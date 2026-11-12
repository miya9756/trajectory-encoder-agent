"""Bounded transactional I/O for the supported in-memory archive decoder.

File streams use ``trajectory-codec decode``; indexed .mseq files use
``trajectory-mesh-sequence decode``; browser bundles use their web player.
This CLI never assumes access to the original source trajectories.
All numerical work runs in a fresh supervised process with limits installed
before numerical imports; the parent owns publication and failure cleanup.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time

from trajectory_common.archive_registry import AUTHOR_FAMILIES, MAX_DECODER_BINARY_BYTES
from trajectory_common.publication import publish_directory as _publish_directory

MAX_INPUT_BYTES = 64 << 20
MAX_METADATA_BYTES = 1 << 20
IO_RESERVE = 4 << 20
CHUNK_BYTES = 64 << 10
FAMILIES = AUTHOR_FAMILIES
FIELDS = (
    ('positions', 'X.npy'),
    ('times', 'times.npy'),
    ('valid', 'valid.npy'),
    ('track_ids', 'track_ids.npy'),
    ('original_track_ids', 'original_track_ids.npy'),
    ('organ_labels', 'organ_labels.npy'),
    ('triangles', 'triangles.npy'),
    ('retained_tracks', 'retained_tracks.npy'),
    ('source_valid', 'source_valid.npy'),
)
NO_SOURCE_AUDIT = 'Original source trajectories were not provided; original-source position error was not re-audited.'


def _integer(value, low, high, label):
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(label + ' must be an integer') from error
    if str(result) != str(value) or not low <= result <= high:
        raise argparse.ArgumentTypeError(label + f' must be in [{low},{high}]')
    return result


def _wall(value):
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError('wall seconds must be finite and positive') from error
    if not math.isfinite(result) or not 0 < result <= 90:
        raise argparse.ArgumentTypeError('wall seconds must be in (0,90]')
    return result


def _decoder(value):
    if '=' not in value:
        raise argparse.ArgumentTypeError('decoder must be FAMILY=/trusted/path')
    family, path = value.split('=', 1)
    if family not in FAMILIES or not path or '\0' in path:
        raise argparse.ArgumentTypeError('decoder family must be ' + ', '.join(FAMILIES))
    return family, path


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    decode = commands.add_parser('decode', help='Decode one bounded archive to a new directory')
    decode.add_argument('input', type=Path)
    decode.add_argument('--output-dir', type=Path, required=True)
    decode.add_argument('--decoder', action='append', type=_decoder, default=[])
    compact = commands.add_parser(
        'compact', help='Losslessly envelope one already accepted archive'
    )
    compact.add_argument('input', type=Path)
    compact.add_argument('-o', '--output', type=Path, required=True)
    for command in (decode, compact):
        command.add_argument(
            '--memory-mib', type=lambda v: _integer(v, 64, 768, 'memory MiB'), default=768
        )
        command.add_argument(
            '--work-mib', type=lambda v: _integer(v, 1, 256, 'workspace MiB'), default=256
        )
        command.add_argument(
            '--disk-mib', type=lambda v: _integer(v, 1, 256, 'output disk MiB'), default=256
        )
        command.add_argument(
            '--cpu-seconds', type=lambda v: _integer(v, 1, 90, 'CPU seconds'), default=90
        )
        command.add_argument('--wall-seconds', type=_wall, default=90.0)
    return p


def _path(value, *, new=False):
    path = Path(os.path.abspath(value))
    # Reject symlinks in both the input and publication path, including parents.
    for parent in reversed(path.parents):
        if parent.is_symlink():
            raise ValueError('Archive input/output paths must not traverse symlinks')
    if path.is_symlink():
        raise ValueError('Archive input/output paths must not be symlinks')
    if new:
        if os.path.lexists(path):
            raise FileExistsError('Output must be new: ' + str(path))
        if not path.parent.is_dir():
            raise ValueError('Output parent directory must already exist')
    elif not path.is_file():
        raise ValueError('Input must be a regular file')
    return path


def _stamp(st):
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]


def _input(path, *, expected=None, read=False):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb', buffering=0) as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= MAX_INPUT_BYTES:
            raise ValueError('Input must be a nonempty regular archive of at most 64 MiB')
        if expected is not None and _stamp(before) != expected['stat']:
            raise ValueError('Input archive changed before decoding')
        if read:
            blob = handle.read(before.st_size + 1)
            digest = hashlib.sha256(blob).hexdigest()
            if len(blob) != before.st_size:
                raise ValueError('Input archive size changed while reading')
        else:
            digest = hashlib.sha256()
            for block in iter(lambda: handle.read(CHUNK_BYTES), b''):
                digest.update(block)
            digest = digest.hexdigest()
            blob = None
        if _stamp(os.fstat(handle.fileno())) != _stamp(before):
            raise ValueError('Input archive changed while reading')
    if expected is not None and digest != expected['sha256']:
        raise ValueError('Input archive content changed')
    return blob, dict(path=str(path), bytes=before.st_size, sha256=digest, stat=_stamp(before))


def _limits(request, *, worker):
    allowed = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {min(allowed)})
    for name in (
        'OPENBLAS_NUM_THREADS',
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS',
        'NUMBA_NUM_THREADS',
        'NUMEXPR_NUM_THREADS',
        'OMP_THREAD_LIMIT',
    ):
        os.environ[name] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    memory = request['memory_mib'] << 20
    requested_hard = memory if worker else max(memory, 128 << 20)
    inherited_hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    hard = (
        requested_hard
        if inherited_hard == resource.RLIM_INFINITY
        else min(requested_hard, inherited_hard)
    )
    soft = hard if worker else min(128 << 20, hard)
    resource.setrlimit(resource.RLIMIT_AS, (soft, hard))
    inherited_cpu = resource.getrlimit(resource.RLIMIT_CPU)[1]
    cpu = (
        request['cpu_seconds']
        if inherited_cpu == resource.RLIM_INFINITY
        else min(request['cpu_seconds'], inherited_cpu)
    )
    resource.setrlimit(resource.RLIMIT_CPU, (cpu if worker else min(10, cpu), cpu))
    inherited_file = resource.getrlimit(resource.RLIMIT_FSIZE)[1]
    disk = request['disk_mib'] << 20
    file_limit = disk if inherited_file == resource.RLIM_INFINITY else min(disk, inherited_file)
    resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, file_limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return dict(
        stage='before-numerical-imports',
        affinity=sorted(os.sched_getaffinity(0)),
        address_space_bytes=list(resource.getrlimit(resource.RLIMIT_AS)),
        cpu_seconds=list(resource.getrlimit(resource.RLIMIT_CPU)),
        file_bytes=list(resource.getrlimit(resource.RLIMIT_FSIZE)),
        thread_environment={
            name: os.environ[name]
            for name in (
                'OPENBLAS_NUM_THREADS',
                'OMP_NUM_THREADS',
                'MKL_NUM_THREADS',
                'NUMBA_NUM_THREADS',
                'NUMEXPR_NUM_THREADS',
                'OMP_THREAD_LIMIT',
            )
        },
    )


def _json(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    if len(raw) > MAX_METADATA_BYTES:
        raise MemoryError('Archive metadata exceeds 1 MiB')
    with path.open('wb') as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())


class _Disk:
    def __init__(self, maximum):
        self.maximum, self.used = maximum, 0

    def write(self, handle, value):
        if self.used + len(value) > self.maximum:
            raise MemoryError('Decoded output exceeds the explicit disk budget')
        handle.write(value)
        self.used += len(value)


def _array(path, value, disk):
    """Write an exact C-order NPY with at most a 64 KiB numerical buffer."""
    import numpy as np

    if (
        not isinstance(value, np.ndarray)
        or value.dtype.kind not in 'biuf'
        or value.dtype.hasobject
        or value.ndim > 3
        or value.dtype.itemsize > 8
    ):
        raise ValueError('Decoded fields must be plain bounded numerical arrays')
    descr = dict(descr=value.dtype.str, fortran_order=False, shape=value.shape)
    header = repr(descr).encode('ascii')
    header += b' ' * ((-12 - len(header) - 1) % 64) + b'\n'
    digest = hashlib.sha256()
    with path.open('xb') as handle:
        prefix = b'\x93NUMPY\x02\x00' + struct.pack('<I', len(header)) + header
        disk.write(handle, prefix)
        digest.update(prefix)
        iterator = np.nditer(
            value,
            flags=['external_loop', 'buffered', 'zerosize_ok'],
            op_flags=['readonly'],
            order='C',
            buffersize=max(1, CHUNK_BYTES // value.dtype.itemsize),
        )
        for chunk in iterator:
            raw = memoryview(np.ascontiguousarray(chunk)).cast('B')
            disk.write(handle, raw)
            digest.update(raw)
        handle.flush()
        os.fsync(handle.fileno())
    return dict(
        file=path.name,
        shape=list(value.shape),
        dtype=value.dtype.str,
        array_bytes=value.nbytes,
        file_bytes=path.stat().st_size,
        sha256=digest.hexdigest(),
    )


def _worker(request_path):
    if request_path.stat().st_size > 64 << 10:
        raise ValueError('Archive worker request exceeds 64 KiB')
    request = json.loads(request_path.read_text())
    # The supervisor creates this request; revalidate its finite resource caps.
    for name, low, high in (
        ('memory_mib', 64, 768),
        ('work_mib', 1, 256),
        ('disk_mib', 1, 256),
        ('cpu_seconds', 1, 90),
    ):
        if type(request.get(name)) is not int or not low <= request[name] <= high:
            raise ValueError('Invalid worker resource limit')
    actual = _limits(request, worker=True)
    stage = Path(request['stage'])
    result_path = request_path.parent / 'result.json'
    try:
        if request['input']['bytes'] * 2 + IO_RESERVE > request['work_mib'] << 20:
            raise MemoryError('Input reading and I/O buffers exceed workspace')
        blob, identity = _input(
            Path(request['input']['path']), expected=request['input'], read=True
        )
        if blob.startswith(b'TRCSTREAM1\n'):
            raise ValueError(
                'File streams use trajectory-codec decode INPUT -o NEW.npy; this command accepts bounded complete archives'
            )
        if blob.startswith(b'MSEQ0001'):
            raise ValueError(
                'Indexed mesh sequences use trajectory-mesh-sequence decode INPUT -o NEW.npy'
            )
        if blob.startswith((b'TVIEW001', b'BTRJ')):
            raise ValueError('Browser playback bundles use their existing web player')
        wall = request['deadline'] - time.monotonic()
        if wall <= 0:
            raise TimeoutError('Archive action exhausted its whole-action wall budget')
        work = (request['work_mib'] << 20) - IO_RESERVE
        if request['action'] == 'decode':
            from trajectory_agent.archive import decode_archive

            record = decode_archive(
                blob,
                decoder_binaries=request['decoders'],
                max_work_bytes=work,
                wall_seconds=wall,
                threads=1,
            )
            disk_bytes = request['disk_mib'] << 20
            disk = _Disk(disk_bytes - min(2 << 20, disk_bytes // 2))
            fields = {}
            for attr, filename in FIELDS:
                value = getattr(record, attr, None)
                if value is not None:
                    fields[attr] = _array(stage / filename, value, disk)
            if not {'positions', 'times'}.issubset(fields):
                raise ValueError('Decoder did not return positions and timestamps')
            metadata = dict(
                schema=1,
                operation='decode',
                input=identity,
                decoded_fields=fields,
                decoded_metadata=getattr(record, 'metadata', {}),
                original_source_error_reaudited=False,
                source_audit_note=NO_SOURCE_AUDIT,
                actual_worker_limits=actual,
                output_array_file_bytes=disk.used,
            )
            _json(stage / 'metadata.json', metadata)
            result = dict(status='pass', operation='decode', manifest=metadata)
        elif request['action'] == 'compact':
            from trajectory_codec import archive_envelope

            wrapped = archive_envelope.compact(blob, max_work_bytes=work)
            receipt = archive_envelope.unpack(wrapped, max_work_bytes=work)
            if receipt.inner != blob:
                raise ValueError('Compaction did not preserve exact inner archive bytes')
            disk_bytes = request['disk_mib'] << 20
            if len(wrapped) + min(2 << 20, disk_bytes // 2) > disk_bytes:
                raise MemoryError('Compact output exceeds the explicit disk budget')
            with (stage / 'archive.trc').open('xb') as handle:
                for first in range(0, len(wrapped), CHUNK_BYTES):
                    handle.write(memoryview(wrapped)[first : first + CHUNK_BYTES])
                handle.flush()
                os.fsync(handle.fileno())
            result = dict(
                status='pass',
                operation='compact',
                input=identity,
                complete_bytes=len(wrapped),
                sha256=hashlib.sha256(wrapped).hexdigest(),
                inner_sha256=identity['sha256'],
                exact_inner_bytes_preserved=True,
                envelope=receipt.metadata,
                actual_worker_limits=actual,
                original_source_error_reaudited=False,
                source_audit_note=NO_SOURCE_AUDIT,
            )
        else:
            raise ValueError('Unknown archive worker action')
        _input(Path(request['input']['path']), expected=request['input'])
        if time.monotonic() > request['deadline']:
            raise TimeoutError('Archive action exhausted its whole-action wall budget')
        _json(result_path, result)
        return 0
    except Exception as error:
        _json(
            result_path,
            dict(status='failed', error_type=type(error).__name__, error=str(error)[:2048]),
        )
        return 1


def _directory_bytes(path, *, live=False):
    total = 0
    for root, dirs, files in os.walk(path):
        for name in dirs + files:
            item = Path(root) / name
            try:
                info = item.lstat()
            except FileNotFoundError:
                if live:
                    # Author adapters create/remove scratch files while the
                    # supervisor monitors them; the post-exit check is strict.
                    continue
                raise
            if stat.S_ISLNK(info.st_mode):
                raise ValueError('Worker staging must not contain symlinks')
            if stat.S_ISREG(info.st_mode):
                total += info.st_size
    return total


def _signal(signum, frame):
    raise TimeoutError('Archive supervisor interrupted or exhausted its CPU budget')


def run(args):
    started = time.monotonic()
    request = dict(
        memory_mib=args.memory_mib,
        work_mib=args.work_mib,
        disk_mib=args.disk_mib,
        cpu_seconds=args.cpu_seconds,
        deadline=started + args.wall_seconds,
        action=args.command,
    )
    parent_limits = _limits(request, worker=False)
    previous = {s: signal.signal(s, _signal) for s in (signal.SIGTERM, signal.SIGXCPU)}
    temporary = None
    process = None
    try:
        source = _path(args.input)
        target = _path(args.output_dir if args.command == 'decode' else args.output, new=True)
        _, identity = _input(source)
        if identity['bytes'] * 2 + IO_RESERVE > args.work_mib << 20:
            raise MemoryError('Input reading and I/O buffers exceed workspace')
        decoders = {}
        dependencies = getattr(args, 'decoder', [])
        if len({family for family, _ in dependencies}) != len(dependencies):
            raise ValueError('Each decoder family may be supplied only once')
        for family, binary in dependencies:
            # This is an explicit trusted dependency, not an archive-selected
            # I/O path. Resolve installed launchers before adapter hash checks.
            installed = Path(binary).resolve(strict=True)
            if (
                not installed.is_file()
                or not os.access(installed, os.X_OK)
                or not 0 < installed.stat().st_size <= MAX_DECODER_BINARY_BYTES[family]
            ):
                raise ValueError('Decoder must resolve to a bounded installed executable')
            decoders[family] = str(installed)
        temporary = Path(tempfile.mkdtemp(prefix='.trajectory-archive-', dir=target.parent))
        stage = temporary / 'output'
        stage.mkdir()
        scratch = temporary / 'scratch'
        scratch.mkdir()
        request.update(input=identity, stage=str(stage), decoders=decoders)
        request_path = temporary / 'request.json'
        _json(request_path, request)
        env = dict(os.environ, TMPDIR=str(scratch))
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        with (temporary / 'worker.log').open('wb') as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    '-m',
                    'trajectory_agent.archive_cli',
                    '--worker',
                    str(request_path),
                ],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            while process.poll() is None:
                remaining = request['deadline'] - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('Archive action exceeded its whole-action wall budget')
                if (
                    _directory_bytes(temporary, live=True) > args.disk_mib << 20
                    or log.tell() > 1 << 20
                ):
                    raise MemoryError('Archive staging/logs exceed the explicit disk budget')
                try:
                    process.wait(timeout=min(0.1, remaining))
                except subprocess.TimeoutExpired:
                    pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        result_path = temporary / 'result.json'
        if not result_path.is_file() or result_path.stat().st_size > MAX_METADATA_BYTES:
            raise RuntimeError('Archive worker exited without a complete result')
        result = json.loads(result_path.read_text())
        if process.returncode != 0 or result.get('status') != 'pass':
            raise RuntimeError(
                result.get('error_type', 'WorkerError')
                + ': '
                + result.get('error', 'Archive worker failed')
            )
        if _directory_bytes(temporary) > args.disk_mib << 20:
            raise MemoryError('Archive staging exceeds the explicit disk budget')
        _input(source, expected=identity)
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        resources = dict(
            supervisor_wall_seconds=time.monotonic() - started,
            worker_tree_cpu_seconds=(usage.ru_utime + usage.ru_stime)
            - (before.ru_utime + before.ru_stime),
            max_individual_child_rss_mib=usage.ru_maxrss / 1024,
            actual_parent_limits=parent_limits,
            requested_workspace_bytes=args.work_mib << 20,
            reserved_io_bytes=IO_RESERVE,
            output_disk_cap_bytes=args.disk_mib << 20,
        )
        if args.command == 'decode':
            manifest = result['manifest']
            manifest['resource_measurements'] = resources
            _json(stage / 'metadata.json', manifest)
            if _directory_bytes(temporary) > args.disk_mib << 20:
                raise MemoryError('Decoded manifest exceeds output disk budget')
            if time.monotonic() > request['deadline']:
                raise TimeoutError('Archive action exceeded its whole-action wall budget')
            _publish_directory(stage, target)
            summary = dict(
                status='pass',
                operation='decode',
                output_dir=str(target),
                fields=list(manifest['decoded_fields']),
                original_source_error_reaudited=False,
                resource_measurements=resources,
            )
        else:
            if time.monotonic() > request['deadline']:
                raise TimeoutError('Archive action exceeded its whole-action wall budget')
            os.link(stage / 'archive.trc', target)
            summary = dict(result, output=str(target), resource_measurements=resources)
        print(json.dumps(summary, sort_keys=True, allow_nan=False))
        return 0
    finally:
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        if temporary is not None:
            shutil.rmtree(temporary)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) == 2 and args[0] == '--worker':
        return _worker(Path(args[1]))
    parsed = parser().parse_args(args)
    try:
        return run(parsed)
    except Exception as error:
        print(
            'trajectory-archive: ' + type(error).__name__ + ': ' + str(error)[:2048],
            file=sys.stderr,
        )
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
