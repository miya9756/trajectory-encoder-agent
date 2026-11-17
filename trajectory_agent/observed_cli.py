"""Supervised local-file compression for bounded observed XYZ fields."""

from __future__ import annotations
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
from trajectory_common import platform_limits as resource
import shutil
import stat
import sys
import tempfile
import time

from trajectory_common import experiment_runtime as runtime
from trajectory_common import catalogue

PROFILES = catalogue.PROFILES['observed-field']
from trajectory_common.publication import publish_directory

MAX_FILE_BYTES = 64 << 20
MAX_JSON_BYTES = 256 << 10
IO_RESERVE = 4 << 20
FIELDS = ('positions', 'times', 'valid', 'track_ids', 'organ_labels')


def _integer(value, low, high, name):
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(name + ' must be an integer') from error
    if str(number) != str(value) or not low <= number <= high:
        raise argparse.ArgumentTypeError(name + f' must be in [{low},{high}]')
    return number


def _positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('value must be finite and positive')
    return number


def _wall(value):
    number = _positive(value)
    if number > 120:
        raise argparse.ArgumentTypeError('whole action wall seconds must be <=120')
    return number


def _decoder(value):
    if '=' not in value:
        raise argparse.ArgumentTypeError('use FAMILY=/trusted/installed/binary')
    family, path = value.split('=', 1)
    if family not in ('mdz', 'hrtc', 'hevc') or not path or '\0' in path:
        raise argparse.ArgumentTypeError(
            'optional observed decoder family must be mdz, hrtc or hevc (FFmpeg)'
        )
    return family, path


def parser():
    result = argparse.ArgumentParser(prog='trajectory', description=__doc__)
    commands = result.add_subparsers(dest='command', required=True)
    command = commands.add_parser(
        'compress', help='Select and publish a complete bounded observed field'
    )
    command.add_argument('positions', type=Path)
    for name in FIELDS[1:]:
        command.add_argument('--' + name.replace('_', '-'), type=Path)
    command.add_argument('--epsilon', type=_positive, required=True)
    command.add_argument('--output-dir', type=Path, required=True)
    command.add_argument(
        '--profile',
        choices=tuple(PROFILES),
        default=catalogue.DEFAULT_PROFILES['observed-field'],
        help='sparse, the default, needs no installed program; with-sparse adds the author rows; with-video adds PLAS CPU + HEVC; with-video-cuda explicitly requests upstream PLAS CUDA + HEVC; with-bases adds the integer linear base under MDZ; with-rig also offers a fitted rig',
    )
    command.add_argument('--candidate', action='append', default=None)
    command.add_argument('--objective', choices=('plain', 'compact'), default='plain')
    command.add_argument('--decoder', action='append', type=_decoder, default=[])
    command.add_argument(
        '--plas-python',
        type=Path,
        help='trusted installed Python with CUDA PyTorch and upstream PLAS, for plas-hevc-cuda only; requires --memory-mib 8192 (512 MiB GPU cap); no CPU fallback',
    )
    for flag, low, high, default in (
        ('memory-mib', 64, 8192, 768),
        ('work-mib', 1, 256, 256),
        ('disk-mib', 1, 256, 256),
        ('cpu-seconds', 1, 120, 120),
        ('batch-tracks', 1, 256, 128),
    ):
        command.add_argument(
            '--' + flag,
            type=lambda value, a=low, b=high, n=flag: _integer(value, a, b, n),
            default=default,
            help='explicit process cap; default 768 MiB, PLAS CUDA helper requires 8192 MiB'
            if flag == 'memory-mib'
            else None,
        )
    command.add_argument('--wall-seconds', type=_wall, default=120.0)
    return result


def _path(value, *, new=False):
    path = Path(os.path.abspath(value))
    if any(parent.is_symlink() for parent in path.parents) or path.is_symlink():
        raise ValueError('Observed-field paths must not traverse symlinks')
    if new:
        if os.path.lexists(path):
            raise FileExistsError('Output must be new: ' + str(path))
        if not path.parent.is_dir():
            raise ValueError('Output parent must already exist')
    elif not path.is_file():
        raise ValueError('Observed-field input must be a regular file')
    return path


def _stamp(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _input(path, deadline, *, expected=None):
    fd = os.open(path, os.O_RDONLY | resource.NOFOLLOW | resource.NONBLOCK)
    with os.fdopen(fd, 'rb', buffering=0) as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= MAX_FILE_BYTES:
            raise ValueError('Each input must be a nonempty regular file <=64MiB')
        if expected is not None and expected['stat'] != _stamp(before):
            raise ValueError('Original source file changed before/during compression')
        digest = hashlib.sha256()
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError('Whole action deadline exhausted while hashing source')
            block = handle.read(1 << 20)
            if not block:
                break
            digest.update(block)
        if _stamp(os.fstat(handle.fileno())) != _stamp(before) or _stamp(path.stat()) != _stamp(
            before
        ):
            raise ValueError('Original source file changed during hashing')
    row = dict(path=str(path), stat=_stamp(before), bytes=before.st_size, sha256=digest.hexdigest())
    if expected is not None and row != expected:
        raise ValueError('Original source file content changed')
    return row


def _json(path, value):
    raw = (
        json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n'
    ).encode()
    if len(raw) > MAX_JSON_BYTES:
        raise MemoryError('Observed-field metadata exceeds256KiB')
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('wb') as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _disk(path, cap, *, live=False):
    total = 0
    entries = 0
    pending = [(Path(path), 0)]
    while pending:
        directory, depth = pending.pop()
        if depth > 12:
            raise MemoryError('Observed-field staging exceeds bounded nesting')
        with os.scandir(directory) as children:
            for child in children:
                entries += 1
                if entries > 8192:
                    raise MemoryError('Observed-field staging exceeds8192 filesystem entries')
                try:
                    info = child.stat(follow_symlinks=False)
                except FileNotFoundError:
                    if live:
                        continue
                    raise
                if stat.S_ISLNK(info.st_mode):
                    raise ValueError('Observed-field staging must not contain symlinks')
                if stat.S_ISDIR(info.st_mode):
                    pending.append((Path(child.path), depth + 1))
                elif stat.S_ISREG(info.st_mode):
                    total += info.st_size
                    if total > cap:
                        raise MemoryError(
                            'Observed-field staging, logs and author scratch exceed disk cap'
                        )
    return total


def _limits(request, *, worker):
    limits = dict(
        runtime.REFERENCE_LIMITS,
        parent_soft_address_space_bytes=128 << 20,
        parent_hard_address_space_bytes=max(2 << 30, request['memory_mib'] << 20),
        worker_soft_address_space_bytes=request['memory_mib'] << 20,
        worker_hard_address_space_bytes=request['memory_mib'] << 20,
        trial_cpu_upper_bound_seconds=request['cpu_seconds'],
    )
    runtime.install_limits(worker, limits=limits, parent_cpu_seconds=request['cpu_seconds'])
    disk = request['disk_mib'] << 20
    inherited = resource.getrlimit(resource.RLIMIT_FSIZE)[1]
    cap = disk if inherited == resource.RLIM_INFINITY else min(disk, inherited)
    resource.setrlimit(resource.RLIMIT_FSIZE, (cap, cap))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return dict(
        installed_before_numerical_imports=True,
        affinity=resource.affinity(),
        platform_limits=resource.report(),
        address_space_bytes=list(resource.getrlimit(resource.RLIMIT_AS)),
        cpu_seconds=list(resource.getrlimit(resource.RLIMIT_CPU)),
        file_bytes=list(resource.getrlimit(resource.RLIMIT_FSIZE)),
        thread_environment={key: os.environ[key] for key in runtime.THREAD_ENVIRONMENT},
    )


def _load(request, stack):
    import numpy as np
    from trajectory_common.npy_io import NpyReader
    from trajectory_agent.observed import MAX_TRACKS, MAX_FRAMES, MAX_SAMPLES

    readers = {
        name: stack.enter_context(NpyReader(Path(row['path'])))
        for name, row in request['inputs'].items()
    }
    source = readers['positions']
    if (
        len(source.shape) != 3
        or source.shape[2] != 3
        or source.dtype not in (np.dtype('float32'), np.dtype('float64'))
    ):
        raise ValueError('Positions must be a native float32/64 (tracks,frames,3) C-order NPY')
    n, frames, _ = source.shape
    if not 1 <= n <= MAX_TRACKS or not 1 <= frames <= MAX_FRAMES or n * frames > MAX_SAMPLES:
        raise ValueError('Field exceeds bounded observed scope; use the streaming workflow')
    for name, reader in readers.items():
        if name == 'times' and (reader.shape != (frames,) or reader.dtype != np.float64):
            raise ValueError('Timestamps must be an exact float64 vector')
        if name == 'valid' and (reader.shape != (n, frames) or reader.dtype != np.bool_):
            raise ValueError('Visibility must be an exact boolean row-time array')
        if name in ('track_ids', 'organ_labels') and (
            reader.shape != (n,)
            or reader.dtype.kind not in 'iu'
            or reader.dtype.itemsize > 8
            or not reader.dtype.isnative
        ):
            raise ValueError('Identities and labels must be native-endian integer vectors <=8bytes')
    loaded = sum(math.prod(reader.shape) * reader.dtype.itemsize for reader in readers.values())
    work = (request['work_mib'] << 20) - loaded - IO_RESERVE
    if work < 20 << 20:
        raise MemoryError('Original input arrays plus I/O leave insufficient selector workspace')
    values = {}
    for name, reader in readers.items():
        expected = request['inputs'][name]
        fingerprint = reader.fingerprint(deadline=request['deadline'])
        if fingerprint['sha256'] != expected['sha256'] or fingerprint['bytes'] != expected['bytes']:
            raise ValueError('Original NPY source changed before reading')
        values[name] = reader.read(math.prod(reader.shape)).reshape(reader.shape)
    return values, readers, loaded, work


def _worker(request_path):
    if request_path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError('Observed-field request exceeds metadata cap')
    request = json.loads(request_path.read_text())
    for name, low, high in (
        ('memory_mib', 64, 8192),
        ('work_mib', 1, 256),
        ('disk_mib', 1, 256),
        ('cpu_seconds', 1, 120),
        ('batch_tracks', 1, 256),
    ):
        if type(request.get(name)) is not int or not low <= request[name] <= high:
            raise ValueError('Invalid observed-field worker limit')
    if not math.isfinite(request.get('deadline', float('nan'))):
        raise ValueError('Invalid whole-action deadline')
    actual = _limits(request, worker=True)
    # Numerical caches belong to this action's monitored disk allowance, even
    # when the caller exported a different global Numba cache directory.
    jit_cache = request_path.parent / 'scratch' / 'numba'
    jit_cache.mkdir(parents=True, exist_ok=True)
    os.environ['NUMBA_CACHE_DIR'] = str(jit_cache)
    actual['jitcache_scope'] = 'monitored per-action scratch'
    result_path = request_path.parent / 'result.json'
    stage = Path(request['stage'])
    try:
        from trajectory_agent.observed import select_field_encoder

        with ExitStack() as stack:
            values, readers, loaded, work = _load(request, stack)
            blob, plan = select_field_encoder(
                values['positions'],
                values.get('times'),
                values.get('valid'),
                request['epsilon'],
                track_ids=values.get('track_ids'),
                organ_labels=values.get('organ_labels'),
                decoder_binaries=request['decoders'],
                profile=request['profile'],
                candidates=request['candidates'],
                plas_python=request.get('plas_python'),
                objective=request['objective'],
                batch_tracks=request['batch_tracks'],
                max_work_bytes=work,
                wall_seconds=min(120.0, request['deadline'] - time.monotonic()),
                progress=lambda snapshot: _json(request_path.parent / 'progress.json', snapshot),
            )
            for name, reader in readers.items():
                fingerprint = reader.fingerprint(deadline=request['deadline'])
                if fingerprint['sha256'] != request['inputs'][name]['sha256']:
                    raise ValueError('Original NPY source changed during selection')
            if len(blob) + (2 << 20) > request['disk_mib'] << 20:
                raise MemoryError('Accepted archive plus publication metadata exceed disk cap')
            with (stage / 'archive.trc').open('xb') as handle:
                handle.write(blob)
                handle.flush()
                os.fsync(handle.fileno())
            _json(stage / 'decision.json', plan)
            result = dict(
                status='pass',
                scope='bounded-observed-field',
                complete_bytes=len(blob),
                archive_sha256=hashlib.sha256(blob).hexdigest(),
                selected=plan['selected']['label'],
                objective=request['objective'],
                original_source_error_reaudited=True,
                original_inputs=request['inputs'],
                source_fingerprint_sha256=plan['source_fingerprint_sha256'],
                actual_worker_limits=actual,
                original_input_array_bytes=loaded,
                selector_workspace_bytes=work,
                reserved_io_bytes=IO_RESERVE,
                worker_usage=runtime.worker_usage(),
            )
            _disk(request_path.parent, request['disk_mib'] << 20)
            if time.monotonic() >= request['deadline']:
                raise TimeoutError('Whole action deadline exhausted before acceptance')
            _json(result_path, result)
            return 0
    except Exception as error:
        (stage / 'archive.trc').unlink(missing_ok=True)
        plan = getattr(error, 'plan', None)
        if plan is not None:
            _json(request_path.parent / 'progress.json', plan)
        _json(
            result_path,
            dict(
                status='failed',
                complete_bytes=None,
                error_type=type(error).__name__,
                error=str(error)[:2048],
                actual_worker_limits=actual,
            ),
        )
        return 1


def run(args):
    started = time.monotonic()
    request = dict(
        memory_mib=args.memory_mib,
        work_mib=args.work_mib,
        disk_mib=args.disk_mib,
        cpu_seconds=args.cpu_seconds,
        batch_tracks=args.batch_tracks,
        deadline=started + args.wall_seconds,
        epsilon=args.epsilon,
        profile=args.profile,
        candidates=args.candidate,
        objective=args.objective,
    )
    request['plas_python'] = (
        str(args.plas_python.absolute()) if args.plas_python is not None else None
    )
    parent_limits = _limits(request, worker=False)
    resource.notice()
    target = _path(args.output_dir, new=True)
    inputs = {
        name: _input(_path(getattr(args, name)), request['deadline'])
        for name in FIELDS
        if getattr(args, name) is not None
    }
    if len({family for family, _ in args.decoder}) != len(args.decoder):
        raise ValueError('Each optional decoder family may be supplied once')
    # Keep missing explicitly configured dependencies in the ledger, rather than
    # changing candidate quality or aborting otherwise useful native selection.
    decoders = {family: str(Path(path).absolute()) for family, path in args.decoder}
    temporary = Path(tempfile.mkdtemp(prefix='.trajectory-field-', dir=target.parent))
    stage = temporary / 'output'
    stage.mkdir()
    scratch = temporary / 'scratch'
    scratch.mkdir()
    request.update(stage=str(stage), inputs=inputs, decoders=decoders)
    _json(temporary / 'request.json', request)
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    failed = True
    try:
        execution = runtime.execute_worker(
            temporary,
            root=Path(__file__).resolve().parents[1],
            worker_module='trajectory_agent.observed',
            wall_seconds=max(0.001, request['deadline'] - time.monotonic()),
            scratch=scratch,
            monitor=lambda: _disk(temporary, args.disk_mib << 20, live=True),
        )
        result_path = temporary / 'result.json'
        if not result_path.is_file() or result_path.stat().st_size > MAX_JSON_BYTES:
            raise RuntimeError(
                'Observed worker exited without accepted result; exit='
                + str(execution['returncode'])
            )
        result = json.loads(result_path.read_text())
        if execution['timed_out'] or execution['returncode'] != 0 or result.get('status') != 'pass':
            raise RuntimeError(
                result.get('error_type', 'WorkerError')
                + ': '
                + result.get('error', 'Observed worker failed')
            )
        for row in inputs.values():
            _input(Path(row['path']), request['deadline'], expected=row)
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        result.update(
            output_dir=str(target),
            resource_measurements=dict(
                supervisor_wall_seconds=time.monotonic() - started,
                worker_tree_cpu_seconds=(usage.ru_utime + usage.ru_stime)
                - (before.ru_utime + before.ru_stime),
                max_individual_child_rss_mib=usage.ru_maxrss / 1024,
                actual_parent_limits=parent_limits,
                requested_workspace_bytes=args.work_mib << 20,
                output_disk_cap_bytes=args.disk_mib << 20,
                concurrent_process_address_space_upper_bound_bytes=(
                    128 + args.memory_mib + args.memory_mib
                )
                << 20,
            ),
        )
        _json(stage / 'summary.json', result)
        _disk(temporary, args.disk_mib << 20)
        if time.monotonic() >= request['deadline']:
            raise TimeoutError('Whole action deadline exhausted before atomic publication')
        publish_directory(stage, target)
        failed = False
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except BaseException as error:
        try:
            _json(
                temporary / 'supervisor-failure.json',
                dict(
                    status='failed',
                    complete_bytes=None,
                    error_type=type(error).__name__,
                    error=str(error)[:2048],
                    resource_measurement_missing_reason='final_worker_tree_total_not_accepted_after_supervisor_failure',
                    worker_result_scope='producer snapshot only; supervisor rejected publication',
                    worker_tree_cpu_seconds=None,
                    max_individual_child_rss_mib=None,
                ),
            )
        except Exception:
            pass
        raise
    finally:
        if failed:
            # Retain diagnostics, never an unaccepted archive, after abnormal
            # exit/timeout. A raced/pre-existing failure path is never replaced.
            (stage / 'archive.trc').unlink(missing_ok=True)
            shutil.rmtree(scratch, ignore_errors=True)
            failure = target.with_name(target.name + '.failure')
            try:
                publish_directory(temporary, failure)
                temporary = None
                print('Failure evidence: ' + str(failure), file=sys.stderr)
            except OSError:
                print('Failure evidence retained: ' + str(temporary), file=sys.stderr)
                temporary = None
        if temporary is not None:
            shutil.rmtree(temporary)


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) == 2 and arguments[0] == '--worker':
        return _worker(Path(arguments[1]))
    args = parser().parse_args(arguments)
    try:
        return run(args)
    except Exception as error:
        print(
            'trajectory-field: ' + type(error).__name__ + ': ' + str(error)[:2048], file=sys.stderr
        )
        return 1
