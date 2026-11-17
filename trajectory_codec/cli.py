"""Streaming .npy CLI with hard Linux address-space/CPU limits.

Archive v1 consists of a JSON identity followed by length-prefixed, independently
verified packets. Output is atomically installed only after every batch passes.
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import struct
import time
import tempfile

ARCHIVE_MAGIC = b'TRCSTREAM1\n'
U64 = struct.Struct('<Q')


def set_limits(threads=1, memory_mib=2048, cpu_seconds=3600, *, require_memory_limit=True):
    """Install the process limits; return whether the address-space limit is in force.

    Some platforms (macOS) refuse an address-space limit. A measurement must
    not run without it, so that is an error unless the caller, a tool that
    only displays, passes ``require_memory_limit=False`` and reports it.
    """
    if not 1 <= threads <= 8 or memory_mib < 256 or cpu_seconds < 1:
        raise ValueError('Require threads in [1,8], memory >=256 MiB, CPU seconds >=1')
    for key in (
        'OPENBLAS_NUM_THREADS',
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS',
        'VECLIB_MAXIMUM_THREADS',
        'NUMEXPR_NUM_THREADS',
    ):
        os.environ[key] = '1'
    os.environ['NUMBA_NUM_THREADS'] = str(threads)
    if hasattr(os, 'sched_getaffinity'):
        cpus = sorted(os.sched_getaffinity(0))[:threads]
        os.sched_setaffinity(0, cpus)
    import resource

    requested = int(memory_mib) * (1 << 20)
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    requested = min(requested, hard) if hard != resource.RLIM_INFINITY else requested
    enforced = True
    try:
        resource.setrlimit(resource.RLIMIT_AS, (requested, requested))
    except (ValueError, OSError) as error:
        if require_memory_limit:
            raise OSError(
                'This platform cannot enforce the address-space limit (%s); '
                'selection, encoding and decoding need Linux' % error
            ) from error
        enforced = False
    _, hard_cpu = resource.getrlimit(resource.RLIMIT_CPU)
    cpu = min(cpu_seconds, hard_cpu) if hard_cpu != resource.RLIM_INFINITY else cpu_seconds
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    return enforced


def _read_exact(handle, size):
    data = handle.read(size)
    if len(data) != size:
        raise ValueError('Truncated trajectory archive')
    return data


from trajectory_common.npy_io import NpyReader


def _npy_header(handle, shape, dtype):
    import numpy as np

    np.lib.format.write_array_header_2_0(
        handle, dict(descr=np.dtype(dtype).str, fortran_order=False, shape=tuple(shape))
    )


def encode_file(args):
    import numpy as np
    from trajectory_codec import api

    started = time.monotonic()
    source = NpyReader(args.input)
    api._shape(list(source.shape))
    M, T, D = source.shape
    if source.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('Positions must be float32 or float64')
    # Reject infeasible one-batch shapes before loading even the timestamps.
    if api.workspace_bound((min(M, args.batch_tracks), T, D), args.method) > args.work_mib << 20:
        raise MemoryError('Batch exceeds workspace budget; reduce --batch-tracks')
    if args.times:
        tr = NpyReader(args.times)
        try:
            if tr.shape != (T,) or tr.dtype != np.dtype('float64'):
                raise ValueError('Times file must be a float64 vector with one value per frame')
            times = tr.read(T)
        finally:
            tr.close()
    else:
        times = np.arange(T, dtype=np.float64)
    mask_source = NpyReader(args.valid) if args.valid else None
    if mask_source is not None and (
        mask_source.shape != (M, T) or mask_source.dtype != np.dtype('bool')
    ):
        raise ValueError('Validity file must have boolean (tracks,frames) shape')
    output = Path(args.output)
    if output.resolve() == Path(args.input).resolve():
        raise ValueError('Output must differ from input')
    fd, temporary_path = tempfile.mkstemp(
        prefix=output.name + '.', suffix='.partial', dir=output.parent
    )
    os.close(fd)
    temporary = Path(temporary_path)
    identity = json.dumps(
        dict(
            version=1,
            shape=list(source.shape),
            dtype=source.dtype.str,
            batch_tracks=args.batch_tracks,
        ),
        separators=(',', ':'),
    ).encode()
    total, maximum = 0, 0.0
    try:
        with temporary.open('wb') as handle:
            handle.write(ARCHIVE_MAGIC)
            handle.write(U64.pack(len(identity)))
            handle.write(identity)
            for first in range(0, M, args.batch_tracks):
                if time.monotonic() - started > args.wall_seconds:
                    raise TimeoutError('Wall-time budget exhausted; no completed archive published')
                count = min(args.batch_tracks, M - first)
                block = source.read(count * T * D).reshape(count, T, D)
                mask = (
                    mask_source.read(count * T).reshape(count, T)
                    if mask_source is not None
                    else np.isfinite(block).all(axis=2)
                )
                options = {}
                if getattr(args, 'storage_layout', 'absolute') != 'absolute':
                    options['storage_layout'] = args.storage_layout
                if getattr(args, 'ordering', None):
                    if args.method not in ('grouped-sparse', 'rigid-groups'):
                        raise ValueError('--ordering requires grouped-sparse or rigid-groups')
                    options['ordering_mode' if args.method == 'grouped-sparse' else 'ordering'] = (
                        args.ordering
                    )
                if getattr(args, 'drop_fraction', 0):
                    options['drop_fraction'] = args.drop_fraction
                if getattr(args, 'search_trials', None) is not None:
                    if args.method != 'auto-grouped':
                        raise ValueError('--search-trials requires auto-grouped')
                    options['max_trials'] = args.search_trials
                packet = api.encode(
                    block,
                    times,
                    mask,
                    args.epsilon,
                    args.method,
                    threads=args.threads,
                    max_work_bytes=args.work_mib << 20,
                    verify=True,
                    **options,
                )
                # API verification includes an independent decode/cast/error audit.
                handle.write(U64.pack(len(packet)))
                handle.write(packet)
                total += len(block)
                from trajectory_codec import container

                info = container.packet_info(packet)['metadata']
                progress = dict(tracks=total, of=M, archive_bytes=handle.tell())
                if 'coverage' in info:
                    progress['coverage'] = info['coverage']
                print(json.dumps(progress), flush=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        source.close()
        if mask_source is not None:
            mask_source.close()
    return dict(
        output=str(output),
        tracks=total,
        bytes=output.stat().st_size,
        seconds=time.monotonic() - started,
    )


def decode_file(args):
    import numpy as np
    from trajectory_codec import api

    started = time.monotonic()
    output = Path(args.output)
    destination = [
        output,
        output.with_name(output.stem + '.times.npy'),
        output.with_name(output.stem + '.valid.npy'),
        output.with_name(output.stem + '.retained.npy'),
        output.with_name(output.stem + '.source-valid.npy'),
    ]
    if len({p.resolve() for p in destination}) != 5 or any(
        p.resolve() == Path(args.input).resolve() for p in destination
    ):
        raise ValueError('Input/output paths overlap')
    parts = []
    for p in destination:
        fd, name = tempfile.mkstemp(prefix=p.name + '.', suffix='.partial', dir=p.parent)
        os.close(fd)
        parts.append(Path(name))
    try:
        with open(args.input, 'rb') as handle:
            if _read_exact(handle, len(ARCHIVE_MAGIC)) != ARCHIVE_MAGIC:
                raise ValueError('Unsupported trajectory archive')
            n = U64.unpack(_read_exact(handle, 8))[0]
            if n > 65536:
                raise ValueError('Archive identity too large')
            header = json.loads(_read_exact(handle, n))
            if header.get('version') != 1:
                raise ValueError('Unsupported archive version')
            M, T, D = api._shape(header['shape'])
            dtype = np.dtype(header['dtype'])
            if dtype not in (np.dtype('float32'), np.dtype('float64')):
                raise ValueError('Unsupported archive dtype')
            result = open(parts[0], 'wb')
            validity = open(parts[2], 'wb')
            retained_file = open(parts[3], 'wb')
            source_validity = open(parts[4], 'wb')
            _npy_header(result, (M, T, D), dtype)
            _npy_header(validity, (M, T), np.bool_)
            _npy_header(retained_file, (M,), np.bool_)
            _npy_header(source_validity, (M, T), np.bool_)
            has_coverage = False
            first, timestamps = 0, None
            while first < M:
                if time.monotonic() - started > args.wall_seconds:
                    raise TimeoutError('Wall-time budget exhausted')
                n = U64.unpack(_read_exact(handle, 8))[0]
                if n > args.work_mib << 20:
                    raise MemoryError('Packet exceeds working budget')
                decoded = api.decode(
                    _read_exact(handle, n), max_work_bytes=args.work_mib << 20, threads=args.threads
                )
                count = len(decoded.positions)
                if (
                    decoded.positions.shape[1:] != (T, D)
                    or first + count > M
                    or decoded.positions.dtype != dtype
                ):
                    raise ValueError('Packet dimensions/dtype differ from stream identity')
                if timestamps is None:
                    timestamps = decoded.times
                elif not np.array_equal(timestamps, decoded.times):
                    raise ValueError('Packet timestamps differ')
                result.write(np.ascontiguousarray(decoded.positions).tobytes())
                validity.write(np.ascontiguousarray(decoded.valid).tobytes())
                retained_file.write(
                    np.ascontiguousarray(
                        decoded.retained_tracks
                        if decoded.retained_tracks is not None
                        else np.ones(count, bool)
                    ).tobytes()
                )
                source_validity.write(
                    np.ascontiguousarray(
                        decoded.source_valid if decoded.source_valid is not None else decoded.valid
                    ).tobytes()
                )
                has_coverage |= decoded.retained_tracks is not None
                first += count
                # Stream output without mapping or retaining earlier packets.
                result.flush()
                validity.flush()
            if handle.read(1):
                raise ValueError('Trailing bytes in trajectory archive')
            with open(parts[1], 'wb') as f:
                np.save(f, timestamps, allow_pickle=False)
            result.close()
            validity.close()
            retained_file.close()
            source_validity.close()
        for part, dest in zip(parts[: 5 if has_coverage else 3], destination):
            os.replace(part, dest)
        if not has_coverage:
            for part, dest in zip(parts[3:], destination[3:]):
                part.unlink()
                # These generated sidecars belong to the same output prefix;
                # stale pruning evidence must not describe a newer strict run.
                dest.unlink(missing_ok=True)
    except BaseException:
        for name in ('result', 'validity', 'retained_file', 'source_validity'):
            handle_to_close = locals().get(name)
            if handle_to_close is not None:
                handle_to_close.close()
        for p in parts:
            p.unlink(missing_ok=True)
        raise
    answer = dict(
        output=str(output),
        times=str(destination[1]),
        valid=str(destination[2]),
        tracks=M,
        seconds=time.monotonic() - started,
    )
    if has_coverage:
        answer.update(retained=str(destination[3]), source_valid=str(destination[4]))
    return answer


def parser():
    p = argparse.ArgumentParser(
        description='Stream bounded-error dense trajectory compression (.npy → .trc → .npy)'
    )
    sub = p.add_subparsers(dest='command', required=True)
    for command in ('encode', 'decode'):
        s = sub.add_parser(command)
        s.add_argument('input')
        s.add_argument('-o', '--output', required=True)
        s.add_argument('--threads', type=int, default=1, choices=range(1, 9))
        s.add_argument(
            '--memory-mib',
            type=int,
            default=2048,
            help='hard process address-space ceiling, including runtime/JIT',
        )
        s.add_argument(
            '--work-mib', type=int, default=256, help='conservative per-packet workspace budget'
        )
        s.add_argument(
            '--cpu-seconds',
            type=int,
            default=3600,
            help='hard process CPU-time ceiling (all threads)',
        )
        s.add_argument(
            '--wall-seconds', type=float, default=3600, help='deadline checked between batches'
        )
        if command == 'encode':
            s.add_argument('--times')
            s.add_argument('--valid')
            s.add_argument('--epsilon', type=float, required=True)
            s.add_argument('--method', default='delta2')
            s.add_argument('--batch-tracks', type=int, default=512)
            s.add_argument(
                '--storage-layout',
                choices=(
                    'absolute',
                    'auto',
                    'auto-bitplanes',
                    'absolute-shuffle',
                    'delta',
                    'delta-shuffle',
                    'spatial-delta',
                    'spatial-delta-shuffle',
                    'zigzag-bitplanes',
                    'delta-zigzag-bitplanes',
                ),
                default='absolute',
                help='reversible layout selection for temporal/grouped-sparse methods',
            )
            s.add_argument(
                '--ordering',
                choices=('motion', 'morton', 'plas'),
                help='grouped/rigid ordering; plas is a fixed-pass CPU heuristic',
            )
            s.add_argument(
                '--drop-fraction',
                type=float,
                default=0.0,
                help='explicit max fraction of visible tracks to drop for square tails, 0..0.25; default keeps all',
            )
            s.add_argument(
                '--search-trials',
                type=int,
                choices=range(1, 7),
                help='auto-grouped top-level profile cap (nested model searches also have fixed caps)',
            )
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if not 1 <= args.work_mib <= args.memory_mib or args.wall_seconds <= 0:
        raise ValueError('Invalid memory/deadline settings')
    if args.command == 'encode' and not 1 <= args.batch_tracks <= 4096:
        raise ValueError('batch-tracks must be in [1,4096]')
    set_limits(args.threads, args.memory_mib, args.cpu_seconds)
    answer = encode_file(args) if args.command == 'encode' else decode_file(args)
    import resource

    answer['peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps(answer, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
