"""``trajectory compress|decode|inspect`` for 4EVER scenes, the ``primitives`` scope.

    trajectory compress scene.4ever --allow-reorder -o scene.4evs
    trajectory compress scene.4ever --allow-reorder --position-bound 0.25 \
        --position-bound-unit smallest-axis -o scene.4evs
    trajectory decode scene.4evs -o scene.4ever
    trajectory inspect scene.4evs

``compress`` runs the selection of ``trajectory_agent.primitives`` and writes the
accepted archive and, in a fresh run directory, ``decision.json`` (every
candidate and its audit) and ``summary.json``. ``decode`` writes the ``.4ever``
file the 4EVER viewer opens; ``inspect`` describes a ``.4evs`` or ``.4ever`` file.
Outputs must be new: nothing is overwritten.

Process limits are installed before any numerical import.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
import tempfile
import time

from trajectory_common import platform_limits

MAX_INPUT_BYTES = 1 << 30
FEVER_MAGIC = b'4EVER\0\0\0'
STREAM_MAGIC = b'4EVS\0\0\0\0'


def _integer(low, high, name):
    def parse(value):
        try:
            number = int(value)
        except (TypeError, ValueError) as error:
            raise argparse.ArgumentTypeError(name + ' must be an integer') from error
        if str(number) != str(value) or not low <= number <= high:
            raise argparse.ArgumentTypeError('%s must be in [%d,%d]' % (name, low, high))
        return number

    return parse


def _seconds(value):
    number = float(value)
    if not math.isfinite(number) or not 0 < number <= 6 * 3600:
        raise argparse.ArgumentTypeError('seconds must be finite, positive and at most 21600')
    return number


def _bound(value):
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError('position-bound must be a number') from error
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('position-bound must be finite and positive')
    return number


def parser():
    from trajectory_common import catalogue

    p = argparse.ArgumentParser(prog='trajectory', description=__doc__.split('\n\n')[0])
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('compress', 'decode', 'inspect'):
        s = sub.add_parser(name)
        s.add_argument('input', type=Path)
        if name == 'inspect':
            continue
        s.add_argument('-o', '--output', type=Path, required=True)
        s.add_argument('--memory-mib', type=_integer(256, 65536, 'memory-mib'), default=4096)
        s.add_argument('--work-mib', type=_integer(1, 8192, 'work-mib'), default=3072)
        s.add_argument('--cpu-seconds', type=_integer(1, 6 * 3600, 'cpu-seconds'), default=3600)
        s.add_argument('--wall-seconds', type=_seconds, default=3600.0)
        if name == 'decode':
            continue
        s.add_argument('--output-dir', type=Path, help='run directory; default OUTPUT.run')
        s.add_argument(
            '--allow-reorder',
            action='store_true',
            help='required: the archive does not keep the order of the primitives',
        )
        s.add_argument('--sh', choices=('palette', 'raw'), default='palette')
        s.add_argument('--palette-size', type=_integer(1, 65536, 'palette-size'), default=65536)
        s.add_argument('--kmeans-iters', type=_integer(0, 64, 'kmeans-iters'), default=5)
        s.add_argument('--segment-frames', type=_integer(1, 65536, 'segment-frames'), default=30)
        s.add_argument(
            '--position-bound',
            type=_bound,
            default=None,
            help='let each centre move by at most this distance (default: keep it bit-exact)',
        )
        s.add_argument(
            '--position-bound-unit',
            choices=('scene', 'smallest-axis'),
            default=None,
            help='scene units (the default) or a fraction of the primitive\'s smallest scale',
        )
        s.add_argument(
            '--profile',
            choices=tuple(catalogue.PROFILES['primitives']),
            default=catalogue.DEFAULT_PROFILES['primitives'],
            help='fast (the default) writes the bytes of compress_4ever.py; thorough adds PLAS',
        )
        s.add_argument('--candidate', action='append', default=None)
    return p


def _read(path, magic):
    """``(bytes, identity)`` of a regular input file that starts with ``magic``."""
    fd = os.open(path, os.O_RDONLY | platform_limits.NOFOLLOW | platform_limits.NONBLOCK)
    with os.fdopen(fd, 'rb', buffering=0) as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= MAX_INPUT_BYTES:
            raise ValueError('The input must be a nonempty regular file of at most 1 GiB')
        data = handle.read(before.st_size + 1)
        after = os.fstat(handle.fileno())
    if len(data) != before.st_size or (after.st_size, after.st_mtime_ns) != (
        before.st_size,
        before.st_mtime_ns,
    ):
        raise ValueError('The input changed while it was read')
    if not data.startswith(magic):
        raise ValueError(
            '%s is not a %s file' % (path, '.4ever' if magic == FEVER_MAGIC else '.4evs')
        )
    return data, dict(
        path=str(Path(path).absolute()),
        bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        mtime_ns=before.st_mtime_ns,
    )


def _new(path):
    path = Path(path).absolute()
    if os.path.lexists(path):
        raise FileExistsError('Output must be new: ' + str(path))
    if not path.parent.is_dir():
        raise ValueError('The output directory must exist: ' + str(path.parent))
    return path


def _publish(data, path):
    """Write ``data`` to the new file ``path``: staged, synced, then linked without replacement."""
    handle, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(handle, 'wb') as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def _json(path, value):
    path.write_text(json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + '\n')


def _limits(args):
    from trajectory_codec.cli import set_limits

    set_limits(1, args.memory_mib, args.cpu_seconds)

    def timeout(signum, frame):
        raise TimeoutError('Whole action wall limit exhausted')

    platform_limits.alarm(timeout, args.wall_seconds)
    return dict(
        memory_mib=args.memory_mib,
        work_mib=args.work_mib,
        cpu_seconds=args.cpu_seconds,
        wall_seconds=args.wall_seconds,
        threads=1,
    )


def _stderr_progress(snapshot):
    print('trajectory: ' + json.dumps(snapshot, sort_keys=True), file=sys.stderr, flush=True)


def compress(args, limits):
    from trajectory_agent.primitives import select_primitive_encoder

    if not args.allow_reorder:
        from trajectory_agent.primitives import REORDER_REQUIRED

        raise PermissionError(REORDER_REQUIRED)
    if args.position_bound_unit is not None and args.position_bound is None:
        raise ValueError('--position-bound-unit needs --position-bound')
    output = _new(args.output)
    run = _new(args.output_dir if args.output_dir is not None else Path(str(output) + '.run'))
    source, identity = _read(args.input, FEVER_MAGIC)
    run.mkdir()
    started = time.monotonic()
    try:
        blob, plan = select_primitive_encoder(
            source,
            allow_reorder=True,
            sh=args.sh,
            palette_size=args.palette_size,
            kmeans_iters=args.kmeans_iters,
            segment_frames=args.segment_frames,
            position_bound=args.position_bound,
            position_bound_unit=args.position_bound_unit or 'scene',
            profile=args.profile,
            candidates=args.candidate,
            max_work_bytes=args.work_mib << 20,
            wall_seconds=args.wall_seconds - (time.monotonic() - started),
            progress=_stderr_progress,
        )
    except BaseException as error:
        # Failures are evidence: the plan so far and the reason, never an archive.
        plan = getattr(error, 'plan', None)
        if plan is not None:
            _json(run / 'decision.json', plan)
        _json(
            run / 'failure.json',
            dict(status='failed', error_type=type(error).__name__, error=str(error)[:2048]),
        )
        raise
    _, again = _read(args.input, FEVER_MAGIC)
    if again != identity:
        raise ValueError('The source changed during compression')
    _json(run / 'decision.json', plan)
    _publish(blob, output)
    usage = platform_limits.getrusage(platform_limits.RUSAGE_SELF)
    summary = dict(
        status='pass',
        scope='primitives',
        contract_id=plan['contract_id'],
        input=identity,
        output=dict(path=str(output), bytes=len(blob), sha256=plan['selected']['archive_sha256']),
        selected=plan['selected']['label'],
        ratio=plan['selected']['ratio'],
        primitives=plan['source']['primitives'],
        sh=plan['shared']['sh_mode'],
        palette_entries=plan['shared']['palette_entries'],
        sh_error=plan['selected']['audit']['sh_error'],
        positions=plan['selected']['audit']['positions'],
        audit='every primitive decoded afresh and checked; see decision.json',
        elapsed_seconds=time.monotonic() - started,
        cpu_seconds=usage.ru_utime + usage.ru_stime,
        peak_rss_mib=usage.ru_maxrss / 1024,
        limits=limits,
        platform_limits=platform_limits.report(),
    )
    _json(run / 'summary.json', summary)
    return dict(summary, run=str(run))


def decode(args, limits):
    import importlib

    from trajectory_common.archive_registry import decoder_route
    from trajectory_codec.primitives.stream_archive import KIND, to_4ever

    output = _new(args.output)
    blob, identity = _read(args.input, STREAM_MAGIC)
    route = decoder_route(dict(kind=KIND))
    decoder = getattr(importlib.import_module(route.module), route.entrypoint)
    record = decoder(blob, max_work_bytes=args.work_mib << 20)
    data = to_4ever(record)
    _publish(data, output)
    return dict(
        status='pass',
        input=identity,
        output=dict(path=str(output), bytes=len(data), sha256=hashlib.sha256(data).hexdigest()),
        primitives=record.count,
        sh=record.metadata['sh_mode'],
        primitive_order=record.metadata['primitive_order'],
        audit='decoded without the source; only compress certifies the scene against it',
    )


def inspect(args):
    data, identity = _read(args.input, b'4EV')
    if data.startswith(STREAM_MAGIC):
        from trajectory_codec.primitives.stream_archive import read_index

        index, start = read_index(data)
        parts = {}
        for block in index['blocks']:
            for image in block['images']:
                parts[image['name']] = parts.get(image['name'], 0) + image['length']
        start_bytes = start + index['header']['length']
        if 'palette' in index['sh']:
            start_bytes += index['sh']['palette']['length']
        start_bytes += sum(
            image['length']
            for block in index['blocks']
            if block['first_segment'] == 0
            for image in block['images']
        )
        return dict(
            input=identity,
            format='4evs',
            version=index['version'],
            primitives=index['primitives'],
            frames=index['frames'],
            fps=index['fps'],
            segment_frames=index['segment_frames'],
            segments=index['segments'],
            blocks=len(index['blocks']),
            sh=index['sh']['mode'],
            palette_entries=index['sh'].get('palette_size'),
            bytes_to_start=start_bytes,
            image_bytes=parts,
            integrity='index validated; payloads are checked when decoded',
        )
    from trajectory_codec.primitives import fever4d
    from trajectory_codec.primitives.lifespan_blocks import frame_count

    h, _, _, _ = fever4d.parse(data)
    return dict(
        input=identity,
        format='4ever',
        primitives=h['n'],
        sh_degrees=[level[0] for level in h['levels']],
        frames=frame_count(h),
        fps=h['fps'],
        time_range=list(h['time_range']),
    )


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == 'inspect':
            result = inspect(args)
        else:
            limits = _limits(args)
            result = compress(args, limits) if args.command == 'compress' else decode(args, limits)
        platform_limits.alarm_off()
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, ValueError, MemoryError, RuntimeError, TimeoutError) as error:
        print(
            json.dumps(
                dict(status='failed', error_type=type(error).__name__, error=str(error)[:2048])
            ),
            file=sys.stderr,
        )
        return 1
    finally:
        platform_limits.alarm_off()


if __name__ == '__main__':
    raise SystemExit(main())
