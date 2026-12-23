"""``trajectory compress|decode|inspect`` for dynamic 3D Gaussian scenes, the ``splats`` scope.

    trajectory compress --scope splats FIELDS --ply point_cloud.ply --allow-reorder \
        --epsilon-position 0.0014 --epsilon-rotvec 0.0087 -o scene.tgs
    trajectory decode scene.tgs -o decoded/
    trajectory inspect scene.tgs

``FIELDS`` is a directory with ``position.npy`` (rows, frames, 3) and either
``rotvec.npy`` (rows, frames, 3) or ``rotation.npy`` (rows, frames, 4; w, x, y,
z), all float32, rows in the order of ``point_cloud.ply``, and optionally
``times.npy`` (frames,) and, for Gaussians that change size, ``scale.npy``
(rows, frames, 3; the linear scale a renderer squares), which needs
``--epsilon-scale``, and, for Gaussians whose colour changes, ``sh.npy``
(rows, frames, 1 + k, 3: the SH coefficients, DC first, k rest coefficients per
colour as in the point cloud), which needs ``--epsilon-dc``: the SH DC moves, a
field within that bound, and the rest coefficients are held still at their time
mean, their departure from it reported. ``compress`` runs the selection of
``trajectory_agent.splats`` and writes the accepted file and, in a fresh run
directory, ``decision.json`` (every candidate and its audit) and
``summary.json``. ``decode`` writes ``position.npy``, ``rotvec.npy``,
``scale.npy`` and ``dc.npy`` when the file has those fields, ``times.npy`` and
``appearance.npz`` in the original row order; ``inspect``
describes a ``.tgs`` file. Outputs must be new: nothing is overwritten.

Process limits are installed before any numerical import.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

from trajectory_agent.primitives_cli import _integer, _json, _limits, _new, _publish
from trajectory_common import platform_limits

MAGIC = b'TGSQ0001'
MAX_FILE_BYTES = 4 << 30


def _positive(name):
    def parse(value):
        try:
            number = float(value)
        except ValueError as error:
            raise argparse.ArgumentTypeError(name + ' must be a number') from error
        if not math.isfinite(number) or number <= 0:
            raise argparse.ArgumentTypeError(name + ' must be finite and positive')
        return number

    return parse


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
        s.add_argument('--memory-mib', type=_integer(256, 65536, 'memory-mib'), default=6144)
        s.add_argument('--work-mib', type=_integer(1, 16384, 'work-mib'), default=3072)
        s.add_argument(
            '--cpu-seconds', type=_integer(1, 24 * 3600, 'cpu-seconds'), default=4 * 3600
        )
        s.add_argument('--wall-seconds', type=_seconds_long, default=4 * 3600.0)
        if name == 'decode':
            continue
        s.add_argument('--output-dir', type=Path, help='run directory; default OUTPUT.run')
        s.add_argument('--ply', type=Path, required=True, help='the canonical 3DGS point cloud')
        s.add_argument(
            '--allow-reorder',
            action='store_true',
            help='required: rows are stored in another order, kept beside them',
        )
        s.add_argument('--epsilon-position', type=_positive('epsilon-position'), required=True)
        s.add_argument('--epsilon-rotvec', type=_positive('epsilon-rotvec'), required=True)
        s.add_argument(
            '--epsilon-scale',
            type=_positive('epsilon-scale'),
            default=None,
            help='bound of the scale field, in source units; needed with scale.npy',
        )
        s.add_argument(
            '--epsilon-dc',
            type=_positive('epsilon-dc'),
            default=None,
            help='bound of the SH DC field (Euclidean over r, g, b); needed with sh.npy',
        )
        s.add_argument('--fps', type=_positive('fps'), default=30.0)
        s.add_argument('--camera', type=Path, help='JSON of an opening camera, stored as given')
        s.add_argument(
            '--palette-size',
            type=_integer(1, 65536, 'palette-size'),
            default=None,
            help='SH palette entries; default one per about 24 Gaussians, 256 to 4096',
        )
        s.add_argument('--kmeans-iters', type=_integer(0, 64, 'kmeans-iters'), default=10)
        s.add_argument(
            '--profile',
            choices=tuple(catalogue.PROFILES['splats']),
            default=catalogue.DEFAULT_PROFILES['splats'],
        )
        s.add_argument('--candidate', action='append', default=None)
    return p


def _seconds_long(value):
    number = float(value)
    if not math.isfinite(number) or not 0 < number <= 24 * 3600:
        raise argparse.ArgumentTypeError('seconds must be finite, positive and at most 86400')
    return number


def _array(path, dims):
    import numpy as np

    a = np.load(path, mmap_mode='r', allow_pickle=False)
    if a.dtype != np.float32 or a.ndim != len(dims) or a.shape[2:] != dims[2:]:
        raise ValueError('%s must be float32 of shape %s' % (path, dims))
    return a


def _file_identity(path):
    path = Path(path)
    stat = path.stat()
    return dict(path=str(path.absolute()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def _sources(directory, run):
    """Memory maps of the fields; rotation vectors from quaternions when needed."""
    import numpy as np

    directory = Path(directory)
    position = _array(directory / 'position.npy', (None, None, 3))
    identities = dict(position=_file_identity(directory / 'position.npy'))
    if (directory / 'rotvec.npy').exists():
        rotvec = _array(directory / 'rotvec.npy', (None, None, 3))
        identities['rotvec'] = _file_identity(directory / 'rotvec.npy')
    else:
        from trajectory_agent.splats import rotvec_from_quaternions

        rotation = _array(directory / 'rotation.npy', (None, None, 4))
        identities['rotation'] = _file_identity(directory / 'rotation.npy')
        rotvec = np.lib.format.open_memmap(
            run / 'rotvec.npy', mode='w+', dtype=np.float32, shape=position.shape
        )
        rotvec_from_quaternions(rotation, rotvec)
        rotvec.flush()
        rotvec = np.load(run / 'rotvec.npy', mmap_mode='r')
    if rotvec.shape != position.shape:
        raise ValueError('The rotation field and the positions differ in shape')
    times = None
    if (directory / 'times.npy').exists():
        times = np.load(directory / 'times.npy', allow_pickle=False).astype(np.float64)
        identities['times'] = _file_identity(directory / 'times.npy')
    scale = None
    if (directory / 'scale.npy').exists():
        scale = _array(directory / 'scale.npy', (None, None, 3))
        identities['scale'] = _file_identity(directory / 'scale.npy')
        if scale.shape != position.shape:
            raise ValueError('The scale field and the positions differ in shape')
    sh = None
    if (directory / 'sh.npy').exists():
        sh = _npy_rows(directory / 'sh.npy')
        identities['sh'] = _file_identity(directory / 'sh.npy')
        if (
            sh['dtype'] != np.float32
            or len(sh['shape']) != 4
            or sh['shape'][:2] != position.shape[:2]
        ):
            raise ValueError('sh.npy must be float32 (rows, frames, coefficients, 3)')
        if sh['shape'][3] != 3:
            raise ValueError('sh.npy must hold r, g, b last')
    return position, rotvec, scale, sh, times, identities


def _npy_rows(path):
    """The header of a C-order ``.npy`` file: its shape, dtype and the offset of its data, so that
    rows can be read a few at a time without mapping the whole file into the address space."""
    import numpy as np

    with open(path, 'rb') as handle:
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(handle)
        else:
            raise ValueError('%s: unsupported .npy version %s' % (path, version))
        offset = handle.tell()
    if fortran or dtype.hasobject:
        raise ValueError('%s must be a C-order numeric array' % path)
    size = offset + int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if Path(path).stat().st_size != size:
        raise ValueError('%s is truncated or has trailing bytes' % path)
    return dict(path=Path(path), shape=tuple(shape), dtype=dtype, offset=offset)


def _read_rows(array, first, stop):
    import numpy as np

    row = int(np.prod(array['shape'][1:], dtype=np.int64))
    with open(array['path'], 'rb') as handle:
        handle.seek(array['offset'] + first * row * array['dtype'].itemsize)
        values = np.fromfile(handle, dtype=array['dtype'], count=(stop - first) * row)
    if values.size != (stop - first) * row:
        raise ValueError('%s ended early' % array['path'])
    return values.reshape((stop - first,) + array['shape'][1:])


def held_sh(sh, run):
    """From SH over time (``_npy_rows`` of ``sh.npy``), ``(dc, rest, report)``: the DC field as
    a memory map written in ``run``, the rest coefficients' time mean (rows, 3, k) in the point
    cloud's layout, and how far the rest coefficients depart from that mean (every row and
    frame). Rows are read a chunk at a time."""
    import numpy as np

    from trajectory_codec.splats.rows import CHUNK_BYTES

    n, frames, coefficients, _ = sh['shape']
    dc = np.lib.format.open_memmap(
        run / 'dc.npy', mode='w+', dtype=np.float32, shape=(n, frames, 3)
    )
    rest = np.empty((n, 3, coefficients - 1), np.float32)
    peak = np.empty(n)
    squared = 0.0
    step = max(1, CHUNK_BYTES // (frames * coefficients * 3 * 4))
    for first in range(0, n, step):
        block = _read_rows(sh, first, min(n, first + step)).astype(np.float64)
        if not np.isfinite(block).all():
            raise ValueError('sh.npy must be finite')
        dc[first : first + step] = block[:, :, 0, :]
        mean = block[:, :, 1:, :].mean(axis=1)
        rest[first : first + step] = mean.transpose(0, 2, 1)
        away = block[:, :, 1:, :] - mean[:, None]
        squared += float((away * away).sum())
        peak[first : first + step] = np.abs(away).max(axis=(1, 2, 3), initial=0.0)
    dc.flush()
    report = dict(
        rule='SH rest coefficients held at their time mean; the SH DC is a field',
        rest_rms_departure=math.sqrt(squared / max(1, n * frames * (coefficients - 1) * 3)),
        rest_max_departure=float(peak.max(initial=0.0)),
        rest_row_max_departure_median=float(np.median(peak)) if n else 0.0,
        rest_row_max_departure_p90=float(np.quantile(peak, 0.9)) if n else 0.0,
    )
    return np.load(run / 'dc.npy', mmap_mode='r'), rest, report


def compress(args, limits):
    from trajectory_agent.splats import REORDER_REQUIRED, select_splat_encoder
    from trajectory_codec.splats import ply as ply_reader

    if not args.allow_reorder:
        raise PermissionError(REORDER_REQUIRED)
    output = _new(args.output)
    run = _new(args.output_dir if args.output_dir is not None else Path(str(output) + '.run'))
    run.mkdir()
    started = time.monotonic()
    camera = None
    if args.camera is not None:
        camera = json.loads(Path(args.camera).read_text())
    position, rotvec, scale, sh, times, identities = _sources(args.input, run)
    if (scale is None) != (args.epsilon_scale is None):
        raise ValueError('--epsilon-scale is needed exactly when the fields hold scale.npy')
    if (sh is None) != (args.epsilon_dc is None):
        raise ValueError('--epsilon-dc is needed exactly when the fields hold sh.npy')
    epsilon = dict(position=args.epsilon_position, rotvec=args.epsilon_rotvec)
    if scale is not None:
        epsilon['scale'] = args.epsilon_scale
    cloud = ply_reader.read(args.ply)
    identities['ply'] = _file_identity(args.ply)
    dc = rest = held = None
    if sh is not None:
        if sh['shape'][2] != 1 + cloud['rest'].shape[2]:
            raise ValueError(
                'sh.npy holds %d coefficients, the point cloud %d'
                % (sh['shape'][2], 1 + cloud['rest'].shape[2])
            )
        epsilon['dc'] = args.epsilon_dc
        dc, rest, held = held_sh(sh, run)
    try:
        blob, plan = select_splat_encoder(
            position,
            rotvec,
            cloud,
            epsilon,
            scale=scale,
            dc=dc,
            rest=rest,
            times=times,
            fps=args.fps,
            camera=camera,
            allow_reorder=True,
            palette_entries=args.palette_size,
            kmeans_iters=args.kmeans_iters,
            profile=args.profile,
            candidates=args.candidate,
            max_work_bytes=args.work_mib << 20,
            wall_seconds=args.wall_seconds - (time.monotonic() - started),
            progress=_stderr_progress,
        )
    except BaseException as error:
        plan = getattr(error, 'plan', None)
        if plan is not None:
            _json(run / 'decision.json', plan)
        _json(
            run / 'failure.json',
            dict(status='failed', error_type=type(error).__name__, error=str(error)[:2048]),
        )
        raise
    for name, identity in identities.items():
        path = identity['path']
        if _file_identity(path) != identity:
            raise ValueError('The source %s changed during compression' % name)
    _json(run / 'decision.json', plan)
    _publish(blob, output)
    usage = platform_limits.getrusage(platform_limits.RUSAGE_SELF)
    selected = next(c for c in plan['candidates'] if c['label'] == plan['selected'])
    summary = dict(
        status='pass',
        scope='splats',
        input=identities,
        output=dict(path=str(output), bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest()),
        selected=plan['selected'],
        candidates={c['label']: c['complete_bytes'] or c['status'] for c in plan['candidates']},
        rows=plan['source']['rows'],
        frames=plan['source']['frames'],
        static_rows=plan['shared']['static_rows'],
        epsilon=plan['epsilon'],
        storage=selected['audit']['storage'],
        position=selected['audit']['position'],
        rotvec=selected['audit']['rotvec'],
        **{name: selected['audit'][name] for name in ('scale', 'dc') if name in plan['epsilon']},
        **({'sh_held': held} if held is not None else {}),
        appearance=selected['audit'].get('appearance'),
        audit='every row and frame decoded afresh and checked; see decision.json',
        elapsed_seconds=time.monotonic() - started,
        cpu_seconds=usage.ru_utime + usage.ru_stime,
        peak_rss_mib=usage.ru_maxrss / 1024,
        limits=limits,
        platform_limits=platform_limits.report(),
    )
    _json(run / 'summary.json', summary)
    return dict(summary, run=str(run))


def _read(path):
    """``(bytes, identity)`` of a regular ``.tgs`` file of at most 4 GiB."""
    import os
    import stat

    fd = os.open(path, os.O_RDONLY | platform_limits.NOFOLLOW | platform_limits.NONBLOCK)
    with os.fdopen(fd, 'rb', buffering=0) as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= MAX_FILE_BYTES:
            raise ValueError('The input must be a nonempty regular file of at most 4 GiB')
        data = handle.read(before.st_size + 1)
        after = os.fstat(handle.fileno())
    if len(data) != before.st_size or (after.st_size, after.st_mtime_ns) != (
        before.st_size,
        before.st_mtime_ns,
    ):
        raise ValueError('The input changed while it was read')
    if not data.startswith(MAGIC):
        raise ValueError('%s is not a .tgs file' % path)
    return data, dict(
        path=str(Path(path).absolute()),
        bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        mtime_ns=before.st_mtime_ns,
    )


def decode(args, limits):
    import numpy as np

    from trajectory_codec.splats import archive

    blob, identity = _read(args.input)
    output = _new(args.output)
    index, start = archive.read(blob)
    n, s, frames = index['rows'], index['static_rows'], index['frames']
    names = archive.field_names(index)
    per_sample = 24 * len(names)
    if (
        n * 256 + archive.moving_rows(index) * frames * per_sample + (64 << 20)
        > args.work_mib << 20
    ):
        raise MemoryError('Decoding this .tgs file needs more workspace')
    output.mkdir()
    ref = archive.reference(blob, index, start)
    order = ref['order']
    fields = {}
    for name in names:
        fields[name] = np.lib.format.open_memmap(
            output / (name + '.npy'), mode='w+', dtype=np.float32, shape=(n, frames, 3)
        )
        if s:
            fields[name][order[:s]] = ref['static_' + name][:, None, :]
    moving = order[s:]
    for block, decoded in archive.iter_blocks(blob, index, start):
        for name in fields:
            fields[name][moving, block['start'] : block['stop']] = decoded[name]
    for array in fields.values():
        array.flush()
    np.save(output / 'times.npy', np.asarray(index['times'], np.float64))
    back = np.argsort(order)
    a = ref['attributes']
    appearance = dict(opacity=a['opacity'][back])
    if a['dc'] is not None:
        appearance['dc'] = a['dc'][back]
    if a['log_scale'] is not None:
        appearance['log_scale'] = a['log_scale'][back]
    if a['sh_degree']:
        appearance['rest'] = a['rest'][back]
    np.savez(output / 'appearance.npz', **appearance)
    return dict(
        status='pass',
        input=identity,
        output=str(output),
        rows=n,
        frames=frames,
        audit='decoded without the source; only compress certifies the scene against it',
    )


def inspect(args):
    from trajectory_codec.splats import archive
    from trajectory_codec.splats.audit import storage

    blob, identity = _read(args.input)
    index, start = archive.read(blob)
    first = index['blocks'][0] if index['blocks'] else None
    names = {row['name']: row['length'] for row in index['parts']}
    to_start = start + names[index['reference']['attributes']]
    to_start += names.get(index['reference'].get('static'), 0)
    if first:
        to_start += sum(names[first[name]] for name in archive.field_names(index))
    return dict(
        input=identity,
        format='tgs',
        version=index['version'],
        rows=index['rows'],
        static_rows=index['static_rows'],
        frames=index['frames'],
        fps=index['fps'],
        sh_degree=index['sh_degree'],
        epsilon=index['epsilon'],
        blocks=[[b['start'], b['stop']] for b in index['blocks']],
        storage=storage(index, start),
        bytes_to_first_frame=to_start,
        integrity='index validated; parts are checked against their SHA-256 when read',
    )


def _stderr_progress(snapshot):
    print('trajectory: ' + json.dumps(snapshot, sort_keys=True), file=sys.stderr, flush=True)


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
