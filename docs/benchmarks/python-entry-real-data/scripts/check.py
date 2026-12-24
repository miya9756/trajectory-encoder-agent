"""Check trajectory_agent.compress and decode on real inputs (24 December 2026).

One job per process: ``python check.py JOB``. A job writes ``results/JOB.json``
and its files under ``out/JOB/``. It compresses one real input through the
Python call, and through the command line on the same files where the command
line takes that input; where only the Python call tiles, ``pair`` compares it
with the tiled selector called directly. Every Python file is decoded afresh
with ``trajectory_agent.decode`` and every position audited against the source.

All inputs were measured before (November and December runs): this checks the
calls, it is not a new measurement of the encoders.
"""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path('/media/disk2/repos/trajectory-encoder-agent/.claude/worktrees/health-fixes')
sys.path.insert(0, str(REPO))
from trajectory_agent import compress, decode  # noqa: E402  (the checkout above)

HERE = Path(__file__).resolve().parent.parent
WORK = HERE.parent
RATIO = 1e-3
GS = WORK / 'newdata-nov15/prepared/dyn3dgs/basketball/X.npy'
GS_D0 = 4.221953053749679
AMA = WORK / 'realdata-nov14/ama-prepared/D_bouncing.p0'
AMA_D0 = 2.1612520395133927
CAMEL_PARTS = [WORK / ('newdata-nov15/prepared/sumner/prepared/camel-gallop.p%d' % i) for i in range(3)]
CAMEL = HERE / 'inputs/camel-gallop'
CAMEL_D0 = 1.2677157955523157
SPLAT = Path('/media/disk1/experiments/siggraph25-tea/exports/dnerf__sf_tri_planes/hellwarrior')
SPLAT_PLY = Path(
    '/media/disk1/experiments/experiments_siggraph_25/dnerf/sf_tri_planes/exp_3/'
    'hellwarrior/point_cloud/iteration_50000/point_cloud.ply'
)
SPLAT_EPSILON = dict(position=0.0014057619514720415, rotvec=0.008753261997651038)


def identity(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 24), b''):
            digest.update(block)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest.hexdigest())


def worst(source, decoded, valid=None, rows=4096):
    """The largest Euclidean error over the visible samples, a block of rows at a time."""
    largest = 0.0
    for first in range(0, len(source), rows):
        x = np.asarray(source[first : first + rows], np.float64)
        y = np.asarray(decoded[first : first + rows], np.float64)
        distance = np.sqrt(((x - y) ** 2).sum(axis=-1))
        if valid is not None:
            distance = distance[np.asarray(valid[first : first + rows])]
        if distance.size:
            largest = max(largest, float(distance.max()))
    return largest


def cli(arguments, output, log):
    began = time.monotonic()
    done = subprocess.run(
        [sys.executable, '-m', 'trajectory_agent', 'compress', *map(str, arguments), '-o', str(output)],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    log.write_text(done.stdout + '\n--- stderr ---\n' + done.stderr)
    row = dict(returncode=done.returncode, seconds=time.monotonic() - began)
    if done.returncode == 0:
        data = output.read_bytes()
        row.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    else:
        row['stderr_tail'] = done.stderr[-2000:]
    return row


def python(out, call):
    began = time.monotonic()
    result = call()
    seconds = time.monotonic() - began
    path = result.save(out / ('python.' + result.format))
    began = time.monotonic()
    record = decode(path)
    row = dict(
        scope=result.scope,
        selector=result.selector,
        format=result.format,
        bytes=result.size,
        sha256=result.sha256,
        winner=result.winner,
        reported_max_error=result.max_error,
        limits=result.limits,
        seconds=seconds,
        decode_seconds=time.monotonic() - began,
    )
    return result, record, row


def stream(out):
    epsilon = RATIO * GS_D0
    x = np.load(GS, mmap_mode='r')
    reference = cli([GS, '--epsilon', repr(epsilon)], out / 'cli.trc', out / 'cli.log')
    _, record, row = python(out, lambda: compress(str(GS), epsilon=epsilon))
    row['audit_max_error'] = worst(x, record.positions)
    return dict(inputs=[identity(GS)], epsilon=epsilon, shape=list(x.shape), python=row, reference=reference)


def observed_tiled(out):
    epsilon = RATIO * GS_D0
    x = np.load(GS, mmap_mode='r')
    ids = np.arange(len(x), dtype=np.uint64)
    result, record, row = python(out, lambda: compress(str(GS), epsilon=epsilon, track_ids=ids))
    row['audit_max_error'] = worst(x, record.positions)
    row['identities_kept'] = bool(np.array_equal(record.track_ids, ids))
    row['tiles'] = len(result.plan['tiles'])
    return dict(inputs=[identity(GS)], epsilon=epsilon, shape=list(x.shape), python=row)


def observed_tiled_direct(out):
    from trajectory_agent import observed, tiled_field

    epsilon = RATIO * GS_D0
    x = np.load(GS, mmap_mode='r')
    ids = np.arange(len(x), dtype=np.uint64)
    began = time.monotonic()
    blob, plan = tiled_field.select_tiled_field(
        x, None, None, epsilon, track_ids=ids, profile=observed.DEFAULT_PROFILE
    )
    (out / 'direct.trc').write_bytes(blob)
    return dict(
        inputs=[identity(GS)],
        epsilon=epsilon,
        direct=dict(
            bytes=len(blob),
            sha256=hashlib.sha256(blob).hexdigest(),
            winners=plan['winners'],
            seconds=time.monotonic() - began,
        ),
    )


def _mesh_files(folder):
    return folder / 'X.npy', folder / 'triangles.npy', folder / 'times.npy'


def _mesh(out, folder, d0, cli_extra, python_extra):
    epsilon = RATIO * d0
    positions, triangles, times = _mesh_files(folder)
    x = np.load(positions, mmap_mode='r')
    faces = np.load(triangles)
    reference = None
    if cli_extra is not None:
        reference = cli(
            [positions, '--triangles', triangles, '--times', times, '--epsilon', repr(epsilon), *cli_extra],
            out / 'cli.out',
            out / 'cli.log',
        )
    result, record, row = python(
        out,
        lambda: compress(
            str(positions), triangles=str(triangles), times=str(times), epsilon=epsilon, **python_extra
        ),
    )
    row['audit_max_error'] = worst(x, record.positions)
    row['triangles_kept'] = bool(np.array_equal(record.triangles, faces))
    row['times_kept'] = bool(np.array_equal(record.times, np.load(times)))
    return dict(
        inputs=[identity(p) for p in (positions, triangles, times)],
        epsilon=epsilon,
        shape=list(x.shape),
        python=row,
        reference=reference,
    )


def prepare_camel(out):
    """The three vertex ranges of camel-gallop as one mesh (triangles across ranges were dropped)."""
    CAMEL.mkdir(parents=True, exist_ok=False)
    parts = [_mesh_files(folder) for folder in CAMEL_PARTS]
    xs = [np.load(p) for p, _, _ in parts]
    offsets = np.cumsum([0] + [len(x) for x in xs[:-1]])
    faces = np.concatenate([np.load(t).astype(np.int64) + o for (_, t, _), o in zip(parts, offsets)])
    times = [np.load(c) for _, _, c in parts]
    assert all(np.array_equal(times[0], t) for t in times)
    np.save(CAMEL / 'X.npy', np.ascontiguousarray(np.concatenate(xs)))
    np.save(CAMEL / 'triangles.npy', faces.astype(np.uint32))
    np.save(CAMEL / 'times.npy', times[0])
    return dict(inputs=[identity(p) for part in parts for p in part], made=[identity(p) for p in _mesh_files(CAMEL)])


def mesh_tiled_direct(out):
    from trajectory_agent import tiled_mesh

    epsilon = RATIO * CAMEL_D0
    positions, triangles, times = _mesh_files(CAMEL)
    began = time.monotonic()
    blob, plan = tiled_mesh.select_tiled_mesh(
        np.load(positions, mmap_mode='r'),
        np.load(times),
        np.load(triangles),
        epsilon,
        profile=tiled_mesh.DEFAULT_PROFILE,
    )
    (out / 'direct.trc').write_bytes(blob)
    return dict(
        inputs=[identity(p) for p in (positions, triangles, times)],
        epsilon=epsilon,
        direct=dict(
            bytes=len(blob),
            sha256=hashlib.sha256(blob).hexdigest(),
            winners=plan['winners'],
            seconds=time.monotonic() - began,
        ),
    )


def splats_cli(out):
    reference = cli(
        [
            '--scope', 'splats', SPLAT, '--ply', SPLAT_PLY, '--allow-reorder',
            '--epsilon-position', repr(SPLAT_EPSILON['position']),
            '--epsilon-rotvec', repr(SPLAT_EPSILON['rotvec']),
            '--profile', 'balanced', '--cpu-seconds', '14400',
        ],
        out / 'cli.tgs',
        out / 'cli.log',
    )  # fmt: skip
    return dict(epsilon=SPLAT_EPSILON, reference=reference)


def splats(out):
    position = np.load(SPLAT / 'position.npy', mmap_mode='r')
    rotvec = np.load(SPLAT / 'rotvec.npy', mmap_mode='r')
    times = np.load(SPLAT / 'times.npy').astype(np.float64)
    _, record, row = python(
        out,
        lambda: compress(
            str(SPLAT / 'position.npy'),
            rotvec=str(SPLAT / 'rotvec.npy'),
            ply=str(SPLAT_PLY),
            times=times,
            epsilon=SPLAT_EPSILON,
            allow_reorder=True,
            profile='balanced',
        ),
    )
    row['audit_max_error'] = dict(position=worst(position, record.position))
    row['rows'], row['frames'] = position.shape[:2]
    names = ('position.npy', 'rotvec.npy', 'times.npy')
    return dict(
        inputs=[identity(SPLAT / n) for n in names] + [identity(SPLAT_PLY)],
        epsilon=SPLAT_EPSILON,
        shape=list(position.shape),
        python=row,
        rotvec_shape=list(rotvec.shape),
    )


JOBS = dict(
    stream=stream,
    observed_tiled=observed_tiled,
    observed_tiled_direct=observed_tiled_direct,
    mesh_staged=lambda out: _mesh(out, AMA, AMA_D0, [], {}),
    mesh_native=lambda out: _mesh(out, AMA, AMA_D0, ['--profile', 'balanced'], dict(profile='balanced')),
    sequence=lambda out: _mesh(out, AMA, AMA_D0, ['--block-frames', '64'], dict(block_frames=64)),
    prepare_camel=prepare_camel,
    mesh_tiled=lambda out: _mesh(out, CAMEL, CAMEL_D0, None, {}),
    mesh_tiled_direct=mesh_tiled_direct,
    splats_cli=splats_cli,
    splats=splats,
)

if __name__ == '__main__':
    name = sys.argv[1]
    out = HERE / 'out' / name
    out.mkdir(parents=True, exist_ok=False)
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True)
    began = time.monotonic()
    row = dict(job=name, code=head.stdout.strip(), pid=os.getpid())
    try:
        row.update(JOBS[name](out), status='done')
    except Exception as error:  # recorded, never retried with a larger budget
        row.update(status='failed', error_type=type(error).__name__, error=str(error)[:4000])
    row['wall_seconds'] = time.monotonic() - began
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results' / (name + '.json')).write_text(json.dumps(row, indent=1, default=str))
    print(name, row['status'], round(row['wall_seconds'], 1))
