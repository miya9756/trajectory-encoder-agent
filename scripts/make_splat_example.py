#!/usr/bin/env python3
"""Create a small deterministic dynamic 3D Gaussian scene, with no external data.

Writes ``fields/`` (``position.npy``, ``rotation.npy`` as unit quaternions
w, x, y, z, ``times.npy`` and, with ``--scale``, ``scale.npy``, with ``--sh``,
``sh.npy``: SH over time whose DC changes for some Gaussians) and
``point_cloud.ply`` in the layout the reference 3DGS code writes. A third of the Gaussians stand still, the rest
swing and turn, so a ``.tgs`` file has static rows and moving blocks. It is
made for tests and the quick start; it is not a trained scene.

    python scripts/make_splat_example.py --output-dir splat-example
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'


def _quaternions(rotvec):
    import numpy as np

    angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    half = 0.5 * angle
    scale = np.where(angle > 1e-12, np.sin(half) / np.maximum(angle, 1e-12), 0.5)
    return np.concatenate([np.cos(half), rotvec * scale], axis=-1)


def scene(rows=1500, frames=24, *, sh_degree=1, seed=3):
    """``(position, rotvec, rotation, times, ply)``: float32 fields and the cloud's attributes."""
    import numpy as np

    rng = np.random.default_rng(seed)
    base = rng.normal(size=(rows, 3)).astype(np.float32)
    turn = rng.normal(scale=0.6, size=(rows, 3))
    t = np.linspace(0.0, 1.0, frames)
    moving = np.arange(rows) % 3 != 0
    position = np.repeat(base[:, None, :], frames, axis=1)
    swing = 0.25 * np.sin(2 * np.pi * t)[None, :, None] * base[moving, None, :]
    position[moving] += swing.astype(np.float32)
    rotvec = np.repeat(turn[:, None, :], frames, axis=1)
    rotvec[moving] += 0.8 * t[None, :, None] * np.array([0.3, -0.2, 0.5])
    rotvec = rotvec.astype(np.float32)
    rotation = _quaternions(rotvec.astype(np.float64)).astype(np.float32)
    coefficients = (sh_degree + 1) ** 2 - 1
    ply = dict(
        xyz=base,
        dc=rng.normal(scale=0.8, size=(rows, 3)).astype(np.float32),
        rest=rng.normal(scale=0.05, size=(rows, 3, coefficients)).astype(np.float32),
        opacity=rng.normal(1.0, 1.5, size=rows).astype(np.float32),
        scale=rng.normal(-4.0, 0.7, size=(rows, 3)).astype(np.float32),
        rotation=rotation[:, 0].copy(),
    )
    return position, rotvec, rotation, t.astype(np.float64), ply


def scale_field(ply, frames, *, seed=4):
    """Linear scales over time, as a deformation field adds them: the canonical scale plus an
    offset that swings through zero for the moving rows, so some scales turn negative."""
    import numpy as np

    rng = np.random.default_rng(seed)
    rows = len(ply['xyz'])
    base = np.exp(ply['scale'].astype(np.float64))
    t = np.linspace(0.0, 1.0, frames)
    swing = rng.uniform(0.005, 0.03, size=(rows, 1, 3)) * np.sin(2 * np.pi * t)[None, :, None]
    swing[np.arange(rows) % 3 == 0] = 0.0
    return (base[:, None, :] + swing).astype(np.float32)


def sh_field(ply, frames, *, seed=5):
    """SH over time (rows, frames, 1 + k, 3), DC first: the canonical coefficients plus a
    flicker. The DC of every odd row swings, still or not; the rest coefficients of every row
    wobble a little around the canonical ones, as a deformation field adds them."""
    import numpy as np

    rng = np.random.default_rng(seed)
    rows = len(ply['xyz'])
    t = np.linspace(0.0, 1.0, frames)
    canonical = np.concatenate([ply['dc'][:, None, :], ply['rest'].transpose(0, 2, 1)], axis=1)
    sh = np.repeat(canonical[:, None].astype(np.float64), frames, axis=1)
    swing = rng.uniform(0.05, 0.3, size=(rows, 1, 3)) * np.sin(2 * np.pi * t)[None, :, None]
    swing[np.arange(rows) % 2 == 0] = 0.0
    sh[:, :, 0, :] += swing
    sh[:, :, 1:, :] += rng.normal(scale=0.01, size=sh[:, :, 1:, :].shape)
    return sh.astype(np.float32)


def write_ply(path, ply):
    import numpy as np

    rows = len(ply['xyz'])
    rest = ply['rest'].reshape(rows, -1)
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2']
    names += ['f_rest_%d' % i for i in range(rest.shape[1])]
    names += ['opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']
    columns = [ply['xyz'], np.zeros((rows, 3), np.float32), ply['dc'], rest]
    columns += [ply['opacity'][:, None], ply['scale'], ply['rotation']]
    data = np.concatenate(columns, axis=1).astype('<f4')
    header = ['ply', 'format binary_little_endian 1.0', 'element vertex %d' % rows]
    header += ['property float ' + name for name in names] + ['end_header']
    with open(path, 'wb') as handle:
        handle.write(('\n'.join(header) + '\n').encode('ascii'))
        handle.write(data.tobytes())


def write(directory, *, scale=False, sh=False, **options):
    """Write ``fields/`` and ``point_cloud.ply`` under a new ``directory``."""
    import numpy as np

    directory = Path(directory)
    position, _, rotation, times, ply = scene(**options)
    (directory / 'fields').mkdir(parents=True)
    np.save(directory / 'fields' / 'position.npy', position)
    np.save(directory / 'fields' / 'rotation.npy', rotation)
    np.save(directory / 'fields' / 'times.npy', times)
    if scale:
        np.save(directory / 'fields' / 'scale.npy', scale_field(ply, position.shape[1]))
    if sh:
        np.save(directory / 'fields' / 'sh.npy', sh_field(ply, position.shape[1]))
    write_ply(directory / 'point_cloud.ply', ply)
    return directory


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--rows', type=int, default=1500)
    p.add_argument('--frames', type=int, default=24)
    p.add_argument('--scale', action='store_true', help='Gaussians that also change size')
    p.add_argument('--sh', action='store_true', help='Gaussians whose colour changes')
    a = p.parse_args()
    if a.output_dir.exists():
        raise SystemExit('%s exists; give a new directory' % a.output_dir)
    write(a.output_dir, rows=a.rows, frames=a.frames, scale=a.scale, sh=a.sh)
    print(a.output_dir)


if __name__ == '__main__':
    main()
