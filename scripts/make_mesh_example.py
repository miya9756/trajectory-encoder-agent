#!/usr/bin/env python3
"""Create a small deterministic nonrigid mesh cache, with no external data."""

from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'


def build(output):
    import numpy as np

    if output.exists() and any(output.iterdir()):
        raise ValueError('Example directory must be new or empty')
    output.mkdir(parents=True, exist_ok=True)
    side = 16
    times = np.linspace(0, 2, 60, dtype=np.float64)
    a, b = np.meshgrid(np.linspace(-1, 1, side), np.linspace(-1, 1, side), indexing='ij')
    u, v = a.ravel(), b.ravel()
    phase = times[None] * np.pi
    x = np.empty((side * side, len(times), 3), np.float32)
    x[:, :, 0] = u[:, None] + 0.12 * np.sin(phase)
    x[:, :, 1] = 0.22 * np.sin(np.pi * u[:, None] + phase) * np.cos(
        np.pi * v[:, None] * 0.5
    ) + 0.12 * u[:, None] * v[:, None] * np.sin(phase * 0.5)
    x[:, :, 2] = v[:, None] + 0.06 * np.cos(phase * 0.7) * u[:, None]
    faces = []
    for i in range(side - 1):
        for j in range(side - 1):
            k = i * side + j
            faces.extend(((k, k + 1, k + side), (k + 1, k + side + 1, k + side)))
    triangles = np.asarray(faces, np.uint32)
    from trajectory_codec.mesh.mesh_archive import _publish_arrays

    values = [
        (output / 'X.npy', x),
        (output / 'times.npy', times),
        (output / 'triangles.npy', triangles),
    ]
    meta = dict(
        kind='synthetic-wave-sheet',
        coordinate_unit='arbitrary world units',
        up_axis='y',
        shape=list(x.shape),
        faces=len(triangles),
        full_visibility=True,
    )
    encoded = (json.dumps(meta, indent=2, allow_nan=False) + '\n').encode()
    _publish_arrays(
        [
            (path, lambda handle, value=value: np.save(handle, value, allow_pickle=False))
            for path, value in values
        ]
        + [(output / 'example.json', lambda handle: handle.write(encoded))]
    )
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, default=Path('mesh-example'))
    a = p.parse_args()
    from trajectory_codec.cli import set_limits

    set_limits(1, 2048, 60)
    try:
        print(json.dumps(build(a.output_dir), indent=2))
    except (OSError, ValueError, MemoryError) as error:
        p.exit(2, str(error) + '\n')


if __name__ == '__main__':
    main()
