#!/usr/bin/env python3
"""Generate a small reproducible field: three rigid objects, gaps, nonuniform time."""

from pathlib import Path
import argparse, os

for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, default=Path('example-data'))
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    targets = [a.output_dir / n for n in ('tracks.npy', 'times.npy', 'valid.npy')]
    if any(x.exists() for x in targets):
        p.error('Example outputs already exist')
    rng = np.random.default_rng(441)
    m = 128
    t = np.cumsum(rng.uniform(0.8, 1.2, 80))
    u = (t - t[0]) / (t[-1] - t[0])
    s = rng.uniform(-2, 2, (m, 3))
    x = np.empty((m, len(t), 3), np.float32)
    for k in range(3):
        ids = np.flatnonzero(np.arange(m) % 3 == k)
        theta = (k + 1) * u * 0.8
        c = np.cos(theta)
        z = np.sin(theta)
        R = np.zeros((len(t), 3, 3))
        R[:, 0, 0] = c
        R[:, 0, 1] = -z
        R[:, 1, 0] = z
        R[:, 1, 1] = c
        R[:, 2, 2] = 1
        x[ids] = (
            np.einsum('tij,nj->nti', R, s[ids])
            + np.c_[u * (k + 1), 0.2 * u * u, np.sin(2 * u)][None, :, :]
        )
    v = np.ones((m, len(t)), bool)
    v[::7, 20:30] = False
    v[0] = False
    x[~v] = np.nan
    for target, value in zip(targets, (x, t, v)):
        np.save(target, value, allow_pickle=False)
    print(a.output_dir.resolve())


if __name__ == '__main__':
    main()
