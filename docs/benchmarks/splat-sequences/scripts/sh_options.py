#!/usr/bin/env python
"""Per scene, the options for its moving SH: degrees 0..L move, degrees above L are held at each row's time mean (L = 0, 1, 2).

For each L: the displayed-colour error of holding the higher degrees still (largest over 64 view directions, frames and
channels, per row; quantiles over rows, in 1/255), and the fraction of rows whose moving SH stays within half its field
bound of frame 0 for colour bounds C/255 (fields grouped per channel as in sh_block_trial.py; colour error <= factor x eps).
Also the fraction of rows whose geometry stays within half its half-pixel bound (position, rotation vector, scale).

Usage: python sh_options.py EXPORT KEY [--stride K]
"""
import argparse, json, os
import numpy as np

exec(open(os.path.join(os.path.dirname(__file__), 'sh_motion.py')).read().split('rng = np.random')[0])  # basis()
FACTOR = {0: 0.28209, 1: 0.7707, 2: 1.8632}
FIELDS = {0: [([0], None)], 1: [([0], None)] + [([1, 2, 3], c) for c in range(3)]}
FIELDS[2] = FIELDS[1] + [([4, 5, 6], c) for c in range(3)] + [([7], None), ([8], None)]
DEGREE_END = {0: 1, 1: 4, 2: 9}

ap = argparse.ArgumentParser(); ap.add_argument('export'); ap.add_argument('key'); ap.add_argument('--stride', type=int, default=4)
a = ap.parse_args()
k = np.arange(64) + 0.5
phi, z = np.pi * (1 + 5 ** 0.5) * k, 1 - 2 * k / 64
dirs = np.stack([np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z], 1)
Y = basis(dirs)  # [64, 16]
eps = json.load(open('bounds_px.v2.json'))['scenes'][a.key]
src = {name: np.load(os.path.join(a.export, name + '.npy'), mmap_mode='r') for name in ('sh', 'position', 'rotvec', 'scale')
       if os.path.exists(os.path.join(a.export, name + '.npy'))}
n, F = src['sh'].shape[:2]
rows = np.arange(0, n, a.stride)
freeze = {L: np.empty(len(rows)) for L in FIELDS}
dev = {L: np.empty((len(rows), len(FIELDS[L]))) for L in FIELDS}
geo = np.ones(len(rows), bool)
step = max(1, (48 << 20) // (F * 48 * 4))
for at in range(0, len(rows), step):
    r = rows[at:at + step]
    sh = np.asarray(src['sh'][r[0]:r[-1] + 1:a.stride], np.float64)  # [k, F, 16, 3]
    held = sh - sh.mean(1, keepdims=True)
    for L in FIELDS:
        e = np.einsum('dc,kfch->kfdh', Y[:, DEGREE_END[L]:], held[:, :, DEGREE_END[L]:])
        freeze[L][at:at + len(r)] = np.abs(e).max(axis=(1, 2, 3))
        d = sh - sh[:, :1]
        for j, (idx, c) in enumerate(FIELDS[L]):
            v = d[:, :, idx, :] if c is None else d[:, :, idx, c]
            dev[L][at:at + len(r), j] = np.sqrt((v.reshape(len(r), F, -1) ** 2).sum(-1)).max(1)
    for name in ('position', 'rotvec', 'scale'):
        if name in src and name in eps.get('epsilon', eps):
            e_ = eps.get('epsilon', eps)[name]
            g = np.asarray(src[name][r[0]:r[-1] + 1:a.stride], np.float64)
            geo[at:at + len(r)] &= np.sqrt(((g - g[:, :1]) ** 2).sum(-1)).max(1) <= e_ / 2
q = lambda v: [round(float(np.quantile(v * 255, x)), 2) for x in (0.5, 0.9, 0.99)]
out = dict(key=a.key, rows=int(n), frames=int(F), sampled=int(len(rows)), geometry_static=float(geo.mean()),
           options={L: dict(fields=len(FIELDS[L]), freeze_error_255_median_p90_p99=q(freeze[L]),
                            sh_static={f'{C}/255': float((dev[L] <= C / 255 / FACTOR[L] / 2).all(1).mean()) for C in (2, 4, 8)})
                    for L in FIELDS})
print(json.dumps(out))
