#!/usr/bin/env python
"""How much the SH coefficients of an export change over time.

For every row: the largest change from frame 0, per SH degree (L2 over RGB of each coefficient, largest coefficient),
and a bound on the change of the displayed colour: sum over coefficients of max|Y_lm| over the sphere x |change|,
per channel, the largest channel. Streams sh.npy in row chunks; prints quantiles and the fraction of rows above
colour thresholds, as JSON.

Usage: python sh_motion.py EXPORT_DIR [--stride K]
"""
import argparse, json, os
import numpy as np

C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658,
      1.445305721320277, -0.5900435899266435]


def basis(d):
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    return np.stack([np.full_like(x, C0), -C1 * y, C1 * z, -C1 * x,
                     C2[0] * xy, C2[1] * yz, C2[2] * (2 * zz - xx - yy), C2[3] * xz, C2[4] * (xx - yy),
                     C3[0] * y * (3 * xx - yy), C3[1] * xy * z, C3[2] * y * (4 * zz - xx - yy),
                     C3[3] * z * (2 * zz - 3 * xx - 3 * yy), C3[4] * x * (4 * zz - xx - yy),
                     C3[5] * z * (xx - yy), C3[6] * x * (xx - 3 * yy)], 1)


rng = np.random.default_rng(0)
d = rng.normal(size=(200000, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
YMAX = np.abs(basis(d)).max(axis=0)  # sampled, slightly below the true maxima

ap = argparse.ArgumentParser()
ap.add_argument('export')
ap.add_argument('--stride', type=int, default=1)
a = ap.parse_args()
sh = np.load(os.path.join(a.export, 'sh.npy'), mmap_mode='r')
n, frames = sh.shape[:2]
rows = np.arange(0, n, a.stride)
DEG = {'dc': [0], 'l1': [1, 2, 3], 'l2': [4, 5, 6, 7, 8], 'l3': list(range(9, 16))}
dev = {k: np.empty(len(rows)) for k in DEG}
colour = np.empty(len(rows)); colour_dc = np.empty(len(rows)); colour_rest = np.empty(len(rows))
step_dev = np.empty(len(rows))  # largest frame-to-frame colour bound
step = max(1, (64 << 20) // (frames * 48 * 4))
for at in range(0, len(rows), step):
    r = rows[at:at + step]
    block = np.asarray(sh[r[0]:r[-1] + 1:a.stride], np.float64)  # [k, F, 16, 3]
    delta = block - block[:, :1]
    for k, idx in DEG.items():
        dev[k][at:at + len(r)] = np.sqrt((delta[:, :, idx, :] ** 2).sum(-1)).max(axis=(1, 2))
    w = np.abs(delta) * YMAX[None, None, :, None]
    colour[at:at + len(r)] = w.sum(2).max(axis=(1, 2))
    colour_dc[at:at + len(r)] = w[:, :, 0].max(axis=(1, 2))
    colour_rest[at:at + len(r)] = w[:, :, 1:].sum(2).max(axis=(1, 2))
    s = np.abs(np.diff(block, axis=1)) * YMAX[None, None, :, None]
    step_dev[at:at + len(r)] = s.sum(2).max(axis=(1, 2))
q = [0.5, 0.9, 0.99, 1.0]
out = dict(export=a.export, rows=int(n), sampled=int(len(rows)), frames=int(frames), ymax=[round(float(v), 4) for v in YMAX],
           deviation={k: [float(np.quantile(v, x)) for x in q] for k, v in dev.items()},
           colour_bound={name: [float(np.quantile(v, x)) for x in q] for name, v in
                         [('all', colour), ('dc', colour_dc), ('rest', colour_rest), ('frame_step', step_dev)]},
           rows_above={f'{t}/255': dict(all=float((colour > t / 255).mean()), dc=float((colour_dc > t / 255).mean()),
                                        rest=float((colour_rest > t / 255).mean())) for t in (0.5, 1, 2, 4, 8, 16)},
           quantiles=q)
print(json.dumps(out, indent=1))
