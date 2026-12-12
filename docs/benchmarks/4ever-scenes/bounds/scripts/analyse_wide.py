"""The same analysis over loose tolerances, plain and opacity-weighted.

    python analyse_wide.py RESIDUALS.npz SOURCE.4ever

E is the worst-direction colour error of a primitive (see analyse.py); with
compositing weights that sum to at most one and do not depend on colour, the
error of every rendered pixel is at most the largest E on its ray. alpha * E
is the largest error the primitive itself can add to a pixel.
"""

import sys
import zlib

import numpy as np

sys.path.insert(0, '.')  # measured with the repository's absolute path; run from its root
from trajectory_codec.primitives import stream_archive  # noqa: E402
from trajectory_codec.primitives.ordering import block_order  # noqa: E402
from trajectory_codec.primitives import fever4d  # noqa: E402

z = np.load(sys.argv[1])
r = z['residual'].astype(np.int64)
steps, degrees = z['steps'], z['degrees']
n = len(r)
widths = [3 * (2 * d + 1) for d in degrees]
step_col = np.concatenate([np.full(w, s) for w, s in zip(widths, steps)])
K = np.sqrt(sum(2 * d + 1 for d in degrees) / (4 * np.pi))
channel = np.arange(r.shape[1]) % 3


def worst(values):
    return K * np.sqrt(np.stack([(values[:, channel == c] ** 2).sum(1) for c in range(3)], 1)).max(1)


E = worst(r * step_col)

# opacity in archive order
prepared = stream_archive.prepare(open(sys.argv[2], 'rb').read(), sh='raw')
perm = []
for first, last, idx in prepared.blocks:
    rows, _ = block_order(fever4d.select(prepared.fields, idx), 'morton')
    perm.append(idx[rows])
alpha = prepared.fields['rgba'][np.concatenate(perm), 3].astype(np.float64) / 255.0
W = alpha * E
print('opacity percentiles:', [round(float(np.percentile(alpha, q)), 3) for q in (10, 50, 90, 99)])
print('alpha*E percentiles (x255):', [round(255 * float(np.percentile(W, q)), 1) for q in (50, 90, 99, 99.9, 100)])


def size(rows):
    return len(zlib.compress(np.ascontiguousarray(rows.T.astype(np.int8)).tobytes(), 6)) if len(rows) else 0


print()
print('measure   tau/255   flagged          exact corrections, B')
for name, metric in (('E', E), ('alpha*E', W)):
    for t255 in (4, 8, 16, 32, 64, 96, 128, 192, 256):
        flag = metric > t255 / 255
        m = int(flag.sum())
        print('%-8s %7d %9d (%6.2f%%) %12d' % (name, t255, m, 100 * m / n, size(r[flag])))
print('all residuals, exact:', size(r))
print('for scale: exact SH images 12,423,940 B; palette part 3,134,157 B; archive 18,037,413 B')
