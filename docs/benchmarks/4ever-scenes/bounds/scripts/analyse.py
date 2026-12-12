"""Worst-direction colour error of the palette, and what corrections would cost.

    python analyse.py RESIDUALS.npz

The colour a primitive adds in direction d is act(sum_l sum_m v_lm Y_lm(d)) per
channel, act 1-Lipschitz. By Unsoeld, sum_m Y_lm(d)^2 = (2l+1)/(4 pi), so the
error in any direction is at most sqrt(sum_l (2l+1)/(4 pi)) * ||dv||_2 for the
channel: E below.
"""

import lzma
import sys
import zlib

import numpy as np

z = np.load(sys.argv[1])
r = z['residual'].astype(np.int64)
steps, degrees = z['steps'], z['degrees']
block = z['block']
n = len(r)
widths = [3 * (2 * d + 1) for d in degrees]
step_col = np.concatenate([np.full(w, s) for w, s in zip(widths, steps)])
K = np.sqrt(sum(2 * d + 1 for d in degrees) / (4 * np.pi))
v = r * step_col
channel = np.arange(r.shape[1]) % 3


def worst(values):
    return K * np.sqrt(np.stack([(values[:, channel == c] ** 2).sum(1) for c in range(3)], 1)).max(1)


E = worst(v)
print('primitives', n, 'K', round(K, 4), 'steps', np.round(steps, 5))
print('E percentiles (colour units, 1/255 = %.5f):' % (1 / 255))
for q in (50, 75, 90, 95, 99, 99.9, 100):
    print('  %5.1f%%  %.4f  (%.2f / 255)' % (q, np.percentile(E, q), 255 * np.percentile(E, q)))
print('mean |residual code| per degree:', [round(float(np.abs(r[:, a:a + w]).mean()), 2) for a, w in zip(np.cumsum([0] + widths[:-1]), widths)])


def packed(arrays):
    raw = b''.join(np.ascontiguousarray(a).tobytes() for a in arrays)
    return len(zlib.compress(raw, 6)), 0


def index_cost(flag):
    # one bit per primitive, per block, deflated; and gaps as varint-ish uint16/32, deflated
    bits = sum(len(zlib.compress(np.packbits(flag[block == b]).tobytes(), 9)) for b in np.unique(block))
    pos = np.flatnonzero(flag)
    gaps = np.diff(np.concatenate([[-1], pos])) - 1
    g = len(zlib.compress(np.minimum(gaps, 65535).astype('<u2').tobytes(), 9))
    return bits, g


print()
print('tau/255  flagged   exact: zlib   -   | k-quantized: k  flagged-after  zlib   | index bits gaps')
for t255 in (0.5, 1, 2, 3, 4, 6, 8, 12, 16):
    tau = t255 / 255
    flag = E > tau
    m = int(flag.sum())
    if m == 0:
        print('%6.1f %8d (none)' % (t255, m))
        continue
    rf = r[flag]
    ex = packed([rf.T.astype(np.int8)])  # column-major: one coefficient at a time
    # coarsest uniform step k (per code) whose rounding keeps every flagged primitive within tau,
    # primitives that fail at k fall back to k=1 (exact), flagged by one more bit
    best = None
    for k in (2, 3, 4, 5, 6, 8):
        q = np.round(rf / k).astype(np.int64)
        left = rf - k * q
        ok = worst(left * step_col) <= tau
        qq = np.where(ok[:, None], q, rf)
        size = packed([qq.T.astype(np.int8)])[0] + len(zlib.compress(np.packbits(~ok).tobytes(), 9))
        if best is None or size < best[1]:
            best = (k, size, int((~ok).sum()))
    ib, ig = index_cost(flag)
    print('%6.1f %8d (%5.2f%%) %8d %8d | %d %8d %9d | %8d %8d' % (t255, m, 100 * m / n, ex[0], ex[1], best[0], best[2], best[1], ib, ig))
print()
print('for scale: exact SH images of Coffee Martini 12,423,940 B; palette part 3,134,157 B; archive 18,037,413 B')
