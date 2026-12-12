"""Bytes of the position images when each centre may move within a bound.

    python positions.py SOURCE.4ever

Each coordinate keeps its fp16 value rounded, in the order-preserving integer
domain, to the coarsest multiple of 2^j whose value stays within eps/sqrt(3)
of the source on that axis (so the vector stays within eps). The result is
still fp16, so the .4evs v1 format and the viewer are unchanged. eps is either
absolute (scene units) or a fraction of the primitive's smallest axis.
"""

import sys
import time

import numpy as np

sys.path.insert(0, '.')  # measured with the repository's absolute path; run from its root
from trajectory_codec.primitives import fever4d, stream_archive  # noqa: E402
from trajectory_codec.primitives.ordering import block_order  # noqa: E402
from trajectory_codec.primitives.planes import (  # noqa: E402
    encode_image,
    half_to_ordered,
    ordered_to_half,
    z_order_grid,
)

prepared = stream_archive.prepare(open(sys.argv[1], 'rb').read(), sh='raw')
f = prepared.fields
blocks = []
for first, last, idx in prepared.blocks:
    rows, _ = block_order(fever4d.select(f, idx), 'morton')
    blocks.append(idx[rows])
order = np.concatenate(blocks)
pos16 = f['pos'][order]  # uint16 fp16 patterns, archive order
value = pos16.view(np.float16).astype(np.float64)
ordered = half_to_ordered(pos16).astype(np.int64)
scales = np.stack([fever4d.decode_scales(f['scale'][order, i]) for i in range(3)], 1)
smallest = scales.min(1)


def snap(limit):
    """Per axis, the coarsest rounding of the ordered integer within ``limit`` (per primitive)."""
    out = ordered.copy()
    for j in range(1, 13):
        k = 1 << j
        cand = (ordered + k // 2) // k * k
        cand = np.clip(cand, 0, 0xFFFF)
        v = ordered_to_half(cand.astype(np.uint16)).view(np.float16).astype(np.float64)
        ok = np.isfinite(v) & (np.abs(v - value) <= limit[:, None])
        out = np.where(ok, cand, out)
    return out


def image_bytes(o):
    total = 0
    start = 0
    for idx in blocks:
        part = o[start : start + len(idx)]
        start += len(idx)
        w, h, gx, gy = z_order_grid(len(idx))
        total += len(encode_image([(part[:, i] >> 8).astype(np.uint8) for i in range(3)], w, h, gx, gy))
        total += len(encode_image([(part[:, i] & 0xFF).astype(np.uint8) for i in range(3)], w, h, gx, gy))
    return total


t = time.time()
base = image_bytes(ordered)
print('exact positions: %d B (%.2f bits/primitive)  [%.0f s]' % (base, 8 * base / len(order), time.time() - t))
settings = [('abs', e) for e in (0.0005, 0.001, 0.002, 0.004)] + [('rel', r) for r in (0.05, 0.1, 0.25, 0.5)]
for kind, x in settings:
    limit = (np.full(len(order), x) if kind == 'abs' else x * smallest) / np.sqrt(3)
    o = snap(limit)
    v = ordered_to_half(o.astype(np.uint16)).view(np.float16).astype(np.float64)
    err = np.linalg.norm(v - value, axis=1)
    bound = limit * np.sqrt(3)
    assert np.all(err <= bound + 1e-12)
    moved = np.mean(np.any(o != ordered, 1))
    b = image_bytes(o)
    print(
        '%s %-6g  %9d B  %5.2f bits/prim  %5.1f%% of exact  moved %5.1f%%  mean err/smallest axis %.3f'
        % (kind, x, b, 8 * b / len(order), 100 * b / base, 100 * moved, np.mean(err / smallest))
    )
