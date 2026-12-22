#!/usr/bin/env python3
"""Create a small deterministic 4EVER (FEVER4D) scene file, with no external data.

The scene is a cloud of 4D ellipsoids with the SH appearance model, in the
layout the 4EVER viewer writes: long-lived primitives on a sphere and
short-lived ones moving through it, so the streaming blocks have work to do.
It is made for tests and the quick start; it is not a trained scene and does
not render as anything recognisable.

    python scripts/make_primitive_example.py --output-dir primitive-example
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

FLAGS_SH = 8  # appearance model 'sh'; bit 7 adds the PPISP block


def scene(n=20000, *, seconds=1.0, fps=30.0, seed=7, sh_mask=0b1110, test_views=2, ppisp=False):
    """The bytes of a valid .4ever file of ``n`` primitives."""
    import numpy as np

    from trajectory_codec.primitives.fever4d import MAGIC, TEX_WIDTH, sh_levels, texture_height

    rng = np.random.default_rng(seed)
    levels = sh_levels(sh_mask)
    tex_h = texture_height(n)
    header = bytearray(MAGIC)
    header += struct.pack('<3I', 1, 1, 1)
    flags = FLAGS_SH | (128 if ppisp else 0)
    header += struct.pack('<12I', n, TEX_WIDTH, tex_h, 3, 0, sh_mask, 0, 0, 0, 0, flags, 0)
    header += struct.pack('<2f', 1.0, 0.0)  # base scale and offset
    header += struct.pack('<3f', 0.5, 0.3, 0.2)  # SH scales per degree
    header += struct.pack('<2f', 0.01, 100.0)  # near, far
    header += struct.pack('<2f', 1.0 / 65535.0, 0.0)  # temporal mean scale, offset
    header += struct.pack('<3f', 0.0, seconds, fps)  # time range and fps
    header += struct.pack('<7f', 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 3.0)  # center, up, distance
    header += struct.pack('<I', test_views)
    header += np.linspace(0.0, 1.0, test_views * 19, dtype='<f4').tobytes()
    if ppisp:
        header += np.full(18 + 18 + 9 + 9 * test_views, 0.5, '<f4').tobytes()
    header += struct.pack('<I', 0)  # no weight texels for the SH model

    long_lived = rng.random(n) < 0.5
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    radius = np.where(long_lived, 1.0, rng.uniform(0.2, 0.9, n))
    pos = (direction * radius[:, None]).astype(np.float16).view(np.uint16)
    tmean = np.where(long_lived, 32768, rng.integers(0, 65536, n)).astype(np.uint32)
    tscale = np.where(long_lived, 250, rng.integers(95, 125, n)).astype(np.uint32)
    scale = rng.integers(40, 80, (n, 3)).astype(np.uint32)
    # Quaternion codes near the identity keep the temporal axis mostly temporal.
    lq = np.stack([rng.integers(120, 136, n), rng.integers(120, 136, n), rng.integers(0, 8, n)], 1)
    rq = np.stack([rng.integers(120, 136, n), rng.integers(120, 136, n), rng.integers(0, 8, n)], 1)
    lq, rq = lq.astype(np.uint32), rq.astype(np.uint32)
    shade = ((direction[:, :1] + 1.0) * 100.0).astype(np.int64)
    rgba = np.concatenate(
        [np.clip(shade + rng.integers(-20, 20, (n, 3)), 0, 255), rng.integers(80, 256, (n, 1))], 1
    ).astype(np.uint32)

    texels = TEX_WIDTH * tex_h
    splat = np.zeros((texels, 4), '<u4')
    splat[:n, 0] = rgba[:, 0] | rgba[:, 1] << 8 | rgba[:, 2] << 16 | rgba[:, 3] << 24
    splat[:n, 1] = pos[:, 0].astype(np.uint32) | pos[:, 1].astype(np.uint32) << 16
    splat[:n, 2] = pos[:, 2].astype(np.uint32) | lq[:, 0] << 16 | lq[:, 1] << 24
    splat[:n, 3] = scale[:, 0] | scale[:, 1] << 8 | scale[:, 2] << 16 | lq[:, 2] << 24
    motion = np.zeros((texels, 2), '<u4')
    motion[:n, 0] = rq[:, 0] | rq[:, 1] << 8 | rq[:, 2] << 16 | tscale << 24
    motion[:n, 1] = tmean
    out = [bytes(header), splat.tobytes(), motion.tobytes()]
    for degree, bits, words in levels:
        count = 3 * (2 * degree + 1)
        q = (1 << (bits - 1)) - 1
        base = rng.normal(0, q / 6, (8, count))
        codes = base[rng.integers(0, 8, n)] + rng.normal(0, q / 20, (n, count))
        codes = np.clip(np.round(codes), -q, q).astype(np.int32)
        u = (codes & ((1 << bits) - 1)).astype(np.uint8)
        b = ((u[:, :, None] >> np.arange(bits, dtype=np.uint8)) & 1).reshape(n, -1)
        b = np.concatenate([b, np.zeros((n, words * 32 - b.shape[1]), np.uint8)], 1)
        packed = np.zeros((texels, words), '<u4')
        packed[:n] = np.packbits(b, axis=1, bitorder='little').view('<u4')
        out.append(packed.tobytes())
    return b''.join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--primitives', type=int, default=20000)
    p.add_argument('--seed', type=int, default=7)
    args = p.parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit('Example directory must be new or empty')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / 'scene.4ever'
    path.write_bytes(scene(args.primitives, seed=args.seed))
    print(path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
