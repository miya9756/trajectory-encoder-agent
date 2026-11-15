"""Pilot for a neural branch: is there room for a learned base or residual?

No network is trained here. For one fixed-topology mesh field at the strict
middle tolerance the script measures, with the existing mesh selector as the
classical coder and a fresh decode and full audit of every reconstruction:

``direct``
    The selector at the strict tolerance. The number to beat.
``layered``
    A coarse selector archive, then its residual at the strict tolerance,
    coded (a) by the selector again and (b) by a uniform quantizer with LZMA.
    The zero-order entropy of the quantized residual is reported as the cost
    when nothing predicts it. A neural residual model has to bring the
    residual below ``direct - coarse``.
``smooth``
    A rank-k linear base (quantized, LZMA-packed, charged in full), then its
    residual coded by the selector. ``residual_bytes`` alone is the total a
    base of that smoothness would reach if it were free.

    python -m benchmarks.neural_pilot --fields FIELDS.json --index 1 \
        --mdz PATH --output DIR

One CPU, one numerical thread, a 2 GiB address-space cap. Results are a pilot:
they do not certify anything and are not part of the published study.
"""

from __future__ import annotations

import argparse
import json
import lzma
import math
import os
import resource
import time
from pathlib import Path

for _name in ('OPENBLAS', 'OMP', 'MKL', 'NUMBA', 'NUMEXPR', 'BLIS'):
    os.environ[_name + '_NUM_THREADS'] = '1'

import numpy as np  # noqa: E402

COARSE = (0.002, 0.01, 0.05)
RANKS = (4, 16, 64)
STRICT = 5e-4
WORK = 256 << 20


def selector(x, clock, triangles, epsilon, binary, **extra):
    """The four-member selector plus whatever members ``extra`` names."""
    from benchmarks.rd_study import FOUR_MEMBER_OPTIONS
    from trajectory_agent.archive import decode_archive
    from trajectory_codec.author.reference_mdz_pipeline import encode_candidate

    start = time.perf_counter()
    blob, metrics = encode_candidate(
        x,
        clock,
        triangles,
        epsilon,
        binary=binary,
        max_work_bytes=WORK,
        **FOUR_MEMBER_OPTIONS,
        **extra,
    )
    record = decode_archive(blob, decoder_binaries={'mdz': binary}, max_work_bytes=WORK)
    decoded = np.asarray(record.positions)
    if decoded.shape != x.shape or decoded.dtype != np.float32:
        raise ValueError('Decoded record differs in shape or dtype')
    return decoded, dict(
        bytes=len(blob),
        seconds=time.perf_counter() - start,
        selected=metrics.get('selected_label'),
    )


def worst(x, y):
    """Largest Euclidean error over all positions, in float64."""
    peak = 0.0
    for first in range(0, len(x), 256):
        d = x[first : first + 256].astype(np.float64) - y[first : first + 256]
        peak = max(peak, float(np.sqrt((d * d).sum(axis=-1)).max()))
    return peak


def entropy_bits(values):
    _, counts = np.unique(values, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum() * values.size)


def uniform(residual, epsilon):
    """Scalar quantization with LZMA; entropies say what a memoryless coder pays."""
    step = 2 * epsilon / math.sqrt(3) * 0.999
    q = np.rint(residual / step).astype(np.int32)
    if np.abs(q).max() > 32767:
        raise ValueError('Quantized residual exceeds 16 bits')
    delta = np.diff(q, axis=1, prepend=0)
    packed = [
        len(lzma.compress(np.ascontiguousarray(v.astype('<i2')).tobytes(), preset=6))
        for v in (q, delta, q.transpose(1, 0, 2), delta.transpose(1, 0, 2))
    ]
    return q * step, dict(
        bytes=min(packed),
        zero_order_entropy_bytes=entropy_bits(q) / 8,
        temporal_delta_entropy_bytes=entropy_bits(delta) / 8,
    )


def close(x, base, epsilon, binary, clock, triangles, with_uniform):
    """Code ``x - base`` to the strict tolerance and audit ``base + residual``."""
    residual = x.astype(np.float64) - base
    out = {}
    decoded, out['selector'] = selector(
        residual.astype(np.float32), clock, triangles, epsilon * 0.999, binary
    )
    out['selector']['worst_over_epsilon'] = worst(x, base + decoded) / epsilon
    if with_uniform:
        decoded, out['uniform'] = uniform(residual, epsilon)
        out['uniform']['worst_over_epsilon'] = worst(x, base + decoded) / epsilon
    for row in out.values():
        if not row['worst_over_epsilon'] <= 1:
            raise ValueError('Layered reconstruction exceeds the strict tolerance')
    return out


def smooth_base(x, rank):
    """A quantized rank-k base; returns the decoded base and its complete bytes."""
    n, t, _ = x.shape
    a = x.reshape(n, 3 * t).astype(np.float64)
    centre = a.mean(axis=0).astype(np.float32)
    u, s, vt = np.linalg.svd(a - centre, full_matrices=False)
    parts = [centre.tobytes()]
    decoded = []
    for block, axis in ((u[:, :rank] * s[:rank], 0), (vt[:rank], 1)):
        scale = np.abs(block).max(axis=axis, keepdims=True)
        scale = np.where(scale > 0, scale, 1).astype(np.float32)
        q = np.rint(block / scale * 32767).astype('<i2')
        parts += [scale.tobytes(), q.tobytes()]
        decoded.append(q.astype(np.float64) / 32767 * scale)
    base = (decoded[0] @ decoded[1] + centre).reshape(n, t, 3)
    return base, len(lzma.compress(b''.join(parts), preset=6))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--fields', required=True)
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--mdz', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    from benchmarks.field_audit import initial_diagonal, source_arrays

    case = json.loads(Path(args.fields).read_text())[args.index]
    if case['record_scope'] == 'observed':
        raise SystemExit('The pilot covers fixed-topology mesh fields only')
    values = source_arrays(case)
    d0 = initial_diagonal(values, case)
    x, clock, triangles = values['positions'], values['times'], values['triangles']
    epsilon = STRICT * d0
    result = dict(
        dataset=case['dataset'],
        sample_id=case['sample_id'],
        shape=list(x.shape),
        epsilon=epsilon,
        layered={},
        smooth={},
    )
    decoded, result['direct'] = selector(x, clock, triangles, epsilon, args.mdz)
    result['direct']['worst_over_epsilon'] = worst(x, decoded.astype(np.float64)) / epsilon
    for ratio in COARSE:
        base, row = selector(x, clock, triangles, ratio * d0, args.mdz)
        row['residual'] = close(
            x, base.astype(np.float64), epsilon, args.mdz, clock, triangles, True
        )
        result['layered'][str(ratio)] = row
    for rank in RANKS:
        if rank >= min(x.shape[0], 3 * x.shape[1]):
            continue
        base, size = smooth_base(x, rank)
        result['smooth'][str(rank)] = dict(
            bytes=size,
            base_worst_over_epsilon=worst(x, base) / epsilon,
            residual=close(x, base, epsilon, args.mdz, clock, triangles, False),
        )
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    name = '%s-%s.json' % (case['dataset'], case['sample_id'])
    with (out / name).open('x') as handle:
        json.dump(result, handle, indent=1)
    print(name, result['direct']['bytes'])


if __name__ == '__main__':
    main()
