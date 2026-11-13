"""Network base plus classical residual on one mesh field, fully accounted.

For each saved network (see ``neural_base_fit.py``) the base is rebuilt in
float64 numpy from the 16-bit weights, its residual is coded by the existing
mesh selector at the strict middle tolerance, and ``base + residual`` is
audited against every original position. The total charges the LZMA-packed
weights and the residual archive. Linear rank-k bases with coarsely quantized
per-vertex coefficients are measured the same way for comparison.

    python -m benchmarks.neural_base --fields FIELDS.json --index 1 \
        --mdz PATH --output DIR --network NAME=FILE.npz ...

A pilot: one CPU, one thread, 2 GiB. The float64 base is not bit-exact across
machines, which a shipped decoder would need; nothing here certifies a field.
"""

from __future__ import annotations

import argparse
import json
import lzma
import os
import resource
from pathlib import Path

from benchmarks.neural_pilot import STRICT, close, selector, worst

import numpy as np  # noqa: E402

RANKS = (16, 32, 64, 128)
STEPS = (0.25, 1.0, 4.0)  # per-vertex coefficient step, in tolerances


def lift(v, frequencies):
    bands = [v]
    for k in range(frequencies):
        bands += [np.sin(v * (2**k * np.pi)), np.cos(v * (2**k * np.pi))]
    return np.concatenate(bands, axis=-1)


def network_base(x, clock, path):
    """Rebuild the base from the saved integers; return it and its bytes."""
    saved = np.load(path, allow_pickle=False)
    names = sorted(k for k in saved.files if saved[k].dtype == np.dtype('<i2'))
    value = {k: saved[k].astype(np.float64) / 32767 * float(saved[k + '_scale']) for k in names}
    packed = b''.join(saved[k].tobytes() + saved[k + '_scale'].tobytes() for k in names)
    n, frames, _ = x.shape
    rest = x[:, 0].astype(np.float64)
    low, high = rest.min(axis=0), rest.max(axis=0)
    d0 = float(np.linalg.norm(high - low))
    p = (rest - low) / np.where(high > low, high - low, 1) * 2 - 1
    t = (clock - clock[0]) / (clock[-1] - clock[0]) * 2 - 1
    frequencies = int(saved['frequencies'])
    layers = sum(k.startswith('w') for k in names)

    def forward(h):
        for index in range(layers):
            h = h @ value['w%d' % index].T + value['b%d' % index]
            if index + 1 < layers:
                h = h / (1 + np.exp(-h))
        return h

    base = np.empty(x.shape, np.float64)
    if str(saved['model']) == 'basis':
        basis = forward(lift(p, frequencies))
        for j in range(frames):
            base[:, j] = basis @ value['frame'][j]
    else:
        for j in range(frames):
            q = np.concatenate([p, np.full((n, 1), t[j])], axis=1)
            base[:, j] = forward(lift(q, frequencies))
    base = base * d0 + rest[:, None]
    extra = dict(
        model=str(saved['model']),
        fit_seconds=float(saved['fit_seconds']),
        weights=int(sum(saved[k].size for k in names)),
    )
    return base, len(lzma.compress(packed, preset=6)), extra


def linear_base(x, rank, step):
    """Rank-k base; per-vertex coefficients quantized with an absolute step."""
    n, t, _ = x.shape
    a = x.reshape(n, 3 * t).astype(np.float64)
    centre = a.mean(axis=0).astype(np.float32)
    u, s, vt = np.linalg.svd(a - centre, full_matrices=False)
    scale = np.abs(vt[:rank]).max(axis=1, keepdims=True).astype(np.float32)
    rows = np.rint(vt[:rank] / scale * 32767).astype('<i2')
    decoded_rows = rows.astype(np.float64) / 32767 * scale
    # Coefficients are refitted to the decoded rows, then quantized.
    coefficients = np.linalg.lstsq(decoded_rows.T, (a - centre).T, rcond=None)[0].T
    q = np.rint(coefficients / step).astype('<i4')
    packed = centre.tobytes() + scale.tobytes() + rows.tobytes()
    size = len(lzma.compress(packed, preset=6)) + min(
        len(lzma.compress(np.ascontiguousarray(v).tobytes(), preset=6)) for v in (q, q.T)
    )
    return ((q * step) @ decoded_rows + centre).reshape(n, t, 3), size


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--fields', required=True)
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--mdz', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--network', action='append', default=[])
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    from benchmarks.field_audit import initial_diagonal, source_arrays

    case = json.loads(Path(args.fields).read_text())[args.index]
    values = source_arrays(case)
    d0 = initial_diagonal(values, case)
    x, clock, triangles = values['positions'], values['times'], values['triangles']
    epsilon = STRICT * d0
    result = dict(dataset=case['dataset'], sample_id=case['sample_id'], network={}, linear={})
    decoded, result['direct'] = selector(x, clock, triangles, epsilon, args.mdz)
    result['direct']['worst_over_epsilon'] = worst(x, decoded.astype(np.float64)) / epsilon

    def measure(base, size, extra):
        d = x.astype(np.float64) - base
        row = dict(
            bytes=size,
            base_rms_over_epsilon=float(np.sqrt((d * d).sum(axis=-1).mean())) / epsilon,
            residual=close(x, base, epsilon, args.mdz, clock, triangles, False)['selector'],
            **extra,
        )
        row['total_over_direct'] = (size + row['residual']['bytes']) / result['direct']['bytes']
        return row

    for item in args.network:
        name, path = item.split('=', 1)
        result['network'][name] = measure(*network_base(x, clock, path))
    for rank in RANKS:
        if rank >= min(x.shape[0], 3 * x.shape[1]):
            continue
        for step in STEPS:
            base, size = linear_base(x, rank, step * epsilon)
            result['linear']['%d@%g' % (rank, step)] = measure(base, size, {})
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    name = '%s-%s.json' % (case['dataset'], case['sample_id'])
    with (out / name).open('x') as handle:
        json.dump(result, handle, indent=1)
    print(name, result['direct']['bytes'])


if __name__ == '__main__':
    main()
