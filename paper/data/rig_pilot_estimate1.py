"""Pilot: estimate the four staged mesh rows before any of them is encoded.

argv: fields json, index, output dir, comma-separated ratios.

For one mesh field and each tolerance, three variants (all vertices, every
4th, every 8th; the stride is lowered so that at least 512 vertices stay) each give, with no archive written:
the spectrum table of the field (the shipped rank estimate at every rank and
coefficient step), a rig of 32 and of 64 bones (fitted once per variant; the
fit does not depend on the tolerance), the rig serialized and decoded as the
codec does, entropy counts of its integers, the corrections left by the rig
alone and the spectrum table of what the rig leaves. Bits are split into
those shared by all vertices and those that grow with the vertices.
"""
import json, os, resource, sys, time

for name in ('OPENBLAS', 'OMP', 'MKL', 'NUMBA', 'NUMEXPR', 'BLIS'):
    os.environ[name + '_NUM_THREADS'] = '1'
from pathlib import Path

import numpy as np

resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
from benchmarks.field_audit import initial_diagonal, source_arrays
from trajectory_codec import sparse_archive as sparse
from trajectory_codec.native import integer_basis, integer_rig
from trajectory_codec.native import spectrum_rank as sr

FACTORS = sparse.COEFFICIENT_FACTORS
STRIDES = (('all', 1), ('quarter', 4), ('eighth', 8))
FLOOR = 512


def parts(field, eps):
    """What integer_basis hands the rank estimate, formed the same way."""
    n, t, _ = field.shape
    a = field.reshape(n, 3 * t).astype(np.float64)
    a -= a.mean(axis=0).astype('<f4')
    top = min(sr.MAX_RANK, n, 3 * t)
    u, singular, vt = np.linalg.svd(a, full_matrices=False)
    projected = u[:, :top] * singular[:top]
    with np.errstate(divide='ignore'):
        wanted = np.ceil(np.log2(np.abs(projected).max(axis=0) / (2 * integer_basis.ROW_SLACK * eps)))
    bits = np.clip(np.where(np.isfinite(wanted), wanted, 0), 0, integer_basis.MAX_BITS).astype('u1')
    curves = np.rint(vt[:top] * (2.0 ** bits.astype(np.float64))[:, None]).astype('<i4')
    return a, projected, curves, bits


def table(a, coefficients, curves, bits, eps, step):
    """Every coefficient step and rank: shared bits (curves), coefficient bits, correction bits."""
    n, columns = a.shape
    t = columns // 3
    top = coefficients.shape[1]
    grid = [rank for rank in sr.GRID if rank <= top] or [top]
    decoded = curves / (2.0 ** bits.astype(np.float64))[:, None]
    curve_bits = np.cumsum([
        sr._entropy_bits(np.diff(row.reshape(t, 3), axis=0, prepend=0).astype(np.int64))
        for row in curves[: grid[-1]]
    ])
    limit = sr._square_limit(eps)
    residual, product, outside = np.empty_like(a), np.empty_like(a), np.empty((n, t), bool)
    out = []
    for factor in FACTORS:
        size = eps * factor
        np.copyto(residual, a)
        done, weight_bits = 0, 0.0
        for rank in grid:
            weights = np.rint(coefficients[:, done:rank] / size)
            weight_bits += sum(sr._entropy_bits(c.astype(np.int64)) for c in weights.T)
            weights *= size
            np.matmul(weights, decoded[done:rank], out=product)
            residual -= product
            done = rank
            count, value_bits = sr._correction_bits(residual, t, limit, step, outside)
            out.append([factor, rank, float(curve_bits[rank - 1]), weight_bits,
                        sr._binary_bits(count, n * t) + value_bits, count / (n * t)])
    return out


def rig_bits(arrays):
    """Zero-order entropy of the rig's integers as stored: shared by all vertices, and per vertex."""
    e = sr._entropy_bits
    twice = lambda v: np.diff(np.diff(v, axis=1, prepend=0), axis=1, prepend=0)
    rotation, translation = twice(arrays['rotation']), twice(arrays['translation'])
    shared = (sum(e(np.ascontiguousarray(rotation[:, :, k])) for k in range(4))
              + sum(e(np.ascontiguousarray(translation[:, :, k])) for k in range(3))
              + e(arrays['centre']))
    rows = (sum(e(np.ascontiguousarray(arrays['bone'][:, k])) for k in range(4))
            + sum(e(np.ascontiguousarray(arrays['weight'][:, k])) for k in range(3))
            + sum(e(np.diff(arrays['rest'][:, k], prepend=0)) for k in range(3)))
    return shared, rows


real_fit, fits, fit_seconds, variant = integer_rig._fit, {}, {}, [None]


def cached_fit(x, bones):
    key = (variant[0], bones)
    if key not in fits:
        began = time.perf_counter()
        fits[key] = real_fit(x, bones)
        fit_seconds[key] = time.perf_counter() - began
    return tuple(np.copy(v) for v in fits[key])


integer_rig._fit = cached_fit

case = json.loads(Path(sys.argv[1]).read_text())[int(sys.argv[2])]
if case['record_scope'] != 'mesh':
    raise SystemExit(0)
v = source_arrays(case)
x = np.ascontiguousarray(v['positions'], dtype=np.float32)
d0 = case['sequence_d0'] if case.get('sequence_d0') else initial_diagonal(v, case)
n, t, _ = x.shape
out = dict(dataset=case['dataset'], sample_id=case['sample_id'], shape=list(x.shape), d0=d0, cells=[])
target = Path(sys.argv[3]) / ('%s-%s.json' % (case['dataset'], case['sample_id']))
checked = False
for ratio in [float(r) for r in sys.argv[4].split(',')]:
    eps = ratio * d0
    step = sparse._step(eps)
    cell = dict(ratio=ratio, variants={})
    for label, stride in STRIDES:
        stride = min(stride, max(1, n // FLOOR))
        if any(r['stride'] == stride for r in cell['variants'].values()):
            continue
        variant[0] = stride
        xs = np.ascontiguousarray(x[::stride])
        m = len(xs)
        began = time.perf_counter()
        given = parts(xs, eps)
        basis = table(*given, eps, step)
        record = dict(vertices=m, stride=stride, basis=basis, basis_seconds=time.perf_counter() - began)
        if stride == 1 and not checked:
            # The table's smallest entry is the shipped estimate.
            rank, shipped = sr.choose(*given, eps, FACTORS, step, max_model_bytes=integer_basis.MAX_MODEL_BYTES)
            best = min((row for row in basis if row[2] + row[3] <= 8 * integer_basis.MAX_MODEL_BYTES),
                       key=lambda row: row[2] + row[3] + row[4])
            if best[1] != rank or abs(best[2] + best[3] + best[4] - 8 * shipped['estimated_bytes']) > 1e-6:
                raise SystemExit('table differs from the shipped estimate')
            checked = True
        del given
        for bones in (32, 64):
            profile = 'rig%d' % bones
            began = time.perf_counter()
            model = integer_rig.fit_model(xs, profile, eps)
            arrays, rig_step = integer_rig.decode_model(model, xs.shape, profile, 256 << 20)
            base = integer_rig.predict(arrays, rig_step)
            shared, rows = rig_bits(arrays)
            left = xs.astype(np.float64) - base
            del base
            count, value_bits = sr._correction_bits(
                left.reshape(m, 3 * t), t, sr._square_limit(eps), step, np.empty((m, t), bool))
            alone = sr._binary_bits(count, m * t) + value_bits
            above = table(*parts(left.astype(np.float32), eps), eps, step)
            record[profile] = dict(
                bones=integer_rig.bone_count(xs.shape, profile), model_bytes=len(model), shared=shared, rows=rows,
                alone=alone, alone_outside=count / (m * t), above=above,
                seconds=time.perf_counter() - began, fit_seconds=fit_seconds[(stride, bones)])
        cell['variants'][label] = record
    out['cells'].append(cell)
    print(case['sample_id'], ratio, {k: r['vertices'] for k, r in cell['variants'].items()}, flush=True)
    json.dump(out, open(target, 'w'))
