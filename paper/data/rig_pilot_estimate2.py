"""Second pilot: as rig_pilot.py, with coefficients counted as the coder stores them.

The linear base stores its coefficients in the smallest of three forms: as
they are, as what is left after predicting each row from its earlier mesh
neighbours, or from the earlier rows nearest in the leading columns. The
table holds the zero-order entropy of each form per rank; a subset of the
vertices has no triangles and so no neighbour form.

First pilot's description: estimate the four staged mesh rows before any of them is encoded.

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
from trajectory_codec import row_prediction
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


def table(a, coefficients, curves, bits, eps, step, graph=None):
    """Every coefficient step and rank: curve bits, coefficient bits in each storage, correction bits."""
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
    columns_bits = lambda values: np.cumsum([sr._entropy_bits(np.ascontiguousarray(c)) for c in values.T])
    lead = integer_basis.LEADING
    out = []
    for factor in FACTORS:
        size = eps * factor
        whole = np.rint(coefficients[:, : grid[-1]] / size).astype(np.int64)
        plain = columns_bits(whole)
        near = columns_bits(row_prediction.residuals(whole, graph)) if graph is not None else None
        nearest = None
        if grid[-1] > lead and np.abs(whole[:, :lead]).max(initial=0) <= 1 << 24:
            found = row_prediction.nearest_earlier(np.ascontiguousarray(whole[:, :lead]), integer_basis.NEAREST)
            nearest = np.concatenate([plain[:lead], plain[lead - 1] + columns_bits(
                row_prediction.residuals(np.ascontiguousarray(whole[:, lead:]), found))])
        np.copyto(residual, a)
        done = 0
        for rank in grid:
            weights = whole[:, done:rank] * size
            np.matmul(weights, decoded[done:rank], out=product)
            residual -= product
            done = rank
            count, value_bits = sr._correction_bits(residual, t, limit, step, outside)
            out.append([factor, rank, float(curve_bits[rank - 1]), float(plain[rank - 1]),
                        None if near is None else float(near[rank - 1]),
                        None if nearest is None or rank <= lead else float(nearest[rank - 1]),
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
graph = row_prediction.earlier_neighbours(v['triangles'], len(x))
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
        near = graph if stride == 1 else None
        basis = table(*given, eps, step, near)
        record = dict(vertices=m, stride=stride, basis=basis, basis_seconds=time.perf_counter() - began)
        if stride == 1 and not checked:
            # The table's smallest entry is the shipped estimate.
            rank, shipped = sr.choose(*given, eps, FACTORS, step, max_model_bytes=integer_basis.MAX_MODEL_BYTES)
            best = min((row for row in basis if row[2] + row[3] <= 8 * integer_basis.MAX_MODEL_BYTES),
                       key=lambda row: row[2] + row[3] + row[6])
            if best[1] != rank or abs(best[2] + best[3] + best[6] - 8 * shipped['estimated_bytes']) > 1e-6:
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
            above = table(*parts(left.astype(np.float32), eps), eps, step, near)
            record[profile] = dict(
                bones=integer_rig.bone_count(xs.shape, profile), model_bytes=len(model), shared=shared, rows=rows,
                alone=alone, alone_outside=count / (m * t), above=above,
                seconds=time.perf_counter() - began, fit_seconds=fit_seconds[(stride, bones)])
        cell['variants'][label] = record
    out['cells'].append(cell)
    print(case['sample_id'], ratio, {k: r['vertices'] for k, r in cell['variants'].items()}, flush=True)
    json.dump(out, open(target, 'w'))
