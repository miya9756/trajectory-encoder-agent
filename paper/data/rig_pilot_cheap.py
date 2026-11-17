"""Third pilot: a rig whose bones are fitted on a fraction of the vertices.

argv: fields json, index, output dir, comma-separated ratios.

The bones' motions come from the shipped fit on every 4th (or 8th) vertex;
slots and weights of all vertices are then solved once against those bones
with the shipped routines. For each tolerance the two layered rows
(rig32-basis64, rig64-basis64) are estimated at rank 64 with coefficients
counted as stored (second pilot), and then encoded, decoded and audited by
the shipped encoder with this rig in place of the full fit.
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


real_fit, fits, fit_seconds, current = integer_rig._fit, {}, {}, [None]


def cheap_fit(x, bones):
    """Bones from every ``stride``-th vertex; slots and weights for all vertices."""
    key = (current[0], bones)
    if key not in fits:
        began = time.perf_counter()
        _, r, d, _, _ = real_fit(np.ascontiguousarray(x[:: current[0]]), bones)
        p = x[:, 0].copy()
        k = min(integer_rig.INFLUENCES, bones)
        slots = np.argsort(integer_rig._errors(p, x.reshape(len(x), -1), r, d), axis=1)[:, :k]
        fits[key] = (p, r, d, slots, integer_rig._weights(p, x, r, d, slots))
        fit_seconds[key] = time.perf_counter() - began
    return tuple(np.copy(v) for v in fits[key])


integer_rig._fit = cheap_fit
case = json.loads(Path(sys.argv[1]).read_text())[int(sys.argv[2])]
if case['record_scope'] != 'mesh':
    raise SystemExit(0)
v = source_arrays(case)
x = np.ascontiguousarray(v['positions'], dtype=np.float32)
clock, tri = v['times'], v['triangles']
graph = row_prediction.earlier_neighbours(tri, len(x))
d0 = case['sequence_d0'] if case.get('sequence_d0') else initial_diagonal(v, case)
n, t, _ = x.shape
everywhere = np.ones(x.shape[:2], bool)
out = dict(dataset=case['dataset'], sample_id=case['sample_id'], shape=list(x.shape), cells=[])
for ratio in [float(r) for r in sys.argv[4].split(',')]:
    eps = ratio * d0
    step = sparse._step(eps)
    cell = dict(ratio=ratio, strides={})
    for stride in (4, 8):
        stride = min(stride, max(1, n // FLOOR))
        if str(stride) in cell['strides']:
            continue
        current[0] = stride
        record = {}
        for bones in (32, 64):
            profile = 'rig%d' % bones
            began = time.perf_counter()
            model = integer_rig.fit_model(x, profile, eps)
            arrays, rig_step = integer_rig.decode_model(model, x.shape, profile, 256 << 20)
            left = x.astype(np.float64) - integer_rig.predict(arrays, rig_step)
            shared, rows = rig_bits(arrays)
            a, projected, curves, bits = parts(left.astype(np.float32), eps)
            top = min(64, projected.shape[1])
            above = table(a, projected[:, :top], curves[:top], bits[:top], eps, step, graph)
            estimate_seconds = time.perf_counter() - began
            del a, projected, left
            began = time.perf_counter()
            blob, metrics = sparse.encode_candidate(x, clock, everywhere, eps, base=profile + '-basis64', triangles=tri)
            record[profile] = dict(
                model_bytes=len(model), shared=shared, rows=rows, above=above,
                estimate_seconds=estimate_seconds, fit_seconds=fit_seconds[(stride, bones)],
                bytes=len(blob), encode_seconds=time.perf_counter() - began)
        cell['strides'][str(stride)] = record
    out['cells'].append(cell)
    print(case['sample_id'], ratio, {k: (r['rig32']['bytes'], r['rig64']['bytes']) for k, r in cell['strides'].items()}, flush=True)
    json.dump(out, open(Path(sys.argv[3]) / ('%s-%s.json' % (case['dataset'], case['sample_id'])), 'w'))
