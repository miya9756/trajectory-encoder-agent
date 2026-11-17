"""basis+sparse with the rank chosen by the second pilot's estimate, on one mesh field.

argv: fields json, index, output dir, comma-separated ratios. The shipped
estimate is replaced in this process only: coefficient bits are the smallest
of the three stored forms (plain, mesh neighbours, nearest earlier rows).
Everything else is the shipped encoder, which decodes and audits its archive.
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
from trajectory_codec.native import integer_basis
from trajectory_codec.native import spectrum_rank as sr

FACTORS = sparse.COEFFICIENT_FACTORS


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


current = {}
real_iter = integer_basis.iter_models


def iter_models(X, profile, epsilon, factors, **options):
    current['graph'] = options.get('neighbours')
    return real_iter(X, profile, epsilon, factors, **options)


def choose(a, coefficients, curves, bits, epsilon, factors, correction_step, *, max_model_bytes):
    assert tuple(factors) == tuple(FACTORS)
    best = None
    rows = table(a, coefficients, curves, bits, epsilon, correction_step, current['graph'])
    for factor, rank, shared, plain, near, nearest, corrections, outside in rows:
        model = shared + min(v for v in (plain, near, nearest) if v is not None)
        if model > 8 * max_model_bytes:
            continue
        if best is None or model + corrections < best[0]:
            best = (model + corrections, rank, factor, outside, model)
    if best is None:
        raise MemoryError('No rank of the linear base fits its model cap')
    total, rank, factor, corrected, model = best
    return rank, dict(rank=rank, estimated_bytes=total / 8, estimated_model_bytes=model / 8,
                      estimated_corrected_fraction=corrected, coefficient_step_tolerances=factor,
                      ranks_offered=len({r[1] for r in rows}), estimates=len(rows))


integer_basis.iter_models = iter_models
sr.choose = choose
case = json.loads(Path(sys.argv[1]).read_text())[int(sys.argv[2])]
if case['record_scope'] != 'mesh':
    raise SystemExit(0)
v = source_arrays(case)
x, clock, tri = v['positions'], v['times'], v['triangles']
d0 = case['sequence_d0'] if case.get('sequence_d0') else initial_diagonal(v, case)
out = dict(dataset=case['dataset'], sample_id=case['sample_id'], shape=list(x.shape), rows=[])
for ratio in [float(r) for r in sys.argv[4].split(',')]:
    began = time.perf_counter()
    blob, metrics = sparse.encode_candidate(x, clock, np.ones(x.shape[:2], bool), ratio * d0, base='basis', triangles=tri)
    out['rows'].append(dict(ratio=ratio, bytes=len(blob), ranks=metrics['base_ranks'], seconds=time.perf_counter() - began))
    print(case['sample_id'], ratio, len(blob), metrics['base_ranks'], flush=True)
    json.dump(out, open(Path(sys.argv[3]) / ('%s-%s.json' % (case['dataset'], case['sample_id'])), 'w'))
