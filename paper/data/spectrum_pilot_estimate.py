"""Pilot: does the spectrum of a mesh's motion predict the rank of its linear base?

One SVD per mesh. For a grid of ranks and the codec's coefficient steps, an
entropy estimate of the model (weights, curves) and of the corrections (which
samples, what values), with no fitted constant. Compared with the bytes the
selector recorded for basis16/32/64+sparse on the same mesh and tolerance.

argv: output.json. Reads the study inputs and recorded results; writes nothing else.
"""

import glob
import json
import math
import sys
import time

import numpy as np

A = '/home/mingyang/Documents/Codex/2026-10-27/i-s/work/ball-nov16/adopt/'
FIELDS = '/home/mingyang/Documents/Codex/2026-10-27/i-s/work/refactor-rd-nov12/fields.json'
GRID = (4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
FACTORS = (1.0, 2.0, 3.0, 4.0, 6.0)
ROW_SLACK = 0.25
STEP_FRACTION = 0.999


def entropy_bits(values):
    """Total zero-order entropy of an integer array, in bits."""
    values = np.asarray(values).ravel()
    if values.size == 0:
        return 0.0
    _, counts = np.unique(values, return_counts=True)
    p = counts / values.size
    return float(-(counts * np.log2(p)).sum())


def binary_bits(count, total):
    if count in (0, total):
        return 0.0
    p = count / total
    return total * -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def estimates(x, epsilon, grid=GRID):
    """{rank: (bits, factor, share of samples corrected, model bits)} and the spectrum."""
    n, t, _ = x.shape
    a = x.reshape(n, 3 * t).astype(np.float64)
    a -= a.mean(axis=0)
    u, singular, vt = np.linalg.svd(a, full_matrices=False)
    top = min(max(grid), len(singular))
    grid = [r for r in grid if r <= top] or [top]
    c = u[:, :top] * singular[:top]
    vt = vt[:top]
    reach = np.abs(c).max(axis=0)
    with np.errstate(divide='ignore'):
        wanted = np.ceil(np.log2(reach / (2 * ROW_SLACK * epsilon)))
    bits = np.clip(np.where(np.isfinite(wanted), wanted, 0), 0, 20)
    curves = np.rint(vt * (2.0**bits)[:, None])
    curve_bits = np.cumsum(
        [
            entropy_bits(np.diff(row.reshape(t, 3), axis=0, prepend=0).astype(np.int64))
            for row in curves
        ]
    )
    decoded = curves / (2.0**bits)[:, None]
    s = 2 * epsilon / math.sqrt(3) * STEP_FRACTION
    best = {}
    for factor in FACTORS:
        step = factor * epsilon
        weights = np.rint(c / step)
        weight_bits = np.cumsum([entropy_bits(col.astype(np.int64)) for col in weights.T])
        residual = a.copy()
        done = 0
        for rank in grid:
            residual -= (weights[:, done:rank] * step) @ decoded[done:rank]
            done = rank
            r3 = residual.reshape(n, t, 3)
            out = np.sqrt((r3 * r3).sum(axis=2)) > epsilon
            count = int(out.sum())
            k = np.rint(r3[out] / s).astype(np.int64)
            model = weight_bits[rank - 1] + curve_bits[rank - 1]
            total = model + binary_bits(count, n * t) + entropy_bits(k)
            if rank not in best or total < best[rank][0]:
                best[rank] = (total, factor, count / (n * t), model)
    return best, singular


def main():
    fields = [f for f in json.load(open(FIELDS)) if f['record_scope'] == 'mesh']
    rows = []
    for f in fields:
        x = np.load(f['input_files']['X.npy']['path'])
        for setting in range(5):
            (path,) = glob.glob(
                A + 'study-selector/trials/*-selector-strict-%d-*%s-encode/result.json'
                % (setting, f['sample_id'])
            )
            metrics = json.load(open(path))['metrics']
            epsilon = metrics['epsilon']
            recorded = {
                int(c['label'][5:7]): dict(bytes=c['complete_bytes'], model=c['model_bytes'])
                for c in metrics['candidates']
                if c['label'] in ('basis16+sparse', 'basis32+sparse', 'basis64+sparse')
            }
            start = time.perf_counter()
            best, singular = estimates(x, epsilon)
            rows.append(
                dict(
                    dataset=f['dataset'],
                    sample_id=f['sample_id'],
                    shape=list(x.shape),
                    setting=setting,
                    epsilon=epsilon,
                    selected=metrics['selected']['label'],
                    selected_bytes=metrics['selected']['complete_bytes'],
                    recorded=recorded,
                    estimate={r: dict(zip(('bits', 'factor', 'corrected', 'model_bits'), v)) for r, v in best.items()},
                    seconds=time.perf_counter() - start,
                    energy=(np.cumsum(singular**2) / (singular**2).sum())[[15, 31, 63]].tolist(),
                )
            )
            print(f['sample_id'], setting, '%.1fs' % rows[-1]['seconds'], flush=True)
    json.dump(rows, open(sys.argv[1], 'w'))


if __name__ == '__main__':
    main()
