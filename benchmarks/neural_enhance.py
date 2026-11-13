"""Does an online-learned enhancer put points under the selector's curve?

This reproduces, on mesh trajectories, the published recipe of a classical
error-bounded compressor followed by a small network trained during
compression to predict the residual from the decompressed data (NeurLZ,
arXiv 2409.05785; no author code was available, so the enhancer in
``neural_enhance_fit.py`` is our reimplementation from the paper's text).

Stage ``prepare`` runs the existing mesh selector on one field at a ladder of
tolerances, records each archive size and measured RMS error, and saves the
decoded positions of the chosen bases. Stage ``summary`` reads the enhancer's
reports and compares, at equal RMS error, the enhanced archive (base, weights
and outlier coordinates) with the selector's own curve for the same field.

    python -m benchmarks.neural_enhance prepare --fields F.json --index 1 --mdz PATH --output DIR
    python -m benchmarks.neural_enhance summary --output DIR

A pilot on one CPU core and 2 GiB; it certifies nothing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
from pathlib import Path

import numpy as np

from benchmarks.neural_pilot import selector

LADDER = (5e-4, 7.5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1)
BASES = (5e-4, 2e-3, 1e-2, 5e-2)


def rms(x, y):
    d = x.astype(np.float64) - y
    return float(np.sqrt((d * d).sum(axis=-1).mean()))


def prepare(args):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    from benchmarks.field_audit import initial_diagonal, source_arrays

    case = json.loads(Path(args.fields).read_text())[args.index]
    values = source_arrays(case)
    d0 = initial_diagonal(values, case)
    x, clock, triangles = values['positions'], values['times'], values['triangles']
    name = '%s-%s' % (case['dataset'], case['sample_id'])
    out = Path(args.output) / name
    out.mkdir(parents=True)
    curve = []
    for ratio in LADDER:
        decoded, row = selector(x, clock, triangles, ratio * d0, args.mdz)
        row.update(ratio=ratio, epsilon=ratio * d0, rms=rms(x, decoded))
        if ratio in BASES:
            row['decoded'] = 'base-%g.npy' % ratio
            np.save(out / row['decoded'], decoded)
        curve.append(row)
    record = dict(
        dataset=case['dataset'],
        sample_id=case['sample_id'],
        positions=case['input_files'][case['semantic_files']['positions']]['path'],
        shape=list(x.shape),
        d0=d0,
        curve=curve,
    )
    (out / 'curve.json').write_text(json.dumps(record, indent=1))
    print(name)


def curve_bytes(curve, value):
    """Selector bytes at an RMS error, interpolated log-log between its points."""
    points = sorted((row['rms'], row['bytes']) for row in curve)
    if not points[0][0] <= value <= points[-1][0]:
        return None
    for (r0, b0), (r1, b1) in zip(points, points[1:]):
        if r0 <= value <= r1:
            w = (math.log(value) - math.log(r0)) / (math.log(r1) - math.log(r0))
            return math.exp(math.log(b0) + w * (math.log(b1) - math.log(b0)))


def summary(args):
    rows = []
    for folder in sorted(Path(args.output).iterdir()):
        if not (folder / 'curve.json').is_file():
            continue
        record = json.loads((folder / 'curve.json').read_text())
        for base in record['curve']:
            report = folder / ('enhanced-%g.json' % base['ratio'])
            if 'decoded' not in base or not report.is_file():
                continue
            e = json.loads(report.read_text())
            total = base['bytes'] + e['weight_bytes'] + e['outlier_bytes']
            same = curve_bytes(record['curve'], e['rms_after'])
            rows.append(
                dict(
                    dataset=record['dataset'],
                    sample_id=record['sample_id'],
                    ratio=base['ratio'],
                    base_bytes=base['bytes'],
                    overhead_bytes=e['weight_bytes'] + e['outlier_bytes'],
                    rms_gain=1 - e['rms_after'] / e['rms_before'],
                    outlier_fraction=e['outlier_fraction'],
                    worst_over_epsilon=e['worst_over_epsilon'],
                    selector_bytes_at_same_rms=same,
                    total_over_selector=None if same is None else total / same,
                    free_weights_over_selector=None
                    if same is None
                    else (base['bytes'] + e['outlier_bytes']) / same,
                    fit_seconds=e['fit_seconds'],
                )
            )
    (Path(args.output) / 'summary.json').write_text(json.dumps(rows, indent=1))
    for dataset in sorted({r['dataset'] for r in rows}):
        for ratio in BASES:
            group = [r for r in rows if r['dataset'] == dataset and r['ratio'] == ratio]
            known = [r for r in group if r['total_over_selector'] is not None]
            if not known:
                continue
            ours = sum(r['base_bytes'] + r['overhead_bytes'] for r in known)
            print(
                '%-6s base %-7g fields %d  RMS gain %5.1f%%  outliers %5.2f%%  '
                'enhanced / selector at equal RMS %.3f  (under the curve on %d)  '
                'with free weights %.3f'
                % (
                    dataset,
                    ratio,
                    len(known),
                    100 * float(np.mean([r['rms_gain'] for r in group])),
                    100 * float(np.mean([r['outlier_fraction'] for r in group])),
                    ours / sum(r['selector_bytes_at_same_rms'] for r in known),
                    sum(r['total_over_selector'] < 1 for r in known),
                    sum(
                        r['free_weights_over_selector'] * r['selector_bytes_at_same_rms']
                        for r in known
                    )
                    / sum(r['selector_bytes_at_same_rms'] for r in known),
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest='stage', required=True)
    first = stages.add_parser('prepare')
    first.add_argument('--fields', required=True)
    first.add_argument('--index', type=int, required=True)
    first.add_argument('--mdz', required=True)
    first.add_argument('--output', required=True)
    stages.add_parser('summary').add_argument('--output', required=True)
    args = parser.parse_args()
    (prepare if args.stage == 'prepare' else summary)(args)


if __name__ == '__main__':
    main()
