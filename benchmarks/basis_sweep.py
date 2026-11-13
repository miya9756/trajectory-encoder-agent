"""Tolerance sweep: the mesh selector with and without the integer basis member.

For one fixed-topology mesh field and each tolerance, the nested MDZ selector
is run as in the published study (four members) and again with the integer
linear base as a fifth member. Every archive is freshly decoded and its worst
and RMS errors are measured against all original positions.

    python -m benchmarks.basis_sweep --fields F.json --index 1 --mdz PATH --output DIR
    python -m benchmarks.basis_sweep --summary DIR
    python -m benchmarks.basis_sweep --csv DIR > paper/data/basis_sweep.csv

One CPU core, one numerical thread, 2 GiB. These fields were used to develop
the member; the sweep is not a held-out measurement.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
from pathlib import Path

import numpy as np

from benchmarks.neural_pilot import selector, worst

RATIOS = (1e-4, 2e-4, 5e-4, 7.5e-4, 1e-3, 2e-3, 1e-2, 5e-2)
PROFILE = 'basis64'


def measure(args):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    from benchmarks.field_audit import initial_diagonal, source_arrays

    case = json.loads(Path(args.fields).read_text())[args.index]
    values = source_arrays(case)
    d0 = initial_diagonal(values, case)
    x, clock, triangles = values['positions'], values['times'], values['triangles']
    rows = []
    for ratio in RATIOS:
        epsilon = ratio * d0
        row = dict(ratio=ratio, epsilon=epsilon)
        for name, extra in (('four', {}), ('five', dict(basis_profile=PROFILE))):
            decoded, result = selector(x, clock, triangles, epsilon, args.mdz, **extra)
            d = x.astype(np.float64) - decoded
            result.update(
                worst_over_epsilon=worst(x, decoded.astype(np.float64)) / epsilon,
                rms_over_d0=float(np.sqrt((d * d).sum(axis=-1).mean())) / d0,
            )
            if not result['worst_over_epsilon'] <= 1:
                raise ValueError('Decoded archive exceeds the tolerance')
            row[name] = result
        rows.append(row)
    record = dict(
        dataset=case['dataset'],
        sample_id=case['sample_id'],
        shape=list(x.shape),
        positions=int(x.shape[0] * x.shape[1]),
        profile=PROFILE,
        rows=rows,
    )
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    name = '%s-%s.json' % (case['dataset'], case['sample_id'])
    with (out / name).open('x') as handle:
        json.dump(record, handle, indent=1)
    print(name)


def summary(folder):
    records = [json.loads(p.read_text()) for p in sorted(Path(folder).glob('*-*.json'))]
    for dataset in sorted({r['dataset'] for r in records}):
        group = [r for r in records if r['dataset'] == dataset]
        positions = sum(r['positions'] for r in group)
        print('%s: %d fields' % (dataset, len(group)))
        for index, ratio in enumerate(RATIOS):
            four = sum(r['rows'][index]['four']['bytes'] for r in group)
            five = sum(r['rows'][index]['five']['bytes'] for r in group)
            chosen = sum(r['rows'][index]['five']['selected'] == 'basis' for r in group)
            print(
                '  %-7g four %9d (%5.2f b/p)  five %9d (%5.2f b/p)  ratio %.3f  basis wins %d/%d'
                % (
                    ratio,
                    four,
                    8 * four / positions,
                    five,
                    8 * five / positions,
                    five / four,
                    chosen,
                    len(group),
                )
            )


def table(folder):
    """One line per field, tolerance and member set, for the paper's assets."""
    print(
        'dataset,sample_id,positions,ratio,members,bytes,selected,seconds,worst_over_epsilon,rms_over_d0'
    )
    for path in sorted(Path(folder).glob('*-*.json')):
        r = json.loads(path.read_text())
        for row in r['rows']:
            for members in ('four', 'five'):
                m = row[members]
                print(
                    '%s,%s,%d,%r,%s,%d,%s,%.3f,%.6f,%.9e'
                    % (
                        r['dataset'],
                        r['sample_id'],
                        r['positions'],
                        row['ratio'],
                        members,
                        m['bytes'],
                        m['selected'],
                        m['seconds'],
                        m['worst_over_epsilon'],
                        m['rms_over_d0'],
                    )
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--summary')
    parser.add_argument('--csv')
    parser.add_argument('--fields')
    parser.add_argument('--index', type=int)
    parser.add_argument('--mdz')
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.summary:
        summary(args.summary)
    elif args.csv:
        table(args.csv)
    else:
        measure(args)


if __name__ == '__main__':
    main()
