#!/usr/bin/env python3
"""Plot the completed matched three-dataset summary, without running codecs.

The input is the validated report builder's main numerical-cohort summary.
Optional post-hoc envelope packing times are deliberately outside this figure.
Matplotlib is imported only after the complete metadata matrix passes checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import signal

ROOT = Path(__file__).resolve().parents[1]
CORPORA = ('growfields', 'cloth', 'dt4d')
RATIOS = (0.0001, 0.0005, 0.001)
MESH_METHODS = (
    'mdz',
    'hrtc',
    'pfpl',
    'sperr',
    'mixpiece',
    'native-auto',
    'native-bitplanes',
    'mdz-lattice',
    'mdz-morton',
    'mdz-combined',
    'sperr-lattice',
    'selector-four',
)
GROW_METHODS = (
    'lossless',
    'delta',
    'delta2',
    'temporal',
    'grouped-motion',
    'grouped-plas',
    'affine',
    'rigid',
    'mdz',
    'hrtc',
    'pfpl',
    'sperr',
    'mixpiece',
)
AUTHORS = {
    'mdz': ('MDZ', '#0072B2', 'o'),
    'hrtc': ('HRTC', '#CC79A7', 'D'),
    'pfpl': ('PFPL', '#009E73', 's'),
    'sperr': ('SPERR', '#D55E00', '^'),
    'mixpiece': ('Mix-Piece', '#B17800', 'v'),
}
TEMPORAL = ('temporal', 'native-auto', 'native-bitplanes')
COMPOSITIONS = ('mdz-lattice', 'mdz-morton', 'mdz-combined', 'sperr-lattice')
LIMITS = dict(
    cpu_seconds=30,
    wall_seconds=45,
    address_space_bytes=384 << 20,
    metadata_bytes=8 << 20,
    output_file_bytes=32 << 20,
    threads=1,
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _number(value, *, positive=False):
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and (value > 0 if positive else value >= 0)
    )


def validate(summary):
    """Reject partial/mixed matrices and unsupported timing or size semantics."""
    if (
        summary.get('schema') != 1
        or summary.get('new_experiments') is not True
        or not isinstance(summary.get('rows'), list)
        or not isinstance(summary.get('numerical_source_sha256'), dict)
        or not summary['numerical_source_sha256']
        or not isinstance(summary.get('studies'), dict)
        or set(summary['studies']) != set(CORPORA)
    ):
        raise ValueError(
            'Need the completed main matched-cohort summary, not historical or transport results'
        )
    if any(
        not isinstance(v, str) or not re.fullmatch('[0-9a-f]{64}', v)
        for v in summary['numerical_source_sha256'].values()
    ):
        raise ValueError('Numerical source identities must be SHA-256 values')
    for dataset in CORPORA:
        study = summary['studies'][dataset]
        expected = 13 if dataset == 'growfields' else 216
        if (
            study.get('status') != 'complete'
            or study.get('expected_cases') != expected
            or study.get('finished_cases') != expected
            or type(study.get('failed_cases')) is not int
            or not 0 <= study['failed_cases'] <= expected
        ):
            raise ValueError('Every original complete study must finish before plotting')
    seen = set()
    by_dataset = {dataset: [] for dataset in CORPORA}
    for row in summary['rows']:
        dataset, method = row.get('dataset'), row.get('method')
        if dataset not in by_dataset:
            raise ValueError('Unknown dataset in the matched summary')
        methods = GROW_METHODS if dataset == 'growfields' else MESH_METHODS
        ratio = row.get('epsilon_ratio')
        cases = 1 if dataset == 'growfields' else 6
        if (
            method not in methods
            or not _number(ratio, positive=True)
            or dataset != 'growfields'
            and ratio not in RATIOS
            or row.get('cases') != cases
            or type(row.get('passing')) is not int
            or not 0 <= row['passing'] <= cases
            or type(row.get('complete')) is not bool
            or row['complete'] is not (row['passing'] == cases)
        ):
            raise ValueError('Changed method, error-ceiling, complete-field or failure scope')
        key = dataset, ratio, method
        if key in seen:
            raise ValueError('Duplicate matched method/error point')
        seen.add(key)
        if row['complete']:
            if (
                type(row.get('complete_bytes')) is not int
                or row['complete_bytes'] <= 0
                or not _number(row.get('encode_seconds'), positive=True)
                or not _number(row.get('decode_seconds'), positive=True)
                or not _number(row.get('rms_error'))
                or not _number(row.get('max_over_epsilon'))
                or row['max_over_epsilon'] > 1
            ):
                raise ValueError(
                    'Passing points require complete bytes and accepted positive main-cohort timings'
                )
            low, high = row.get('byte_repetition_min'), row.get('byte_repetition_max')
            if (
                (low is None) != (high is None)
                or low is not None
                and (
                    type(low) is not int
                    or type(high) is not int
                    or not 0 < low <= row['complete_bytes'] <= high
                )
            ):
                raise ValueError(
                    'Repetition byte ranges must contain the first accepted archive size'
                )
        elif any(
            row.get(k) is not None for k in ('complete_bytes', 'encode_seconds', 'decode_seconds')
        ):
            raise ValueError(
                'Failed/partial methods cannot advertise winning size or timing points'
            )
        by_dataset[dataset].append(row)
    for dataset, rows in by_dataset.items():
        ratios = {row['epsilon_ratio'] for row in rows}
        expected_ratios = ratios if dataset == 'growfields' else set(RATIOS)
        methods = set(GROW_METHODS if dataset == 'growfields' else MESH_METHODS)
        if (
            (dataset == 'growfields' and len(ratios) != 1)
            or ratios != expected_ratios
            or len(rows) != len(methods) * len(expected_ratios)
            or {(r['epsilon_ratio'], r['method']) for r in rows}
            != {(ratio, method) for ratio in expected_ratios for method in methods}
        ):
            raise ValueError('The full frozen method/error matrix is required')
        failed = sum(row['cases'] - row['passing'] for row in rows)
        if failed != summary['studies'][dataset]['failed_cases']:
            raise ValueError('Aggregate and study failure counts differ')
    if summary.get('all_cases_passed') is not all(
        s['failed_cases'] == 0 for s in summary['studies'].values()
    ):
        raise ValueError('Overall failure accounting differs')
    return by_dataset


def select_rows(summary):
    rows = validate(summary)
    return {
        dataset: [
            row
            for row in rows[dataset]
            if dataset == 'growfields' or row['epsilon_ratio'] == 0.0005
        ]
        for dataset in CORPORA
    }


def role(method):
    if method in AUTHORS:
        return 'author'
    if method == 'selector-four':
        return 'shipped'
    if method in TEMPORAL:
        return 'temporal'
    return 'composition' if method in COMPOSITIONS else 'other-native'


def style(method):
    category = role(method)
    if category == 'author':
        _, color, marker = AUTHORS[method]
        return dict(color=color, marker=marker, size=61, zorder=4)
    if category == 'shipped':
        return dict(color='#F4B942', marker='*', size=230, zorder=7)
    if category == 'temporal':
        return dict(color='#007F86', marker='P', size=70, zorder=5)
    return dict(
        color='#7E8995', marker='^' if category == 'composition' else 'o', size=29, zorder=2
    )


def build(summary_path, output_dir, *, dpi=140, table_link='../README.md'):
    summary_path = Path(summary_path)
    if (
        summary_path.is_symlink()
        or not summary_path.is_file()
        or summary_path.stat().st_size > LIMITS['metadata_bytes']
    ):
        raise ValueError('Need bounded regular final summary metadata')
    summary = json.loads(summary_path.read_text())
    selected = select_rows(summary)
    # No codec, original arrays or packet witnesses enter this script.
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    plt.rcParams.update(
        {
            'font.family': 'DejaVu Sans',
            'font.size': 10,
            'axes.unicode_minus': False,
            'svg.fonttype': 'none',
            'svg.hashsalt': 'trajectory-matched-three-overview-v1',
            'axes.edgecolor': '#A2ABB5',
            'axes.labelcolor': '#263747',
            'xtick.color': '#405263',
            'ytick.color': '#405263',
        }
    )
    fig = plt.figure(figsize=(13.2, 11.8), facecolor='white')
    grid = fig.add_gridspec(
        3, 2, left=0.085, right=0.975, top=0.775, bottom=0.16, hspace=0.45, wspace=0.19
    )
    fig.text(
        0.085,
        0.969,
        'Fresh matched trajectory benchmarks',
        fontsize=22,
        fontweight='bold',
        color='#172E41',
        va='top',
    )
    fig.text(
        0.085,
        0.929,
        'Lower left is better: smaller archives and faster execution. '
        'Same observations and maximum-error ceilings; actual RMS errors can differ.',
        fontsize=10.3,
        color='#4A6070',
        va='top',
    )
    handles = [
        Line2D(
            [],
            [],
            marker=marker,
            linestyle='none',
            color=color,
            markeredgecolor='white',
            markeredgewidth=0.8,
            markersize=8,
            label=label + ' (author)',
        )
        for label, color, marker in AUTHORS.values()
    ]
    handles += [
        Line2D(
            [],
            [],
            marker='*',
            linestyle='none',
            color='#F4B942',
            markeredgecolor='#39424B',
            markeredgewidth=0.7,
            markersize=13,
            label='★ Shipped mesh selector',
        ),
        Line2D(
            [],
            [],
            marker='P',
            linestyle='none',
            color='#007F86',
            markersize=8,
            label='Native temporal policies',
        ),
        Line2D(
            [],
            [],
            marker='o',
            linestyle='none',
            color='#7E8995',
            markersize=6,
            label='Other native candidates',
        ),
        Line2D(
            [],
            [],
            marker='^',
            linestyle='none',
            color='#7E8995',
            markersize=6,
            label='Fixed compositions',
        ),
    ]
    fig.legend(
        handles=handles,
        loc='upper left',
        bbox_to_anchor=(0.078, 0.897),
        frameon=False,
        ncol=5,
        fontsize=9.2,
        columnspacing=1.4,
        handletextpad=0.45,
        labelspacing=0.9,
    )
    labels = dict(
        growfields='GrowFields  ·  one complete bake  ·  ε = 0.5 source units',
        cloth='Cloth  ·  six complete fields  ·  ε / D₀ = 0.0005',
        dt4d='DeformingThings4D  ·  six complete fields  ·  ε / D₀ = 0.0005',
    )
    points = []
    failures = []
    for row_index, dataset in enumerate(CORPORA):
        rows = selected[dataset]
        passing = [row for row in rows if row['complete']]
        failed = [row['method'] for row in rows if not row['complete']]
        failures.extend((dataset, method) for method in failed)
        if not passing:
            raise ValueError('A dataset has no accepted points to plot')
        low = min(row.get('byte_repetition_min') or row['complete_bytes'] for row in passing) / 1e6
        high = max(row.get('byte_repetition_max') or row['complete_bytes'] for row in passing) / 1e6
        axes = [fig.add_subplot(grid[row_index, col]) for col in range(2)]
        fig.text(
            axes[0].get_position().x0,
            axes[0].get_position().y1 + 0.016,
            labels[dataset]
            + (f'  ·  {len(failed)} incomplete methods; see table' if failed else ''),
            fontsize=11,
            fontweight='bold',
            color='#203B50',
        )
        for column, field in enumerate(('encode_seconds', 'decode_seconds')):
            ax = axes[column]
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_ylim(low / 1.25, high * 1.25)
            times = [row[field] for row in passing]
            ax.set_xlim(min(times) / 1.55, max(times) * 1.55)
            ax.set_axisbelow(True)
            ax.grid(which='major', color='#D8DFE5', linewidth=0.65)
            ax.grid(which='minor', color='#EEF1F4', linewidth=0.45)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=8))
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 3.0, 5.0), numticks=8))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.3g}'))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.3g}'))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(which='both', labelsize=9)
            if column:
                ax.tick_params(axis='y', labelleft=False)
            if row_index == 2:
                ax.set_xlabel('Time (seconds, logarithmic scale)', labelpad=9)
            for row in sorted(passing, key=lambda r: style(r['method'])['zorder']):
                s = style(row['method'])
                x, y = row[field], row['complete_bytes'] / 1e6
                lower = (row.get('byte_repetition_min') or row['complete_bytes']) / 1e6
                upper = (row.get('byte_repetition_max') or row['complete_bytes']) / 1e6
                if lower != upper:
                    ax.errorbar(
                        x,
                        y,
                        yerr=[[y - lower], [upper - y]],
                        fmt='none',
                        ecolor=s['color'],
                        alpha=0.65,
                        linewidth=0.8,
                        capsize=2,
                        zorder=s['zorder'] - 0.1,
                    )
                ax.scatter(
                    [x],
                    [y],
                    s=s['size'],
                    marker=s['marker'],
                    c=s['color'],
                    edgecolors='#39424B' if role(row['method']) == 'shipped' else 'white',
                    linewidths=0.7,
                    zorder=s['zorder'],
                )
                points.append(
                    dict(
                        dataset=dataset,
                        method=row['method'],
                        role=role(row['method']),
                        x_field=field,
                        seconds=x,
                        complete_bytes=row['complete_bytes'],
                        byte_repetition_min=row.get('byte_repetition_min'),
                        byte_repetition_max=row.get('byte_repetition_max'),
                        cases=row['cases'],
                    )
                )
    fig.text(
        0.287,
        0.815,
        'Verified encoding time (seconds)',
        fontsize=11.4,
        fontweight='bold',
        color='#223D50',
        ha='center',
    )
    fig.text(
        0.773,
        0.815,
        'Isolated decoding time (seconds)',
        fontsize=11.4,
        fontweight='bold',
        color='#223D50',
        ha='center',
    )
    fig.text(
        0.018,
        0.467,
        'Complete archive size (MB, logarithmic scale)',
        rotation=90,
        fontsize=11,
        color='#223D50',
        va='center',
    )
    fig.text(
        0.085,
        0.108,
        'Size = first accepted complete archive. Mesh time = sum of six per-field medians; '
        'GrowFields time = one bake. Three repetitions per case.',
        fontsize=9.1,
        color='#40596B',
    )
    fig.text(
        0.085,
        0.083,
        'Whiskers: minimum–maximum accepted repetition bytes, when variable; not confidence intervals. '
        'All original observed samples are retained.',
        fontsize=9.1,
        color='#40596B',
    )
    fig.text(
        0.085,
        0.058,
        'Temporal markers denote greedy sparse packets and their frozen packing alternatives. '
        'Gray triangles are predictor/order compositions with author codecs.',
        fontsize=9.1,
        color='#40596B',
    )
    link = fig.text(
        0.085,
        0.033,
        'All methods and exact values: companion matched table. '
        'Optional compact-envelope packing times are excluded.',
        fontsize=9.1,
        color='#0072B2',
    )
    link.set_url(table_link)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    names = dict(
        png=output_dir / 'performance-overview.png', svg=output_dir / 'performance-overview.svg'
    )
    fig.savefig(
        names['svg'],
        facecolor='white',
        metadata={'Date': None, 'Creator': 'Trajectory Encoder Agent'},
    )
    # Matplotlib leaves trailing spaces inside multiline SVG path attributes.
    # Newlines still separate path tokens after normalization.
    names['svg'].write_text(
        '\n'.join(line.rstrip() for line in names['svg'].read_text().splitlines()) + '\n'
    )
    fig.savefig(
        names['png'], dpi=dpi, facecolor='white', metadata={'Software': 'Trajectory Encoder Agent'}
    )
    plt.close(fig)
    result = dict(
        schema=1,
        input_summary_sha256=sha(summary_path),
        plotter_sha256=sha(Path(__file__)),
        numerical_source_sha256=summary['numerical_source_sha256'],
        matplotlib_version=matplotlib.__version__,
        output={
            name: dict(path=path.name, bytes=path.stat().st_size, sha256=sha(path))
            for name, path in names.items()
        },
        limits=LIMITS,
        png_dpi=dpi,
        svg_quality='vector',
        mesh_epsilon_ratio=0.0005,
        growfields_absolute_epsilon=0.5,
        points=points,
        failed_points=[dict(dataset=d, method=m) for d, m in failures],
        size_scope='first accepted complete archive; optional descriptive accepted repetition min/max',
        timing_scope='verified public encoder plus fresh decode/source audit; separate source-free full decoder; sum of per-case three-repeat medians',
        table_link=table_link,
        compact_envelope_timings_included=False,
    )
    (output_dir / 'performance-overview.json').write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n'
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--summary', type=Path, default=ROOT / 'docs/benchmarks/matched-three-dataset/summary.json'
    )
    parser.add_argument(
        '--output-dir', type=Path, default=ROOT / 'docs/benchmarks/matched-three-dataset/figures'
    )
    parser.add_argument('--cache-dir', type=Path, default=ROOT.parent / 'plot-cache')
    parser.add_argument('--table-link', default='../README.md')
    args = parser.parse_args(argv)
    for name, child in (('MPLCONFIGDIR', 'matplotlib'), ('XDG_CACHE_HOME', 'xdg')):
        directory = args.cache_dir / child
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(directory.resolve())
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    for name in (
        'OPENBLAS_NUM_THREADS',
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS',
        'NUMEXPR_NUM_THREADS',
        'NUMBA_NUM_THREADS',
    ):
        os.environ[name] = '1'
    resource.setrlimit(resource.RLIMIT_AS, (LIMITS['address_space_bytes'],) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (LIMITS['cpu_seconds'],) * 2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (LIMITS['output_file_bytes'],) * 2)

    def expired(*_):
        raise TimeoutError('Matched figure wall deadline exceeded')

    signal.signal(signal.SIGALRM, expired)
    signal.alarm(LIMITS['wall_seconds'])
    result = build(args.summary, args.output_dir, table_link=args.table_link)
    print(
        json.dumps(
            dict(
                status='pass',
                output=str(args.output_dir),
                plotted_points=len(result['points']),
                failed_points=len(result['failed_points']),
            ),
            sort_keys=True,
        )
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
