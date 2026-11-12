#!/usr/bin/env python3
"""Build metadata-only tables and figures for the knot-allocation experiment.

No encoders, author binaries or trajectory source arrays are loaded. The
hand-authored report.tex consumes results.tex and the two generated PDF figures.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

METHODS = (
    ('native', 'uniform-linear', 'Uniform linear'),
    ('native', 'greedy-linear', 'Greedy linear'),
    ('native', 'dp-linear', 'DP linear'),
    ('native', 'uniform-mixed', 'Uniform mixed'),
    ('native', 'greedy-mixed', 'Greedy mixed'),
    ('native', 'dp-mixed', 'DP mixed'),
    ('native', 'dp-count', 'DP count-first'),
    ('splineop', 'observed', 'SplineOP observed'),
    ('splineop', 'jitter5', 'SplineOP jitter5'),
)
RATIOS = (0.0001, 0.0005, 0.001)


def read(path):
    raw = path.read_bytes()
    if len(raw) > 32 << 20:
        raise ValueError('Metadata file exceeds cap')
    if path.suffix == '.gz':
        with gzip.open(path, 'rb') as stream:
            raw = stream.read((64 << 20) + 1)
        if len(raw) > 64 << 20:
            raise ValueError('Decompressed metadata exceeds cap')
    return json.loads(raw)


def validate(report):
    p = report['protocol']
    expected = {(s['id'], e, f, m) for s in p['samples'] for e in RATIOS for f, m, _ in METHODS}
    found = {
        (r['sample_id'], r['epsilon_ratio'], r['method'], r['profile']) for r in report['rows']
    }
    if (
        report['status'] != 'complete'
        or len(expected) != 162
        or found != expected
        or len(report['rows']) != 162
        or len(report['groups']) != 54
        or tuple(p['ratios']) != RATIOS
        or not report['source_unchanged']
        or not report['evidence_unchanged']
    ):
        raise ValueError('Need complete, unchanged 18-case / 162-policy study')
    raw = json.dumps(p, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if hashlib.sha256(raw).hexdigest() != report['protocol_sha256']:
        raise ValueError('Protocol fingerprint differs')
    for r in report['rows']:
        if r['status'] != 'pass':
            if r['complete_bytes'] is not None:
                raise ValueError('Failed row advertises winning bytes')
            continue
        a, b = r['encoding'], r['decoding']
        audit = r['independent_audit']
        if (
            not r['source_loaded_after_all_decode_timers']
            or not r['full_coverage']
            or a['archive_sha256'] != b['archive_sha256']
            or a['encode_decoded_sha256'] != b['decoded_sha256']
            or r['complete_bytes'] != a['complete_bytes']
            or r['complete_bytes'] != b['complete_bytes']
            or not audit['audit_passed']
            or not audit['full_coverage']
            or audit['max_error'] > r['epsilon']
            or len(b['decode_repetitions']) != 3
        ):
            raise ValueError('Accepted row lacks matched packet/replay/audit evidence')
    return p


def summarize(report):
    diagonals = {s['id']: s['initial_bbox_diagonal'] for s in report['protocol']['samples']}
    summary = []
    for family, profile, label in METHODS:
        for ratio in RATIOS:
            rows = [
                r
                for r in report['rows']
                if (r['method'], r['profile'], r['epsilon_ratio']) == (family, profile, ratio)
            ]
            passed = [r for r in rows if r['status'] == 'pass']
            d = dict(
                method=family,
                profile=profile,
                label=label,
                epsilon_ratio=ratio,
                passed=len(passed),
                expected=len(rows),
                complete=len(passed) == 6,
            )
            for k in (
                'complete_bytes',
                'segments',
                'controls',
                'parameter_scalars',
                'additive_arc_bytes',
                'verified_encode_seconds',
                'decode_seconds',
                'rms_over_D0',
                'max_error_over_epsilon',
            ):
                d[k] = None
            if d['complete']:
                metrics = [r['encoding']['metrics'] for r in rows]
                d.update(
                    complete_bytes=sum(r['complete_bytes'] for r in rows),
                    segments=sum(m['segments'] for m in metrics),
                    controls=sum(m['stored_control_vectors'] for m in metrics),
                    parameter_scalars=sum(
                        m.get('parameter_scalars', m['stored_control_vectors'] * 3) for m in metrics
                    ),
                    additive_arc_bytes=sum(m['additive_arc_bytes'] for m in metrics),
                    verified_encode_seconds=sum(r['verified_encode_seconds'] for r in rows),
                    decode_seconds=sum(r['decode_seconds']['median'] for r in rows),
                    rms_over_D0=math.sqrt(
                        sum(
                            (r['independent_audit']['rms_error'] / diagonals[r['sample_id']]) ** 2
                            for r in rows
                        )
                        / 6
                    ),
                    max_error_over_epsilon=max(
                        r['independent_audit']['max_error'] / r['epsilon'] for r in rows
                    ),
                )
            summary.append(d)
    return summary


def graphs(summary, out):
    import numpy as np
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            'font.size': 9,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'pdf.fonttype': 42,
            'svg.fonttype': 'none',
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.7), layout='constrained')
    u = np.linspace(0, 1, 301)
    ctrl = [1, 5 / 6, -5 / 6, 0.5]
    cubic = (
        (1 - u) ** 3 * ctrl[0]
        + 3 * u * (1 - u) ** 2 * ctrl[1]
        + 3 * u * u * (1 - u) * ctrl[2]
        + u**3 * ctrl[3]
    )
    a = axes[0]
    a.plot([0, 1, 2], [1, 0, 1], color='#126b58', lw=2.2, label='DP: two lines, 34 B')
    a.plot(1.5 * u, cubic, '--', color='#cc6b28', label='Greedy: cubic + line, 58 B')
    a.plot([1.5, 2], [0.5, 1], '--', color='#cc6b28')
    a.scatter([0, 0.5, 1, 1.5, 2], [1, 0.5, 0, 0.5, 1], c='black', s=20, zorder=3)
    a.set(
        xlabel='Time', ylabel='One position coordinate', title='Allocation can change stored degree'
    )
    a.legend(fontsize=8, loc='lower right')
    a.grid(alpha=0.18)
    a = axes[1]
    eps = 0.47
    q = eps / (2 * math.sqrt(3))
    a.plot(u, 2 * (1 - u) * u * 7 * q, color='#a83d46', ls='--', label='LS quadratic: rejected')
    a.plot(
        u,
        2 * (1 - u) * u * 8 * q,
        color='#126b58',
        lw=2,
        label='Alternative: admitted by error test',
    )
    a.plot(u, 3 * (1 - u) * u * 5 * q, color='#cc6b28', ls=':', label='LS cubic: rejected')
    x = np.array([0, 0.25, 0.5, 0.75, 1])
    y = np.array([0, 0, 1, 0, 0])
    a.errorbar(x, y, yerr=eps, fmt='ko', ms=3, capsize=3, ecolor='#aeb5bc', zorder=4)
    a.set(
        xlabel='Time',
        ylabel='One position coordinate',
        title='Rejected proposal is not infeasibility',
    )
    a.legend(fontsize=7.5, loc='lower right')
    a.grid(alpha=0.18)
    fig.savefig(out / 'allocation-examples.pdf')
    fig.savefig(out / 'allocation-examples.png', dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(7, 3.15), layout='constrained')
    colors = ['#999999', '#b06a37', '#126b58', '#111111', '#3873ae', '#a83d75']
    main = [
        ('native', 'uniform-mixed'),
        ('native', 'greedy-mixed'),
        ('native', 'dp-mixed'),
        ('native', 'dp-count'),
        ('splineop', 'observed'),
        ('splineop', 'jitter5'),
    ]
    for key, color in zip(main, colors):
        rows = [r for r in summary if (r['method'], r['profile']) == key and r['complete']]
        if not rows:
            continue
        label = rows[0]['label']
        x = [r['epsilon_ratio'] * 100 for r in rows]
        axes[0].plot(
            x, [r['complete_bytes'] / 1024 for r in rows], 'o-', color=color, label=label, ms=4
        )
        axes[1].plot(
            [r['rms_over_D0'] * 100 for r in rows],
            [r['complete_bytes'] / 1024 for r in rows],
            'o-',
            color=color,
            ms=4,
        )
        axes[2].plot(x, [r['controls'] for r in rows], 'o-', color=color, ms=4)
    for a in axes:
        a.grid(alpha=0.2)
    axes[0].set(
        xlabel='Error ceiling (% of D0)',
        ylabel='Six complete packets (KiB)',
        title='Hard-bound results',
    )
    axes[1].set(xlabel='Actual RMS / D0 (%)', title='Actual distortion')
    axes[2].set(
        xlabel='Error ceiling (% of D0)', ylabel='Stored XYZ parameter vectors', title='Model size'
    )
    for a in axes:
        a.tick_params(labelsize=8)
        a.xaxis.label.set_size(8)
        a.yaxis.label.set_size(8)
        a.title.set_size(9)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc='outside lower center',
        ncol=3,
        fontsize=8,
        frameon=False,
    )
    fig.savefig(out / 'allocation-results.pdf')
    fig.savefig(out / 'allocation-results.png', dpi=140)
    plt.close(fig)


def write_tables(report, summary, out):
    middle = [r for r in summary if r['epsilon_ratio'] == 0.0005]
    header = '| Policy | Pass | Complete B | Pieces | XYZ vectors | Verified E (s) | Decode D (s) | RMS / D0 |'
    lines = [header, '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    tex = [
        r'\begin{center}\small',
        r'\begin{tabular}{lrrrrrr}',
        r'\toprule',
        r'Policy & Bytes & Pieces & XYZ vectors & E (s) & D (ms) & RMS/$D_0$ \\\midrule',
    ]
    for r in middle:
        if r['complete']:
            values = [
                f"{r['complete_bytes']:,}",
                f"{r['segments']:,}",
                f"{r['controls']:,}",
                f"{r['verified_encode_seconds']:.3f}",
                f"{r['decode_seconds']:.4f}",
                f"{r['rms_over_D0']:.3g}",
            ]
            lines.append('| ' + r['label'] + ' | 6/6 | ' + ' | '.join(values) + ' |')
            tex.append(
                r['label']
                + ' & '
                + ' & '.join(
                    [
                        values[0],
                        values[1],
                        values[2],
                        values[3],
                        f"{1000*r['decode_seconds']:.2f}",
                        values[5],
                    ]
                )
                + r' \\'
            )
        else:
            lines.append(f"| {r['label']} | {r['passed']}/6 | - | - | - | - | - | - |")
            tex.append(
                r['label']
                + f" & \\multicolumn{{6}}{{c}}{{{r['passed']}/6 eligible; incomplete aggregate}}"
                + r' \\'
            )
    tex += [
        r'\bottomrule\end{tabular}\end{center}',
        'Middle ceiling $\\eps=0.0005D_0$. Bytes, pieces, parameter vectors and E are sums across six windows. D sums the six three-replay medians; E has one measured search per case. RMS is root-mean-square of the six per-window RMS/$D_0$ values, with equal sample counts. XYZ vectors include velocity for SplineOP and all stored controls for native models. Incomplete rows have no ranked aggregate.\\par',
        r'\begin{figure}[ht]\centering\includegraphics[width=\linewidth]{allocation-results.pdf}',
        r'\caption{All three original error ceilings. Actual RMS points do not imply a continuous RD frontier or matched-RMS dominance. Each total contains six complete 8-track, 64-frame packets.}\end{figure}',
    ]
    lookup = {(r['profile'], r['epsilon_ratio']): r for r in summary}
    d, g, u = (lookup[p, 0.0005] for p in ('dp-mixed', 'greedy-mixed', 'uniform-mixed'))
    if all(r['complete'] for r in (d, g, u)):
        saving = 100 * (1 - d['complete_bytes'] / g['complete_bytes'])
        uniform_saving = 100 * (1 - d['complete_bytes'] / u['complete_bytes'])
        tex.append(
            f"At the middle ceiling, mixed-degree DP saves {saving:.2f}\\% complete bytes relative to mixed greedy and {uniform_saving:.2f}\\% relative to mixed uniform. It uses {d['segments']} pieces versus greedy's {g['segments']}, but only {d['controls']} stored control vectors versus {g['controls']}. Minimizing pieces and minimizing storage are therefore visibly different problems.\\par"
        )
        savings = [
            100
            * (
                1
                - lookup['dp-mixed', e]['complete_bytes']
                / lookup['greedy-mixed', e]['complete_bytes']
            )
            for e in RATIOS
        ]
        tex.append(
            f"Across the three ceilings, mixed DP saves {min(savings):.2f}--{max(savings):.2f}\\% over mixed greedy in summed complete bytes. This is modest but consistent on these windows. Linear DP can have slightly larger complete packets than linear greedy despite no larger additive objective, illustrating the entropy-coding limitation.\\par"
        )
    peak = max(
        g['resources']['max_individual_process_rss_mib']
        for g in report['groups']
        if g.get('resources', {}).get('max_individual_process_rss_mib') is not None
    )
    tex.append(
        f"All {sum(r['status']=='pass' for r in report['rows'])}/162 policy cases pass full coverage and hard-error audits. The study takes {report['elapsed_seconds']:.2f} seconds wall time; peak recorded individual-process RSS is {peak:.2f} MiB. SplineOP's smaller actual RMS in the middle-bound table shows that the common maximum-error ceiling does not align the attained distortion. Its current finite catalogue and float64 C1 model must not be interpreted as a matched-family allocation contest."
    )
    (out / 'table.md').write_text('\n'.join(lines) + '\n')
    (out / 'results.tex').write_text('\n'.join(tex) + '\n')
    analysis = dict(
        status=report['status'],
        passed=sum(r['status'] == 'pass' for r in report['rows']),
        expected=162,
        points=18,
        worker_groups=54,
        elapsed_seconds=report['elapsed_seconds'],
        summary=summary,
    )
    (out / 'summary.json').write_text(
        json.dumps(analysis, indent=2, sort_keys=True, allow_nan=False) + '\n'
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    report = read(args.report)
    validate(report)
    summary = summarize(report)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_tables(report, summary, args.output_dir)
    graphs(summary, args.output_dir)
    receipt = dict(
        input_sha256=hashlib.sha256(args.report.read_bytes()).hexdigest(),
        builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        codecs_run=False,
        source_arrays_loaded=False,
    )
    (args.output_dir / 'build.json').write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + '\n'
    )


if __name__ == '__main__':
    main()
