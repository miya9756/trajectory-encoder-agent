#!/usr/bin/env python3
"""Build a bounded academic-baseline addendum from four saved JSON records only.

No encoder, decoder, source arrays, author source or third-party binaries are
opened. Evidence inputs are copied byte-for-byte; derived values are validated
against frozen protocols before plotting. The CLI limits CPU affinity, address
space, CPU time and input sizes before importing numerical/plotting libraries.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import math
import os
from pathlib import Path
import resource
import time

ROOT = Path(__file__).resolve().parents[1]
MAX_INPUT = 16 << 20
MEDIUM = 5e-4
TEAL, ORANGE, INK, MUTED = '#087f81', '#d88a2b', '#173349', '#627785'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def identity(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def read_record(path):
    path = Path(path).resolve()
    if path.stat().st_size > MAX_INPUT:
        raise ValueError('Saved JSON record exceeds 16 MiB')
    with path.open('rb') as stream:
        raw = stream.read(MAX_INPUT + 1)
    if len(raw) > MAX_INPUT:
        raise ValueError('Saved JSON record exceeds 16 MiB')

    def bad(value):
        raise ValueError('Nonfinite JSON number: ' + value)

    return path, raw, json.loads(raw, parse_constant=bad)


def short(name):
    kind = 'Garment' if 'garment' in name else 'Grasp' if 'grasp' in name else 'Collision'
    return kind + ' ' + str(int(name.rsplit('sim_', 1)[1]))


def quality(row):
    m = row['metrics']
    return {
        k: m.get(k, m.get('normal_metrics', {}).get(k))
        for k in (
            'max_error',
            'rms_error',
            'normal_p95_degrees',
            'normal_flip_count',
            'normal_mean_area_weighted_degrees',
            'normal_max_degrees',
            'source_degenerate_face_samples',
            'decoded_degenerate_face_samples',
        )
    }


def validate(hpez, native, author, tvmc, raw_native, raw_author):
    if hpez.get('status') != 'complete' or native.get('status') != 'complete':
        raise ValueError('Only complete saved experiments may receive a headline')
    hp, np = hpez['protocol'], native['protocol']
    if identity(hp) != hpez['protocol_sha256'] or identity(np) != native['protocol_sha256']:
        raise ValueError('Frozen protocol identity differs')
    if hp['native_evaluation_sha256'] != sha(raw_native) or hp['author_handoff_sha256'] != sha(
        raw_author
    ):
        raise ValueError('HPEZ experiment is not linked to these exact native/author records')
    if (
        not hpez.get('source_unchanged')
        or not hpez.get('author_binary_unchanged')
        or native['source_sha256_start'] != native['source_sha256_end']
    ):
        raise ValueError('Measurement source/binary identity changed')
    if (
        hp['data_manifest_sha256'] != np['data_manifest_sha256']
        or hp['author_commit'] != author['implementation']['commit']
        or hp['author_binary_sha256'] != author['implementation']['binary_sha256']
    ):
        raise ValueError('Data or author implementation identity differs')
    if hp['native_flags'] != ['-q', '4', '-T', 'CR', '-M', 'ABS']:
        raise ValueError('Unexpected HPEZ policy: require full q4, CR objective and ABS mode')
    samples = {s['id']: s for s in hp['samples']}
    cal_ids = {s['id'] for s in hp['samples'] if s['split'] == 'calibration'}
    eval_ids = {s['id'] for s in hp['samples'] if s['split'] == 'evaluation'}
    if len(cal_ids) != 3 or len(eval_ids) != 6 or cal_ids & eval_ids:
        raise ValueError('Expected three calibration and six disjoint evaluation clip IDs')
    if eval_ids != {s['id'] for s in np['samples']}:
        raise ValueError('This is an addendum on the original six cases, not a new split')
    if set(hp['evaluation_ratios']) != set(np['epsilon_ratios']):
        raise ValueError('Position-budget sets differ')
    seen = set()
    for row in hpez['rows']:
        key = row['split'], row['sample_id'], row['epsilon_ratio'], row['layout']
        if key in seen:
            raise ValueError('Duplicate HPEZ row')
        seen.add(key)
        s = samples[row['sample_id']]
        m = row['metrics']
        expected_raw = math.prod(s['shape']) * 4 + s['shape'][1] * 8 + s['faces'] * 12
        if (
            row['status'] != 'pass'
            or m['audit_passed'] is not True
            or m['full_coverage'] is not True
            or row['source_sha256_before'] != hp['adapter_source_sha256']
            or row['source_sha256_after'] != hp['adapter_source_sha256']
            or row['complete_bytes'] != m['complete_bytes']
            or row['complete_bytes'] <= 0
            or m['raw_geometry_bytes'] != expected_raw
            or m['source_shape'] != s['shape']
            or m['visible_samples'] != s['shape'][0] * s['shape'][1]
            or not 0 <= m['max_error'] <= row['epsilon']
            or not math.isclose(
                row['epsilon'], row['epsilon_ratio'] * s['initial_bbox_diagonal'], rel_tol=1e-12
            )
        ):
            raise ValueError('HPEZ byte/coverage/quality/source audit differs')
        if (
            row['split'] != s['split']
            or row['split'] == 'calibration'
            and (
                row['sample_id'] not in cal_ids
                or row['layout'] not in hp['calibration_layouts']
                or row['epsilon_ratio'] != hp['calibration_ratio']
            )
        ):
            raise ValueError('HPEZ calibration row differs from frozen plan')
    expected_cal = {
        ('calibration', sid, hp['calibration_ratio'], layout)
        for sid in cal_ids
        for layout in hp['calibration_layouts']
    }
    sums = {
        layout: sum(
            r['complete_bytes']
            for r in hpez['rows']
            if r['split'] == 'calibration' and r['layout'] == layout
        )
        for layout in hp['calibration_layouts']
    }
    chosen = min(
        hp['calibration_layouts'],
        key=lambda layout: (sums[layout], hp['calibration_layouts'].index(layout)),
    )
    if (
        chosen != hpez['selection']['layout']
        or sums[chosen] != hpez['selection']['calibration_complete_bytes']
    ):
        raise ValueError('Frozen layout is not the complete-byte calibration minimum')
    if (
        sha(
            (
                json.dumps(hpez['selection'], indent=2, sort_keys=True, allow_nan=False) + '\n'
            ).encode()
        )
        != hpez['selection_sha256']
    ):
        raise ValueError('Layout selection identity differs')
    expected_eval = {
        ('evaluation', sid, ratio, chosen) for sid in eval_ids for ratio in hp['evaluation_ratios']
    }
    if seen != expected_cal | expected_eval or len(seen) != 27:
        raise ValueError('Missing or extra planned HPEZ trial')
    if len(native['rows']) != 180 or any(r['status'] != 'pass' for r in native['rows']):
        raise ValueError('Expected the immutable 180-row passing native comparison')
    return samples, sums


def summarize(hpez, native, author, tvmc, samples, layout_sums):
    order = [s['id'] for s in native['protocol']['samples']]
    ratios = sorted(hpez['protocol']['evaluation_ratios'])
    native_lookup = {r['trial_id']: r for r in native['rows']}
    native_selected = {(r['sample_id'], r['epsilon_ratio']): r for r in native['selected']}
    hpez_lookup = {
        (r['sample_id'], r['epsilon_ratio']): r for r in hpez['rows'] if r['split'] == 'evaluation'
    }
    pairs, aggregates = [], []
    for sid in order:
        for ratio in ratios:
            h = hpez_lookup[sid, ratio]
            selection = native_selected[sid, ratio]
            n = native_lookup[selection['trial_id']]
            alternatives = [
                r for r in native['rows'] if r['sample_id'] == sid and r['epsilon_ratio'] == ratio
            ]
            if (
                selection['complete_bytes'] != min(r['complete_bytes'] for r in alternatives)
                or h['metrics']['raw_geometry_bytes'] != n['raw_geometry_bytes']
                or h['epsilon'] != n['epsilon']
            ):
                raise ValueError(
                    'Paired input, tolerance, native selection or complete-byte scope differs'
                )
            pairs.append(
                dict(
                    sample_id=sid,
                    case=short(sid),
                    epsilon_ratio=ratio,
                    epsilon=h['epsilon'],
                    raw_geometry_bytes=n['raw_geometry_bytes'],
                    hpez_bytes=h['complete_bytes'],
                    native_bytes=n['complete_bytes'],
                    native_method=n['label'],
                    hpez_quality=quality(h),
                    native_quality=quality(n),
                    winner='HPEZ'
                    if h['complete_bytes'] < n['complete_bytes']
                    else 'Native tournament',
                    hpez_archive_sha256=h['archive_sha256'],
                    native_archive_sha256=n['archive_sha256'],
                )
            )
    for ratio in ratios:
        group = [r for r in pairs if r['epsilon_ratio'] == ratio]
        raw = sum(r['raw_geometry_bytes'] for r in group)
        hb, nb = sum(r['hpez_bytes'] for r in group), sum(r['native_bytes'] for r in group)
        envelope = sum(min(r['hpez_bytes'], r['native_bytes']) for r in group)
        aggregates.append(
            dict(
                epsilon_ratio=ratio,
                raw_geometry_bytes=raw,
                hpez_bytes=hb,
                native_bytes=nb,
                hpez_ratio=raw / hb,
                native_ratio=raw / nb,
                native_fewer_bytes_percent=100 * (1 - nb / hb),
                hpez_win_count=sum(r['winner'] == 'HPEZ' for r in group),
                native_win_count=sum(r['winner'] == 'Native tournament' for r in group),
                posthoc_envelope_bytes=envelope,
                posthoc_envelope_ratio=raw / envelope,
                posthoc_scope='Theoretical per-case minimum only; no combined selector implemented; extra routing/package overhead excluded',
            )
        )
    mid = next(a for a in aggregates if a['epsilon_ratio'] == MEDIUM)
    return dict(
        schema=1,
        status='complete',
        scope='Additional author-code scientific-array baseline on the six already-seen native cloth evaluation clips; not new held-out data or a dynamic-mesh SOTA comparison',
        headline=mid,
        aggregates=aggregates,
        pairs=pairs,
        case_order=order,
        epsilon_ratios=ratios,
        layout=dict(
            selected=hpez['selection']['layout'],
            calibration_complete_bytes=layout_sums,
            candidates=hpez['protocol']['calibration_layouts'],
            calibration_clips=3,
        ),
        evaluation_clips=6,
        frames_per_clip=240,
        calibration_rows=9,
        evaluation_rows=18,
        passing_rows=27,
        author_commit=hpez['protocol']['author_commit'],
        author_binary_sha256=hpez['protocol']['author_binary_sha256'],
        hpez_policy=hpez['protocol']['native_flags'],
        data_manifest_sha256=hpez['protocol']['data_manifest_sha256'],
        hpez_source_sha256=hpez['protocol']['adapter_source_sha256'],
        native_source_sha256=native['source_sha256_start'],
        limits=hpez['protocol']['limits'],
        study_wall_seconds=hpez['elapsed_seconds'],
        measured_archive_bytes=hpez['complete_archive_bytes'],
        largest_observed_individual_rss_mib=max(r['max_process_rss_mib'] for r in hpez['rows']),
        build=author['resources'],
        tvmc_status=tvmc['status'],
        tvmc_component=tvmc['component'],
    )


def plots(summary, output):
    import numpy as np
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            'font.size': 10,
            'font.family': 'DejaVu Sans',
            'text.color': INK,
            'axes.labelcolor': INK,
            'axes.edgecolor': '#b7c6cf',
            'xtick.color': MUTED,
            'ytick.color': MUTED,
            'svg.fonttype': 'none',
            'svg.hashsalt': 'academic-hpez-addendum-v1',
        }
    )
    fig, ax = plt.subplots(2, 2, figsize=(13.2, 9.0))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.18, hspace=0.48, wspace=0.26)
    fig.suptitle(
        'An academic baseline on the same cloth trajectories',
        x=0.075,
        ha='left',
        fontsize=20,
        fontweight='bold',
        color=INK,
    )
    fig.text(
        0.075,
        0.91,
        'HPEZ author code: full q4 + CR objective · frozen layout · all vertices, 240 frames and exact static faces',
        color=MUTED,
        fontsize=10.5,
    )
    a = ax[0, 0]
    ratios = [100 * r['epsilon_ratio'] for r in summary['aggregates']]
    for key, name, color in [
        ('native_ratio', 'Native 10-policy tournament', TEAL),
        ('hpez_ratio', 'HPEZ (SIGMOD 2024)', ORANGE),
    ]:
        a.plot(
            ratios,
            [r[key] for r in summary['aggregates']],
            '-o',
            label=name,
            color=color,
            lw=2.4,
            ms=6,
        )
    a.set_title('A  Aggregate complete-archive compression', loc='left', fontweight='bold', pad=11)
    a.set_xticks(ratios, [f'{r:.2f}%' for r in ratios])
    a.set_xlabel('Maximum vertex error / initial-frame bbox diagonal')
    a.set_ylabel('Raw geometry / complete archive (×)')
    a.set_ylim(0, None)
    medium = [r for r in summary['pairs'] if r['epsilon_ratio'] == MEDIUM]
    x = np.arange(len(medium))
    width = 0.36
    labels = [r['case'].replace(' ', '\n') for r in medium]
    a = ax[0, 1]
    a.bar(x - width / 2, [r['native_bytes'] / 1e6 for r in medium], width, color=TEAL)
    a.bar(x + width / 2, [r['hpez_bytes'] / 1e6 for r in medium], width, color=ORANGE)
    a.set_xticks(x, labels)
    a.set_ylabel('Complete archive (decimal MB)')
    a.set_title(
        'B  Per-case storage at relative error 0.05%', loc='left', fontweight='bold', pad=11
    )
    a.annotate(
        'HPEZ wins',
        xy=(x[-1] + width / 2, medium[-1]['hpez_bytes'] / 1e6),
        xytext=(-2, 18),
        textcoords='offset points',
        ha='right',
        color=ORANGE,
        fontsize=9,
        fontweight='bold',
        arrowprops=dict(arrowstyle='-', color=ORANGE, lw=0.8),
    )
    a = ax[1, 0]
    for offset, key, color in [
        (-width / 2, 'native_quality', TEAL),
        (width / 2, 'hpez_quality', ORANGE),
    ]:
        a.bar(x + offset, [r[key]['max_error'] / r['epsilon'] for r in medium], width, color=color)
        a.plot(
            x + offset,
            [r[key]['rms_error'] / r['epsilon'] for r in medium],
            linestyle='none',
            marker='o',
            ms=5,
            mfc='white',
            mec=INK,
            mew=0.8,
        )
    a.axhline(1, color=INK, lw=1, ls='--')
    a.set_ylim(0, 1.1)
    a.set_xticks(x, labels)
    a.set_ylabel('Position error / ε')
    a.set_title(
        'C  Audited max error at 0.05%; circles show RMS', loc='left', fontweight='bold', pad=11
    )
    a = ax[1, 1]
    a.bar(
        x - width / 2,
        [r['native_quality']['normal_p95_degrees'] for r in medium],
        width,
        color=TEAL,
    )
    a.bar(
        x + width / 2,
        [r['hpez_quality']['normal_p95_degrees'] for r in medium],
        width,
        color=ORANGE,
    )
    a.set_xticks(x, labels)
    a.set_ylabel('Normal-angle p95 (degrees)')
    a.set_title(
        'D  Surface normals at the middle error budget', loc='left', fontweight='bold', pad=11
    )
    for a in ax.flat:
        a.grid(axis='y', color='#e4ebef', lw=0.8)
        a.set_axisbelow(True)
        a.spines[['top', 'right']].set_visible(False)
    handles, legend = ax[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend,
        loc='lower left',
        bbox_to_anchor=(0.065, 0.065),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.075,
        0.025,
        'Complete geometry bytes, not source NPZ size. Normals are measured outcomes; neither position tolerance nor this plot certifies contact preservation.',
        fontsize=9,
        color=MUTED,
    )
    paths = []
    for ext in ('png', 'svg'):
        path = output / f'comparison.{ext}'
        fig.savefig(
            path,
            dpi=170,
            metadata={'Date': None} if ext == 'svg' else {'Software': 'Trajectory Encoder Agent'},
        )
        if ext == 'svg':
            path.write_text(
                '\n'.join(line.rstrip() for line in path.read_text().splitlines()) + '\n'
            )
        paths.append(path)
    plt.close(fig)
    return paths


def number(value, digits=3):
    return f'{value:,.{digits}f}'


def aggregate_table(s, markdown=True):
    rows = [
        [
            f"{a['epsilon_ratio']*100:.2f}%",
            number(a['native_bytes'] / 1e6),
            number(a['hpez_bytes'] / 1e6),
            f"{a['native_ratio']:.2f}×",
            f"{a['hpez_ratio']:.2f}×",
            f"{a['native_fewer_bytes_percent']:.1f}%",
        ]
        for a in s['aggregates']
    ]
    columns = [
        'ε / bbox diagonal',
        'Native MB',
        'HPEZ MB',
        'Native ratio',
        'HPEZ ratio',
        'Native fewer bytes',
    ]
    if markdown:
        return (
            '| '
            + ' | '.join(columns)
            + ' |\n|'
            + '|'.join(['---'] * len(columns))
            + '|\n'
            + '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows)
        )
    return table(columns, rows)


def table(columns, rows):
    cell = lambda v: html.escape(str(v))
    return (
        '<div class="table-wrap"><table><thead><tr>'
        + ''.join('<th>' + cell(c) + '</th>' for c in columns)
        + '</tr></thead><tbody>'
        + ''.join(
            '<tr>' + ''.join('<td>' + cell(v) + '</td>' for v in row) + '</tr>' for row in rows
        )
        + '</tbody></table></div>'
    )


def markdown(s, author, tvmc):
    m = s['headline']
    portfolio = m['posthoc_envelope_bytes']
    return f'''# Academic baseline addendum: HPEZ with author code

[HTML report](report.html) · [Saved comparison data](summary.json) · [Full figure](comparison.svg) · [Original cloth study](../../../cookbook/report.md#evidence)

The native workflow stores the six previously evaluated cloth clips in **{m['native_bytes']/1e6:.3f} MB**, versus **{m['hpez_bytes']/1e6:.3f} MB for HPEZ**, at maximum position error equal to 0.05% of each initial-frame bounding-box diagonal: **{m['native_ratio']:.2f}× versus {m['hpez_ratio']:.2f}× compression**, or **{m['native_fewer_bytes_percent']:.1f}% fewer native bytes**. This is an additional baseline on already-seen cases, not a new unseen test set or a dynamic-mesh state-of-the-art claim.

{aggregate_table(s)}

![Storage, position error and normal quality](comparison.png)

**What ran.** [HPEZ / QoZ2](https://doi.org/10.1145/3639259) is a SIGMOD 2024 structured-array compressor using auto-tuned interpolation, including cubic splines. Its [unmodified author implementation](https://github.com/szcompressor/QoZ/tree/{s['author_commit']}) was pinned to `{s['author_commit']}` and run with full `-q 4 -T CR -M ABS`. Three layouts were compared on three separate calibration clips; summed complete bytes froze `planes-nt` (three C-order vertex-by-time scalar planes) before all 18 evaluation trials. All 27 calibration/evaluation trials passed fresh float32 vertex audits. All original vertices, 240 frame times and triangle faces remain present.

**Fairness limits.** HPEZ uses one frozen configuration over whole-field arrays. Native results choose a complete archive per case from ten policies; point policies use 128-track batches, while mesh-graph uses whole-field context. This compares measured workflows, not equal search effort. HPEZ bounds each coordinate by `nextafter(ε/√3, 0)`: an inscribed error cube is conservative relative to a Euclidean ball. Both sides meet the same maximum Euclidean position budget, but RMS errors and normals differ. Complete bytes count streams, headers, exact timestamps and static topology; unrelated NPZ attributes are excluded on both sides.

**Negative cases matter.** HPEZ wins **Collision 204 at all three budgets**. The native workflow wins the other 15 settings. At the middle budget a post-hoc per-case minimum would total **{portfolio/1e6:.3f} MB ({m['posthoc_envelope_ratio']:.2f}×)** before routing/package overhead; this is a theoretical lower envelope, **not an implemented combined selector**. The HTML table retains maximum/RMS errors, normal p95, flips and degeneracies. Position tolerance does not certify normals, collisions or contact.

**Resources and timing.** HPEZ trials used one CPU and a concurrent address-space budget of 512 MiB parent + 512 MiB worker + 1 GiB author process = 2 GiB. Each trial has a 90-second wall deadline, hence at most 90 CPU seconds on one core. The study took {s['study_wall_seconds']:.2f} seconds and retained {s['measured_archive_bytes']/1e6:.2f} MB of archives, under 1,800 seconds/256 MiB. The largest observed **individual-process** RSS was {s['largest_observed_individual_rss_mib']:.1f} MiB; concurrent RSS was not summed. Compilation peaked near 1,040 MiB. Historical native timings and the new run have different warm-up/load conditions, including overlapping TVMC component work, so no controlled steady-state speedup is claimed.

**TVMC attempt.** [TVMC (MMSys 2025)](https://doi.org/10.1145/3712676.3714440), pinned to `{tvmc['paper']['commit'][:12]}`, remained dependency-blocked under a fixed 32 MiB fetch cap: the standard .NET SDK and Open3D wheel alone are 218.5 MB and 399.7 MB. This is not an algorithm failure; CPU paths exist and open cloth is not categorically excluded. A reference-center MDS component passed in 39.4 seconds/245.7 MiB, but it produced no complete codec result. The released evaluator also uses original uncompressed displacement/reference geometry for ordering. A fair future DRC-only comparison requires recovering or transmitting those mappings and decoding in isolation.

**Reproduction and evidence.** [HPEZ measurements](evidence/hpez.json), [immutable native measurements](evidence/native.json), [author provenance](evidence/author.json), and [TVMC audit](evidence/tvmc.json) are exact saved inputs; [build provenance](build-provenance.json) fingerprints the generated report artifacts. The [measured source snapshot](measured-source.zip) preserves the HPEZ harness and project code; author implementation is separately pinned. The builder reads only JSON, performs no encoding and opens no source arrays. Rebuild with `python scripts/build_academic_baseline_report.py --help`; pass these four evidence files and a fresh output directory. Author source, binaries, raw fixtures and large native archives stay outside Git.

HPEZ acknowledgment: “{author['license']['redistribution_acknowledgment']}”
'''


def html_report(s, author, tvmc, figure):
    h = s['headline']
    image = base64.b64encode(figure.read_bytes()).decode()
    body = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Academic baseline: HPEZ on cloth trajectories</title><style>:root{{font:16px/1.6 system-ui,sans-serif;color:{INK};background:#f1f6f8}}body{{margin:0}}main{{max-width:1160px;margin:auto;padding:42px 25px}}h1{{font-size:clamp(30px,4vw,48px);line-height:1.12;max-width:900px}}h2{{margin-top:36px}}p{{max-width:1020px;color:#425b6b}}a{{color:{TEAL}}}img{{width:100%;background:white;border-radius:12px}}.tag{{letter-spacing:.12em;font-size:12px;font-weight:750;color:{TEAL}}}.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}}.cards div,.note{{background:white;border:1px solid #dce5e9;border-radius:12px;padding:20px}}.cards strong{{display:block;color:{TEAL};font-size:30px}}.note{{background:#e5f2f1}}table{{width:100%;border-collapse:collapse;font-size:13px;background:white}}td,th{{padding:9px 10px;border-bottom:1px solid #dce5e9;text-align:right;white-space:nowrap}}td:first-child,th:first-child{{text-align:left}}th{{background:#e5efef}}.table-wrap{{overflow-x:auto}}code{{overflow-wrap:anywhere;font-size:.9em}}small{{color:{MUTED}}}@media(max-width:650px){{.cards{{grid-template-columns:1fr}}}}</style><main>
<p class="tag">AUTHOR CODE · SAVED EXPERIMENT ADDENDUM</p><h1>HPEZ is a useful baseline—and a useful additional choice.</h1>
<p>The native ten-policy workflow stores the six original evaluation clips in {h['native_bytes']/1e6:.3f} MB, versus {h['hpez_bytes']/1e6:.3f} MB for frozen-layout HPEZ, at relative maximum vertex error 0.05%. This reuses already-seen cases; it is not new held-out evidence or a specialist dynamic-mesh SOTA comparison.</p>
<section class="cards"><div><strong>{h['native_ratio']:.2f}× / {h['hpez_ratio']:.2f}×</strong>Native / HPEZ pooled compression</div><div><strong>{h['native_fewer_bytes_percent']:.1f}%</strong>Fewer native bytes at the middle budget</div><div><strong>27 / 27</strong>HPEZ calibration/evaluation trials passed</div></section>
<p>Every successful archive preserves all original vertices, 240 frame times and exact static faces. Raw geometry totals 63.674 MB: float32 XYZ, float64 timestamps and one uint32 triangle array. Other NPZ attributes are excluded from both sides.</p>
<img alt="Four measured comparisons: compression ratios, per-case archive size, normalized max/RMS vertex error, and normal p95" src="data:image/png;base64,{image}">
<h2>Matched maximum position budgets</h2>{aggregate_table(s,False)}
<p>HPEZ is the <a href="https://doi.org/10.1145/3639259">SIGMOD 2024 structured-array compressor</a>, not a specialist dynamic-mesh codec. The <a href="https://github.com/szcompressor/QoZ/tree/{s['author_commit']}">author implementation</a> is pinned to <code>{s['author_commit']}</code>, binary SHA-256 <code>{s['author_binary_sha256']}</code>, with <code>-q 4 -T CR -M ABS</code>. Three layouts were measured on three calibration clips; <code>planes-nt</code> was frozen before the 18 evaluation runs.</p>
<div class="note"><b>Comparison scope.</b> Native results are per-case minima over ten evaluated policies, while HPEZ uses one calibration-selected configuration over complete arrays. Native point policies use 128-track packets; mesh-graph and HPEZ see whole fields. The scalar bound <code>nextafter(ε/√3, 0)</code> defines an inscribed error cube, conservative relative to a Euclidean ball. Equal maximum position budgets do not imply equal RMS or normal errors. Complete packet/wrapper, timestamp and topology bytes count.</div>
<h2>Per-case outcomes and geometry quality</h2>
<p>HPEZ wins Collision 204 at every tested budget; native selection wins the remaining 15 settings. A hypothetical per-case minimum at the middle budget is {h['posthoc_envelope_bytes']/1e6:.3f} MB ({h['posthoc_envelope_ratio']:.2f}×), excluding extra routing/package overhead. That lower envelope is <b>not an implemented combined selector</b>.</p>
'''
    rows = []
    for r in s['pairs']:
        for key, name in [
            ('native_quality', 'Native / ' + r['native_method']),
            ('hpez_quality', 'HPEZ'),
        ]:
            q = r[key]
            size = r['native_bytes'] if key == 'native_quality' else r['hpez_bytes']
            rows.append(
                [
                    r['case'],
                    f"{r['epsilon_ratio']*100:.2f}%",
                    name,
                    number(size / 1000, 1),
                    number(q['max_error'], 8),
                    number(q['rms_error'], 8),
                    number(q['normal_p95_degrees'], 3),
                    q['normal_flip_count'],
                    f"{q['source_degenerate_face_samples']} / {q['decoded_degenerate_face_samples']}",
                ]
            )
    body += table(
        [
            'Clip',
            'ε / diag',
            'Policy',
            'Complete kB',
            'Max error',
            'RMS error',
            'Normal p95°',
            'Flips',
            'Degenerate source / decoded samples',
        ],
        rows,
    )
    body += '''<p>Normal p95 is pooled over corresponding jointly nondegenerate face-time samples within each clip. Normal flips use a negative normal dot product; exact zero-area samples are counted separately. Position error is in source world units. No normal, self-intersection, collision or contact certificate is supplied.</p>'''
    body += f'''<h2>Resources and timing limits</h2><p>The HPEZ run used one CPU and concurrent address-space budgets of 512 MiB parent + 512 MiB worker + 1 GiB author process = 2 GiB. The trial wall cap is 90 seconds; on one core CPU use cannot exceed that. All 27 trials took {s['study_wall_seconds']:.2f} seconds, retaining {s['measured_archive_bytes']/1e6:.2f} MB of archives under a 1,800-second study and 256 MiB archive cap. The largest observed individual process peak was {s['largest_observed_individual_rss_mib']:.1f} MiB; concurrent RSS was not summed. Compiling the author binary peaked near 1,040 MiB.</p><p>Native measurements are historical; HPEZ wall times also overlap a TVMC component run on the same CPU. Warm-up and host-load conditions differ. No controlled steady-state speedup is claimed, and the winning native codec's encode time must not be confused with the cost of its full ten-candidate selection.</p>
<h2>TVMC: a genuine attempt, without a complete codec result</h2><p><a href="https://doi.org/10.1145/3712676.3714440">TVMC, MMSys 2025</a> author source was pinned to <a href="https://github.com/SINRG-Lab/TVMC/tree/{tvmc['paper']['commit']}">{tvmc['paper']['commit']}</a>. The full pipeline is dependency-blocked, not a failed compression algorithm. A fixed 32 MiB dependency/source fetch cap excluded the standard 218.5 MB .NET SDK and 399.7 MB Open3D wheel; missing dependencies also include Draco. CPU paths are supported, and the paper does not strictly require watertight input.</p><p>The reference-center MDS component passed on three author-provided 1,000-center frames in {tvmc['component']['wall_seconds']:.1f} seconds with {tvmc['component']['child_peak_rss_mib']:.1f} MiB peak RSS. Only an unused Open3D import/version print was removed; numerical operations were retained. This is not tracking, mesh compression, a complete bytestream or a distortion/storage comparison.</p><p>The <a href="{tvmc['standalone_decoder_audit']['source']}">released evaluator</a> uses original uncompressed displacement arrays and original reference geometry to recover ordering, while counting DRC files. Before a fair standalone DRC-only comparison, these mappings must be recovered from transmitted data or counted as auxiliary bytes, followed by input-isolated decoding. This is a released-evaluator audit limit, not a claim that the published algorithm is invalid. TVMC's changing-topology surface metrics also differ from our fixed-identity contract.</p>
<h2>Exact evidence and reproduction</h2><p><a href="evidence/hpez.json">HPEZ experiment</a> · <a href="evidence/native.json">Immutable native experiment</a> · <a href="evidence/author.json">Author build provenance</a> · <a href="evidence/tvmc.json">TVMC audit</a> · <a href="summary.json">Derived tables</a> · <a href="build-provenance.json">Report fingerprints</a> · <a href="measured-source.zip">Measured harness/project source</a> · <a href="README.md">Concise addendum</a> · <a href="comparison.svg">Reusable vector figure</a></p><p>These four evidence files are copied byte-for-byte. The builder opens JSON records only and runs no codecs, source arrays or author binaries. All statistical values derive from the saved complete-archive witnesses. The original six-case native record remains unchanged. Author source, binaries, raw fixtures and large archives remain outside Git. HPEZ streams can differ by a few bytes across reruns even with identical decoded arrays, so actual passing stream sizes and SHA-256 witnesses are retained.</p><p>Rebuild from the checkout with <code>python scripts/build_academic_baseline_report.py --help</code>; provide the four saved evidence paths and a fresh output directory. Source fingerprints identify measured versions, which may differ from the current tree. Dataset attribution and the original cloth protocol are retained in the exact input records.</p><small>HPEZ acknowledgment: {html.escape(author['license']['redistribution_acknowledgment'])}</small></main></html>'''
    return body


def build(hpez_path, native_path, author_path, tvmc_path, output):
    started = time.monotonic()
    inputs = {
        key: read_record(path)
        for key, path in [
            ('hpez', hpez_path),
            ('native', native_path),
            ('author', author_path),
            ('tvmc', tvmc_path),
        ]
    }
    output = Path(output).resolve()
    for path, _, _ in inputs.values():
        if output == path or output in path.parents:
            raise ValueError('Output cannot contain or overwrite input evidence')
    _, hr, h = inputs['hpez']
    _, nr, n = inputs['native']
    _, ar, a = inputs['author']
    _, tr, t = inputs['tvmc']
    samples, sums = validate(h, n, a, t, nr, ar)
    summary = summarize(h, n, a, t, samples, sums)
    output.mkdir(parents=True, exist_ok=True)
    evidence = output / 'evidence'
    evidence.mkdir(exist_ok=True)
    for key, (_, raw, _) in inputs.items():
        (evidence / (key + '.json')).write_bytes(raw)
    figures = plots(summary, output)
    (output / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + '\n'
    )
    text = markdown(summary, a, t)
    (output / 'README.md').write_text(text)
    (output / 'report.html').write_text(html_report(summary, a, t, figures[0]))
    artifacts = [
        output / 'summary.json',
        output / 'README.md',
        output / 'report.html',
        *figures,
        *sorted(evidence.glob('*.json')),
    ]
    provenance = dict(
        schema=1,
        status='pass',
        builder_sha256=sha(Path(__file__).read_bytes()),
        input_sha256={key: sha(raw) for key, (_, raw, _) in inputs.items()},
        input_paths={key: str(path) for key, (path, _, _) in inputs.items()},
        output_sha256={str(p.relative_to(output)): sha(p.read_bytes()) for p in artifacts},
        recorded_hpez_source_sha256=summary['hpez_source_sha256'],
        recorded_native_source_sha256=summary['native_source_sha256'],
        author_commit=summary['author_commit'],
        author_binary_sha256=summary['author_binary_sha256'],
        data_manifest_sha256=summary['data_manifest_sha256'],
        evidence_copies_byte_identical=True,
        no_source_arrays_or_encoders_opened=True,
        resources=dict(
            affinity=sorted(os.sched_getaffinity(0)),
            hard_address_space_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
            cpu_seconds=resource.getrlimit(resource.RLIMIT_CPU)[0],
            peak_self_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        ),
        elapsed_seconds=time.monotonic() - started,
    )
    (output / 'build-provenance.json').write_text(
        json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False) + '\n'
    )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('hpez', 'native', 'author', 'tvmc'):
        p.add_argument('--' + key, type=Path, required=True, help='Saved ' + key + ' JSON evidence')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/academic-baseline-report')
    args = p.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/trajectory-academic-report-mpl')
    os.environ.setdefault('XDG_CACHE_HOME', '/tmp/trajectory-academic-report-cache')
    try:
        summary = build(args.hpez, args.native, args.author, args.tvmc, args.output_dir)
    except (ValueError, KeyError, TypeError, OSError, MemoryError) as e:
        p.exit(2, 'build_academic_baseline_report: ' + str(e) + '\n')
    print(
        json.dumps(dict(status='pass', output=str(args.output_dir), headline=summary['headline']))
    )


if __name__ == '__main__':
    main()
