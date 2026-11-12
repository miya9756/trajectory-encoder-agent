#!/usr/bin/env python3
"""Validate frozen grouped-codec evidence and render a standalone report.

This script performs no compression experiments. Run only after all four input
JSON files are final. Resource limits are set before numerical/plotting imports.
"""

from __future__ import annotations

import argparse
import ast
import base64
import csv
import hashlib
import html
import json
import math
import os
from pathlib import Path
import resource

for _name in (
    'OPENBLAS_NUM_THREADS',
    'OMP_NUM_THREADS',
    'MKL_NUM_THREADS',
    'BLIS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
    'NUMBA_NUM_THREADS',
):
    os.environ[_name] = '1'
if hasattr(os, 'sched_getaffinity'):
    _allowed = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {14 if 14 in _allowed else _allowed[0]})
resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
resource.setrlimit(resource.RLIMIT_CPU, (60, 65))

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parent.parent if SCRIPT.parent.name == 'scripts' else SCRIPT.parents[2]
os.environ.setdefault(
    'MPLCONFIGDIR', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'fit-outline-grouped-report-mpl')
)
_cache_root = Path(os.environ.get('TMPDIR', '/tmp')) / 'fit-outline-grouped-report-cache'
_cache_root.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('XDG_CACHE_HOME', str(_cache_root))

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

DATASETS = ('kubric', 'adt', 'pstudio', 'drivetrack')
DATASET_NAMES = {'kubric': 'Kubric', 'adt': 'ADT', 'pstudio': 'PStudio', 'drivetrack': 'DriveTrack'}
LABELS = {
    'delta': 'Dense delta',
    'sparse': 'Temporal sparse',
    'sparse-layout': 'Sparse + layout auto',
    'grouped-motion': 'Knot groups + motion',
    'grouped-plas': 'Knot groups + PLAS-inspired',
    'rigid-motion': 'Shared rigid + motion',
    'rigid-plas': 'Shared rigid + PLAS-inspired',
    'old-auto': 'Previous Auto',
    'new-auto': 'New Auto',
    'drop5-plas': 'PLAS-inspired + drop ≤5%',
}
COLORS = {
    'old-auto': '#8996a3',
    'new-auto': '#007f76',
    'delta': '#476b9a',
    'sparse-layout': '#9c6a9f',
    'grouped-plas': '#d39332',
    'rigid-plas': '#007f76',
}
ABLATION = (
    'delta',
    'sparse',
    'sparse-layout',
    'grouped-motion',
    'grouped-plas',
    'rigid-motion',
    'rigid-plas',
)
QUALITY = ('delta', 'old-auto', 'new-auto', 'grouped-plas', 'drop5-plas')
SYNTHETICS = (
    'synthetic-rigid',
    'synthetic-three-rigid-groups',
    'synthetic-rigid-plus-sparse-deformation',
    'synthetic-independent-noise',
)
SYNTHETIC_NAMES = (
    'One rigid\nobject',
    'Three rigid\nobjects',
    'Rigid + sparse\ndeformation',
    'Independent\nnoise',
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value, digits=3):
    return f'{value:,.{digits}f}'


def load_evidence(directory, checkout):
    reports = {
        name: json.loads((directory / (name + '.json')).read_text())
        for name in ('synthetic', 'calibration', 'heldout')
    }
    tests = json.loads((directory / 'tests.json').read_text())
    source_hashes = None
    manifest_hash = None
    benchmark_hash = None
    for phase, report in reports.items():
        assert report['status'] == 'complete', f'{phase} is not final'
        assert report['all_retained_audits_passed'] is True
        assert report['single_timed_pass'] is True
        assert report['code_unchanged'] is True
        config = report['frozen_config']
        assert (
            hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
            == report['frozen_config_sha256']
        )
        assert config['code_sha256'] == report['code_end_sha256']
        assert config['batch_tracks'] == 128
        assert config['split'] == phase
        assert config['profile'] == ('quality' if phase == 'heldout' else 'ablation')
        labels = QUALITY if phase == 'heldout' else ABLATION
        assert tuple(p[0] for p in config['profiles']) == labels
        controls = report['resource_controls']
        assert controls['threads'] == controls['blas_threads'] == 1
        assert len(controls['affinity']) == 1
        assert controls['hard_address_space_bytes'] == 2 << 30
        assert controls['packet_work_bytes'] == 256 << 20
        if source_hashes is None:
            source_hashes = config['code_sha256']
            manifest_hash = config['data_manifest_sha256']
            benchmark_hash = config['benchmark_sha256']
        assert source_hashes == config['code_sha256'], 'runs used different codec sources'
        assert manifest_hash == config['data_manifest_sha256'], 'prepared-source manifests differ'
        assert benchmark_hash == config['benchmark_sha256'], 'benchmark source differs'
        by_case = {}
        for row in report['rows']:
            assert row['label'] in labels
            assert row['passed'] is True
            assert row['packets'] == math.ceil(row['shape'][0] / 128)
            assert 0 <= row['max_error'] <= row['epsilon']
            assert 0 <= row['rms_error'] <= row['max_error'] + 1e-14
            assert row['encoded_bytes'] > 0
            assert row['encode_seconds'] > 0 and row['decode_seconds'] > 0
            assert 0 <= row['retained_visible_samples'] <= row['source_visible_samples']
            assert 0 <= row['retained_nonempty_tracks'] <= row['source_nonempty_tracks']
            assert math.isclose(
                row['sample_coverage'],
                row['retained_visible_samples'] / max(1, row['source_visible_samples']),
            )
            assert math.isclose(
                row['track_coverage'],
                row['retained_nonempty_tracks'] / max(1, row['source_nonempty_tracks']),
            )
            if row['label'] != 'drop5-plas':
                assert row['full_coverage'] is True
                assert row['source_visible_samples'] == row['retained_visible_samples']
                assert row['source_nonempty_tracks'] == row['retained_nonempty_tracks']
            else:
                assert row['options']['drop_fraction'] == 0.05
                assert (
                    row['retained_nonempty_tracks'] >= 0.95 * row['source_nonempty_tracks'] - 1e-10
                )
            by_case.setdefault(row['case'], []).append(row)
        assert by_case
        for case, rows in by_case.items():
            assert sorted(r['label'] for r in rows) == sorted(labels), f'incomplete case {case}'
            reference = rows[0]
            for row in rows:
                for key in (
                    'shape',
                    'units',
                    'epsilon',
                    'source_visible_samples',
                    'source_nonempty_tracks',
                    'dataset',
                    'packets',
                ):
                    assert (
                        row[key] == reference[key]
                    ), f'{phase}/{case} source contract differs: {key}'
                if row['label'] == 'new-auto':
                    old = next(r for r in rows if r['label'] == 'old-auto')
                    assert (
                        row['encoded_bytes'] <= old['encoded_bytes']
                    ), 'complete-packet witness failed'
                if row['label'] == 'drop5-plas':
                    strict = next(r for r in rows if r['label'] == 'grouped-plas')
                    assert (
                        row['encoded_bytes'] <= strict['encoded_bytes']
                    ), 'coverage complete-packet witness failed'
        assert len(by_case) == (4 if phase == 'synthetic' else 6 if phase == 'calibration' else 12)
        if phase != 'synthetic':
            assert {r['dataset'] for r in report['rows']} == set(DATASETS)
        else:
            assert set(by_case) == set(SYNTHETICS)
    for filename, expected in source_hashes.items():
        assert digest(checkout / filename) == expected, f'frozen source changed: {filename}'
    assert digest(checkout / 'benchmarks/trajectory_grouped.py') == benchmark_hash
    if 'phases' in tests:
        assert all(p['passed'] is True for p in tests['phases'])
        count = sum(p['tests'] for p in tests['phases'])
    else:
        assert tests.get('passed', tests.get('status') in ('pass', 'passed')) is True
        count = tests.get('tests', tests.get('tests_run'))
        assert isinstance(count, int) and count > 0
    assert tests.get('source_hashes_unchanged', True) is True
    assert tests.get('code_unchanged', True) is True
    if 'code_start' in tests:
        assert tests['code_start'] == tests['code_end'] == source_hashes
    return reports, tests, count, source_hashes, manifest_hash


def aggregate(rows):
    assert rows
    units = {r['units'] for r in rows}
    epsilon = {r['epsilon'] for r in rows}
    assert len(units) == len(epsilon) == 1, 'do not pool dimensional error budgets'
    source = sum(r['source_visible_samples'] for r in rows)
    kept = sum(r['retained_visible_samples'] for r in rows)
    source_tracks = sum(r['source_nonempty_tracks'] for r in rows)
    kept_tracks = sum(r['retained_nonempty_tracks'] for r in rows)
    eps = next(iter(epsilon))
    encoded = sum(r['encoded_bytes'] for r in rows)
    seconds = sum(r['encode_seconds'] for r in rows)
    decode = sum(r['decode_seconds'] for r in rows)
    rms = math.sqrt(sum(r['squared_error_sum'] for r in rows) / max(1, kept))
    return dict(
        clips=len(rows),
        units=next(iter(units)),
        epsilon=eps,
        encoded_bytes=encoded,
        encode_seconds=seconds,
        decode_seconds=decode,
        encode_ms_per_1000_visible=seconds * 1e6 / max(1, source),
        decode_ms_per_1000_retained=decode * 1e6 / max(1, kept),
        source_visible_samples=source,
        retained_visible_samples=kept,
        source_nonempty_tracks=source_tracks,
        retained_nonempty_tracks=kept_tracks,
        track_coverage=kept_tracks / max(1, source_tracks),
        sample_coverage=kept / max(1, source),
        rms_error=rms,
        max_error=max(r['max_error'] for r in rows),
        normalized_rms=rms / eps,
        normalized_max=max(r['max_error'] for r in rows) / eps,
        full_coverage=all(r['full_coverage'] for r in rows),
    )


def aggregates(reports):
    result = {}
    for phase, report in reports.items():
        keys = SYNTHETICS if phase == 'synthetic' else DATASETS
        labels = QUALITY if phase == 'heldout' else ABLATION
        result[phase] = {}
        for key in keys:
            result[phase][key] = {}
            for label in labels:
                rows = [
                    r
                    for r in report['rows']
                    if r['label'] == label
                    and r['case' if phase == 'synthetic' else 'dataset'] == key
                ]
                result[phase][key][label] = aggregate(rows)
    return result


def make_figure(data, path):
    plt.rcParams.update(
        {
            'font.family': 'DejaVu Sans',
            'font.size': 10.5,
            'axes.labelsize': 10.5,
            'axes.titlesize': 13,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'savefig.facecolor': 'white',
            'svg.fonttype': 'none',
            'svg.hashsalt': 'fit-outline-grouped-v1',
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.6))
    fig.subplots_adjust(left=0.075, right=0.925, top=0.87, bottom=0.205, wspace=0.30, hspace=0.53)
    fig.suptitle(
        'Grouped spatiotemporal compression: gains and costs',
        x=0.075,
        y=0.977,
        ha='left',
        fontsize=21,
        fontweight='bold',
    )
    fig.text(
        0.075,
        0.934,
        'Frozen re-evaluation · complete packets · 128-track batches · one CPU worker / BLAS thread',
        fontsize=11.4,
        color='#4b5763',
    )
    held = data['heldout']
    names = [DATASET_NAMES[d] + '\n' + ('0.5 px' if d == 'kubric' else '1 cm') for d in DATASETS]
    x = np.arange(len(DATASETS))
    ax = axes[0, 0]
    ratios = [
        held[d]['new-auto']['encoded_bytes'] / held[d]['old-auto']['encoded_bytes']
        for d in DATASETS
    ]
    bars = ax.bar(x, ratios, color=COLORS['new-auto'], width=0.58)
    ax.axhline(1, color='#64707b', lw=1.2, ls='--', zorder=0)
    ax.set(
        title='A  Strict storage: New Auto / Previous Auto',
        ylabel='Complete packet byte ratio (lower is better)',
        xticks=x,
        xticklabels=names,
    )
    ax.set_title(ax.get_title(), pad=30)
    ax.set_ylim(0, 1.19)
    for bar, value in zip(bars, ratios):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.032,
            f'{value:.3f}×\n{(1-value)*100:.1f}% saved',
            ha='center',
            va='bottom',
            fontsize=10.5,
        )
    ax.text(
        0.01,
        1.045,
        'Same original samples and error bound; no tracks dropped.',
        transform=ax.transAxes,
        fontsize=9.8,
        color='#4b5763',
    )
    ax.yaxis.grid(True, alpha=0.18)
    ax.set_axisbelow(True)
    ax = axes[0, 1]
    width = 0.33
    for offset, label in ((-0.5, 'old-auto'), (0.5, 'new-auto')):
        values = [held[d][label]['encode_ms_per_1000_visible'] for d in DATASETS]
        bars = ax.bar(x + offset * width, values, width, color=COLORS[label], label=LABELS[label])
        for bar, value in zip(bars, values):
            ax.annotate(
                f'{value:.2f}',
                (bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 4),
                textcoords='offset points',
                ha='center',
                va='bottom',
                fontsize=9,
            )
    ax.set_yscale('log')
    ax.set(
        title='B  Encoding cost at the same strict budgets',
        ylabel='ms per 1,000 source-visible positions (log)',
        xticks=x,
        xticklabels=names,
    )
    ax.set_title(ax.get_title(), pad=30)
    ax.text(
        0.01,
        1.045,
        'Configured candidate search and internal checks are included.',
        transform=ax.transAxes,
        fontsize=9.6,
        color='#4b5763',
    )
    ax.margins(y=0.25)
    ax.legend(frameon=False, loc='upper left', fontsize=9.8)
    ax.yaxis.grid(True, which='both', alpha=0.18)
    ax.set_axisbelow(True)
    ax = axes[1, 0]
    chosen = ('delta', 'sparse-layout', 'grouped-plas', 'rigid-plas')
    width = 0.19
    for i, label in enumerate(chosen):
        values = [data['synthetic'][case][label]['encoded_bytes'] / 1024 for case in SYNTHETICS]
        ax.bar(x + (i - 1.5) * width, values, width, color=COLORS[label], label=LABELS[label])
    ax.set_yscale('log')
    ax.set(
        title='C  Controlled coherence and failure cases',
        ylabel='Actual packet KiB (log; lower is better)',
        xticks=x,
        xticklabels=SYNTHETIC_NAMES,
    )
    ax.set_title(ax.get_title(), pad=30)
    ax.text(
        0.01,
        1.045,
        '128 tracks × 80 frames; ε = 0.005 synthetic units.',
        transform=ax.transAxes,
        fontsize=9.8,
        color='#4b5763',
    )
    ax.legend(frameon=False, fontsize=8.8, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.22))
    ax.yaxis.grid(True, which='both', alpha=0.18)
    ax.set_axisbelow(True)
    ax = axes[1, 1]
    ratios = [
        held[d]['drop5-plas']['encoded_bytes'] / held[d]['grouped-plas']['encoded_bytes']
        for d in DATASETS
    ]
    bars = ax.bar(x, ratios, width=0.5, color='#d39332', label='Bytes / strict PLAS-inspired')
    ax.axhline(1, color='#64707b', lw=1.1, ls='--')
    ax.set(
        title='D  Optional coverage loss: bytes and retained data',
        ylabel='Packet byte ratio vs strict PLAS-inspired',
        xticks=x,
        xticklabels=names,
    )
    ax.set_title(ax.get_title(), pad=30)
    ax.text(
        0.01,
        1.045,
        'Position tolerance applies only to retained observations.',
        transform=ax.transAxes,
        fontsize=9.7,
        color='#4b5763',
    )
    ax.set_ylim(0, max(1.18, max(ratios) * 1.19))
    for bar, value in zip(bars, ratios):
        ax.annotate(
            f'{value:.3f}×',
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4),
            textcoords='offset points',
            ha='center',
            fontsize=9.5,
        )
    right = ax.twinx()
    right.spines['right'].set_visible(True)
    tracks = [held[d]['drop5-plas']['track_coverage'] * 100 for d in DATASETS]
    samples = [held[d]['drop5-plas']['sample_coverage'] * 100 for d in DATASETS]
    right.plot(x, tracks, 'o-', color='#334e68', lw=1.6, label='Nonempty tracks retained')
    right.plot(x, samples, 's--', color='#b04e42', lw=1.6, label='Visible samples retained')
    right.set(ylabel='Retained source coverage (%)', ylim=(max(0, min(tracks + samples) - 2), 101))
    for i, (track, sample) in enumerate(zip(tracks, samples)):
        right.annotate(
            f'{track:.1f} / {sample:.1f}%',
            (i, min(track, sample)),
            xytext=(0, -16),
            textcoords='offset points',
            ha='center',
            fontsize=8.9,
            color='#263746',
        )
    handles, labels = ax.get_legend_handles_labels()
    h, l = right.get_legend_handles_labels()
    ax.legend(
        handles + h,
        labels + l,
        frameon=False,
        fontsize=8.7,
        loc='upper center',
        bbox_to_anchor=(0.5, -0.22),
        ncol=1,
    )
    ax.yaxis.grid(True, alpha=0.18)
    ax.set_axisbelow(True)
    fig.text(
        0.075,
        0.076,
        'A–B: compare within each dataset; pixel and meter errors are never pooled. C: all synthetic cases, including independent noise.',
        fontsize=10,
        color='#394956',
    )
    fig.text(
        0.075,
        0.051,
        'D: ≤5% of nonempty tracks may be removed per batch; sample loss can differ. Error is certified only on retained original samples.',
        fontsize=10,
        color='#394956',
    )
    fig.text(
        0.075,
        0.026,
        'Storage includes headers, permutations and nested models. Timings are one exploratory pass, with configured search/checks; no confidence intervals.',
        fontsize=10,
        color='#394956',
    )
    fig.savefig(
        path.with_suffix('.png'),
        dpi=210,
        metadata={
            'Title': 'Grouped spatiotemporal compression comparison',
            'Description': 'Frozen full-packet comparison; independent panel scales, no composite score.',
        },
    )
    fig.savefig(
        path.with_suffix('.svg'),
        metadata={
            'Title': 'Grouped spatiotemporal compression comparison',
            'Creator': 'Fit Outline evidence report builder',
            'Date': None,
        },
    )
    plt.close(fig)


def table(headers, rows, classes=''):
    return (
        '<div class="table-wrap"><table class="'
        + classes
        + '"><thead><tr>'
        + ''.join('<th>' + html.escape(str(h)) + '</th>' for h in headers)
        + '</tr></thead><tbody>'
        + ''.join(
            '<tr>' + ''.join('<td>' + str(cell) + '</td>' for cell in row) + '</tr>' for row in rows
        )
        + '</tbody></table></div>'
    )


def result_table(data, phase):
    labels = QUALITY if phase == 'heldout' else ABLATION
    rows = []
    for dataset in DATASETS:
        for label in labels:
            a = data[phase][dataset][label]
            rows.append(
                (
                    DATASET_NAMES[dataset],
                    html.escape(LABELS[label]),
                    number(a['encoded_bytes'] / 1024, 1),
                    number(a['encode_ms_per_1000_visible'], 2),
                    number(a['decode_ms_per_1000_retained'], 2),
                    f"{a['normalized_rms']:.3f} / {a['normalized_max']:.3f}",
                    f"{a['track_coverage']*100:.2f}% / {a['sample_coverage']*100:.2f}%",
                )
            )
    return table(
        (
            'Dataset',
            'Codec',
            'Packet KiB',
            'Encode ms / 1k source',
            'Decode ms / 1k retained',
            'RMS / ε | max / ε',
            'Track | sample coverage',
        ),
        rows,
    )


def make_html(
    data,
    reports,
    tests_count,
    skipped_tests,
    png,
    input_hashes,
    source_hashes,
    manifest_hash,
    model_cap,
):
    held = data['heldout']
    summary = []
    for dataset in DATASETS:
        old = held[dataset]['old-auto']
        new = held[dataset]['new-auto']
        saving = 100 * (1 - new['encoded_bytes'] / old['encoded_bytes'])
        cost = new['encode_seconds'] / old['encode_seconds']
        summary.append(
            f"<li><b>{DATASET_NAMES[dataset]}</b>: {saving:.2f}% fewer bytes; {cost:.2f}× encoding time versus Previous Auto.</li>"
        )
    strict_rows = [
        r for report in reports.values() for r in report['rows'] if r['label'] != 'drop5-plas'
    ]
    drop_rows = [r for r in reports['heldout']['rows'] if r['label'] == 'drop5-plas']
    max_strict = max(r['max_error'] / r['epsilon'] for r in strict_rows)
    max_drop = max(r['max_error'] / r['epsilon'] for r in drop_rows)
    source_table = []
    for dataset in DATASETS:
        rows = [
            r
            for r in reports['heldout']['rows']
            if r['dataset'] == dataset and r['label'] == 'old-auto'
        ]
        source_table.append(
            (
                DATASET_NAMES[dataset],
                len(rows),
                sum(r['shape'][0] for r in rows),
                sum(r['source_nonempty_tracks'] for r in rows),
                sum(r['source_visible_samples'] for r in rows),
                '0.5 pixel' if dataset == 'kubric' else '0.01 meter',
            )
        )
    resources = []
    for phase in ('synthetic', 'calibration', 'heldout'):
        r = reports[phase]
        controls = r['resource_controls']
        resources.append(
            (
                phase,
                number(r['process_peak_rss_bytes'] / (1 << 20), 1),
                number(r['total_wall_seconds'], 2),
                number(r['total_cpu_seconds'], 2),
                ', '.join(map(str, controls['affinity'])),
                controls['hard_address_space_bytes'] // (1 << 20),
            )
        )
    synthetic = []
    for case in SYNTHETICS:
        for label in ABLATION:
            a = data['synthetic'][case][label]
            synthetic.append(
                (
                    case.removeprefix('synthetic-'),
                    html.escape(LABELS[label]),
                    number(a['encoded_bytes'] / 1024, 2),
                    number(a['encode_ms_per_1000_visible'], 2),
                    f"{a['normalized_rms']:.3f} / {a['normalized_max']:.3f}",
                )
            )
    image_data = base64.b64encode(png.read_bytes()).decode()
    links = ' · '.join(
        f'<a href="trajectory-grouped-benchmark/{name}.json">{name}.json</a>'
        for name in ('synthetic', 'calibration', 'heldout', 'tests')
    )
    hash_rows = [
        (html.escape(name), '<code>' + value + '</code>') for name, value in input_hashes.items()
    ]
    status_rows = []
    for dataset in DATASETS:
        a = held[dataset]['drop5-plas']
        b = held[dataset]['grouped-plas']
        ratio = a['encoded_bytes'] / b['encoded_bytes']
        status_rows.append(
            (
                DATASET_NAMES[dataset],
                f'{ratio:.4f}×',
                f"{a['track_coverage']*100:.3f}%",
                f"{a['sample_coverage']*100:.3f}%",
                'smaller packet' if ratio < 1 else 'strict witness retained',
            )
        )
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Grouped spatiotemporal compression — methods and frozen evaluation</title>
<style>
:root{{--ink:#193047;--muted:#526578;--accent:#007f76;--line:#dce4e9;--paper:#fff;--back:#f4f7f8}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--back);color:var(--ink);font:17px/1.65 system-ui,sans-serif}}
main{{max-width:1280px;margin:0 auto;padding:50px 38px 90px;background:var(--paper)}}
h1{{font-size:clamp(30px,4vw,48px);line-height:1.16;letter-spacing:-.025em;max-width:1000px;margin:12px 0 22px}}
h2{{font-size:27px;margin:48px 0 12px;padding-top:15px;border-top:1px solid var(--line)}}h3{{font-size:20px;margin:26px 0 8px}}
p{{max-width:1050px;margin:13px 0}}a{{color:#006b86}}code{{font-family:ui-monospace,monospace;font-size:.88em;overflow-wrap:anywhere}}
pre{{background:#102b3b;color:#edf5f7;border-radius:9px;padding:22px;overflow:auto;line-height:1.5;font-size:14px}}
figure{{margin:26px -10px}}figure img{{display:block;width:100%;height:auto}}figcaption{{font-size:14px;color:var(--muted);margin:12px 12px}}
.tag{{color:var(--accent);text-transform:uppercase;letter-spacing:.11em;font-weight:700;font-size:13px}}
.lead{{font-size:21px;line-height:1.6}}.note{{background:#eff7f5;border-left:4px solid var(--accent);padding:17px 22px;margin:24px 0}}
.warning{{background:#fff8ec;border-left-color:#ce9238}}.table-wrap{{overflow:auto;margin:20px 0}}table{{border-collapse:collapse;width:100%;font-size:14px;line-height:1.5}}
th,td{{padding:11px 12px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}th{{background:#edf3f5;font-weight:650;white-space:nowrap}}
td:nth-child(n+3){{font-variant-numeric:tabular-nums}}tbody tr:hover{{background:#f3f8f8}}.equation{{font:20px/1.8 Georgia,serif;background:#f5f7f9;padding:15px 22px;overflow:auto}}
.steps{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:24px 0}}.steps div{{border:1px solid var(--line);border-radius:9px;padding:15px;font-size:15px}}
.steps b{{display:block;color:var(--accent);margin-bottom:8px}}.small{{font-size:14px;color:var(--muted)}}li{{margin:7px 0}}details{{margin:18px 0}}summary{{cursor:pointer;font-weight:650}}
@media(max-width:700px){{main{{padding:26px 17px 55px}}.steps{{grid-template-columns:1fr 1fr}}figure{{margin:18px -7px}}body{{font-size:16px}}}}
@media print{{main{{max-width:none;padding:0}}body{{background:white}}details{{display:block}}a{{color:inherit}}}}
</style></head><body><main>
<div class="tag">Fit Outline · technical experiment · frozen results</div>
<h1>Share the motion, sparsify the corrections, then compress their layout</h1>
<p class="lead">A rigid collection of trajectories does not need a separate dense motion curve for every point. This extension combines shared rigid predictors, temporal sparsity, knot-count grouping and reversible integer layouts. An optional policy removes a bounded number of entire tracks while reporting the resulting coverage loss.</p>
<div class="note"><b>What the strict selector guarantees.</b> New Auto includes the unchanged Previous Auto packet among its candidates and returns the smallest complete packet. For every successful comparison here it uses no more bytes, keeps every original track and visible sample, and meets the same maximum position error. Search time can increase substantially.</div>
<ul>{''.join(summary)}</ul>
<figure><img alt="Four-panel comparison of strict packet size, encoding cost, synthetic coherence and optional coverage loss" src="data:image/png;base64,{image_data}"><figcaption>Each panel has its own scale. Compare codecs within the same dataset and error budget. All storage values count headers, identity permutations, models and nested residuals. The optional drop experiment has a different fidelity contract.</figcaption></figure>
<p class="small"><a href="trajectory-grouped-comparison.png">PNG figure</a> · <a href="trajectory-grouped-comparison.svg">Vector SVG</a> · <a href="trajectory-grouped-aggregates.csv">Aggregated values</a> · {links}</p>

<h2>1. The problem and its error certificate</h2>
<p>Input is an array X of shape <code>(tracks, frames, dimensions)</code>, an increasing timestamp vector, and a visibility mask. A track may disappear, reappear or contain a single visible sample. We preserve these gaps: fitting never invents a connection across an invisible interval. A strict decoder restores positions in their original track order, timestamps and source floating-point dtype.</p>
<div class="equation">max over retained visible (i,t) of ‖Xᵢ(t) − X̂ᵢ(t)‖₂ ≤ ε.</div>
<p>This is a sample-time guarantee on the supplied observations. It does not certify intermediate continuous time, derivatives or downstream task quality. Strict rows retain the full mask. Optional coverage rows certify only the retained mask and mark every removed coordinate as NaN.</p>
<p><b>Verified evidence:</b> {len(strict_rows)} strict rows retained all source samples; {len(drop_rows)} optional-coverage rows passed the retained-source audit. The largest measured max-error/ε was {max_strict:.6f} for strict rows and {max_drop:.6f} for coverage rows. All are at most 1. The recorded run completed {tests_count} tests ({skipped_tests} skipped), with no failures.</p>

<h2>2. A simple temporal example</h2>
<p>Suppose 80 observed positions lie almost on one cubic trajectory. Instead of storing 80 position vectors, temporal fitting stores a run seed and the controls for a few constant, linear, quadratic or cubic spans. The fit uses the actual timestamps. Quantized controls are checked by decoding and casting to the original dtype before accepting a span. Degree-zero spans describe stationary runs, and isolated visible samples keep their own seed.</p>
<p>Our grouping key is the <em>actual number of stored control vectors</em>, including one seed for every visible run. It is an operational storage count, rather than a claim that mathematical knot multiplicities or geometric corners are identical. A track with many gaps can need several seeds even if each visible piece is constant.</p>

<h2>3. Put similar records next to each other</h2>
<div class="steps"><div><b>Fit once</b>Build quantized temporal spans in original track order.</div><div><b>Count controls</b>Place tracks in exact integer count buckets.</div><div><b>Order each bucket</b>Use position, motion or a bounded PLAS-inspired arrangement.</div><div><b>Restore IDs</b>Store a full permutation and invert it during decoding.</div></div>
<p>The motion descriptor contains the first visible position, four normalized sampled displacements and visibility flags. One ordering applies across every frame. The CPU PLAS-inspired variant forms independent grids with at most 256 slots, blurs the local descriptors from coarse to fine, then checks all 24 assignments of groups of four positions. A fixed seed and hard pass cap make work predictable. It retains the best measured grid-energy state.</p>
<p>This is our bounded CPU heuristic, distinct from upstream Parallel Linear Assignment Sorting. It uses box filters, fixed passes and small tiles; it does not run the upstream GPU code or reproduce the original paper's complete training and compression pipeline. Non-square tails are padded only in auxiliary sorting grids by default. No track is silently truncated.</p>

<h2>4. Reversible delta and byte layouts</h2>
<p>After fitting, controls are integers. For every visible run we may store the first control absolutely and successive integer differences; segment end indices become positive span lengths. Prefix summation restores the original integers. Byte shuffling places equal byte positions together before Zstd. Neither transform adds reconstruction error, and integer overflow is checked rather than allowed to wrap.</p>
<p>Ordinary temporal payloads offer four full-packet layouts: absolute, absolute plus shuffle, delta, and delta plus shuffle. Grouped payloads additionally offer <code>spatial-delta</code> and <code>spatial-delta-shuffle</code>. These keep the within-run temporal differences and encode each run's first control relative to the previous ordered run's first control; the first overall seed remains absolute. The decoder restores the run seeds before integrating the within-run differences. All six layouts are lossless and overflow-checked, with unrepresentable candidates omitted.</p>
<p>The unchanged absolute packet is a witness; metadata overhead can therefore never erase a measured layout gain in <code>storage_layout='auto'</code>. Ordering and layout leave the decoded values bit-identical to the corresponding temporal fit.</p>

<h2>5. Shared rigid motion plus temporally sparse corrections</h2>
<p>Within a small tile, several tracks may move as one object. We propose at most four motion groups using bounded descriptor clustering and one additional distance-invariant clique proposal. Rigid motion preserves pairwise distances, so that extra proposal can separate objects even when the raw displacement descriptor is ambiguous. It examines at most eight time probes and tile-local pair distances; there is no global matrix over millions of tracks.</p>
<div class="equation">X̂ᵢ(t) = R<sub>g(i)</sub>(t) sᵢ + b<sub>g(i)</sub>(t) + r̂ᵢ(t).</div>
<p>Here sᵢ is a stored reference position, g(i) is a stored group label, and R and b describe rotation and translation. Translation-only and proper Kabsch rigid models compete. Shared parameter curves themselves can be encoded as temporal polynomials, alongside a dense parameter option. Decoded rotation matrices are projected back to proper rotations. The per-track residual curves are also compressed: this makes <em>both the shared model and its corrections temporally sparse</em>.</p>
<p>For that projection, write a decoded matrix as UΣVᵀ and replace it by U diag(1,…,det(UVᵀ)) Vᵀ. The resulting matrix is in SO(D): its axes are orthonormal and its determinant is +1, so it rotates without introducing a reflection, scale or shear. Invariant clique proposals are coupled across tracks: a clique grows only if the candidate's sampled distances are compatible with every existing member. A connected chain alone is insufficient. Unmatched tracks may be attached by descriptor similarity and still receive ordinary corrections; this attachment does not claim rigidity. These probes propose groups; the complete residual audit still checks all retained times.</p>
<p>To compress a rigid model, matrix entries are multiplied by the group's stored reference radius before fitting them jointly with translation coordinates. This puts their effects on roughly comparable position scales. The radius is serialized too. The default auxiliary parameter tolerance is 0.1ε; its role is to propose a compact predictor, while the residual and final sample audit provide the actual ε guarantee.</p>
<p>Crucially, the residual is formed against the model after serialization and decoding. Model quantization, parameter sparsification and rotation projection are already included in that predictor. We then freshly decode the complete corrected trajectory and test the original position tolerance. The model's parameter tolerance is a search setting, not an extra unverified position-error allowance.</p>
<p>A seed predictor is always available. Candidate models, labels, seeds and residuals all count toward the selected packet. Default rigid search permits at most 17 model trials per tile: 13 from three descriptor group counts plus four from the invariant proposal. The hard maximum is {model_cap} trials when all four descriptor group counts are requested. Invalid or expensive candidates can be skipped; this is bounded model search, not a globally optimal spatiotemporal partition.</p>

<h2>6. What the frozen evaluation actually says</h2>
<p>Calibration contains six previously prepared clips. The heldout run re-evaluates the previous frozen 12-clip holdout; these are <b>not newly unseen data</b>. Data selection and code/configuration hashes were frozen before evaluation, and no heldout tuning was performed in this experiment. Every method uses identical prepared sources, timestamps, masks, 128-track outer batches and the middle error budget. The loader verifies each prepared source against its manifest hash.</p>
{table(('Dataset','Clips','Source rows','Nonempty tracks','Visible positions','Error bound'),source_table)}
<p>Dataset aggregates sum complete packet bytes and timing across clips. RMS is pooled with visible-sample weights: <code>sqrt(sum(clip squared error sum) / sum(retained visible samples))</code>. Max error is the maximum across clips. Each dataset keeps its own unit and tolerance; pixel and meter errors are never averaged together. Encoding includes configured candidate search and internal checks. Warm-up, loading and the independent fresh decode/audit are outside that encoder timing. One timed pass is exploratory evidence, without confidence intervals.</p>
<h3>Strict and optional-coverage results</h3>{result_table(data,'heldout')}
<p>The new selector's complete-packet guarantee applies to strict inputs. It does not imply faster encoding, a universal rigid-model win, or a lower bound on the best possible compressor. Standalone PLAS-inspired grouping may lose to simpler codecs; the Auto witness protects the final strict choice.</p>
<details><summary>All seven calibration ablations</summary>{result_table(data,'calibration')}</details>
<details><summary>All controlled synthetic measurements, including unfavorable cases</summary>{table(('Synthetic case','Codec','Packet KiB','Encode ms / 1k','RMS / ε | max / ε'),synthetic)}</details>

<h2>7. Optional dropping is a different contract</h2>
<div class="note warning"><b>The 5% setting limits nonempty tracks, not visible samples.</b> A dropped long track can remove more observations than a dropped short track. Position error is conditional on retained original samples. These packets cannot claim the strict full-source quality guarantee.</div>
<p>The explicit <code>drop_fraction</code> policy first fits the full source and groups by stored control count. Inside each bucket it keeps every complete 256-track tile and may trim the last tail to a smaller square, spending at most the requested global budget within that batch. Higher-complexity tails get priority, and removal positions are spread through a tail. Existing all-invalid identities stay present.</p>
<p><b>Dropping is accepted only for a net byte win.</b> The complete ordinary packet is preserved as a witness. A proposed subset is wrapped with original visibility and retained IDs, then compared including every header byte. If no whole square-tail action fits the budget, or the wrapped subset is not strictly smaller, the original packet is returned byte for byte. Thus the optional setting may retain 100% of tracks, and it never increases bytes versus the same strict codec under identical options.</p>
<p>This is an initial-fit square-tail selection rule. The retained subset is then re-encoded: quantization origin, controls and grouping may change, so the final inner PLAS-inspired buckets need not be square or padding-free. The policy does not itself prove task-aware redundancy or preservation of object boundaries. Source-mask and wrapper overhead can erase the apparent gain from fewer tracks; the complete-packet witness rejects such proposals.</p>
{table(('Dataset','Drop / strict PLAS bytes','Nonempty tracks retained','Visible samples retained','Storage outcome'),status_rows)}
<p>The archive stores original visibility, retained original IDs and the covered mask. Decoding returns the full original array shape with NaNs for removed coordinates. CLI exports <code>.valid.npy</code> for covered samples and, for coverage streams, <code>.retained.npy</code> and <code>.source-valid.npy</code> so coverage can be audited independently.</p>

<h2>8. Fixed resource bounds and observed whole-job use</h2>
<p>Outer streaming keeps the number of live trajectories bounded. Assignment tiles have at most 256 slots and 16 PLAS-inspired passes. Rigid tiles have at most four motion groups, six descriptor-clustering iterations, eight invariant time probes and {model_cap} model trials. The full Auto profile tests at most six complete codec candidates. Temporal fitting caps frames at 4,096 and enforces candidate/sample work budgets. NumPy allocation estimates preflight each packet, while hard process limits also cover runtime and JIT allocations.</p>
<p>These experiments use one CPU worker and one BLAS thread, a 2 GiB hard address-space ceiling and a 256 MiB per-packet workspace setting. RSS is resident memory; the address-space ceiling is a different measurement. The recorded peaks below belong to whole sequential jobs and cannot rank individual codecs' RAM consumption.</p>
{table(('Whole job','Peak RSS MiB','Measured loop wall s','Total process CPU s','CPU affinity','Hard address space MiB'),resources)}

<h2>9. Use the Python API or streaming CLI</h2>
<pre>from trajectory_codec import api

# Strict: every original track and visible sample remains.
packet = api.encode(X, times, valid, epsilon=0.01, method="auto-grouped")
record = api.decode(packet)

# Explicit optional coverage loss; bound applies only to retained samples.
packet = api.encode(X, times, valid, epsilon=0.01,
                    method="grouped-sparse", ordering_mode="plas",
                    storage_layout="auto", drop_fraction=0.05)
record = api.decode(packet)
retained_ids = record.retained_tracks
covered_samples = record.valid
original_visibility = record.source_valid</pre>
<pre>python fit_trajectories.py encode tracks.npy -o strict.trc \\
  --times times.npy --valid visible.npy --epsilon 0.01 \\
  --method auto-grouped --batch-tracks 128 --threads 1 \\
  --memory-mib 2048 --work-mib 256 --cpu-seconds 900

python fit_trajectories.py encode tracks.npy -o subset.trc \\
  --times times.npy --valid visible.npy --epsilon 0.01 \\
  --method grouped-sparse --ordering plas --storage-layout auto \\
  --drop-fraction 0.05 --batch-tracks 128 --threads 1 \\
  --memory-mib 2048 --work-mib 256 --cpu-seconds 900

python fit_trajectories.py decode subset.trc -o reconstructed.npy \\
  --threads 1 --memory-mib 2048 --work-mib 256</pre>
<p>These CLI limits bound the process; a million-track file is processed through bounded independent batches. This new experiment evaluates the frozen clips and synthetic cases listed above, and does not claim a fresh million-track throughput result for the grouped pipeline.</p>
<p>Regenerate this report from the repository without rerunning compression:</p>
<pre>python scripts/build_grouped_report.py \\
  --evidence-dir docs/trajectory-grouped-benchmark \\
  --checkout . \\
  --output-dir outputs</pre>

<h2>10. Evidence and references</h2>
<p>{links}. Full per-clip raw values, timings, selected codecs and selected rigid models remain in those files. The figure and tables are regenerated from them without running any codec. Source data arrays are local and are not redistributed with this report.</p>
<p><b>Prepared manifest SHA-256:</b> <code>{manifest_hash}</code>. All three runs record identical codec and benchmark source hashes, and unchanged end-of-run codec hashes. The builder independently checks these hashes against the frozen checkout.</p>
<details><summary>Input evidence SHA-256 hashes</summary>{table(('Evidence file','SHA-256'),hash_rows)}</details>
<details><summary>Frozen codec SHA-256 hashes</summary>{table(('Source file','SHA-256'),[(html.escape(k),'<code>'+v+'</code>') for k,v in source_hashes.items()])}</details>
<p>PLAS inspiration: Wieland Morgenstern, Florian Barthel, Anna Hilsmann and Peter Eisert, <a href="https://arxiv.org/abs/2312.13299">Compact 3D Scene Representation via Self-Organizing Gaussian Grids</a> (2024 revision / ECCV 2024), and the <a href="https://github.com/fraunhoferhhi/PLAS">official Parallel Linear Assignment Sorting repository</a>. Their Gaussian-grid compression and training results are not used as evidence for trajectory compression gains here.</p>
</main></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_evidence = (
        ROOT / 'docs/trajectory-grouped-benchmark'
        if (ROOT / 'docs/trajectory-grouped-benchmark').is_dir()
        else ROOT / 'outputs/trajectory-grouped-benchmark'
    )
    default_checkout = (
        ROOT if (ROOT / 'trajectory_codec').is_dir() else ROOT / 'work/trajectory-grouped/checkout'
    )
    parser.add_argument('--evidence-dir', type=Path, default=default_evidence)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs')
    parser.add_argument('--checkout', type=Path, default=default_checkout)
    args = parser.parse_args()
    assert args.evidence_dir.is_dir(), 'final benchmark evidence directory is missing'
    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = ('synthetic.json', 'calibration.json', 'heldout.json', 'tests.json')
    input_hashes = {name: digest(args.evidence_dir / name) for name in names}
    reports, tests, count, source_hashes, manifest_hash = load_evidence(
        args.evidence_dir, args.checkout
    )
    data = aggregates(reports)
    source = ast.parse((args.checkout / 'trajectory_codec/rigid_groups.py').read_text())
    caps = [
        ast.literal_eval(node.value)
        for node in source.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == '_MAX_MODEL_TRIALS'
            for target in node.targets
        )
    ]
    assert caps == [21], 'report bound requires final invariant-proposal implementation'
    assert (
        'bounded-distance-cliques'
        in (args.checkout / 'trajectory_codec/rigid_groups.py').read_text()
    )
    stem = args.output_dir / 'trajectory-grouped-comparison'
    make_figure(data, stem)
    csv_rows = []
    for phase, groups in data.items():
        for key, labels in groups.items():
            for label, values in labels.items():
                csv_rows.append(dict(phase=phase, dataset_or_case=key, label=label, **values))
    csv_path = args.output_dir / 'trajectory-grouped-aggregates.csv'
    with csv_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    report_path = args.output_dir / 'trajectory-grouped-improvement-report.html'
    skipped = tests.get('skipped', sum(p.get('skipped', 0) for p in tests.get('phases', [])))
    report_path.write_text(
        make_html(
            data,
            reports,
            count,
            skipped,
            stem.with_suffix('.png'),
            input_hashes,
            source_hashes,
            manifest_hash,
            caps[0],
        )
    )
    assert input_hashes == {
        name: digest(args.evidence_dir / name) for name in names
    }, 'evidence changed while rendering'
    provenance = dict(
        schema=1,
        input_sha256=input_hashes,
        source_sha256=source_hashes,
        prepared_manifest_sha256=manifest_hash,
        tests=count,
        aggregates=data,
        generated_files={
            path.name: digest(path)
            for path in (stem.with_suffix('.png'), stem.with_suffix('.svg'), csv_path, report_path)
        },
        rendering_limits=dict(
            cpu_affinity=sorted(os.sched_getaffinity(0))
            if hasattr(os, 'sched_getaffinity')
            else None,
            blas_threads=1,
            address_space_bytes=1 << 30,
            cpu_seconds=60,
        ),
        method_notes=dict(
            plas='bounded CPU heuristic, not upstream PLAS',
            coverage_error_scope='retained-original-samples',
            holdout='previous frozen holdout re-evaluation, not newly unseen data',
        ),
    )
    (args.output_dir / 'trajectory-grouped-improvement-report.provenance.json').write_text(
        json.dumps(provenance, indent=2, allow_nan=False) + '\n'
    )
    print(
        json.dumps(
            dict(
                report=str(report_path),
                figure=str(stem.with_suffix('.png')),
                tests=count,
                strict_rows=sum(
                    r['label'] != 'drop5-plas' for p in reports.values() for r in p['rows']
                ),
            )
        )
    )


if __name__ == '__main__':
    main()
