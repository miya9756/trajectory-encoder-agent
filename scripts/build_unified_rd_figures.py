#!/usr/bin/env python3
"""Publish architecture and measured-point comparison figures, without fitting."""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal


def setup(output):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'
    os.environ['MPLCONFIGDIR'] = str(output / 'mpl-cache')
    os.environ['XDG_CACHE_HOME'] = str(output / 'mpl-cache')
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(90)
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            'font.family': 'DejaVu Sans',
            'font.size': 10,
            'svg.fonttype': 'none',
            'svg.hashsalt': 'trajectory-unified-architecture-rd-v1',
            'axes.spines.top': False,
            'axes.spines.right': False,
            'savefig.facecolor': 'white',
        }
    )
    return plt


def architecture(plt, output):
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set(xlim=(0, 16), ylim=(0, 9))
    ax.axis('off')
    ink = '#203b50'
    blue = '#126da4'
    teal = '#227e73'

    def box(x, y, w, h, title, body, face='#f0f5f8', edge='#c4d3dc', size=10):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle='round,pad=0.04,rounding_size=0.07',
                facecolor=face,
                edgecolor=edge,
                linewidth=1.2,
            )
        )
        ax.text(
            x + w / 2,
            y + h - 0.18,
            title,
            ha='center',
            va='top',
            fontsize=size + 1,
            fontweight='semibold',
            color=ink,
        )
        ax.text(
            x + w / 2,
            y + h - 0.54,
            body,
            ha='center',
            va='top',
            fontsize=size,
            color='#405b6d',
            linespacing=1.45,
        )

    def arrow(a, b, *, color=ink, dash=False):
        ax.add_patch(
            FancyArrowPatch(
                a,
                b,
                arrowstyle='-|>',
                mutation_scale=13,
                linewidth=1.3,
                color=color,
                linestyle='--' if dash else '-',
            )
        )

    ax.text(
        0.15,
        8.83,
        'Trajectory compression: current product architecture',
        fontsize=21,
        fontweight='bold',
        color=ink,
        va='top',
    )
    ax.text(
        0.15,
        8.38,
        'One declared observation contract, finite measured choices, and source-free reconstruction.',
        fontsize=12,
        color='#536b7c',
        va='top',
    )
    ax.text(
        0.15,
        7.86,
        'ENCODE / SELECT   ·   trajectory_agent',
        fontsize=11,
        fontweight='semibold',
        color=blue,
    )
    y, h = 6.12, 1.38
    boxes = [
        (
            0.15,
            2.05,
            'Request',
            'Positions, clock, mask\nIDs / labels / topology\nError / resource budget',
        ),
        (
            2.65,
            2.1,
            'Compatible plan',
            'Scope / policy\nRequired dependencies\nFinite candidate list',
        ),
        (5.2, 2.05, 'Bounded execution', 'Native / authored / video\nBounded codec calls'),
        (
            7.7,
            2.1,
            'Complete candidate',
            'Identity framing\nFresh decode + audit\nFull archive byte count',
        ),
        (10.25, 2.05, 'Selection', 'Smallest passing archive\nRecord choice and effort'),
    ]
    for x, w, t, b in boxes:
        box(x, y, w, h, t, b, size=11)
    for (x, w, _, _), (nx, _, _, _) in zip(boxes, boxes[1:]):
        arrow((x + w, y + h / 2), (nx - 0.06, y + h / 2), color=blue)
    # The codec layer owns representations and both directions of transport.
    ax.text(
        0.15,
        5.69,
        'REPRESENTATIONS AND TRANSPORT   ·   trajectory_codec',
        fontsize=11,
        fontweight='semibold',
        color=teal,
    )
    box(
        0.15,
        4.19,
        3.15,
        1.15,
        'Native representations',
        'Temporal knots / polynomials\nDeltas, groups and spatial models',
        face='#edf6f3',
        edge='#b9d7cf',
        size=10,
    )
    box(
        3.65,
        4.19,
        3.15,
        1.15,
        'Author compositions',
        'Ordering + predictor + residual coder\nPinned MDZ / HRTC / other engines',
        face='#edf6f3',
        edge='#b9d7cf',
        size=10,
    )
    box(
        7.15,
        4.19,
        3.15,
        1.15,
        'Optional PLAS + HEVC',
        'Explicit CUDA sorting + video profile\nGeometry quantization stays separate',
        face='#edf6f3',
        edge='#b9d7cf',
        size=10,
    )
    box(
        10.65,
        4.19,
        1.65,
        1.15,
        'Archive',
        'Versioned kind\nFull side information\nIdentity / integrity',
        face='#fff4df',
        edge='#d6bd8c',
        size=9,
    )
    arrow((11.27, 6.1), (11.47, 5.38), color=blue)
    ax.text(
        0.15,
        3.76,
        'DECODE   ·   fixed route registry + public archive facade',
        fontsize=11,
        fontweight='semibold',
        color=blue,
    )
    box(
        0.15,
        2.17,
        3.15,
        1.22,
        'Typed reconstruction',
        'Positions + exact clock / identities\nDeclared point or mesh record',
        size=10,
    )
    box(
        3.65,
        2.17,
        3.15,
        1.22,
        'Bounded decoder',
        'Reverse transport and representation\nNo source arrays, sorting or refitting',
        size=10,
    )
    box(
        7.15,
        2.17,
        3.15,
        1.22,
        'Registered dispatch',
        'Magic / schema / whitelisted kind\nTrusted dependencies from caller',
        size=10,
    )
    arrow((7.13, 2.78), (6.86, 2.78))
    arrow((3.63, 2.78), (3.36, 2.78))
    arrow((11.47, 4.15), (11.47, 3.02))
    arrow((11.47, 3.02), (10.35, 3.02))
    ax.text(
        10.67,
        2.54,
        'Streams, indexed sequences\nand browser previews retain\nseparate framing / entry points.',
        fontsize=9,
        color='#536b7c',
        va='top',
    )
    box(
        0.15,
        0.38,
        12.15,
        1.22,
        'Shared contracts and runtime  ·  trajectory_common',
        'Observation and trial contracts  •  capability / policy metadata  •  fixed decoder routes\nBounded recursive source inventory  •  immutable protocol binding  •  workspace, process and disk limits',
        face='#e8edf3',
        edge='#bbc9d6',
        size=10,
    )
    # Benchmarks call product APIs; they do not own production implementations.
    ax.add_patch(
        FancyBboxPatch(
            (12.8, 0.38),
            3.05,
            7.12,
            boxstyle='round,pad=0.04,rounding_size=.07',
            facecolor='#f4f4f4',
            edgecolor='#aab7bf',
            linestyle='--',
            linewidth=1.2,
        )
    )
    ax.text(
        14.32, 7.3, 'BENCHMARKS', ha='center', va='top', fontsize=12, fontweight='bold', color=ink
    )
    ax.text(
        14.32,
        6.85,
        'Study policy and evidence\nremain outside product code',
        ha='center',
        va='top',
        fontsize=10,
        color='#536b7c',
        linespacing=1.5,
    )
    box(
        13.02,
        5.05,
        2.6,
        1.14,
        'Frozen study',
        'Same inputs + bounds\nSource / binary / protocol hashes',
        face='white',
        size=9,
    )
    box(
        13.02,
        3.18,
        2.6,
        1.14,
        'Public API cases',
        'Bounded encode / adapt + decode\nFull observations and source audits',
        face='white',
        size=9,
    )
    box(
        13.02,
        1.22,
        2.6,
        1.14,
        'Measured artifacts',
        'Complete rates + actual errors\nStraight lines join tested settings',
        face='white',
        size=9,
    )
    arrow((14.32, 5.02), (14.32, 4.37), dash=True)
    arrow((14.32, 3.15), (14.32, 2.4), dash=True)
    arrow((12.78, 6.8), (12.35, 6.8), dash=True, color='#728b99')
    ax.text(
        0.15,
        0.04,
        'Source-free decoding validates the archive; only an encoder-side audit with the original data certifies source distortion.',
        fontsize=9,
        color='#536b7c',
        va='bottom',
    )
    fig.subplots_adjust(left=0.015, right=0.995, bottom=0.02, top=0.995)
    for ext in ('png', 'svg', 'pdf'):
        meta = (
            {'Date': None}
            if ext == 'svg'
            else {'CreationDate': None, 'ModDate': None}
            if ext == 'pdf'
            else None
        )
        path = output / f'architecture-overview.{ext}'
        fig.savefig(path, dpi=200, metadata=meta)
        if ext == 'svg':
            path.write_text(
                '\n'.join(line.rstrip() for line in path.read_text().splitlines()) + '\n'
            )
    plt.close(fig)


STYLES = {
    'selector': ('★ Current selector', '#126da4', '*', 2.5),
    'native-temporal': ('Native temporal · GrowFields', '#237f81', 'P', 1.3),
    'mdz': ('MDZ', '#16965e', 'o', 1.3),
    'hrtc': ('HRTC', '#d44577', 'D', 1.3),
    'pfpl': ('PFPL', '#c29924', 'v', 1.1),
    'sperr': ('SPERR', '#5f69aa', '^', 1.1),
    'mixpiece': ('Mix-Piece', '#8f6251', '>', 1.1),
    'hevc8-gray': ('8-bit geometry + HEVC · gray', '#db7600', 'o', 1.5),
    'hevc8-rgb': ('8-bit geometry + HEVC · RGB', '#8551b0', 's', 1.5),
    'hevc12-lossless': ('12-bit geometry + lossless HEVC', '#526472', 'd', 0.0),
    'hevc-byteplanes-v4': ('Byte planes + lossless HEVC · v4', '#273746', '^', 0.0),
}


def validate_summary(path):
    if not path.is_file() or path.stat().st_size > 16 << 20:
        raise ValueError('Bounded completed RD summary required')
    a = json.loads(path.read_bytes())
    if (
        a.get('schema') != 'unified-field-rd-v1'
        or a.get('complete_cases') != 1021
        or a.get('complete_points') != 201
        or len(a['points']) != 201
    ):
        raise ValueError('Require all1021 cases and201 complete points')
    for p in a['points']:
        if (
            not p['complete']
            or not p['full_coverage']
            or not p['passes_own_caps']
            or p['fields'] != {'growfields': 1, 'cloth': 6, 'dt4d': 6}[p['dataset']]
        ):
            raise ValueError('Every plotted point requires all original fields')
        for key in ('rate_bits_per_observed_XYZ', 'rms_percent_D0', 'max_error_percent_D0'):
            import math

            if not isinstance(p[key], (float, int)) or not math.isfinite(p[key]) or p[key] < 0:
                raise ValueError('Finite measured values required')
    return a


def comparisons(plt, summary, output):
    from matplotlib.lines import Line2D

    corpora = ('growfields', 'cloth', 'dt4d')
    names = dict(
        growfields='GrowFields · 1 complete bake',
        cloth='Cloth · 6 complete fields',
        dt4d='DeformingThings4D · 6 complete fields',
    )
    seen = {p['series'] for p in summary['points']}
    handles = [
        Line2D(
            [],
            [],
            color='#aebbc4',
            marker='.',
            markersize=5,
            lw=0.9,
            label='Other retained predictor / native policies',
        )
    ]
    for name, (label, color, marker, width) in STYLES.items():
        if name in seen:
            handles.append(
                Line2D(
                    [],
                    [],
                    color=color,
                    marker=marker,
                    markersize=10 if name == 'selector' else 6,
                    lw=width,
                    label=label,
                )
            )
    handles.append(
        Line2D(
            [], [], color='#526472', marker='x', lw=0, label='Native8 above earlier max-error caps'
        )
    )
    for key, label, stem in (
        (
            'rms_percent_D0',
            'Observation-weighted RMS (% initial-frame diagonal)',
            'rd-unified-overview',
        ),
        (
            'max_error_percent_D0',
            'Worst Euclidean error (% initial-frame diagonal)',
            'rd-max-error-overview',
        ),
    ):
        fig, axes = plt.subplots(1, 3, figsize=(16, 6.6))
        for ax, dataset in zip(axes, corpora):
            points = [p for p in summary['points'] if p['dataset'] == dataset]
            series = sorted(
                {p['series'] for p in points}, key=lambda q: (q in STYLES, q == 'selector', q)
            )
            for name in series:
                rows = sorted([p for p in points if p['series'] == name], key=lambda q: q[key])
                text, color, marker, width = STYLES.get(name, (name, '#aebbc4', '.', 0.8))
                major = name in STYLES
                ax.plot(
                    [p[key] for p in rows],
                    [p['rate_bits_per_observed_XYZ'] for p in rows],
                    color=color,
                    lw=width,
                    alpha=1 if major else 0.65,
                    zorder=5 if name == 'selector' else 3 if major else 1,
                )
                for point in rows:
                    x, y = point[key], point['rate_bits_per_observed_XYZ']
                    mark = (
                        'x'
                        if point['native8'] and not point['passes_original_maximum_caps']
                        else marker
                    )
                    ax.scatter(
                        [x],
                        [y],
                        marker=mark,
                        s=155 if name == 'selector' else 43 if major else 15,
                        color=color,
                        edgecolors='white' if name == 'selector' else None,
                        linewidths=0.6 if name == 'selector' else 1.0,
                        zorder=7 if name == 'selector' else 4 if major else 2,
                    )
                    on_hull = (
                        point['on_combined_rms_hull']
                        if key == 'rms_percent_D0'
                        else point['on_combined_max_error_hull']
                    )
                    if point['native8'] and on_hull:
                        ax.scatter(
                            [x],
                            [y],
                            marker='o',
                            s=100,
                            facecolors='none',
                            edgecolors='#243b55',
                            linewidths=1,
                            zorder=8,
                        )
            vals = [p[key] for p in points]
            positive = [v for v in vals if v > 0]
            ax.set_xscale('symlog', linthresh=min(positive) / 4) if any(
                x == 0 for x in vals
            ) else ax.set_xscale('log')
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.18)
            ax.set_axisbelow(True)
            ax.set_xlabel(label, fontsize=10)
            ax.set_title(names[dataset], fontsize=12, fontweight='semibold')
            if key == 'max_error_percent_D0':
                d0 = points[0]['field_archives'][0]['initial_bbox_diagonal']
                oldcap = 200 / d0 if dataset == 'growfields' else 0.1
                ax.axvline(oldcap, color='#72828c', lw=1, ls=':', zorder=1)
                ax.text(
                    oldcap,
                    0.96,
                    ' earlier max cap',
                    rotation=90,
                    va='top',
                    ha='right',
                    fontsize=8,
                    color='#657985',
                    transform=ax.get_xaxis_transform(),
                )
        axes[0].set_ylabel('Complete bits / observed XYZ', fontsize=11)
        title = (
            'Unified rate-RMS comparison'
            if key == 'rms_percent_D0'
            else 'Unified rate-maximum-error comparison'
        )
        fig.suptitle(
            title + ' · same original fields and full coverage',
            fontsize=18,
            fontweight='semibold',
            y=0.995,
        )
        ring = Line2D(
            [],
            [],
            color='#243b55',
            marker='o',
            markerfacecolor='none',
            markersize=9,
            lw=0,
            label='Native8 on rate-RMS hull'
            if key == 'rms_percent_D0'
            else 'Native8 on rate-max-error hull',
        )
        fig.legend(
            handles=handles + [ring],
            loc='upper center',
            bbox_to_anchor=(0.5, 0.94),
            ncol=4,
            frameon=False,
            fontsize=8.4,
            columnspacing=1.6,
            labelspacing=0.9,
        )
        fig.text(
            0.015,
            0.025,
            'Straight segments join measured settings only; no smoothing, fitted archives or ideal-mixture interpolation. Hull rings use linear error coordinates; axes are logarithmic.\n'
            'Normalize each field by its own initial diagonal: RMS is observation weighted; maximum error is the worst field. ★ Fresh selector: 13 ceilings.\n'
            'Retained references preserve geometry; identity framing is charged. The v4 byte-plane control is fresh. Native8 error tails appear in the maximum-error panel.',
            fontsize=8.5,
            color='#485f70',
        )
        fig.tight_layout(rect=(0, 0.15, 1, 0.745), w_pad=2.6)
        for ext in ('png', 'svg', 'pdf'):
            meta = (
                {'Date': None}
                if ext == 'svg'
                else {'CreationDate': None, 'ModDate': None}
                if ext == 'pdf'
                else None
            )
            path = output / f'{stem}.{ext}'
            fig.savefig(path, dpi=220, metadata=meta)
            if ext == 'svg':
                path.write_text(
                    '\n'.join(line.rstrip() for line in path.read_text().splitlines()) + '\n'
                )
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--architecture-only', action='store_true')
    p.add_argument('--summary', type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    plt = setup(a.output)
    architecture(plt, a.output)
    if not a.architecture_only:
        if a.summary is None:
            p.error('--summary is required unless --architecture-only')
        summary = validate_summary(a.summary)
        comparisons(plt, summary, a.output)
    files = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(a.output.iterdir())
        if f.suffix in ('.png', '.svg', '.pdf')
    }
    manifest = dict(
        schema=1,
        metadata_only=True,
        producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        summary_sha256=hashlib.sha256(a.summary.read_bytes()).hexdigest() if a.summary else None,
        outputs=files,
        connector_rule='Straight segments between measured vertices; no smoothing/interpolated mixture curves',
    )
    (a.output / 'figure-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(output=str(a.output), architecture=True, files=len(files))))


if __name__ == '__main__':
    main()
