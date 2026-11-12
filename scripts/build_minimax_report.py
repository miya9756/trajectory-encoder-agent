#!/usr/bin/env python3
"""Rebuild LP proposal tables/plots from bounded saved metadata, without fits."""

from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import zipfile

PROFILES = ('ls-dp', 'scan-lp', 'incumbent-lp')
LABELS = ('LS DP', 'LP scan', 'LP guided')
RATIOS = (0.0001, 0.0005, 0.001)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    if path.stat().st_size > 32 << 20:
        raise ValueError('Metadata exceeds cap')
    with gzip.open(path, 'rb') if path.suffix == '.gz' else path.open('rb') as f:
        raw = f.read((64 << 20) + 1)
    if len(raw) > 64 << 20:
        raise ValueError('Decompressed metadata exceeds cap')
    return json.loads(raw)


def validate(r, source):
    p = r['protocol']
    samples = {s['id']: s for s in p['samples']}
    if (
        r['status'] != 'complete'
        or len(samples) != 6
        or len(r['rows']) != 54
        or len(r['groups']) != 72
        or not r['source_unchanged']
        or not r['evidence_unchanged']
        or p['profiles'] != list(PROFILES)
        or p['ratios'] != list(RATIOS)
    ):
        raise ValueError('Need complete unchanged 18-point /54-row /72-worker study')
    encoded = json.dumps(p, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest() != r['protocol_sha256']:
        raise ValueError('Protocol hash differs')
    expected = {(s, e, m) for s in samples for e in RATIOS for m in PROFILES}
    if {(a['sample_id'], a['epsilon_ratio'], a['profile']) for a in r['rows']} != expected:
        raise ValueError('Repeated/missing/out-of-scope policy rows')
    groups = {(g['sample_id'], g['epsilon_ratio'], g['profile']) for g in r['groups']}
    if groups != {(s, e, m) for s in samples for e in RATIOS for m in (*PROFILES, None)}:
        raise ValueError('Repeated/missing worker groups')
    if digest(source) != p['measured_source_zip_sha256']:
        raise ValueError('Source ZIP differs')
    with zipfile.ZipFile(source) as z:
        infos = z.infolist()
        if (
            len(infos) != len(p['source_sha256'])
            or {i.filename for i in infos} != set(p['source_sha256'])
            or sum(i.file_size for i in infos) > 8 << 20
        ):
            raise ValueError('Source inventory differs')
        for i in infos:
            if hashlib.sha256(z.read(i)).hexdigest() != p['source_sha256'][i.filename]:
                raise ValueError('Measured source entry differs')
    for row in r['rows']:
        if (
            row['epsilon']
            != row['epsilon_ratio'] * samples[row['sample_id']]['initial_bbox_diagonal']
        ):
            raise ValueError('Error ceiling differs')
        if row['status'] != 'pass':
            if row['complete_bytes'] is not None:
                raise ValueError('Failed row has winning bytes')
            continue
        a, b = row['encoding'], row['decoding']
        m = a['metrics']
        q = row['independent_audit']
        if (
            not row['source_loaded_after_all_decode_timers']
            or not row['full_coverage']
            or a['archive_sha256'] != b['archive_sha256']
            or a['encode_decoded_sha256'] != b['decoded_sha256']
            or row['complete_bytes'] != a['complete_bytes']
            or row['complete_bytes'] != b['complete_bytes']
            or not q['audit_passed']
            or not q['full_coverage']
            or q['max_error'] > row['epsilon']
            or len(b['decode_repetitions']) != 3
            or m['raw_proposal']['additive_arc_bytes'] > m['baseline']['additive_arc_bytes']
            or row['complete_bytes']
            != min(m['baseline']['complete_bytes'], m['raw_proposal']['complete_bytes'])
        ):
            raise ValueError('Accepted row lacks matching decoded/packet/LS union evidence')
    return samples


def summarize(r, samples):
    output = []
    for profile, label in zip(PROFILES, LABELS):
        for ratio in RATIOS:
            rows = [a for a in r['rows'] if a['profile'] == profile and a['epsilon_ratio'] == ratio]
            passed = [a for a in rows if a['status'] == 'pass']
            s = dict(
                profile=profile, label=label, epsilon_ratio=ratio, passed=len(passed), expected=6
            )
            s['complete'] = len(passed) == 6
            if not s['complete']:
                output.append(s)
                continue
            metrics = [a['encoding']['metrics'] for a in rows]
            lp = [m['lp'] for m in metrics if m.get('lp')]
            s.update(
                complete_bytes=sum(a['complete_bytes'] for a in rows),
                raw_proposal_bytes=sum(m['raw_proposal']['complete_bytes'] for m in metrics),
                baseline_bytes=sum(m['baseline']['complete_bytes'] for m in metrics),
                additive_arc_bytes=sum(m['additive_arc_bytes'] for m in metrics),
                baseline_additive_arc_bytes=sum(
                    m['baseline']['additive_arc_bytes'] for m in metrics
                ),
                segments=sum(m['segments'] for m in metrics),
                controls=sum(m['stored_control_vectors'] for m in metrics),
                verified_encode_seconds=sum(a['verified_encode_seconds'] for a in rows),
                decode_seconds=sum(a['decode_seconds']['median'] for a in rows),
                rms_over_D0=math.sqrt(
                    sum(
                        (
                            a['independent_audit']['rms_error']
                            / samples[a['sample_id']]['initial_bbox_diagonal']
                        )
                        ** 2
                        for a in rows
                    )
                    / 6
                ),
                lp_trials=sum(x['trials'] for x in lp),
                lp_calls=sum(x['calls'] for x in lp),
                lp_accepted=sum(x['accepted'] for x in lp),
                skipped_low_cost_runs=sum(x.get('skipped_low_cost_runs', 0) for x in lp),
                truncated_cases=sum(bool(x['truncated']) for x in lp),
                improved_cases=sum(m['selected'] == 'proposal' for m in metrics),
                raw_entropy_regressions=sum(
                    m['raw_proposal']['complete_bytes'] > m['baseline']['complete_bytes']
                    for m in metrics
                ),
            )
            s['savings_percent'] = 100 * (1 - s['complete_bytes'] / s['baseline_bytes'])
            output.append(s)
    return output


def figures(summary, out):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            'font.size': 9,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'svg.fonttype': 'none',
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.2))
    for p, label, color, style in zip(
        PROFILES, LABELS, ('#59636d', '#b46c2d', '#14745d'), ('-', '--', ':')
    ):
        rows = [r for r in summary if r['profile'] == p and r['complete']]
        if not rows:
            continue
        x = [r['epsilon_ratio'] * 100 for r in rows]
        axes[0].plot(
            x,
            [r['complete_bytes'] / 1024 for r in rows],
            marker='o',
            ls=style,
            label=label,
            color=color,
            ms=4,
        )
        axes[1].plot(
            x, [r['savings_percent'] for r in rows], marker='o', ls=style, color=color, ms=4
        )
        axes[2].plot(
            x, [r['verified_encode_seconds'] for r in rows], marker='o', ls=style, color=color, ms=4
        )
    axes[0].set(title='Complete storage', ylabel='Six packets (KiB)')
    axes[1].set(title='Gain over LS', ylabel='Complete-byte saving (%)')
    axes[2].set(title='Verified encoding cost', ylabel='Six searches (seconds)', yscale='log')
    for a in axes:
        a.set_xlabel('Error ceiling (% of D0)', fontsize=8)
        a.grid(alpha=0.2)
        a.tick_params(labelsize=8)
        a.title.set_size(9)
        a.yaxis.label.set_size(8)
    fig.tight_layout(rect=(0, 0.13, 1, 1), pad=0.7, w_pad=0.8)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc='lower center',
        bbox_to_anchor=(0.5, 0.005),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    fig.savefig(out / 'comparison.png', dpi=150, bbox_inches='tight')
    fig.savefig(out / 'comparison.svg', bbox_inches='tight')
    plt.close(fig)
    svg = out / 'comparison.svg'
    svg.write_text('\n'.join(s.rstrip() for s in svg.read_text().splitlines()) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--measured-source', type=Path)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    r = read(a.report)
    source = a.measured_source or a.report.parent / 'measured-source.zip'
    samples = validate(r, source)
    s = summarize(r, samples)
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    table = [
        '| Ceiling / D0 | Policy | Complete B | Saved | Controls | E (s) | D (ms) | LP calls | Accepted proposals |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for e in RATIOS:
        for row in s:
            if row['epsilon_ratio'] != e:
                continue
            if not row['complete']:
                table.append(
                    f"| {e:g} | {row['label']} | {row['passed']}/6 eligible | - | - | - | - | - | - |"
                )
                continue
            table.append(
                f"| {e:g} | {row['label']} | {row['complete_bytes']:,} | {row['savings_percent']:.2f}% | {row['controls']:,} | {row['verified_encode_seconds']:.3f} | {1000*row['decode_seconds']:.2f} | {row['lp_calls']:,} | {row['lp_accepted']:,} |"
            )
    (out / 'table.md').write_text('\n'.join(table) + '\n')
    facts = dict(
        passed=sum(x['status'] == 'pass' for x in r['rows']),
        expected=54,
        points=18,
        workers=72,
        elapsed_seconds=r['elapsed_seconds'],
        summary=s,
        peak_individual_process_rss_mib=max(
            g['resources']['max_individual_process_rss_mib']
            for g in r['groups']
            if g.get('resources', {}).get('max_individual_process_rss_mib') is not None
        ),
    )
    (out / 'summary.json').write_text(json.dumps(facts, indent=2, sort_keys=True) + '\n')
    figures(s, out)
    (out / 'build.json').write_text(
        json.dumps(
            dict(
                builder_sha256=digest(Path(__file__)),
                input_sha256=digest(a.report),
                measured_source_sha256=digest(source),
                codecs_run=False,
                source_arrays_loaded=False,
            ),
            indent=2,
            sort_keys=True,
        )
        + '\n'
    )


if __name__ == '__main__':
    main()
