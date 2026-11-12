#!/usr/bin/env python3
"""Compare frozen performance-round evidence without executing any codec.

The unified reporter owns raw-phase certification, aggregation and portable
evidence packaging. This adds before/after identity checks and a reuse ablation.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'performance_unified_reporter', ROOT / 'scripts/build_unified_report.py'
)
U = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(U)
LABELS = dict(U.LABELS, **{'native-auto': 'Native temporal, auto packing'})
SHORT = dict(
    U.SHORT,
    **{
        'native-auto': 'Native auto',
        'native-bitplanes': 'Native bitplanes',
        'mdz-combined': 'Morton+lattice/MDZ',
    },
)
SELECTOR = 'selector-four'
ABLATION = 'selector-no-reuse'
MAX_COMPACT_BYTES = 12 << 10
COUNTERS = (
    'source_position_audits',
    'normal_diagnostic_audits',
    'order_executions',
    'order_cache_hits',
    'topology_executions',
    'topology_cache_hits',
    'payload_builds',
    'author_encode_streams',
    'cache_reservation_fallbacks',
)


def case_key(row, method=None):
    return (method or row['method'], row['sample_id'], row['epsilon_ratio'])


def lookup(report):
    result = {}
    for row in report['rows']:
        key = case_key(row)
        if key in result:
            raise ValueError('Duplicate comparison case')
        result[key] = row
    return result


def compare_protocols(before, after, *, ablation=False):
    """Profiles, originals, host and budgets are matched; source may improve."""
    U.validate(before)
    U.validate(after)
    a, b = before['protocol'], after['protocol']
    for field in (
        'samples',
        'ratios',
        'repeats',
        'data_manifest_sha256',
        'methods_config_sha256',
        'hardware',
        'limits',
        'normalization',
        'observation_contract',
        'byte_scope',
        'timing_contract',
    ):
        if a.get(field) != b.get(field):
            raise ValueError('Comparison changed frozen ' + field)
    if ablation:
        expected = dict(a['methods'][SELECTOR])
        expected['options'] = dict(expected.get('options', {}), reuse_work=False)
        if b['methods'] != {ABLATION: expected}:
            raise ValueError('Reuse ablation changed more than its declared reuse option')
        if a['authors'].get('mdz') != b['authors'].get('mdz'):
            raise ValueError('Reuse ablation changed the authored MDZ decoder')
        if a.get('source_sha256') != b.get('source_sha256'):
            raise ValueError('Reuse ablation must use the exact primary numerical source')
    elif a['methods'] != b['methods'] or a['authors'] != b['authors']:
        raise ValueError('Before/after comparison changed profiles or decoder dependencies')


def identity_pairs(before, after, *, ablation=False):
    old = lookup(before)
    result = []
    for row in after['rows']:
        method = SELECTOR if ablation else row['method']
        key = case_key(row, method)
        if key not in old:
            raise ValueError('Missing matched before case')
        earlier = old[key]
        complete = earlier['status'] == row['status'] == 'pass'
        first_old = earlier.get('encode_repetitions', [{}])[0]
        first_new = row.get('encode_repetitions', [{}])[0]
        result.append(
            dict(
                method=method,
                sample_id=row['sample_id'],
                epsilon_ratio=row['epsilon_ratio'],
                comparison_complete=complete,
                complete_bytes_equal=complete
                and earlier['complete_bytes'] == row['complete_bytes'],
                archive_sha256_equal=complete
                and earlier.get('archive_sha256') == row.get('archive_sha256'),
                decoded_sha256_equal=complete
                and earlier.get('warmup_decoded_sha256') == row.get('warmup_decoded_sha256'),
                every_repetition_packet_identical=complete
                and all(
                    value.get('archive_sha256') == first_old.get('archive_sha256')
                    for value in earlier.get('encode_repetitions', [])
                    + row.get('encode_repetitions', [])
                ),
                decoded_sha256_before=earlier.get('warmup_decoded_sha256'),
                decoded_sha256_after=row.get('warmup_decoded_sha256'),
                archive_sha256_before=first_old.get('archive_sha256'),
                archive_sha256_after=first_new.get('archive_sha256'),
            )
        )
    expected = sum(1 for row in before['rows'] if not ablation or row['method'] == SELECTOR)
    if len(result) != expected:
        raise ValueError('Before/after comparison lacks the complete matched case set')
    return result


def counters(rows):
    """Counters are from the first timed API call, not all three repetitions."""
    values = [row.get('metrics', {}).get('execution_counters') for row in rows]
    present = bool(values) and all(isinstance(value, dict) for value in values)
    result = dict(
        scope='First timed public API call per clip; outer benchmark acceptance audit is additional',
        clips=len(rows),
        available=present,
    )
    for key in COUNTERS:
        numbers = [value.get(key) for value in values] if present else []
        result[key] = (
            sum(numbers) if numbers and all(type(n) is int and n >= 0 for n in numbers) else None
        )
    numbers = [value.get('cache_peak_bytes') for value in values] if present else []
    result['maximum_request_cache_peak_bytes'] = (
        max(numbers) if numbers and all(type(n) is int and n >= 0 for n in numbers) else None
    )
    result['per_clip'] = (
        [dict(sample_id=row['sample_id'], counters=value) for row, value in zip(rows, values)]
        if present
        else []
    )
    return result


def compare_groups(before, after, pairs, *, ablation=False):
    left = {(a['method'], a['epsilon_ratio']): a for a in U.aggregate(before)}
    groups = U.aggregate(after)
    result = []
    for a in groups:
        method = SELECTOR if ablation else a['method']
        b = left.get((method, a['epsilon_ratio']))
        if b is None:
            raise ValueError('Missing matched pooled method/bound')
        complete = a['comparison_complete'] and b['comparison_complete']
        group = [
            p for p in pairs if p['method'] == method and p['epsilon_ratio'] == a['epsilon_ratio']
        ]

        def change(field):
            x, y = b.get(field), a.get(field)
            return (
                dict(
                    before=x,
                    after=y,
                    speedup=x['median'] / y['median'],
                    reduction_percent=100 * (1 - y['median'] / x['median']),
                )
                if complete and x and y
                else None
            )

        result.append(
            dict(
                method=method,
                epsilon_ratio=a['epsilon_ratio'],
                comparison_complete=complete,
                complete_bytes_before=b['complete_bytes'],
                complete_bytes_after=a['complete_bytes'],
                rms_before_percent_D0=b['rms_percent_D0'],
                rms_after_percent_D0=a['rms_percent_D0'],
                max_over_epsilon_before=b['max_over_epsilon'],
                max_over_epsilon_after=a['max_over_epsilon'],
                verified_encode=change('verified_encode_seconds'),
                isolated_decode=change('decode_seconds'),
                matched_cases=len(group),
                exact_archive_cases=sum(p['archive_sha256_equal'] for p in group),
                exact_decoded_cases=sum(p['decoded_sha256_equal'] for p in group),
                size_equal_cases=sum(p['complete_bytes_equal'] for p in group),
                before_passing_clips=b['passing_clips'],
                after_passing_clips=a['passing_clips'],
                after_max_individual_process_rss_mib=a['max_individual_process_rss_mib'],
                after_total_trial_cpu_seconds=a['total_trial_cpu_seconds'],
                after_first_repetition_counters=counters(
                    [
                        r
                        for r in after['rows']
                        if r['method'] == a['method'] and r['epsilon_ratio'] == a['epsilon_ratio']
                    ]
                ),
            )
        )
    return result


def summarize(before, after, ablation):
    compare_protocols(before, after)
    compare_protocols(after, ablation, ablation=True)
    pairs = identity_pairs(before, after)
    reuse_pairs = identity_pairs(after, ablation, ablation=True)
    groups = compare_groups(before, after, pairs)
    # Orient the ablation as no reuse -> reuse. Its matched data and defaults are
    # identical, so this isolates request-local shared work within the new code.
    ablation_groups = U.aggregate(ablation)
    current = {(a['method'], a['epsilon_ratio']): a for a in U.aggregate(after)}
    reuse = []
    for off in ablation_groups:
        on = current[SELECTOR, off['epsilon_ratio']]
        complete = off['comparison_complete'] and on['comparison_complete']
        changed = lambda key: (
            dict(
                before=off[key],
                after=on[key],
                speedup=off[key]['median'] / on[key]['median'],
                reduction_percent=100 * (1 - on[key]['median'] / off[key]['median']),
            )
            if complete and off[key] and on[key]
            else None
        )
        group = [p for p in reuse_pairs if p['epsilon_ratio'] == off['epsilon_ratio']]
        reuse.append(
            dict(
                method=SELECTOR,
                epsilon_ratio=off['epsilon_ratio'],
                comparison_complete=complete,
                complete_bytes_without_reuse=off['complete_bytes'],
                complete_bytes_with_reuse=on['complete_bytes'],
                verified_encode=changed('verified_encode_seconds'),
                isolated_decode=changed('decode_seconds'),
                exact_archive_cases=sum(p['archive_sha256_equal'] for p in group),
                exact_decoded_cases=sum(p['decoded_sha256_equal'] for p in group),
                matched_cases=len(group),
                counters_without_reuse=counters(
                    [r for r in ablation['rows'] if r['epsilon_ratio'] == off['epsilon_ratio']]
                ),
                counters_with_reuse=counters(
                    [
                        r
                        for r in after['rows']
                        if r['method'] == SELECTOR and r['epsilon_ratio'] == off['epsilon_ratio']
                    ]
                ),
            )
        )
    old_source, new_source = (
        before['protocol'].get('source_sha256', {}),
        after['protocol'].get('source_sha256', {}),
    )
    changed_source = [
        dict(path=name, before_sha256=old_source.get(name), after_sha256=new_source.get(name))
        for name in sorted(set(old_source) | set(new_source))
        if old_source.get(name) != new_source.get(name)
    ]
    return dict(
        schema=1,
        groups=groups,
        reuse_ablation=reuse,
        identity_pairs=pairs,
        reuse_identity_pairs=reuse_pairs,
        source_delta=changed_source,
        methods=list(after['protocol']['methods']),
        ratios=after['protocol']['ratios'],
        baseline_cases=len(before['rows']),
        current_cases=len(after['rows']),
        ablation_cases=len(ablation['rows']),
        all_current_passed=all(r['status'] == 'pass' for r in after['rows']),
        all_ablation_passed=all(r['status'] == 'pass' for r in ablation['rows']),
        exact_archive_cases=sum(p['archive_sha256_equal'] for p in pairs),
        exact_decoded_cases=sum(p['decoded_sha256_equal'] for p in pairs),
        timing_statistic='Sum of per-clip medians; brackets sum per-clip minima/maxima; three local repetitions, not confidence intervals',
        timing_comparison_scope='Earlier saved same-host baseline versus new serial studies, not contemporaneous paired execution',
        scope=after['protocol'].get('scope'),
        hardware=after['protocol'].get('hardware'),
        limits=after['protocol'].get('limits'),
        source_report=U.summarize(after),
    )


def compact_summary(result):
    groups = []
    for row in result['groups']:
        if row['epsilon_ratio'] != 0.0005:
            continue
        groups.append(
            dict(
                method=row['method'],
                bytes_before=row['complete_bytes_before'],
                bytes_after=row['complete_bytes_after'],
                encode_before=row['verified_encode']['before']['median']
                if row['verified_encode']
                else None,
                encode_after=row['verified_encode']['after']['median']
                if row['verified_encode']
                else None,
                encode_speedup=row['verified_encode']['speedup']
                if row['verified_encode']
                else None,
                decode_before=row['isolated_decode']['before']['median']
                if row['isolated_decode']
                else None,
                decode_after=row['isolated_decode']['after']['median']
                if row['isolated_decode']
                else None,
                exact_archives=row['exact_archive_cases'],
                exact_decoded=row['exact_decoded_cases'],
            )
        )
    reuse = [
        dict(
            epsilon_ratio=r['epsilon_ratio'],
            encode_without_reuse=r['verified_encode']['before']['median']
            if r['verified_encode']
            else None,
            encode_with_reuse=r['verified_encode']['after']['median']
            if r['verified_encode']
            else None,
            speedup=r['verified_encode']['speedup'] if r['verified_encode'] else None,
        )
        for r in result['reuse_ablation']
    ]
    compact = dict(
        schema=1,
        scope=result['scope'],
        timing_scope=result['timing_comparison_scope'],
        current_cases=result['current_cases'],
        ablation_cases=result['ablation_cases'],
        exact_archive_cases=result['exact_archive_cases'],
        exact_decoded_cases=result['exact_decoded_cases'],
        middle_bound=groups,
        shared_work_ablation=reuse,
        details='summary.json',
        report='README.md',
    )
    if len(json.dumps(compact, sort_keys=True, indent=2).encode()) > MAX_COMPACT_BYTES:
        raise MemoryError('Performance discovery summary exceeds 12 KiB')
    return compact


def value(number, digits=3):
    return f'{number:.{digits}f}' if number is not None else '—'


def duration(item, side):
    if item is None:
        return '—'
    t = item[side]
    return f"{t['median']:.3f} [{t['minimum']:.3f}, {t['maximum']:.3f}]"


def table(groups):
    lines = [
        '| Method | MB before → after | Verified encode s before → after | Speedup | Decode s before → after | Exact packet / decoded cases |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in groups:
        enc, dec = row['verified_encode'], row['isolated_decode']
        old, new = row['complete_bytes_before'], row['complete_bytes_after']
        lines.append(
            f"| {LABELS.get(row['method'], row['method'])} | {value(old/1e6 if old else None)} → {value(new/1e6 if new else None)} | "
            f"{duration(enc, 'before')} → {duration(enc, 'after')} | {value(enc['speedup'] if enc else None, 2)}× | "
            f"{value(dec['before']['median'] if dec else None)} → {value(dec['after']['median'] if dec else None)} | "
            f"{row['exact_archive_cases']} / {row['exact_decoded_cases']} of {row['matched_cases']} |"
        )
    return '\n'.join(lines)


def markdown(result):
    middle_groups = [g for g in result['groups'] if g['epsilon_ratio'] == 0.0005]
    selector = next((g for g in middle_groups if g['method'] == SELECTOR), None)
    headline = []
    if selector and selector['verified_encode']:
        t = selector['verified_encode']
        size = (
            f"It retains the same {selector['complete_bytes_after']/1e6:.3f} MB pooled archive; "
            if selector['complete_bytes_before'] == selector['complete_bytes_after']
            else f"Its pooled archive changes from {selector['complete_bytes_before']/1e6:.3f} MB to {selector['complete_bytes_after']/1e6:.3f} MB; "
        )
        headline = [
            f"At the middle error ceiling, the complete four-way selector's verified encoding time changes from "
            f"**{t['before']['median']:.2f} s to {t['after']['median']:.2f} s ({t['speedup']:.2f}×)** across the six clips. "
            + size
            + f"{selector['exact_archive_cases']}/{selector['matched_cases']} first-packet and {selector['exact_decoded_cases']}/{selector['matched_cases']} "
            'complete decoded-array hashes match. These are same-host local observations with an earlier saved baseline.',
            '',
        ]
    lines = [
        '# Performance round: fewer fits and less repeated work',
        '',
        '![Same-data before/after encoding, decoding and work reuse](figures/performance.png)',
        '',
        *headline,
        f"The current primary run has **{result['current_cases']} complete cases**, with a separate **{result['ablation_cases']}-case** shared-work ablation. "
        'Both retain all original float32 vertices, all 240 frames, exact clocks and lossless static topology. '
        'The six clips and three error ceilings are unchanged; these are already-seen development workloads.',
        '',
        '[Self-contained HTML](report.html) · [full metadata](summary.json) · [evidence](evidence/manifest.json) · '
        '[implementation and proof](../../../cookbook/report.md#evidence) · [reproduction](../../../cookbook/report.md#evidence)',
        '',
        '## Middle maximum-error ceiling',
        '',
        '`epsilon = 0.0005 × D0`, using each complete initial-frame box diagonal in original coordinate units.',
        '',
        table(middle_groups),
        '',
        'Every encoder value measures the complete public call followed by the same common fresh decode/source audit. '
        'All internal search and mandatory validations remain charged. Decoder measurements use a separate process, '
        'one untimed complete decode and three timed decodes before source arrays are loaded. '
        'Times sum per-clip medians; brackets sum per-clip minima/maxima and are not confidence intervals.',
        '',
        f"Across the full primary comparison, **{result['exact_archive_cases']}/{result['current_cases']} first archive hashes** and "
        f"**{result['exact_decoded_cases']}/{result['current_cases']} complete decoded-array hashes** match the earlier study. "
        'The hashes cover decoded XYZ dtype/shape/values, exact clocks and original topology. First packets supply storage and error; later repetitions cannot replace them with smaller outputs.',
        '',
        '## Shared-work ablation',
        '',
        'The updated selector is repeated with `reuse_work=False`. Its numerical sources, four candidate definitions, '
        'normal-diagnostic policy and mandatory original-source position checks are otherwise unchanged. '
        'This isolates the request-local order/topology work cache within the new implementation.',
        '',
        '| Maximum error / D0 | Verified selector s, reuse off → on | Speedup | MB off → on | Exact packet / decoded cases |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for row in result['reuse_ablation']:
        item = row['verified_encode']
        lines.append(
            f"| {100*row['epsilon_ratio']:.2f}% | {duration(item, 'before')} → {duration(item, 'after')} | "
            f"{value(item['speedup'] if item else None, 2)}× | {value(row['complete_bytes_without_reuse']/1e6 if row['complete_bytes_without_reuse'] else None)} → "
            f"{value(row['complete_bytes_with_reuse']/1e6 if row['complete_bytes_with_reuse'] else None)} | {row['exact_archive_cases']} / {row['exact_decoded_cases']} of {row['matched_cases']} |"
        )
    middle = next((r for r in result['reuse_ablation'] if r['epsilon_ratio'] == 0.0005), None)
    if middle:
        item = middle['verified_encode']
        if item:
            lines += [
                '',
                f"At the middle bound, reuse changes the summed median from {item['before']['median']:.3f} s "
                f"to {item['after']['median']:.3f} s: {item['before']['median']-item['after']['median']:.3f} s "
                f"({item['reduction_percent']:.2f}%). Most of the observed selector reduction is already present in the updated no-reuse path. "
                'The cache removes duplicate preparation work, while its small observed latency difference does not establish a substantial speed gain. '
                'The local timing envelopes overlap.',
                '',
            ]
        lines += [
            '',
            '| Work counter at the middle bound | Reuse off | Reuse on |',
            '| --- | ---: | ---: |',
        ]
        for key in COUNTERS:
            shown = [middle['counters_' + side + '_reuse'].get(key) for side in ('without', 'with')]
            lines.append(
                f"| `{key}` | {shown[0] if shown[0] is not None else 'unknown'} | {shown[1] if shown[1] is not None else 'unknown'} |"
            )
        peaks = [
            middle['counters_' + side + '_reuse'].get('maximum_request_cache_peak_bytes')
            for side in ('without', 'with')
        ]
        lines.append(
            f"| Maximum request cache bytes | {peaks[0] if peaks[0] is not None else 'unknown'} | {peaks[1] if peaks[1] is not None else 'unknown'} |"
        )
        lines += [
            '',
            'Counters sum the first timed public API call from each clip. The common outer benchmark acceptance '
            'audit is additional and is timed in both runs. Audit counters count actual invocations, including failed audits; '
            'payload-build and author-stream counters count attempted function entries, not guaranteed child launches after a preflight failure. '
            'Cache peak bytes are a per-request peak, not a summed memory measurement.',
            '',
        ]
    lines += [
        '## What changed',
        '',
        '- The native greedy scan visits the same candidate family from the farthest endpoint down and stops at its first feasible candidate. Lowest-degree preference and canonical controls are unchanged. No monotonic-feasibility assumption is used.',
        '- MDZ compositions build internal payloads without repeatedly decoding and auditing intermediate residual surfaces. Every complete public candidate still receives a fresh decode and original-source position/identity audit.',
        '- The selector reuses bounded request-local Morton ordering, permuted inputs and compressed topology. Floating-point model fitting is not reused across different vertex orders.',
        '- Normal diagnostics describe the final selected geometry. They are separate from mandatory source-position acceptance; absent intermediate diagnostics are marked explicitly.',
        '',
        'These are implementation and integration improvements. They introduce no new temporal allocation objective or new authored MDZ numerical compressor.',
        '',
        '## All error ceilings',
        '',
    ]
    for ratio in result['ratios']:
        lines += [
            f'### Maximum error / D0 = {100*ratio:.2f}%',
            '',
            table([g for g in result['groups'] if g['epsilon_ratio'] == ratio]),
            '',
        ]
    limits = result['limits']
    rss_values = [g['after_max_individual_process_rss_mib'] for g in result['groups']]
    rss_note = (
        f"The largest recorded individual-process peak across current primary phases is {max(rss_values):.1f} MiB. "
        'It includes import/setup and the common warmup helper where used, rather than an isolated codec-only peak. '
        if rss_values and all(v is not None for v in rss_values)
        else 'Some final phase memory measurements are unknown; recorded known peaks remain in the full metadata. '
    )
    lines += [
        '## Measurement limits and attribution',
        '',
        'The baseline is the saved earlier same-host unified study. The new studies use identical hardware/version, '
        'input, profile, timing and resource contracts, but the before/after runs are not contemporaneously paired. '
        'The four unchanged adapter controls (HRTC, PFPL, SPERR and Mix-Piece) help describe ambient drift; '
        'MDZ\'s authored engine is unchanged but its Python adapter is refactored. Three repetitions do not establish statistical significance '
        'for small timing differences. A cache hit count does not by itself establish a useful speed gain.',
        '',
        f"Numerical work uses one CPU/thread, {limits['max_work_bytes']//(1<<20)} MiB workspace, "
        f"{limits['worker_hard_address_space_bytes']//(1<<20)} MiB hard worker address space, and a "
        f"{limits['concurrent_effective_address_space_bytes']//(1<<20)} MiB combined declared address-space budget. "
        'Address-space ceilings are not observed simultaneous RSS. '
        + rss_note
        + 'Setup/warmup costs remain in phase records; '
        'warmed decoding is not browser, cold-start or random-access playback latency.',
        '',
        'These results do not establish full-field discrete-DP gains: the whole-field native representation still uses greedy allocation. '
        'The earlier [allocation pilots](../../../cookbook/report.md#evidence) retain their finite-catalogue and short-window scope.',
        '',
        'Author numerical engines remain attributed in the [unified study](../../../cookbook/report.md#evidence). '
        'MDZ prediction, quantization and entropy coding remain the authored engine; first-party predictors, ordering, '
        'packing, validation and bounded orchestration are separate components.',
        '',
    ]
    return '\n'.join(line.rstrip() for line in lines)


def render_figure(result, directory):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'svg.fonttype': 'none'})
    groups = [
        g for g in result['groups'] if g['epsilon_ratio'] == 0.0005 and g['comparison_complete']
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10))
    fig.subplots_adjust(left=0.18, right=0.97, top=0.93, bottom=0.10, hspace=0.36, wspace=0.35)
    labels = [SHORT.get(g['method'], g['method']) for g in groups]
    for ax, key, title, xlabel in (
        (
            axes[0, 0],
            'verified_encode',
            'A  Verified encoding through acceptance',
            'Seconds, sum of six per-clip medians (log scale)',
        ),
        (
            axes[0, 1],
            'isolated_decode',
            'B  Isolated, warmed full decoding',
            'Seconds, sum of six per-clip medians (log scale)',
        ),
    ):
        for i, row in enumerate(groups):
            ax.plot(
                [row[key]['before']['median'], row[key]['after']['median']],
                [i - 0.14, i + 0.14],
                color='#b9c4cc',
                lw=1,
                zorder=1,
            )
            for side, offset, color in (('before', -0.14, '#8295a5'), ('after', 0.14, '#007f8b')):
                t = row[key][side]
                ax.errorbar(
                    t['median'],
                    i + offset,
                    fmt='o',
                    ms=4,
                    color=color,
                    xerr=[
                        [max(0, t['median'] - t['minimum'])],
                        [max(0, t['maximum'] - t['median'])],
                    ],
                    capsize=1.5,
                    label=side if i == 0 else None,
                    zorder=2,
                )
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_xscale('log')
        ax.legend(
            handles=[
                Line2D([], [], marker='o', linestyle='none', color=color, label=label, markersize=4)
                for color, label in (
                    ('#8295a5', 'Earlier baseline'),
                    ('#007f8b', 'Current implementation'),
                )
            ],
            frameon=True,
            facecolor='white',
            edgecolor='#d6dfe5',
            framealpha=0.97,
            loc='upper right',
            fontsize=8,
        )
    ax = axes[1, 0]
    selector = next((g for g in groups if g['method'] == SELECTOR), None)
    reuse = next((g for g in result['reuse_ablation'] if g['epsilon_ratio'] == 0.0005), None)
    points = []
    if selector:
        points.append(('Earlier selector', selector['verified_encode']['before'], '#a6b4c2'))
    if reuse and reuse['comparison_complete']:
        points.extend(
            [
                ('New, reuse off', reuse['verified_encode']['before'], '#da9b32'),
                ('New, reuse on', reuse['verified_encode']['after'], '#007f8b'),
            ]
        )
    for i, (label, t, color) in enumerate(points):
        ax.barh(
            i,
            t['median'],
            color=color,
            xerr=[[max(0, t['median'] - t['minimum'])], [max(0, t['maximum'] - t['median'])]],
            capsize=2,
        )
        ax.text(t['maximum'] + 0.25, i, f"{t['median']:.2f} s", va='center', fontsize=9)
    ax.set_yticks(range(len(points)), [p[0] for p in points])
    ax.invert_yaxis()
    ax.set_xlabel('Verified encoding seconds')
    ax.set_title('C  Same four-candidate selector, less repeated work')
    if points:
        ax.set_xlim(right=max(p[1]['maximum'] for p in points) * 1.22)
    ax = axes[1, 1]
    show = (
        'source_position_audits',
        'normal_diagnostic_audits',
        'order_executions',
        'topology_executions',
    )
    if reuse:
        for i, key in enumerate(show):
            for side, offset, color in (('without', -0.18, '#da9b32'), ('with', 0.18, '#007f8b')):
                n = reuse['counters_' + side + '_reuse'].get(key)
                if n is not None:
                    ax.barh(
                        i + offset,
                        n,
                        height=0.33,
                        color=color,
                        label='Reuse ' + ('off' if side == 'without' else 'on') if i == 0 else None,
                    )
        ax.set_yticks(
            range(len(show)),
            [
                'Source position audits',
                'Normal diagnostics',
                'Order executions',
                'Topology compressions',
            ],
        )
        ax.invert_yaxis()
        ax.legend(frameon=False)
        ax.set_xlabel('Executions across six first timed calls')
    ax.set_title('D  Reuse preserves acceptance work')
    for ax in axes.ravel():
        ax.grid(True, axis='x', alpha=0.18)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(
        'Trajectory compression performance round: unchanged data and error ceilings', fontsize=14
    )
    fig.text(
        0.5,
        0.025,
        'Middle bound ε/D0 = 0.05% · one CPU · three local repetitions · earlier saved same-host baseline\n'
        'Points/bars sum per-clip medians; whiskers sum minima/maxima. Decode differences can reflect local timing variation.',
        ha='center',
        fontsize=8.5,
        color='#435466',
    )
    directory.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(directory / f'performance.{ext}', dpi=180)
    p = directory / 'performance.svg'
    p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines()) + '\n')
    plt.close(fig)


def baseline_reference(before, baseline_study, evidence_dir=None):
    path = ROOT / 'docs/demos/cloth/unified/summary.json'
    frozen = U.read(path)
    expected = U.digest(Path(baseline_study) / 'report.json')
    if frozen.get('input_report_sha256') != expected:
        raise ValueError('Baseline differs from the repository\'s preserved unified study')
    directory = path.parent / 'evidence'
    target = (
        ROOT / 'docs/demos/cloth/performance/evidence'
        if evidence_dir is None
        else Path(evidence_dir)
    )
    files = {p.name: U.digest(p) for p in sorted(directory.iterdir()) if p.is_file()}
    return dict(
        scope='Existing immutable baseline evidence is referenced instead of duplicated',
        input_report_sha256=expected,
        protocol_sha256=before['protocol_sha256'],
        relative_evidence=Path(os.path.relpath(directory, target)).as_posix(),
        files_sha256=files,
        previous_source_sha256=before['protocol'].get('source_sha256'),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline-study', 'current-study', 'ablation-study', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    before = U.load_study(args.baseline_study)
    after = U.load_study(args.current_study)
    ablation = U.load_study(args.ablation_study)
    result = summarize(before, after, ablation)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    evidence = out / 'evidence'
    evidence.mkdir(exist_ok=True)
    baseline = baseline_reference(before, args.baseline_study, evidence)
    (evidence / 'baseline-reference.json').write_text(
        json.dumps(baseline, indent=2, sort_keys=True) + '\n'
    )

    def preserve(study, report, name):
        # The shared packager owns its evidence/ directory. Stage it before
        # copying the fixed set of metadata artifacts into a study namespace.
        with tempfile.TemporaryDirectory(prefix='performance-evidence-', dir=out) as temp:
            staged = Path(temp)
            manifest = U.archive_evidence(study, staged, report)
            shutil.copytree(staged / 'evidence', evidence / name, dirs_exist_ok=True)
            return manifest

    current_evidence = preserve(args.current_study, after, 'current')
    ablation_evidence = preserve(args.ablation_study, ablation, 'reuse-off')
    result['evidence'] = dict(
        baseline_reference=baseline, current=current_evidence, ablation=ablation_evidence
    )
    result['input_sha256'] = {
        name: U.digest(path / 'report.json')
        for name, path in [
            ('baseline', args.baseline_study),
            ('current', args.current_study),
            ('ablation', args.ablation_study),
        ]
    }
    result['builder_sha256'] = U.digest(__file__)
    manifest = dict(
        schema=1,
        baseline='baseline-reference.json',
        current='current/manifest.json',
        ablation='reuse-off/manifest.json',
        input_sha256=result['input_sha256'],
    )
    (evidence / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    (out / 'summary.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    compact = compact_summary(result)
    (out / 'agent-summary.json').write_text(json.dumps(compact, indent=2, sort_keys=True) + '\n')
    render_figure(result, out / 'figures')
    text = markdown(result)
    (out / 'README.md').write_text(text)
    html = (
        U.html_report(result, text, out / 'figures/performance.png')
        .replace(
            'Unified trajectory compression benchmark', 'Trajectory compression performance round'
        )
        .replace(
            'Unified rate distortion, encoding, decoding, selection and memory measurements',
            'Before and after encoding and decoding, selector latency and shared-work counters',
        )
    )
    (out / 'report.html').write_text(html)
    print(
        json.dumps(
            dict(
                output=str(out),
                primary=result['current_cases'],
                ablation=result['ablation_cases'],
                exact_archives=result['exact_archive_cases'],
                exact_decoded=result['exact_decoded_cases'],
            )
        )
    )


if __name__ == '__main__':
    main()
