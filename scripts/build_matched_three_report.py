#!/usr/bin/env python3
"""Build the fresh three-corpus comparison from immutable measured metadata.

Never invokes a codec or reads source trajectory arrays. Local packet witnesses
remain in their study directories; portable metadata and measured source are
copied into the report with hashes.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
import zipfile
from build_cross_dataset_report import html_report, table

ROOT = Path(__file__).resolve().parents[1]
RATIOS = (0.0001, 0.0005, 0.001)
AUTHORS = ('mdz', 'hrtc', 'pfpl', 'sperr', 'mixpiece')
LABELS = {
    'selector-four': '★ Shipped MDZ selector',
    'mdz': 'MDZ',
    'hrtc': 'HRTC',
    'pfpl': 'PFPL',
    'sperr': 'SPERR',
    'mixpiece': 'Mix-Piece',
    'temporal': 'Native temporal (greedy)',
    'lossless': 'Native lossless',
    'delta': 'Native delta',
    'delta2': 'Native delta2',
    'grouped-motion': 'Native grouped motion',
    'grouped-plas': 'Native grouped PLAS-inspired',
    'affine': 'Native affine',
    'rigid': 'Native rigid groups',
    'native-auto': 'Native temporal / auto packing',
    'native-bitplanes': 'Native temporal / bitplanes',
    'mdz-lattice': 'Lattice + MDZ',
    'mdz-morton': 'Morton + MDZ',
    'mdz-combined': 'Morton + lattice + MDZ',
    'sperr-lattice': 'Lattice + SPERR',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    ).hexdigest()


def read(path):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 64 << 20:
        raise ValueError('Expected bounded regular metadata: ' + str(path))
    return json.loads(path.read_text())


def validate(report, corpus):
    p = report['protocol']
    if (
        report.get('status') != 'complete'
        or report.get('source_unchanged') is not True
        or report.get('evidence_unchanged') is not True
        or report.get('protocol_sha256') != identity(p)
        or report.get('finished_cases') != report.get('expected_cases')
        or len(report['rows']) != report['expected_cases']
    ):
        raise ValueError('Incomplete or changed frozen study: ' + corpus)
    if p['repeats'] != 3 or p['limits']['max_work_bytes'] != 256 << 20:
        raise ValueError('Changed timing/workspace contract')
    if p['limits']['trial_wall_seconds'] != 90 or p['limits']['study_disk_cap_bytes'] != 1024 << 20:
        raise ValueError('Changed phase/disk limits')
    failed = sum(r.get('status') != 'pass' for r in report['rows'])
    if report.get('failed_cases') != failed or report.get('all_cases_passed') is not (failed == 0):
        raise ValueError('Failure summary differs from measured cases')
    expected_limits = {
        'trial_cpu_upper_bound_seconds': 90,
        'study_wall_seconds': 2700,
        'parent_soft_address_space_bytes': 384 << 20,
        'worker_soft_address_space_bytes': 768 << 20,
        'worker_hard_address_space_bytes': 768 << 20,
        'author_child_address_space_bytes': 768 << 20,
    }
    if any(p['limits'].get(k) != v for k, v in expected_limits.items()):
        raise ValueError('Changed CPU, RAM or study deadline')
    samples = {s['id']: s for s in p['samples'] if s.get('split') == 'evaluation'}
    if len(samples) != (1 if corpus == 'growfields' else 6) or len(samples) != len(p['samples']):
        raise ValueError('Changed complete evaluation sample scope')
    planned = [(r['sample_id'], r['epsilon_ratio'], r['method']) for r in p['planned_cases']]
    plan = set(planned)
    if len(planned) != len(plan) or plan != {
        (s, r, m) for s in samples for r in p['ratios'] for m in p['methods']
    }:
        raise ValueError('Plan must contain the entire frozen Cartesian case set')
    seen = set()
    for r in report['rows']:
        key = (r['sample_id'], r['epsilon_ratio'], r['method'])
        if key not in plan or key in seen:
            raise ValueError('Missing/duplicate/unplanned case')
        seen.add(key)
        sample = samples[r['sample_id']]
        expected_visible = (
            sample['visible_positions']
            if corpus == 'growfields'
            else math.prod(sample['shape'][:2])
        )
        if r['epsilon'] != r['epsilon_ratio'] * sample['initial_bbox_diagonal']:
            raise ValueError('Changed per-source error ceiling')
        if corpus == 'growfields' and (
            r['epsilon'] != 0.5
            or p.get('absolute_epsilon') != 0.5
            or sample.get('absolute_epsilon') != 0.5
        ):
            raise ValueError('Changed original absolute GrowFields ceiling')
        if r['status'] != 'pass':
            if r['complete_bytes'] is not None:
                raise ValueError('Failed bytes must be null')
            continue
        a = r['independent_audit']
        if (
            a.get('exact_original_timestamps') is not True
            or a.get('exact_original_identities') is not True
            or a.get('visible_samples') != expected_visible
        ):
            raise ValueError('Changed original identities, clock or observed coverage')
        if corpus == 'growfields' and any(
            a.get(k) is not True
            for k in (
                'exact_original_visibility',
                'exact_original_organ_labels',
                'hidden_samples_are_nan',
            )
        ):
            raise ValueError('Changed original GrowFields visibility or labels')
        if (
            a.get('full_coverage') is not True
            or a.get('audit_passed') is not True
            or not 0 <= a['max_error'] <= r['epsilon']
            or r.get('source_loaded_after_all_decode_timers') is not True
            or len(r['encode_seconds']['samples']) != 3
            or len(r['decode_seconds']['samples']) != 3
            or not isinstance(r['complete_bytes'], int)
            or r['complete_bytes'] <= 0
        ):
            raise ValueError('Acceptance/timing identity contract failed')
        reps = r.get('encode_repetitions', [])
        if len(reps) != 3 or reps[0]['complete_bytes'] != r['complete_bytes']:
            raise ValueError('Complete size must identify the first accepted packet witness')
        for rep in reps:
            quality = rep['audit']
            if (
                quality.get('audit_passed') is not True
                or quality.get('full_coverage') is not True
                or quality['visible_samples'] != expected_visible
                or not 0 <= quality['max_error'] <= r['epsilon']
            ):
                raise ValueError('An encoding repetition failed original-source acceptance')
    if seen != plan:
        raise ValueError('Study does not cover frozen plan')
    if corpus != 'growfields':
        if (
            len(seen) != 216
            or len(p['methods']) != 12
            or tuple(p['ratios']) != RATIOS
            or not set(AUTHORS).issubset(p['methods'])
        ):
            raise ValueError('Incomplete mesh method/error matrix')
    elif len(seen) != 13 or len(p['methods']) != 13:
        raise ValueError('Expected eight native and five author GrowFields cases')
    return p


def aggregate(report, corpus):
    p = report['protocol']
    samples = {s['id']: s for s in p['samples'] if s.get('split') == 'evaluation'}
    # Grow's worker records the same single complete bake as evaluation input.
    if not samples:
        samples = {s['id']: s for s in p['samples']}
    groups = {}
    for r in report['rows']:
        groups.setdefault((r['epsilon_ratio'], r['method']), []).append(r)
    result = []
    for (ratio, method), cases in sorted(groups.items()):
        passed = all(r['status'] == 'pass' for r in cases) and len(cases) == len(samples)
        out = dict(
            dataset=corpus,
            method=method,
            label=LABELS.get(method, method),
            epsilon_ratio=ratio,
            cases=len(cases),
            passing=sum(r['status'] == 'pass' for r in cases),
            complete=passed,
            complete_bytes=None,
            encode_seconds=None,
            decode_seconds=None,
        )
        if passed:
            count = sum(r['independent_audit']['visible_samples'] for r in cases)
            out.update(
                complete_bytes=sum(r['complete_bytes'] for r in cases),
                byte_repetition_min=sum(
                    min(q['complete_bytes'] for q in r['encode_repetitions']) for r in cases
                ),
                byte_repetition_max=sum(
                    max(q['complete_bytes'] for q in r['encode_repetitions']) for r in cases
                ),
                encode_seconds=sum(r['encode_seconds']['median'] for r in cases),
                decode_seconds=sum(r['decode_seconds']['median'] for r in cases),
                visible_samples=count,
                rms_error=math.sqrt(
                    sum(
                        r['independent_audit']['rms_error'] ** 2
                        * r['independent_audit']['visible_samples']
                        for r in cases
                    )
                    / count
                ),
                max_over_epsilon=max(
                    r['independent_audit']['max_error'] / r['epsilon'] for r in cases
                ),
                rms_percent_D0=100
                * math.sqrt(
                    sum(
                        (
                            r['independent_audit']['rms_error']
                            / samples[r['sample_id']]['initial_bbox_diagonal']
                        )
                        ** 2
                        * r['independent_audit']['visible_samples']
                        for r in cases
                    )
                    / count
                ),
            )
            if corpus != 'growfields':
                raw = sum(s['raw_geometry_bytes'] for s in samples.values())
                out.update(raw_bytes=raw, raw_ratio=raw / out['complete_bytes'])
        result.append(out)
    return result


def fmt(value, digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def rows_table(rows, grow=False):
    ordered = sorted(
        rows,
        key=lambda r: (
            r['method'] != 'selector-four',
            r['complete_bytes'] is None,
            r['complete_bytes'] or 0,
            r['method'],
        ),
    )
    data = []
    for r in ordered:
        data.append(
            [
                r['label'],
                str(r['passing']) + '/' + str(r['cases']),
                fmt(r['complete_bytes'] / 1e6 if r['complete_bytes'] is not None else None),
                fmt(r.get('rms_error') if grow else r.get('rms_percent_D0'), 5),
                fmt(r.get('max_over_epsilon')),
                fmt(r['encode_seconds']),
                fmt(r['decode_seconds']),
            ]
        )
    return table(
        [
            'Method',
            'Pass',
            'Complete MB',
            'RMS (source units)' if grow else 'RMS / D0 (%)',
            'Max / ε',
            'Verified encode s',
            'Isolated decode s',
        ],
        data,
    )


def validate_factorial(report, source, reports):
    p = report['protocol']
    if (
        report.get('status') != 'complete'
        or report.get('finished_cases') != 12
        or report.get('expected_cases') != 12
        or len(report['rows']) != 12
        or report.get('protocol_sha256') != identity(p)
        or report.get('source_unchanged') is not True
        or report.get('evidence_unchanged') is not True
        or p['source_sha256'] != source
        or p['limits']['study_wall_seconds'] != 600
        or p['quantization_ratio'] != 0.5
        or p['batch_tracks'] != 128
    ):
        raise ValueError('Changed/incomplete temporal factorial screen')
    cells = ('T0S0', 'T0S1', 'T1S0', 'T1S1')
    samples = {s['dataset']: s for s in p['samples']}
    expected = {(d, c) for d in ('growfields', 'cloth', 'dt4d') for c in cells}
    actual = [(r['dataset'], r['cell']) for r in report['rows']]
    if (
        len(set(actual)) != 12
        or set(actual) != expected
        or set(samples) != {'growfields', 'cloth', 'dt4d'}
    ):
        raise ValueError('Changed factorial cases or cells')
    expected_samples = {
        name: min(r['protocol']['samples'], key=lambda s: s['id']) for name, r in reports.items()
    }
    for dataset, sample in samples.items():
        base = expected_samples[dataset]
        if sample['id'] != base['id'] or sample['epsilon'] != (
            0.5 if dataset == 'growfields' else 0.0005 * base['initial_bbox_diagonal']
        ):
            raise ValueError('Factorial changed deterministic field selection or error ceiling')
        paths = (
            {
                'positions_path': base['source_files']['X.npy']['path'],
                'times_path': base['source_files']['times.npy']['path'],
                'valid_path': base['source_files']['valid.npy']['path'],
                'organ_labels_path': base['source_files']['organ_ids.npy']['path'],
            }
            if dataset == 'growfields'
            else {k: base[k] for k in ('positions_path', 'times_path', 'triangles_path')}
        )
        if any(sample.get(k) != v for k, v in paths.items()):
            raise ValueError('Factorial source identity differs')
    for row in report['rows']:
        if row['status'] != 'pass':
            if row['complete_bytes'] is not None:
                raise ValueError('Failed factorial bytes must be null')
            continue
        base = expected_samples[row['dataset']]
        visible = (
            base['visible_positions']
            if row['dataset'] == 'growfields'
            else math.prod(base['shape'][:2])
        )
        if (
            row['epsilon'] != samples[row['dataset']]['epsilon']
            or row['full_coverage'] is not True
            or row['source_shape'] != base['shape']
            or row['source_dtype'] != '<f4'
            or row['visible_samples'] != visible
            or row['independent_audit']['visible_samples'] != visible
            or row['independent_audit']['passed'] is not True
            or not 0 <= row['independent_audit']['max_error'] <= row['epsilon']
        ):
            raise ValueError('Factorial original-source audit failed')
    if report.get('all_cases_passed'):
        if (
            report.get('all_spatial_pairs_bitwise_equal') is not True
            or report.get('all_canonical_quantization_equal') is not True
        ):
            raise ValueError('Factorial changed decoded geometry or quantization')
        for dataset in samples:
            cells = {r['cell']: r for r in report['rows'] if r['dataset'] == dataset}
            signature = lambda r: [
                (q['q'], q['origin'], q['integer_dtype']) for q in r['packet_parameters']
            ]
            if any(signature(r) != signature(cells['T0S0']) for r in cells.values()):
                raise ValueError('Factorial quantization signatures differ')
            for t in ('T0', 'T1'):
                a, b = cells[t + 'S0'], cells[t + 'S1']
                if (
                    a['decoded_sha256'] != b['decoded_sha256']
                    or a['stored_control_vectors'] != b['stored_control_vectors']
                    or a['segments'] != b['segments']
                ):
                    raise ValueError('Spatial packing altered temporal representation')
            if cells['T0S0']['stored_control_vectors'] != cells['T0S0']['visible_samples']:
                raise ValueError('Temporal-off did not retain every observed endpoint')
    return p


def factorial_table(report):
    data = []
    for dataset in ('growfields', 'cloth', 'dt4d'):
        rows = {r['cell']: r for r in report['rows'] if r['dataset'] == dataset}
        values = [rows[c]['complete_bytes'] for c in ('T0S0', 'T1S0', 'T0S1', 'T1S1')]
        reductions = []
        for a, b in ((values[0], values[1]), (values[2], values[3])):
            reductions.append('—' if a is None or b is None else f'{100*(1-b/a):.2f}%')
        data.append(
            [dataset, *[fmt(v / 1e6 if v is not None else None) for v in values], *reductions]
        )
    return table(
        [
            'Full field',
            'T0S0 MB',
            'T1S0 MB',
            'T0S1 MB',
            'T1S1 MB',
            'T saving at S0',
            'T saving at S1',
        ],
        data,
    )


def validate_framing(report, reference, reference_sha):
    p = report['protocol']
    old = {r['method']: r for r in reference['rows']}
    if (
        report.get('status') != 'complete'
        or report.get('finished_cases') != 13
        or report.get('expected_cases') != 13
        or len(report['rows']) != 13
        or report.get('protocol_sha256') != identity(p)
        or report.get('source_unchanged') is not True
        or report.get('evidence_unchanged') is not True
        or p['source_reference_report_sha256'] != reference_sha
        or p['epsilon'] != 0.5
        or p['repeats'] != 3
        or p['limits']['study_wall_seconds'] != 600
        or p['input_archive_sha256'] != {k: r['archive_sha256'] for k, r in old.items()}
        or len({r['method'] for r in report['rows']}) != 13
        or {r['method'] for r in report['rows']} != set(old)
    ):
        raise ValueError('Changed/incomplete fixed-witness framing study')
    visible = p['samples'][0]['visible_positions']
    for row in report['rows']:
        if row['status'] != 'pass':
            if row['complete_bytes'] is not None:
                raise ValueError('Failed transport bytes must be null')
            continue
        if (
            row['original_archive_sha256'] != old[row['method']]['archive_sha256']
            or row['plain_bytes'] != old[row['method']]['complete_bytes']
            or row['complete_bytes'] != row['compact_bytes']
            or row['saved_bytes'] != row['plain_bytes'] - row['compact_bytes']
            or row['decoded_bitwise_equal'] is not True
            or row['decoded_sha256']['plain'] != row['decoded_sha256']['compact']
            or row['source_loaded_after_all_decode_timers'] is not True
            or len(row['wrapper_seconds']['samples']) != 3
            or row['retained_workspace_reserve_bytes'] + row['inner_decode_work_bytes'] != 256 << 20
        ):
            raise ValueError('Transport changed its accepted witness or timing/work contract')
        for mode in ('plain', 'compact'):
            a = row['paired_audits'][mode]
            if (
                a.get('audit_passed') is not True
                or a.get('full_coverage') is not True
                or a['visible_samples'] != visible
                or not 0 <= a['max_error'] <= 0.5
                or any(
                    a.get(k) is not True
                    for k in (
                        'exact_original_timestamps',
                        'exact_original_identities',
                        'exact_original_visibility',
                        'exact_original_organ_labels',
                        'hidden_samples_are_nan',
                    )
                )
                or len(row['decode_seconds'][mode]['samples']) != 3
            ):
                raise ValueError('Transport original-source acceptance failed')
    return p


def framing_table(report):
    rows = sorted(
        report['rows'], key=lambda r: (r['status'] != 'pass', r.get('compact_bytes', float('inf')))
    )
    data = []
    for r in rows:
        passed = r['status'] == 'pass'
        name = LABELS.get(r['method'], r['method'])
        data.append(
            [
                name,
                f"{r['plain_bytes']:,}" if passed else '—',
                f"{r['compact_bytes']:,}" if passed else '—',
                f"{100*r['saved_bytes']/r['plain_bytes']:.2f}%" if passed else '—',
                fmt(r['wrapper_seconds']['median'] * 1000) if passed else '—',
                fmt(r['decode_seconds']['plain']['median']) if passed else '—',
                fmt(r['decode_seconds']['compact']['median']) if passed else '—',
            ]
        )
    return table(
        [
            'Same accepted inner archive',
            'Plain B',
            'Compact B',
            'Fewer bytes',
            'Wrapper only ms',
            'Plain decode s',
            'Compact decode s',
        ],
        data,
    )


def render_html(text):
    rendered = html_report(text).replace(
        'Cross-dataset evidence scorecard', 'Fresh matched trajectory comparison'
    )
    return re.sub(
        r'<p>!<a href="([^"]+)">([^<]+)</a></p>',
        r'<figure style="margin:24px 0"><img src="\1" alt="\2" style="width:100%;height:auto"><figcaption>\2</figcaption></figure>',
        rendered,
    )


def markdown(summary):
    rows = summary['rows']
    text = [
        '# Fresh matched comparison across three datasets',
        '',
        'The complete common catalogue is rerun in one recorded baseline source version. '
        'The mesh studies each cover twelve policies, six complete fields and three error ceilings (216 cases each). '
        'GrowFields covers eight native candidates and five pinned author cores on the complete original bake (13 cases). '
        'These are development-known inputs, not a new holdout.',
        '',
        'Product development continues independently of these measurement snapshots. The later optional framing experiment uses its own recorded source '
        'and the exact same accepted GrowFields inner archives. It is reported separately below.',
        '',
        '![Complete size versus verified encoding and isolated decoding time](figures/performance-overview.png)',
        '',
        '## What is matched',
        '',
        'Every method retains original identities, exact clocks, source dtype and all observed samples; '
        'mesh topology and GrowFields visibility/organ labels are retained exactly. '
        'Maximum error is Euclidean distance at original visible sample times, after source-dtype reconstruction. '
        'Every reported size includes framing and all decoder side information. Equal error ceilings permit different actual RMS errors.',
        '',
        'Verified encode time includes the public encoder, internal search/verification and a common fresh decode plus original-source audit. '
        'Decode uses a separate process: one untimed decode, then three timed source-free decodes; original arrays are loaded only afterward. '
        'Tables sum per-field medians of three repetitions. Input loading, imports, setup/warmup and hash checks are outside those timers '
        'and retained separately in the evidence. Wall time is local and sequential; repetition ranges are descriptive, not confidence intervals.',
        '',
        'Complete sizes identify the first accepted packet witness for each field; all three independently accepted encoding repetitions '
        'and their byte ranges are retained. Valid author outputs need not be bitwise deterministic. The aggregate JSON includes pooled '
        'minimum/maximum repetition bytes; these are descriptive ranges, not confidence intervals.',
        '',
        'Native methods retain their frozen 128-track packet context; author references retain their whole-field context on meshes. '
        'For GrowFields, an explicit transport groups equal contiguous visible intervals, codes only observations, and stores lossless routes, '
        'mask, clocks, IDs and organ labels. The author algorithm is unchanged; this wrapper is ours. Small unsupported groups use a common exact fallback. '
        'Native and author packets use their own complete containers. This matches semantic scope and error ceilings, not equal search effort or identical coding context.',
        '',
        '## GrowFields: complete native/author archives',
        '',
        'One locally trained GrowFields model bake: 2,981 tracks × 97 times, 236,045 observed positions. '
        'The ceiling is **0.5 source units (~mm)** against the bake, separate from neural reconstruction error against real scans. '
        'Dense playback records occupy 3,771,741 bytes; a visible-only raw representation occupies 3,134,397 bytes. '
        'Both include the original byte mask, clock and organ labels. Track IDs are implicit original row identities.',
        '',
        rows_table([r for r in rows if r['dataset'] == 'growfields'], True),
        '',
        'This table compares native/author archives. The shipped browser demo remains **177,001 bytes** with its own browser decoder and '
        'transport; it is not compared to these native sizes as though the formats were interchangeable. '
        'A minimum across the measured candidates is an experimental catalogue result, not a newly deployed 13-way selector.',
        '',
    ]
    text += [
        '## Lossless framing follow-up',
        '',
        'The [byte breakdown](../../cookbook/report.md#evidence) identified repeated packet headers as a concrete transport cost. '
        'The product now offers one optional versioned compact envelope and a [common decoder/CLI](../../cookbook/report.md#archive-decoding). '
        'The following post-hoc comparison applies the **same envelope to all thirteen first accepted GrowFields archives**. '
        'Unwrapping must recover every inner byte; plain/compact decoded fields must be bitwise equal and pass fresh original-source audits.',
        '',
        framing_table(summary['framing_transport']),
        '',
        'Wrapper time measures lossless packaging only. It is **not full encoder time**, and must not be added to an earlier cohort\'s median to fabricate one. '
        'Whole-decoder times use the new common dispatcher, alternating plain/compact order by method; each mode has one untimed and three timed decodes. '
        'Original arrays are loaded only after both modes finish their timers. This is a separate source/timing cohort from the baseline catalogue above.',
        '',
        'This layer changes framing, not knot allocation, quantization or numerical reconstruction. It is opt-in postprocessing. '
        'Existing MDZ pruning and selection remain in their original inner-byte domain; their byte bounds cannot be compared to a compressed-envelope incumbent. '
        'Wrapping an inner winner does not establish that it is the best envelope-compressed candidate. The encoder policies and browser bundle are unchanged.',
        '',
    ]
    for corpus, title in [('cloth', 'Cloth'), ('dt4d', 'DeformingThings4D')]:
        text += [
            '## ' + title,
            '',
            '★ marks the shipped four-member MDZ selector. The other first-party rows are its fixed components or native candidate policies.',
            '',
        ]
        for ratio in RATIOS:
            text += [
                f'### Maximum error ε / D0 = {ratio:g}',
                '',
                rows_table(
                    [r for r in rows if r['dataset'] == corpus and r['epsilon_ratio'] == ratio]
                ),
                '',
            ]
    text += [
        '## Temporal sparsification: contribution evidence',
        '',
        'The mesh selector chooses among MDZ compositions; its wins do not measure temporal knot allocation. '
        'GrowFields exposes the native temporal candidates under the matched full-field contract. '
        'The separate controlled [temporal contribution audit](../../cookbook/report.md#temporal-allocation) distinguishes '
        'whole-field temporal sparsification, spatial control packing and finite-grammar discrete allocation. '
        'The previous [same-grammar knot-allocation study](../../cookbook/report.md#evidence) remains a small-window diagnostic. '
        'Dynamic programming is optimal for admitted additive records, not for arbitrary splines or final entropy-coded bytes.',
        '',
        factorial_table(summary['factorial']),
        '',
        'This twelve-cell screen uses the complete lexicographically first existing evaluation field per mesh dataset plus the complete GrowFields bake. '
        'T0 retains every quantized endpoint in the polynomial grammar; T1 uses greedy mixed-degree spans. Both have identical quantization, packet membership and Zstd level. '
        'S0 uses identity order/shuffled absolute controls; S1 uses fixed source-motion order plus spatial-delta-shuffle, including within-run temporal differencing. '
        'Paired S cells must have bitwise-identical decoded geometry. T0 pays per-endpoint index/degree overhead, so these are fixed-grammar mechanism savings, '
        'not gains against the strongest dense codec. Actual RMS can differ between T0 and T1. This is a one-field-per-corpus diagnostic, not a new holdout, '
        'a DP ablation, or a controlled timing comparison. The full quantization/identity/audit witnesses remain in the metadata.',
        '',
        '## Related methods and decoder scope',
        '',
        'The measured author cores are MDZ (2022), HRTC (2016), SPERR (2023), Mix-Piece (2024) and PFPL (2025). '
        'They remain attributed to their authors; our contribution is the bounded transport, compositions and measured orchestration. '
        'See the [reference coverage audit](../../cookbook/report.md#evidence) and '
        '[temporal prior art and integration plan](../../cookbook/report.md#temporal-allocation). '
        'TVMC and N4MC use a different surface-RD contract and are not assigned fabricated results in the original-ID trajectory table.',
        '',
        '“All methods” here means the predeclared twelve-policy common mesh catalogue and thirteen GrowFields candidates. '
        'The historical HPEZ/QoZ2 cloth addendum and per-frame Draco DT4D supplement remain in the previous scorecard; '
        'their timing is not refreshed or mixed into this cohort. PILOT-C and SPOP/SplineOP are identified as next comparisons in the related-work audit, '
        'not presented as measured baselines here.',
        '',
        'A common file extension is a container convention, not one numerical decoder. Built-in trajectory packets share `trajectory_codec.api.decode`, '
        'which dispatches by stored codec/version metadata. The new `trajectory_agent.archive.decode_archive` and `trajectory-archive` CLI '
        'dispatch supported bounded native and registered author archives, including the optional compact envelope. '
        'Streamed `.trc`, indexed `.mseq` and browser `.btrj` workflows retain their separate routes. Optional author packets require pinned external dependencies. '
        'The precise claim is **a common decoding interface for registered bounded archive formats**, not a universal decoder for every project output.',
        '',
        '## Resource and evidence contract',
        '',
        'Heavy phases run serially on one CPU with one numerical-library thread. Each phase has a 90-second CPU/wall ceiling, '
        '256 MiB numerical workspace, 768 MiB worker address-space cap and at most one 768 MiB author-child cap; '
        'the coordinator has a 384 MiB soft address-space cap. The declared combined 1,920 MiB address-space allowance is not a measured simultaneous RSS. '
        'Each main study has its own 2,700-second wall cap and 1 GiB disk cap, with a 272 MiB phase reserve. '
        'Failures are visible, have null winning bytes and cannot be selected. No scientific case is retried to repair a benchmark result.',
        '',
        '[Machine-readable aggregate](summary.json) · [Frozen source and metadata identities](source-manifest.json) · '
        '[Portable measured metadata](evidence/source-metadata.zip). '
        'Local original data, executables and compressed packet witnesses remain outside Git; their identities are recorded. '
        '[Reproduction and metadata-only table rebuilding](../../cookbook/report.md#evidence).',
        '',
        '[Previous scorecard and historical timing cohorts](../../cookbook/report.md#evidence) · [Benchmark index](../../cookbook/report.md#evidence)',
        '',
    ]
    return '\n'.join(text)


def readme_block(summary):
    rows = summary['rows']
    data = []
    grow = [r for r in rows if r['dataset'] == 'growfields' and r['complete']]
    authored = [
        r for r in grow if r['method'] in AUTHORS or r['method'].removeprefix('author-') in AUTHORS
    ]
    native = [r for r in grow if r not in authored]
    if native and authored:
        n = min(native, key=lambda r: r['complete_bytes'])
        a = min(authored, key=lambda r: r['complete_bytes'])
        percent = 100 * (n['complete_bytes'] / a['complete_bytes'] - 1)
        comparison = (
            f"{abs(percent):.2f}% {'more' if percent>0 else 'fewer'} bytes than {a['label']}"
        )
        data.append(
            [
                'GrowFields native candidate',
                f"**{n['complete_bytes']/1e6:.3f} MB** ({n['label']})",
                comparison,
                f"{n['encode_seconds']:.2f} / {n['decode_seconds']:.2f} s",
            ]
        )
    for corpus, title in [('cloth', 'Cloth'), ('dt4d', 'DeformingThings4D')]:
        current = next(
            r
            for r in rows
            if r['dataset'] == corpus
            and r['method'] == 'selector-four'
            and r['epsilon_ratio'] == 0.0005
        )
        authors = [
            r
            for r in rows
            if r['dataset'] == corpus
            and r['method'] in AUTHORS
            and r['epsilon_ratio'] == 0.0005
            and r['complete']
        ]
        if not current['complete'] or not authors:
            continue
        best = min(authors, key=lambda r: r['complete_bytes'])
        data.append(
            [
                title,
                f"**★ {current['complete_bytes']/1e6:.3f} MB ({current['raw_ratio']:.2f}×)**",
                f"**{100*(1-current['complete_bytes']/best['complete_bytes']):.2f}% fewer bytes** than {best['label']}",
                f"**{current['encode_seconds']:.2f} / {current['decode_seconds']:.2f} s**",
            ]
        )
    framing = summary['framing_transport']
    candidates = [r for r in framing['rows'] if r['status'] == 'pass']
    native = [r for r in candidates if r['method'] not in AUTHORS]
    author = [r for r in candidates if r['method'] in AUTHORS]
    extra = ''
    if native and author:
        n = min(native, key=lambda r: r['compact_bytes'])
        a = min(author, key=lambda r: r['compact_bytes'])
        difference = 100 * (n['compact_bytes'] / a['compact_bytes'] - 1)
        extra = (
            f"The optional **lossless framing follow-up** stores the same accepted {LABELS.get(n['method'],n['method'])} inner archive in "
            f"**{n['compact_bytes']:,} B**, versus **{a['compact_bytes']:,} B** for {LABELS[a['method']]} with the same envelope "
            f"({abs(difference):.2f}% {'more' if difference>0 else 'fewer'} bytes). "
            f"At the same 0.5-unit maximum-error ceiling, RMS is {n['paired_audits']['compact']['rms_error']:.5f} versus {a['paired_audits']['compact']['rms_error']:.5f}. "
            'This changes framing, not fitting; paired source-free decoding and full source audits are reported separately. '
            'Wrapper packing time is not whole encoder time.'
        )
    return '\n'.join(
        [
            '[Fresh matched three-dataset table, all methods and error ceilings](docs/cookbook/report.md#evidence)',
            '',
            table(
                [
                    'Dataset / tested path',
                    'Complete archive',
                    'Matched authored reference',
                    'Verified encode / decode',
                ],
                data,
            ),
            '',
            'One recorded baseline source cohort; three repetitions per encoder and isolated decoder. Mesh rows sum six complete fields at `ε = 0.0005 × D0`; '
            'GrowFields is one complete bake at 0.5 source units. All observations, identities, clocks, visibility and mesh topology are retained. '
            'Context widths and complete transports are documented in the full table. These development-known inputs do not establish universal SOTA.',
            '',
            '★ marks the shipped mesh selector. The GrowFields row is the smallest measured native candidate, not the browser transport or a new 13-way selector. '
            'The shipped [GrowFields browser demo](docs/cookbook/report.md#playback) remains **177,001 B (21.31× dense playback compression)**.',
            '',
            extra,
            '',
            '[Temporal contribution and related-work audit](docs/cookbook/report.md#temporal-allocation) · '
            '[Exact selector search-cost comparison](docs/cookbook/report.md#evidence) · '
            '[Common bounded archive decoder and compact CLI](docs/cookbook/report.md#archive-decoding)',
        ]
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--studies-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--update-readme', action='store_true')
    a = p.parse_args()
    out = a.output_dir.resolve()
    studies = a.studies_dir.resolve()
    reports = {
        name: read(studies / name / 'report.json') for name in ('cloth', 'dt4d', 'growfields')
    }
    protocols = {name: validate(r, name) for name, r in reports.items()}
    factorial = read(studies / 'factorial/report.json')
    protocols['factorial'] = validate_factorial(
        factorial, protocols['cloth']['source_sha256'], reports
    )
    framing = read(studies / 'framing/report.json')
    framing_protocol = validate_framing(
        framing, reports['growfields'], sha(studies / 'growfields/report.json')
    )
    for name, p in dict(protocols, framing=framing_protocol).items():
        if (
            read(studies / name / 'protocol.json') != p
            or sha(studies / name / 'measured-source.zip') != p['measured_source_zip_sha256']
        ):
            raise ValueError('Embedded protocol or measured source differs from stored witness')
        with zipfile.ZipFile(studies / name / 'measured-source.zip') as z:
            if set(z.namelist()) != set(p['source_sha256']) or any(
                hashlib.sha256(z.read(k)).hexdigest() != v for k, v in p['source_sha256'].items()
            ):
                raise ValueError('Measured numerical snapshot content differs')
    common = protocols['cloth']['source_sha256']
    if any(p['source_sha256'] != common for p in protocols.values()):
        raise ValueError('Main studies must share identical frozen numerical source')
    if any(
        p['hardware'] != protocols['cloth']['hardware']
        for name, p in protocols.items()
        if name != 'factorial'
    ):
        raise ValueError('Main studies must share hardware/runtime identity')
    extras = {}
    for name in ('round-plan.json', 'factorial-cases.json'):
        path = studies / name if (studies / name).exists() else studies.parent / name
        extras[name] = path
        read(path)
    if read(extras['round-plan.json'])['source_sha256'] != common:
        raise ValueError('Main study source differs from its premeasurement plan')
    recipe_sha = sha(extras['factorial-cases.json'])
    declared = next(
        s for s in read(extras['round-plan.json'])['studies'] if s['corpus'] == 'temporal-factorial'
    )
    if (
        declared['cases_sha256'] != recipe_sha
        or recipe_sha not in protocols['factorial']['evidence_sha256'].values()
    ):
        raise ValueError('Factorial recipe differs from original premeasurement declaration')
    result = dict(
        schema=1,
        new_experiments=True,
        rows=[r for name, report in reports.items() for r in aggregate(report, name)],
        studies={
            name: dict(
                status=r['status'],
                expected_cases=r['expected_cases'],
                finished_cases=r['finished_cases'],
                failed_cases=r['failed_cases'],
                protocol_sha256=r['protocol_sha256'],
                elapsed_seconds=r['elapsed_seconds'],
            )
            for name, r in reports.items()
        },
        all_cases_passed=all(r.get('all_cases_passed') is True for r in reports.values()),
        numerical_source_sha256=common,
        hardware=protocols['cloth']['hardware'],
        factorial=factorial,
        framing_transport=framing,
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / 'evidence').mkdir(exist_ok=True)
    source_files = {}
    with zipfile.ZipFile(
        out / 'evidence/source-metadata.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for name in [*protocols, 'framing']:
            for file in ('report.json', 'protocol.json', 'measured-source.zip'):
                path = studies / name / file
                key = name + '/' + file
                source_files[key] = sha(path)
                item = zipfile.ZipInfo(key, (1980, 1, 1, 0, 0, 0))
                item.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(item, path.read_bytes())
        for name, path in extras.items():
            source_files[name] = sha(path)
            item = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(item, path.read_bytes())
    builder_sha = sha(Path(__file__))
    (out / 'summary.json').write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n'
    )
    (out / 'source-manifest.json').write_text(
        json.dumps(
            dict(
                schema=1,
                sources=source_files,
                builder_sha256=builder_sha,
                html_helper_sha256=sha(Path(__file__).with_name('build_cross_dataset_report.py')),
                metadata_archive_sha256=sha(out / 'evidence/source-metadata.zip'),
            ),
            indent=2,
            sort_keys=True,
        )
        + '\n'
    )
    text = markdown(result)
    (out / 'README.md').write_text(text)
    (out / 'report.html').write_text(render_html(text))
    if a.update_readme:
        path = ROOT / 'README.md'
        old = path.read_text()
        start = '<!-- cross-dataset-results:start -->'
        end = '<!-- cross-dataset-results:end -->'
        if old.count(start) != 1 or old.count(end) != 1:
            raise ValueError('Need unique marked README result region')
        before, tail = old.split(start)
        _, after = tail.split(end)
        path.write_text(before + start + '\n' + readme_block(result) + '\n' + end + after)
    print(
        json.dumps(
            dict(
                output=str(out),
                cases=sum(r['finished_cases'] for r in reports.values()),
                all_cases_passed=result['all_cases_passed'],
            )
        )
    )


if __name__ == '__main__':
    main()
