#!/usr/bin/env python3
"""Build the round-two scientific report from saved JSON only; never encode.

Inputs may be raw JSON or gzip JSON. Hashes refer to exact uncompressed JSON
bytes, so the report can be rebuilt from the portable compressed evidence.
"""

from __future__ import annotations
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
import time

RATIOS = (0.0001, 0.0005, 0.001)
MIDDLE = 0.0005
RAW_BYTES = 63_673_848
DIRECT = 'Direct authored MDZ'
PREVIOUS = 'Expanded five-family portfolio'
ORACLE = 'Enlarged finite oracle (experimental)'
NEW = {'pfpl': 'PFPL', 'sperr': 'SPERR', 'mixpiece': 'Mix-Piece'}
NATIVE = (
    'uniform-linear',
    'greedy-linear',
    'dp-linear',
    'uniform-mixed',
    'greedy-mixed',
    'dp-mixed',
    'dp-count',
)
POLICIES = {
    'fixed': 'Fixed, one attempt',
    'bounded_two': 'Bounded, two attempts',
    'finite_oracle': 'New-family finite oracle',
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 16 << 20:
        raise ValueError('Expected a saved report of at most 16 MiB')
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rb') as handle:
        raw = handle.read((16 << 20) + 1)
    if len(raw) > 16 << 20:
        raise ValueError('Decompressed report exceeds 16 MiB')
    return json.loads(raw), sha(raw)


def number(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= 0
    )


def hexadecimal(value, length=64):
    return (
        isinstance(value, str)
        and len(value) == length
        and all(c in '0123456789abcdef' for c in value)
    )


def cost(rows):
    known = [r['cpu_seconds'] for r in rows if number(r.get('cpu_seconds'))]
    walls = [r['process_wall_seconds'] for r in rows if number(r.get('process_wall_seconds'))]
    return dict(
        attempts=len(rows),
        failed_attempts=sum(r['status'] != 'pass' for r in rows),
        known_cpu_seconds=sum(known),
        unknown_cpu_attempts=len(rows) - len(known),
        cpu_seconds=sum(known) if rows and len(known) == len(rows) else None,
        wall_seconds=sum(walls) if rows and len(walls) == len(rows) else None,
    )


def quality(row):
    return row.get('independent_audit', row.get('metrics', {}))


def aggregate(rows, samples, ratio, *, pilot=False):
    selected = [r for r in rows if r['epsilon_ratio'] == ratio]
    ids = {s['id'] for s in samples}
    if len({r['sample_id'] for r in selected}) != len(selected):
        raise ValueError('Duplicate aggregate sample')
    good = [r for r in selected if r['status'] == 'pass']
    complete = len(good) == len(ids) and {r['sample_id'] for r in good} == ids
    scales = {s['id']: s['initial_bbox_diagonal'] for s in samples}
    counts = {s['id']: (512 if pilot else s['shape'][0] * s['shape'][1]) for s in samples}
    result = dict(
        complete=complete,
        complete_bytes=sum(r['complete_bytes'] for r in good) if complete else None,
        passing=len(good),
        expected=len(ids),
        missing=len(ids) - len(selected),
        **cost(selected),
    )
    result.update(normalized_rms_percent=None, max_error_over_epsilon=None, rms_error=None)
    if complete:
        count = sum(counts.values())
        result.update(
            normalized_rms_percent=100
            * math.sqrt(
                sum(
                    counts[r['sample_id']] * (quality(r)['rms_error'] / scales[r['sample_id']]) ** 2
                    for r in good
                )
                / count
            ),
            max_error_over_epsilon=max(quality(r)['max_error'] / r['epsilon'] for r in good),
            rms_error=math.sqrt(
                sum(counts[r['sample_id']] * quality(r)['rms_error'] ** 2 for r in good) / count
            ),
        )
        result['raw_to_complete'] = (40128 if pilot else RAW_BYTES) / result['complete_bytes']
    else:
        result['raw_to_complete'] = None
    return result


def validate(report, *, pilot=False):
    if report.get('status') != 'complete':
        raise ValueError(
            'Only completed studies may be rendered; failed trials remain valid evidence'
        )
    flags = (
        (
            'source_unchanged',
            'binary_unchanged',
            'evidence_unchanged',
            'prepared_unchanged',
            'author_source_unchanged',
        )
        if pilot
        else ('source_unchanged', 'evidence_unchanged')
    )
    if any(report.get(k) is not True for k in flags):
        raise ValueError('Study source/data/provenance changed')
    if not pilot and not all(report.get('decoders_unchanged', {}).values()):
        raise ValueError('Author decoder changed')
    protocol = report['protocol']
    samples = protocol['samples']
    by_id = {s['id']: s for s in samples}
    if len(by_id) != 9 or sum(s['split'] == 'evaluation' for s in samples) != 6:
        raise ValueError('Expected the frozen three-calibration/six-evaluation split')
    seen = set()
    for row in report['rows']:
        sid = row['sample_id']
        key = (sid, row['epsilon_ratio'], row['method'], row['profile'])
        if key in seen or sid not in by_id or row['split'] != by_id[sid]['split']:
            raise ValueError('Duplicate or unexpected measured row')
        seen.add(key)
        s = by_id[sid]
        if row['epsilon_ratio'] not in RATIOS or not math.isclose(
            row['epsilon'], row['epsilon_ratio'] * s['initial_bbox_diagonal'], rel_tol=1e-12
        ):
            raise ValueError('Measured error normalization differs')
        if not number(row.get('process_wall_seconds')):
            raise ValueError('Every attempted trial needs charged process wall time')
        if row.get('cpu_seconds') is not None and not number(row['cpu_seconds']):
            raise ValueError('CPU measurements must be finite or explicitly unavailable')
        if row['status'] != 'pass':
            if row.get('complete_bytes') is not None:
                raise ValueError('Failed trial advertises an archive size')
            continue
        m = row['metrics']
        q = quality(row)
        wanted = [8, 64, 3] if pilot else s['shape']
        if (
            type(row.get('complete_bytes')) is not int
            or row['complete_bytes'] <= 0
            or m.get('complete_bytes') != row['complete_bytes']
            or not hexadecimal(row.get('archive_sha256'))
            or m.get('source_shape') != wanted
            or m.get('full_coverage') is not True
            or not m.get('audit_passed')
            or m.get('visible_samples') != wanted[0] * wanted[1]
            or not all(number(q.get(k)) for k in ('max_error', 'rms_error'))
            or q['max_error'] > row['epsilon']
        ):
            raise ValueError('Passing archive lacks complete float32/error/coverage evidence')
        if pilot:
            if (
                q.get('exact_original_timestamps') is not True
                or q.get('exact_original_track_ids') is not True
                or q.get('audit_passed') is not True
                or q.get('full_coverage') is not True
            ):
                raise ValueError('Pilot fresh source-free replay audit missing')
            if row['method'] == 'native':
                if m.get('options') != dict(
                    quantization_ratio=0.5,
                    storage_layout='absolute',
                    compression='zstd',
                    level=3,
                    threads=1,
                ):
                    raise ValueError('Native allocator left the shared grammar/framing')
                segments, controls = m['segments'], m['stored_control_vectors']
                qbytes = (m['segment_payload_bytes'] - 5 * segments) / (3 * controls)
                histogram = m['degree_histogram']
                if (
                    qbytes not in (4, 8)
                    or sum(histogram.values()) != segments
                    or controls != 8 + sum(int(k) * v for k, v in histogram.items())
                    or m['preentropy_bytes']
                    != m['additive_arc_bytes'] + 8 * 3 * qbytes + 2 * 9 * 8 + 64 * 8 + 8 * 4
                    or m['temporal_payload_bytes'] + 544 != m['preentropy_bytes']
                ):
                    raise ValueError(
                        'Native pre-entropy/count accounting differs from actual grammar'
                    )
    expected = {
        (s['id'], r, m, p)
        for s in samples
        for r in (RATIOS if s['split'] == 'evaluation' else (MIDDLE,))
        for m, profiles in protocol['profiles'].items()
        for p in profiles
    }
    if not pilot:
        eligible = {m for m, v in report['selections'].items() if v['status'] == 'selected'}
        expected = {
            key
            for key in expected
            if by_id[key[0]]['split'] == 'calibration'
            or (key[2] in eligible and key[3] == report['selections'][key[2]]['profile'])
        }
    if seen != expected:
        raise ValueError('Saved study does not contain exactly the predeclared attempted trials')
    if pilot and (len(report['rows']) != 168 or tuple(protocol['profiles']['native']) != NATIVE):
        raise ValueError('Incomplete or changed predeclared knot pilot')
    return [s for s in samples if s['split'] == 'evaluation']


def validate_selection(report):
    """Check chosen profiles against calibration only, without importing codecs."""
    cal_ids = {s['id'] for s in report['protocol']['samples'] if s['split'] == 'calibration'}
    eligible = {}
    for method, profiles in report['protocol']['profiles'].items():
        candidates = []
        for index, profile in enumerate(profiles):
            rows = [
                r
                for r in report['rows']
                if r['split'] == 'calibration' and r['method'] == method and r['profile'] == profile
            ]
            if len(rows) != 3 or {r['sample_id'] for r in rows} != cal_ids:
                raise ValueError('Calibration profile was not completely attempted')
            if all(r['status'] == 'pass' for r in rows):
                candidates.append((sum(r['complete_bytes'] for r in rows), index, profile))
        selection = report['selections'][method]
        if candidates:
            size, _, profile = min(candidates)
            if (
                selection['status'] != 'selected'
                or selection['profile'] != profile
                or selection['calibration_complete_bytes'] != size
            ):
                raise ValueError('Family profile differs from frozen calibration selection')
            eligible[method] = profile
        elif selection['status'] == 'selected':
            raise ValueError('Failed calibration profile was selected')
    policy = report['selector_policy']
    if (
        policy.get('selected_profiles') != eligible
        or set(policy['oracle_methods']) != set(eligible)
        or policy['bounded_methods'] != policy['oracle_methods'][:2]
        or policy['fixed_method'] != (policy['oracle_methods'][0] if eligible else None)
    ):
        raise ValueError('Selector replay differs from frozen family/profile catalogue')
    for row in report['rows']:
        if row['split'] == 'evaluation' and (
            row['method'] not in eligible or row['profile'] != eligible[row['method']]
        ):
            raise ValueError('Evaluation retuned a calibrated profile')
    return eligible


def verify_replay(report, samples):
    """Independently check charged replay sums using saved attempted rows only."""
    lookup = {
        (r['sample_id'], r['epsilon_ratio'], r['method']): r
        for r in report['rows']
        if r['split'] == 'evaluation'
    }
    policy = report['selector_policy']
    recorded = report['selector_replay']
    seen = set()
    for case in recorded['cases']:
        key = case['sample_id'], case['epsilon_ratio']
        if key in seen:
            raise ValueError('Duplicate selector replay case')
        seen.add(key)
        for label, methods in [
            ('fixed', [policy['fixed_method']] if policy['fixed_method'] else []),
            ('bounded_two', policy['bounded_methods']),
            ('finite_oracle', policy['oracle_methods']),
        ]:
            rows = [lookup[(key[0], key[1], m)] for m in methods]
            passing = [r for r in rows if r['status'] == 'pass']
            best = min(passing, key=lambda r: r['complete_bytes']) if passing else None
            r = case['policies'][label]
            unknown = sum(x.get('cpu_seconds') is None for x in rows)
            cpu = sum(x['cpu_seconds'] for x in rows) if not unknown else None
            if (
                r['attempts'] != len(rows)
                or r['failures'] != sum(x['status'] != 'pass' for x in rows)
                or r['complete_bytes'] != (best['complete_bytes'] if best else None)
                or r['method'] != (best['method'] if best else None)
                or r['unknown_cpu_attempts'] != unknown
                or not math.isclose(
                    r['known_cpu_seconds'],
                    sum(x.get('cpu_seconds') or 0 for x in rows),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
                or not math.isclose(
                    r['charged_process_wall_seconds'],
                    sum(x['process_wall_seconds'] for x in rows),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
                or ((r['charged_cpu_seconds'] is None) != (cpu is None))
                or (
                    cpu is not None
                    and not math.isclose(
                        r['charged_cpu_seconds'], cpu, rel_tol=1e-12, abs_tol=1e-12
                    )
                )
            ):
                raise ValueError('Selector replay mischarges attempts/failures/unknown CPU')
    if seen != {(s['id'], r) for s in samples for r in RATIOS}:
        raise ValueError('Selector replay clip/tolerance coverage differs')
    for a in recorded['aggregates']:
        rows = [
            c['policies'][a['policy']]
            for c in recorded['cases']
            if c['epsilon_ratio'] == a['epsilon_ratio']
        ]
        complete = all(x['status'] == 'pass' and x['evidence_complete'] for x in rows)
        if (
            a['complete_bytes'] != (sum(x['complete_bytes'] for x in rows) if complete else None)
            or a['attempts'] != sum(x['attempts'] for x in rows)
            or a['failed_attempts'] != sum(x['failures'] for x in rows)
            or a['unknown_cpu_attempts'] != sum(x['unknown_cpu_attempts'] for x in rows)
            or not math.isclose(
                a['charged_process_wall_seconds'],
                sum(x['charged_process_wall_seconds'] for x in rows),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        ):
            raise ValueError('Selector aggregate miscounts saved cases')


def build_summary(codecs, knots, previous, hashes):
    full_samples = validate(codecs)
    pilot_samples = validate(knots, pilot=True)
    selected_profiles = validate_selection(codecs)
    verify_replay(codecs, full_samples)
    if {s['id'] for s in full_samples} != {s['id'] for s in pilot_samples}:
        raise ValueError('Whole-field and diagnostic clip identities differ')
    if sum(s['raw_geometry_bytes'] for s in full_samples) != RAW_BYTES:
        raise ValueError('Raw complete-geometry denominator changed')
    scales = {s['id']: s['initial_bbox_diagonal'] for s in full_samples}
    for s in pilot_samples:
        if s['initial_bbox_diagonal'] != scales[s['id']]:
            raise ValueError('Pilot used a window-specific error scale')
    methods = {}
    for name in (DIRECT, PREVIOUS):
        methods[name] = {}
        for ratio in RATIOS:
            old = previous['aggregates'][name][str(ratio)]
            if not old['complete'] or old['raw_geometry_bytes'] != RAW_BYTES:
                raise ValueError('Historical reference incomplete')
            methods[name][str(ratio)] = dict(
                old,
                max_error_over_epsilon=None,
                cpu_seconds=None,
                wall_seconds=None,
                known_cpu_seconds=None,
                unknown_cpu_attempts=None,
                attempts=None,
                failed_attempts=None,
                missing=0,
                historical_summary_only=True,
            )
    for method, label in NEW.items():
        rows = [r for r in codecs['rows'] if r['split'] == 'evaluation' and r['method'] == method]
        methods[label] = {str(r): aggregate(rows, full_samples, r) for r in RATIOS}
    old_winners = {(w['sample_id'], w['epsilon_ratio']): w for w in previous['winners']}
    if (
        len(old_winners) != 18
        or len(previous['winners']) != 18
        or set(old_winners) != {(s['id'], r) for s in full_samples for r in RATIOS}
    ):
        raise ValueError('Historical winners use different clip/tolerance identities')
    for ratio in RATIOS:
        if (
            sum(w['complete_bytes'] for w in previous['winners'] if w['epsilon_ratio'] == ratio)
            != methods[PREVIOUS][str(ratio)]['complete_bytes']
        ):
            raise ValueError('Historical aggregate differs from saved winners')
    eval_lookup = {
        (r['sample_id'], r['epsilon_ratio'], r['method']): r
        for r in codecs['rows']
        if r['split'] == 'evaluation'
    }
    winners = []
    winner_rows = []
    for s in full_samples:
        for ratio in RATIOS:
            old = old_winners[(s['id'], ratio)]
            if (
                not hexadecimal(old['archive_sha256'])
                or not number(old['max_error'])
                or old['max_error'] > ratio * s['initial_bbox_diagonal']
            ):
                raise ValueError('Historical portfolio winner lacks valid archive/error evidence')
            candidates = [
                dict(
                    sample_id=s['id'],
                    epsilon_ratio=ratio,
                    method=old['winner'],
                    profile=old['winner'],
                    status='pass',
                    complete_bytes=old['complete_bytes'],
                    archive_sha256=old['archive_sha256'],
                    epsilon=ratio * s['initial_bbox_diagonal'],
                    metrics=dict(max_error=old['max_error'], rms_error=old['rms_error']),
                    from_previous_portfolio=True,
                )
            ]
            candidates += [
                eval_lookup[(s['id'], ratio, m)]
                for m in NEW
                if (s['id'], ratio, m) in eval_lookup
                and eval_lookup[(s['id'], ratio, m)]['status'] == 'pass'
            ]
            best = min(candidates, key=lambda r: r['complete_bytes'])
            winner_rows.append(best)
            winners.append(
                dict(
                    sample_id=s['id'],
                    epsilon_ratio=ratio,
                    winner=best['method'] + '/' + best['profile']
                    if not best.get('from_previous_portfolio')
                    else best['method'],
                    complete_bytes=best['complete_bytes'],
                    archive_sha256=best['archive_sha256'],
                    max_error=quality(best)['max_error'],
                    rms_error=quality(best)['rms_error'],
                    previous_portfolio_bytes=old['complete_bytes'],
                    new_family_won=not bool(best.get('from_previous_portfolio')),
                )
            )
    methods[ORACLE] = {}
    for ratio in RATIOS:
        a = aggregate(winner_rows, full_samples, ratio)
        # Selecting the smallest archive is not the complete cost of searching
        # the old five-family pool plus the new engines. That cost is unavailable.
        a.update(
            cpu_seconds=None,
            wall_seconds=None,
            known_cpu_seconds=None,
            unknown_cpu_attempts=None,
            attempts=None,
            failed_attempts=None,
            search_cost_available=False,
        )
        methods[ORACLE][str(ratio)] = a
    sampled_rd = []
    for name, values in methods.items():
        for ratio in RATIOS:
            a = values[str(ratio)]
            if a['complete_bytes'] is not None:
                sampled_rd.append(
                    dict(
                        method=name,
                        epsilon_ratio=ratio,
                        complete_bytes=a['complete_bytes'],
                        normalized_rms_percent=a['normalized_rms_percent'],
                    )
                )
    for point in sampled_rd:
        point['dominated_by'] = [
            dict(method=p['method'], epsilon_ratio=p['epsilon_ratio'])
            for p in sampled_rd
            if p['complete_bytes'] <= point['complete_bytes']
            and p['normalized_rms_percent'] <= point['normalized_rms_percent']
            and (
                p['complete_bytes'] < point['complete_bytes']
                or not math.isclose(
                    p['normalized_rms_percent'], point['normalized_rms_percent'], rel_tol=1e-12
                )
            )
        ]
    allocation = {}
    for profile in NATIVE:
        rows = [
            r
            for r in knots['rows']
            if r['split'] == 'evaluation' and r['method'] == 'native' and r['profile'] == profile
        ]
        allocation[profile] = {}
        for ratio in RATIOS:
            a = aggregate(rows, pilot_samples, ratio, pilot=True)
            these = [r for r in rows if r['epsilon_ratio'] == ratio]
            for key in (
                'preentropy_bytes',
                'additive_arc_bytes',
                'segments',
                'stored_control_vectors',
                'dense_position_vectors',
            ):
                a[key] = sum(r['metrics'][key] for r in these) if a['complete'] else None
            allocation[profile][str(ratio)] = a
    native_lookup = {
        (r['sample_id'], r['epsilon_ratio'], r['profile']): r
        for r in knots['rows']
        if r['split'] == 'evaluation' and r['method'] == 'native'
    }
    comparisons = dict(expected_cases=18, checked_cases=0, violations=[], post_zstd_reversals=[])
    for s in pilot_samples:
        for ratio in RATIOS:
            rows = {p: native_lookup[(s['id'], ratio, p)] for p in NATIVE}
            if not all(r['status'] == 'pass' for r in rows.values()):
                continue
            comparisons['checked_cases'] += 1
            for dp, others, metric in [
                ('dp-linear', ('uniform-linear', 'greedy-linear'), 'preentropy_bytes'),
                ('dp-mixed', tuple(p for p in NATIVE if p != 'dp-mixed'), 'preentropy_bytes'),
                ('dp-count', tuple(p for p in NATIVE if p != 'dp-count'), 'segments'),
            ]:
                for other in others:
                    if rows[dp]['metrics'][metric] > rows[other]['metrics'][metric]:
                        comparisons['violations'].append(
                            dict(
                                sample_id=s['id'],
                                epsilon_ratio=ratio,
                                optimizer=dp,
                                comparator=other,
                                metric=metric,
                            )
                        )
            for dp, other in [
                ('dp-linear', 'greedy-linear'),
                ('dp-linear', 'uniform-linear'),
                ('dp-mixed', 'greedy-mixed'),
                ('dp-mixed', 'uniform-mixed'),
                ('dp-mixed', 'dp-count'),
            ]:
                if rows[dp]['complete_bytes'] > rows[other]['complete_bytes']:
                    comparisons['post_zstd_reversals'].append(
                        dict(
                            sample_id=s['id'],
                            epsilon_ratio=ratio,
                            optimizer=dp,
                            comparator=other,
                            optimizer_bytes=rows[dp]['complete_bytes'],
                            comparator_bytes=rows[other]['complete_bytes'],
                        )
                    )
    comparisons['verified'] = comparisons['checked_cases'] == 18 and not comparisons['violations']
    comparisons['post_zstd_compared_pairs'] = [
        ('dp-linear', 'greedy-linear'),
        ('dp-linear', 'uniform-linear'),
        ('dp-mixed', 'greedy-mixed'),
        ('dp-mixed', 'uniform-mixed'),
        ('dp-mixed', 'dp-count'),
    ]
    diagnostic_example = None
    for s in pilot_samples:
        for ratio in RATIOS:
            group = {
                p: native_lookup[(s['id'], ratio, p)]
                for p in ('greedy-mixed', 'dp-mixed', 'dp-count')
            }
            if not all(r['status'] == 'pass' for r in group.values()):
                continue
            greedy, dp = group['greedy-mixed']['metrics'], group['dp-mixed']['metrics']
            if (
                dp['segments'] > greedy['segments']
                and dp['stored_control_vectors'] < greedy['stored_control_vectors']
                and dp['preentropy_bytes'] < greedy['preentropy_bytes']
            ):
                diagnostic_example = dict(
                    sample_id=s['id'],
                    epsilon_ratio=ratio,
                    profiles={
                        p: {
                            k: r['metrics'][k]
                            for k in (
                                'segments',
                                'stored_control_vectors',
                                'preentropy_bytes',
                                'complete_bytes',
                                'additive_arc_bytes',
                            )
                        }
                        for p, r in group.items()
                    },
                )
                break
        if diagnostic_example:
            break
    all_native = {
        (r['sample_id'], r['epsilon_ratio'], r['profile']): r
        for r in knots['rows']
        if r['method'] == 'native'
    }
    all_checks = dict(
        expected_byte_groups=42,
        checked_byte_groups=0,
        byte_violations=[],
        expected_count_groups=21,
        checked_count_groups=0,
        count_violations=[],
    )
    for s in knots['protocol']['samples']:
        for ratio in RATIOS if s['split'] == 'evaluation' else (MIDDLE,):
            group = {p: all_native[(s['id'], ratio, p)] for p in NATIVE}
            for grammar in ('linear', 'mixed'):
                names = ['uniform-' + grammar, 'greedy-' + grammar, 'dp-' + grammar]
                if not all(group[p]['status'] == 'pass' for p in names):
                    continue
                all_checks['checked_byte_groups'] += 1
                if group[names[2]]['metrics']['preentropy_bytes'] > min(
                    group[p]['metrics']['preentropy_bytes'] for p in names[:2]
                ):
                    all_checks['byte_violations'].append(
                        dict(sample_id=s['id'], epsilon_ratio=ratio, grammar=grammar)
                    )
            if all(r['status'] == 'pass' for r in group.values()):
                all_checks['checked_count_groups'] += 1
                if group['dp-count']['metrics']['segments'] > min(
                    r['metrics']['segments'] for r in group.values()
                ):
                    all_checks['count_violations'].append(
                        dict(sample_id=s['id'], epsilon_ratio=ratio)
                    )
    all_checks['verified'] = (
        all_checks['checked_byte_groups'] == 42
        and all_checks['checked_count_groups'] == 21
        and not all_checks['byte_violations']
        and not all_checks['count_violations']
    )
    comparisons['all_split_objective_checks'] = all_checks
    compressed_counterexample = next(
        (
            x
            for x in comparisons['post_zstd_reversals']
            if x['epsilon_ratio'] == MIDDLE
            and x['optimizer'] == 'dp-linear'
            and x['comparator'] == 'greedy-linear'
        ),
        None,
    )
    bbrows = [r for r in knots['rows'] if r['split'] == 'evaluation' and r['method'] == 'bbsolver']
    bb = {}
    for ratio in RATIOS:
        a = aggregate(bbrows, pilot_samples, ratio, pilot=True)
        these = [r for r in bbrows if r['epsilon_ratio'] == ratio]
        for key, path in [
            ('key_count', ('counts', 'key_count')),
            ('segment_count', ('counts', 'segment_count')),
            ('key_json_bytes', ('key_json_bytes',)),
            ('uncompressed_payload_bytes', ('uncompressed_payload_bytes',)),
        ]:
            total = 0
            if a['complete']:
                for row in these:
                    value = row['metrics']
                    for k in path:
                        value = value[k]
                    total += value
            a[key] = total if a['complete'] else None
        bb[str(ratio)] = a
    bb_successes = []
    for row in knots['rows']:
        if row['method'] != 'bbsolver' or row['status'] != 'pass':
            continue
        m = row['metrics']
        q = quality(row)
        bb_successes.append(
            dict(
                sample_id=row['sample_id'],
                split=row['split'],
                epsilon_ratio=row['epsilon_ratio'],
                complete_bytes=row['complete_bytes'],
                archive_sha256=row['archive_sha256'],
                key_count=m['counts']['key_count'],
                segments=m['counts']['segment_count'],
                temporal_ease_scalars=m['counts']['temporal_ease_scalars'],
                spatial_tangent_scalars=m['counts']['spatial_tangent_scalars'],
                key_json_bytes=m['key_json_bytes'],
                max_error_over_epsilon=q['max_error'] / row['epsilon'],
                rms_error=q['rms_error'],
                cpu_seconds=row.get('cpu_seconds'),
                wall_seconds=row['process_wall_seconds'],
            )
        )
    failures = [
        dict(
            experiment=label,
            **{
                k: r.get(k)
                for k in (
                    'trial_id',
                    'sample_id',
                    'split',
                    'epsilon_ratio',
                    'method',
                    'profile',
                    'status',
                    'error_type',
                    'error',
                    'cpu_seconds',
                    'process_wall_seconds',
                )
            },
        )
        for label, report in [('whole-field', codecs), ('allocation', knots)]
        for r in report['rows']
        if r['status'] != 'pass'
    ]
    for failure in failures:
        if failure['method'] == 'bbsolver' and 'Key span does not preserve pilot endpoints' in (
            failure.get('error') or ''
        ):
            failure['classification'] = 'adapter-envelope-rejection'
        elif failure.get('error_type') == 'TimeoutError' or failure['status'] == 'budget_failure':
            failure['classification'] = 'budget-limit'
        else:
            failure['classification'] = 'runtime-or-validation-failure'
    inputs = {
        name: dict(raw_json_sha256=h, hash_scope='exact uncompressed JSON bytes', link=link)
        for name, h, link in [
            ('codec_study', hashes[0], 'evidence/codec-study.json.gz'),
            ('knot_study', hashes[1], 'evidence/knot-study.json.gz'),
            ('previous_summary', hashes[2], '../morton-lattice/summary.json'),
        ]
    }
    return dict(
        schema=1,
        scope='Incremental development on the same three calibration/six already-seen evaluation clips; no unseen-data or universal-optimality claim',
        inputs=inputs,
        raw_geometry_bytes=RAW_BYTES,
        full_field=methods,
        sampled_rate_distortion=sampled_rd,
        selected_profiles=selected_profiles,
        selector_policy=codecs['selector_policy'],
        selector_replay=codecs['selector_replay'],
        experimental_oracle_winners=winners,
        native_allocation=allocation,
        allocation_comparisons=comparisons,
        allocation_example=diagnostic_example,
        compressed_counterexample=compressed_counterexample,
        bbsolver=bb,
        bbsolver_successful_cases=bb_successes,
        trial_status_counts={
            label: dict(Counter(r['status'] for r in report['rows']))
            for label, report in [('whole-field', codecs), ('allocation', knots)]
        },
        failed_trials=failures,
        limits=dict(
            whole_field=codecs['protocol']['limits'], allocation=knots['protocol']['limits']
        ),
        measured_source_sha256=dict(
            whole_field=codecs['protocol']['source_sha256'],
            allocation=knots['protocol']['source_sha256'],
        ),
        provenance=dict(
            no_source_arrays_loaded=True,
            no_codec_execution=True,
            build_script_sha256=sha(Path(__file__).read_bytes()),
        ),
    )


def add_supplement(summary, supplement, digest, knots):
    """Keep corrected envelope validation separate from immutable original rows."""
    if (
        supplement.get('schema') != 1
        or supplement.get('status') != 'complete'
        or supplement.get('original_study_sha256')
        != summary['inputs']['knot_study']['raw_json_sha256']
        or not isinstance(supplement.get('rows'), list)
        or any(
            supplement.get(k) is not True
            for k in (
                'source_unchanged',
                'binary_unchanged',
                'evidence_unchanged',
                'author_source_unchanged',
            )
        )
    ):
        raise ValueError('Validation supplement does not identify this completed original study')
    original = {r['trial_id']: r for r in knots['rows']}
    seen = set()
    for row in supplement['rows']:
        old = original.get(row.get('original_trial_id'))
        if (
            old is None
            or old['method'] != 'bbsolver'
            or old['status'] == 'pass'
            or row.get('sample_id') != old['sample_id']
            or row.get('epsilon_ratio') != old['epsilon_ratio']
            or row['original_trial_id'] in seen
        ):
            raise ValueError('Supplement must name a distinct unsuccessful original bbsolver trial')
        seen.add(row['original_trial_id'])
        if row['status'] == 'pass':
            m, q = row['metrics'], quality(row)
            if (
                type(row.get('complete_bytes')) is not int
                or row['complete_bytes'] <= 0
                or not hexadecimal(row.get('archive_sha256'))
                or m.get('complete_bytes') != row['complete_bytes']
                or m.get('author_commit') != knots['protocol']['author']['author_commit']
                or m.get('source_shape') != [8, 64, 3]
                or not m.get('full_coverage')
                or not m.get('audit_passed')
                or not all(number(q.get(k)) for k in ('max_error', 'rms_error'))
                or q['max_error'] > old['epsilon']
                or q.get('exact_original_timestamps') is not True
                or q.get('exact_original_track_ids') is not True
            ):
                raise ValueError(
                    'Corrected validation lacks fresh original-f32 identity/error audit'
                )
        elif row.get('complete_bytes') is not None:
            raise ValueError('Unsuccessful supplemental validation advertises archive bytes')
    summary['validation_supplement'] = supplement
    summary['inputs']['validation_supplement'] = dict(
        raw_json_sha256=digest,
        hash_scope='exact uncompressed JSON bytes',
        link='evidence/validation-supplement.json.gz',
    )


def add_runtime_followup(summary, followup, digest, original):
    """Runtime-only Mix-Piece study stays separate from original policy replay."""
    samples = validate(followup)
    chosen = validate_selection(followup)
    verify_replay(followup, samples)
    if (
        set(followup['protocol']['methods']) != {'mixpiece'}
        or set(chosen) != {'mixpiece'}
        or followup['protocol']['data_manifest_sha256']
        != original['protocol']['data_manifest_sha256']
        or followup['protocol']['methods']['mixpiece']['author_commit']
        != original['protocol']['methods']['mixpiece']['author_commit']
        or followup['protocol']['source_sha256']['trajectory_codec/author/reference_mixpiece.py']
        != original['protocol']['source_sha256']['trajectory_codec/author/reference_mixpiece.py']
    ):
        raise ValueError('Mix-Piece runtime follow-up changed the authored/numerical/data contract')
    before = original['protocol']['methods']['mixpiece']['decoder_files_sha256']
    after = followup['protocol']['methods']['mixpiece']['decoder_files_sha256']
    jars = {p: h for p, h in before.items() if p.endswith('.jar')}
    if not jars or any(after.get(p) != h for p, h in jars.items()):
        raise ValueError('Runtime follow-up used different author JAR files')
    old_samples = {s['id']: s for s in original['protocol']['samples']}
    if any(
        s['shape'] != old_samples[s['id']]['shape']
        or s['initial_bbox_diagonal'] != old_samples[s['id']]['initial_bbox_diagonal']
        for s in samples
    ):
        raise ValueError('Runtime follow-up used different complete-cloth geometry')
    rows = [r for r in followup['rows'] if r['split'] == 'evaluation']
    summary['mixpiece_runtime_followup'] = dict(
        scope='Separate runtime allocator experiment; original selector replay and enlarged oracle remain unchanged',
        selected_profile=chosen['mixpiece'],
        aggregates={str(r): aggregate(rows, samples, r) for r in RATIOS},
        trial_status_counts=dict(Counter(r['status'] for r in followup['rows'])),
        failed_trials=[
            {
                k: r.get(k)
                for k in (
                    'trial_id',
                    'sample_id',
                    'split',
                    'epsilon_ratio',
                    'status',
                    'error_type',
                    'error',
                    'cpu_seconds',
                    'process_wall_seconds',
                )
            }
            for r in followup['rows']
            if r['status'] != 'pass'
        ],
        source_sha256=followup['protocol']['source_sha256'],
        author_identity=followup['protocol']['methods']['mixpiece'],
    )
    summary['inputs']['mixpiece_runtime_study'] = dict(
        raw_json_sha256=digest,
        hash_scope='exact uncompressed JSON bytes',
        link='evidence/mixpiece-runtime-study.json.gz',
    )


def table(headers, rows):
    return '\n'.join(
        [
            '| ' + ' | '.join(headers) + ' |',
            '| ' + ' | '.join('---' for _ in headers) + ' |',
            *['| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows],
        ]
    )


def fmt(value, digits=3):
    return '—' if value is None else f'{value:,.{digits}f}'


def mb(value):
    return '—' if value is None else f'{value/1e6:.3f}'


def saving(new, old):
    return None if new is None or old is None else 1 - new / old


def change(value):
    return (
        'unavailable'
        if value is None
        else 'no byte change'
        if abs(value) < 1e-12
        else f'{100*abs(value):.2f}% {"fewer" if value>=0 else "more"} bytes'
    )


def cpu_text(row):
    if row.get('known_cpu_seconds') is None:
        return 'not available'
    if row.get('unknown_cpu_attempts'):
        return f'{row["known_cpu_seconds"]:.2f} known + {row["unknown_cpu_attempts"]} unknown'
    return fmt(row.get('cpu_seconds'), 2)


def write_readme(summary, output):
    f = summary['full_field']
    mid = str(MIDDLE)
    candidates = [
        (a[mid]['complete_bytes'], name)
        for name, a in f.items()
        if name in NEW.values() and a[mid]['complete']
    ]
    best = min(candidates)[1] if candidates else None
    old = f[PREVIOUS][mid]
    enlarged = f[ORACLE][mid]
    native = summary['native_allocation']
    checks = summary['allocation_comparisons']
    bb_all_failures = [r for r in summary['failed_trials'] if r['method'] == 'bbsolver']
    lines = [
        '# Author codecs and discrete allocation: measured results',
        '',
        'This study asks two different questions: which encoder stores complete dense cloth trajectories most compactly, and whether global knot allocation helps when the representation is held fixed. All results use the existing three calibration and six evaluation clips. These clips have already informed development; this is an incremental comparison, not an unseen-data claim.',
        '',
        '![Complete-field storage, measured distortion, allocation and selector cost](figures/round2.png)',
        '',
        f'At the middle tolerance (`epsilon/D0 = 0.05%`), the previous five-family portfolio stores **{mb(old["complete_bytes"])} MB** and the enlarged experimental finite oracle stores **{mb(enlarged["complete_bytes"])} MB** ({change(saving(enlarged["complete_bytes"],old["complete_bytes"]))}). The enlarged oracle uses saved winners from the old portfolio plus the newly measured engines; it is not a newly integrated production selector.',
        '',
    ]
    retained = sum(not w['new_family_won'] for w in summary['experimental_oracle_winners'])
    lines += [
        f'The existing five-family portfolio retains the winner in **{retained}/18** clip/tolerance cases after adding PFPL, SPERR and Mix-Piece. This supports its competitiveness on this corpus; it is not a universal codec ranking.',
        '',
    ]
    if best:
        a = f[best][mid]
        lines += [
            f'The smallest new standalone family at this tolerance is **{best}**, at **{mb(a["complete_bytes"])} MB**, with measured normalized RMS error **{fmt(a["normalized_rms_percent"],5)}% of D0**. This is {change(saving(a["complete_bytes"],f[DIRECT][mid]["complete_bytes"]))} than direct authored MDZ. The rate–distortion panel uses actual measured error, so a storage improvement is not presented as dominance at equal distortion.',
            '',
        ]
    pfpl_points = [p for p in summary['sampled_rate_distortion'] if p['method'] == 'PFPL']
    sperr_tight = next(
        (
            p
            for p in summary['sampled_rate_distortion']
            if p['method'] == 'SPERR' and p['epsilon_ratio'] == RATIOS[0]
        ),
        None,
    )
    if pfpl_points and all(
        any(d['method'] == PREVIOUS for d in p['dominated_by']) for p in pfpl_points
    ):
        lines += [
            'At all three sampled PFPL points, the previous portfolio uses fewer bytes and also has lower measured RMS. '
            + (
                f"SPERR's tightest point remains nondominated in this sampled set: **{sperr_tight['normalized_rms_percent']:.8f}% RMS / D0**, below every measured portfolio point."
                if sperr_tight and not sperr_tight['dominated_by']
                else ''
            )
            + ' These are comparisons between actual sampled points; no equal-RMS interpolation is assumed.',
            '',
        ]
    replay_mid = {
        a['policy']: a
        for a in summary['selector_replay']['aggregates']
        if a['epsilon_ratio'] == MIDDLE
    }
    bounded, oracle = replay_mid['bounded_two'], replay_mid['finite_oracle']
    if bounded['comparison_complete'] and oracle['comparison_complete']:
        regret = bounded['complete_bytes'] / oracle['complete_bytes'] - 1
        lines += [
            f"Within the new three-family catalogue, the calibrated two-attempt policy stores **{mb(bounded['complete_bytes'])} MB**, within **{100*regret:.2f}%** of its finite oracle, while charging **{fmt(bounded['charged_cpu_seconds'],2)} versus {fmt(oracle['charged_cpu_seconds'],2)} CPU seconds** at the middle tolerance. These are replayed full-trial costs, not a wall-clock speedup inferred from reused measurements.",
            '',
        ]
    lines += [
        '## Complete-field storage',
        '',
        'Every archive includes all 240 original float32 frames, every original vertex, exact float64 times, one lossless static topology and all required stream/settings/model/framing bytes. The six-clip raw denominator is **63,673,848 bytes** (63.674 decimal MB). Tolerance uses the complete initial-mesh bounding-box diagonal `D0`; world-coordinate units are unchanged. Scalar codecs receive at most `epsilon/sqrt(3)`, a conservative cube inside the native Euclidean error ball.',
        '',
        table(
            ['Method', '0.01%: MB', '0.05%: MB', '0.10%: MB', '0.05%: raw/archive'],
            [
                [
                    name,
                    *[mb(a[str(r)]['complete_bytes']) for r in RATIOS],
                    fmt(a[mid].get('raw_to_complete'), 2) + '×'
                    if a[mid].get('raw_to_complete')
                    else '—',
                ]
                for name, a in f.items()
            ],
        ),
        '',
        'A dash means a complete six-clip result is unavailable, not zero storage. One profile per new family was selected only on the three calibration clips at 0.05%, then frozen for every evaluation tolerance: '
        + ', '.join(f'`{m}/{p}`' for m, p in summary['selected_profiles'].items())
        + '.',
        '',
        'The following errors and costs are at 0.05%; [summary.json](summary.json) contains all three tolerances. RMS normalization is `100 sqrt(sum_i N_i T_i (RMS_i/D0_i)^2 / sum_i N_i T_i)`. Max/epsilon is the largest measured ratio across the six clips. CPU and process wall time charge complete attempted trials, including fresh decode, audit and failures.',
        '',
        table(
            [
                'Method',
                'RMS / D0 (%)',
                'max / epsilon',
                'CPU seconds',
                'Wall seconds',
                'Pass / attempted; failures',
            ],
            [
                [
                    name,
                    fmt(a[mid].get('normalized_rms_percent'), 5),
                    fmt(a[mid].get('max_error_over_epsilon'), 4),
                    cpu_text(a[mid]),
                    fmt(a[mid].get('wall_seconds'), 2),
                    f'{a[mid].get("passing",6)}/{a[mid].get("attempts")}; {a[mid].get("failed_attempts")}'
                    if a[mid].get('attempts') is not None
                    else 'historical / oracle summary',
                ]
                for name, a in f.items()
            ],
        ),
        '',
        'Historical MDZ costs and max/epsilon are not present in the supplied previous summary. Enlarged-oracle search cost cannot be reconstructed from winner-only records; neither is fabricated here. The new engines use genuine pinned author algorithms. PFPL uses our safe one-invocation I/O driver around unchanged author cores; SPERR uses its official CLI; Mix-Piece uses its authored PLA/grouping/quantization with bounded I/O infrastructure. See [protocol and citations](../../../cookbook/report.md#evidence).',
        '',
        '## Calibrated selector replay',
        '',
        'This finite policy ranks only the new codec families by pooled calibration bytes. Fixed tries the first eligible family; bounded tries the first two; the new-family finite oracle tries all eligible families. Each retains the smallest passing complete archive. This replay charges every attempt and failure; it does not claim LLM decisions or wall-clock savings from evidence reuse. It is separate from the enlarged old-plus-new oracle above.',
        '',
        table(
            [
                'Tolerance',
                'Policy',
                'MB',
                'Attempts / failed',
                'Wall (s)',
                'CPU (s)',
                'CPU-unknown attempts',
            ],
            [
                [
                    f'{100*a["epsilon_ratio"]:.2f}%',
                    POLICIES[a['policy']],
                    mb(a['complete_bytes']),
                    f'{a["attempts"]} / {a["failed_attempts"]}',
                    fmt(a['charged_process_wall_seconds'], 2),
                    fmt(a['charged_cpu_seconds'], 2),
                    a['unknown_cpu_attempts'],
                ]
                for a in summary['selector_replay']['aggregates']
            ],
        ),
        '',
        'A killed worker can have unknown CPU use. In that case the total CPU cell stays unavailable; known CPU is retained separately in the machine-readable summary. Calibration cost is an offline selection cost and is not silently amortized into these evaluation replay totals.',
        '',
        '## Allocation with the representation fixed',
        '',
        'Each evaluation diagnostic has eight hash-selected original tracks and one contiguous 64-frame window, for **3,072 original XYZ vectors** across the six clips. The complete raw packet identity totals 40,128 bytes. This is a small allocation experiment, not a complete-field compression ratio. All seven native methods share quantization ratio 0.5, origin, integer width, canonical endpoints, fitted/admitted polynomial candidates, absolute storage, exact clocks/IDs and Zstd3 framing. The shared candidate family contains every interval. Uniform searches every fixed integer step per track; greedy restricts its traversal; DP searches the finite interval graph.',
        '',
        table(
            [
                'Native profile',
                'Pre-entropy B',
                'Arc-objective B',
                'Complete B',
                'Segments',
                'Control vectors',
                'RMS / D0 (%)',
                'Wall (s)',
            ],
            [
                [
                    p,
                    *[
                        f'{a[mid][k]:,}' if a[mid].get(k) is not None else '—'
                        for k in (
                            'preentropy_bytes',
                            'additive_arc_bytes',
                            'complete_bytes',
                            'segments',
                            'stored_control_vectors',
                        )
                    ],
                    fmt(a[mid]['normalized_rms_percent'], 5),
                    fmt(a[mid]['wall_seconds'], 3),
                ]
                for p, a in native.items()
            ],
        ),
        '',
        'Values in this table sum the six evaluation windows at 0.05%. A varying span costs `5 + degree × 3 × integer_bytes`; initial controls and run offsets, clocks and original uint32 IDs are also counted in pre-entropy and complete bytes. Control vectors include polynomial handles and shared run seeds; they are not counts of original position knots. Linear permits degrees 0–1; mixed permits degrees 0–3. Byte DP minimizes the additive pre-entropy objective; count DP minimizes segment count and then bytes. Neither optimizes the Zstd bitstream.',
        '',
        (
            f'Across **{checks["checked_cases"]}/{checks["expected_cases"]}** complete evaluation cases, the expected byte-DP and count-DP inequalities all hold within the shared grammar.'
            if checks['verified']
            else f'**Allocation inequality validation is incomplete or violated:** {checks["checked_cases"]}/{checks["expected_cases"]} cases checked; {len(checks["violations"])} recorded violations. See summary.json.'
        ),
        f' There are **{len(checks["post_zstd_reversals"])}** recorded optimizer/comparator reversals after Zstd across the five declared comparisons per case; these are retained rather than treating pre-entropy optimality as compressed-byte optimality.',
        '',
        '## Authored bbsolver comparison',
        '',
        'The following table retains the **original frozen experiment**; corrected envelope validation is separate below. bbsolver uses its own hold/linear/temporal-Bezier interpolation and key objective. Its complete packet includes authored key JSON, timing/handle information, original IDs/clock and our Zstd framing. Its grammar and representation differ from the native allocation experiment, so byte differences cannot isolate knot allocation.',
        '',
        table(
            [
                'Tolerance',
                'Pass / attempted',
                'Complete B',
                'Keys / segments',
                'Uncompressed key JSON B',
                'Wall (s)',
                'CPU-unknown attempts',
            ],
            [
                [
                    f'{100*r:.2f}%',
                    f'{a["passing"]}/{a["attempts"]}',
                    f'{a["complete_bytes"]:,}' if a['complete_bytes'] is not None else '—',
                    f'{a["key_count"]} / {a["segment_count"]}'
                    if a['key_count'] is not None
                    else '—',
                    f'{a["key_json_bytes"]:,}' if a['key_json_bytes'] is not None else '—',
                    fmt(a['wall_seconds'], 2),
                    a['unknown_cpu_attempts'],
                ]
                for r in RATIOS
                for a in [summary['bbsolver'][str(r)]]
            ],
        ),
        '',
        f'{len(bb_all_failures)} of the 21 bbsolver calibration-plus-evaluation trials did not produce an accepted complete archive under the frozen budget. Failed trials have no compression ratio. Limits are not measured CPU/RSS values; unsuccessful runs do not establish how bbsolver performs with a larger budget.',
        '',
        '## Per-clip enlarged-oracle winners',
        '',
        'This table is the middle-tolerance storage oracle over previous five-family winners and the newly measured family profiles. It is a descriptive finite-catalogue lower envelope, with every winning archive already audited. All 18 tolerance/clip winners and archive hashes are in summary.json.',
        '',
        table(
            ['Clip', 'Winning candidate', 'Complete bytes', 'Previous portfolio bytes'],
            [
                [
                    w['sample_id'],
                    w['winner'],
                    f'{w["complete_bytes"]:,}',
                    f'{w["previous_portfolio_bytes"]:,}',
                ]
                for w in summary['experimental_oracle_winners']
                if w['epsilon_ratio'] == MIDDLE
            ],
        ),
        '',
        '## Evidence and reproduction',
        '',
        '* [Frozen protocol, bounds, author pins and references](../../../cookbook/report.md#evidence)',
        '* [Reproduction commands and external build requirements](../../../cookbook/report.md#evidence)',
        '* [Saved whole-field codec study](evidence/codec-study.json.gz) and [knot study](evidence/knot-study.json.gz)',
        '* [Evidence layout and hash interpretation](evidence/README.md)',
        '* [Machine-readable summary](summary.json), [vector figure](figures/round2.svg), and [previous five-family report](../../../cookbook/report.md#evidence)',
        '',
        'This report builder reads saved JSON only. It does not load source trajectories, decode arrays or run encoders. Input hashes below refer to exact decompressed JSON bytes. Every failure is retained in summary.json and the original evidence.',
        '',
        table(
            ['Input', 'SHA256 of uncompressed JSON'],
            [[k, '`' + v['raw_json_sha256'] + '`'] for k, v in summary['inputs'].items()],
        ),
        '',
        'The MDZ residual/position engine is authored by Kai Zhao, Sheng Di, Danny Perez, Xin Liang, Zizhong Chen and Franck Cappello, **MDZ: An Efficient Error-bounded Lossy Compressor for Molecular Dynamics**, ICDE 2022 ([DOI](https://doi.org/10.1109/ICDE53745.2022.00007)). The previous portfolio adds first-party field predictors/permutations around this engine; [detailed attribution](../mdz-hybrids/attribution.md) distinguishes those contributions.',
        '',
    ]
    all_checks = summary['allocation_comparisons']['all_split_objective_checks']
    at = lines.index('## Authored bbsolver comparison')
    lines[at:at] = [
        f"Including calibration, **{all_checks['checked_byte_groups']-len(all_checks['byte_violations'])}/{all_checks['expected_byte_groups']}** sample/bound/grammar groups satisfy `byte DP pre-entropy <= min(uniform, greedy)`, and count DP has no more segments than the other profiles in **{all_checks['checked_count_groups']-len(all_checks['count_violations'])}/{all_checks['expected_count_groups']}** complete seven-profile groups. Recorded violations: **{len(all_checks['byte_violations'])+len(all_checks['count_violations'])}**.",
        '',
    ]
    successful_bb = summary.get('bbsolver_successful_cases', [])
    if successful_bb:
        at = lines.index('## Per-clip enlarged-oracle winners')
        lines[at:at] = [
            'Accepted original bbsolver cases are also shown individually below. These are partial diagnostic cases, not complete six-clip ratios; key vectors and separate ease/tangent scalars use the author grammar.',
            '',
            table(
                [
                    'Clip',
                    'Tolerance',
                    'Keys',
                    'Ease / tangent scalars',
                    'Raw key JSON B',
                    'Complete B',
                    'max / epsilon',
                    'Wall (s)',
                ],
                [
                    [
                        r['sample_id'],
                        f"{100*r['epsilon_ratio']:.2f}%",
                        r['key_count'],
                        f"{r['temporal_ease_scalars']} / {r['spatial_tangent_scalars']}",
                        f"{r['key_json_bytes']:,}",
                        f"{r['complete_bytes']:,}",
                        fmt(r['max_error_over_epsilon'], 5),
                        fmt(r['wall_seconds'], 2),
                    ]
                    for r in successful_bb
                ],
            ),
            '',
        ]
    runtime = summary.get('mixpiece_runtime_followup')
    if runtime:
        at = lines.index('## Calibrated selector replay')
        lines[at:at] = [
            '### Runtime-only Mix-Piece follow-up',
            '',
            'A separate predeclared follow-up limits glibc arenas with `MALLOC_ARENA_MAX=1`, retaining the same authored JARs, numerical adapter, Java heap and resource ceilings. Its new launcher/provenance and calibration are recorded separately. This investigates virtual-address allocation under the existing cap; it does not increase the budget or change the codec. Original failures, original selector replay and enlarged-oracle candidates above remain unchanged.',
            '',
            'The selected follow-up profile is `' + runtime['selected_profile'] + '`.',
            '',
            table(
                [
                    'Tolerance',
                    'Original MB',
                    'Follow-up MB',
                    'RMS / D0 (%)',
                    'max / epsilon',
                    'Pass / attempted',
                    'CPU (s)',
                    'Wall (s)',
                ],
                [
                    [
                        f'{100*r:.2f}%',
                        mb(summary['full_field']['Mix-Piece'][str(r)]['complete_bytes']),
                        mb(a['complete_bytes']),
                        fmt(a['normalized_rms_percent'], 5),
                        fmt(a['max_error_over_epsilon'], 4),
                        f"{a['passing']}/{a['attempts']}",
                        cpu_text(a),
                        fmt(a['wall_seconds'], 2),
                    ]
                    for r in RATIOS
                    for a in [runtime['aggregates'][str(r)]]
                ],
            ),
            '',
            '[Complete runtime-follow-up evidence and hashes](evidence/mixpiece-runtime-study.json.gz) retain every attempted calibration/evaluation trial. These values are not substituted into the original policy costs.',
            '',
        ]
    at = lines.index('## Authored bbsolver comparison')
    lines[at:at] = [
        '### What is globally optimized?',
        '',
        'Fewest spans, fewest control vectors, additive bytes and final Zstd bytes are different objectives. Control count is reported but is not a separate optimization objective among these seven profiles. Native byte DP is global over the finite interval catalogue with fixed least-squares, quantized candidate controls. It is not continuous spline optimization or a global optimizer of the entropy-coded packet. The complete-cloth temporal candidate uses greedy-mixed allocation; the earlier 18.85× five-family portfolio result is therefore not evidence of a whole-field DP gain. The controlled pilot above tests allocation separately.',
        '',
        'A future, unimplemented extension is to retain a bounded set of low-additive-cost paths and rerank their actual complete packets after common entropy coding. [Mix-Piece](https://doi.org/10.1007/s00778-024-00862-z) groups compatible linear segments, illustrating why interactions between records can matter. Such a bounded reranker would still need its own rate–distortion and search-cost study; it would not establish entropy-global optimality.',
        '',
    ]
    envelope = [
        r for r in bb_all_failures if r.get('classification') == 'adapter-envelope-rejection'
    ]
    if envelope:
        at = lines.index('## Per-clip enlarged-oracle winners')
        lines[at:at] = [
            f"**{len(envelope)} original rejection(s) came from our endpoint envelope**, not an authored accuracy failure. The author evaluator permits constant clamping before/after stored keys while preserving the full clock. "
            + (
                'Separate corrected validation follows.'
                if summary.get('validation_supplement')
                else 'A separate acceptance-only revalidation is pending; the frozen original rows remain unchanged.'
            ),
            '',
        ]
    supplement = summary.get('validation_supplement')
    if supplement:
        at = lines.index('## Per-clip enlarged-oracle winners')
        extra = [
            '### Supplemental envelope validation',
            '',
            'The original results above are unchanged. A later validation corrects a first-party endpoint-envelope restriction: the author evaluator legally clamps outside its stored key range while the full original clock remains in the packet. This is an adapter issue, not evidence of an authored accuracy failure. Corrected cases use separately frozen adapter/replay sources and are reported here without silently replacing original statuses or costs.',
            '',
            table(
                [
                    'Original trial',
                    'Original result',
                    'Corrected result',
                    'Keys / spans',
                    'Raw key JSON B',
                    'Complete B',
                    'max / epsilon',
                    'Additional wall (s)',
                    'Additional CPU (s)',
                ],
                [
                    [
                        r['original_trial_id'],
                        next(
                            x['status']
                            for x in summary['failed_trials']
                            if x['trial_id'] == r['original_trial_id']
                        ),
                        r['status'],
                        f"{r['metrics']['counts']['key_count']} / {r['metrics']['counts']['segment_count']}"
                        if r['status'] == 'pass'
                        else '—',
                        f"{r['metrics']['key_json_bytes']:,}" if r['status'] == 'pass' else '—',
                        f"{r['complete_bytes']:,}" if r.get('complete_bytes') is not None else '—',
                        fmt(quality(r).get('max_error') / r['epsilon'], 5)
                        if r['status'] == 'pass' and r.get('epsilon')
                        else '—',
                        fmt(r.get('process_wall_seconds'), 2),
                        fmt(r.get('cpu_seconds'), 2),
                    ]
                    for r in supplement['rows']
                ],
            ),
            '',
            '[Supplemental source/binary hashes and original-f32 audits](evidence/validation-supplement.json.gz) accompany these results. No corrected result is inserted into the original aggregates or used to retune profiles.',
            '',
        ]
        accepted_original = len(summary.get('bbsolver_successful_cases', []))
        accepted_supplement = sum(r['status'] == 'pass' for r in supplement['rows'])
        remaining = [
            r
            for r in bb_all_failures
            if r['trial_id']
            not in {x['original_trial_id'] for x in supplement['rows'] if x['status'] == 'pass'}
        ]
        extra += [
            f"After this separately recorded validation, the 21 authored cases have **{accepted_original+accepted_supplement} accepted reconstructions** and **{sum(r.get('classification')=='budget-limit' for r in remaining)} resource-limit failures**. The original rows and their charged costs remain unchanged.",
            '',
        ]
        lines[at:at] = extra
    example = summary.get('allocation_example')
    if example:
        at = lines.index('## Authored bbsolver comparison')
        explanation = [
            'A concrete parameter-versus-span example: **'
            + example['sample_id']
            + '**, tolerance '
            + f"{100*example['epsilon_ratio']:.2f}%"
            + '. More spans can use fewer polynomial control vectors and fewer pre-entropy bytes.',
            '',
            table(
                ['Allocator', 'Segments', 'Control vectors', 'Pre-entropy B', 'Complete B'],
                [
                    [
                        p,
                        *[
                            f"{m[k]:,}"
                            for k in (
                                'segments',
                                'stored_control_vectors',
                                'preentropy_bytes',
                                'complete_bytes',
                            )
                        ],
                    ]
                    for p, m in example['profiles'].items()
                ],
            ),
            '',
            'Byte DP optimizes the span/control tradeoff; count DP optimizes span count. Complete Zstd packet size remains a separate measurement.',
            '',
        ]
        dp, count = example['profiles']['dp-mixed'], example['profiles']['dp-count']
        qbytes = round(
            (dp['additive_arc_bytes'] - 5 * dp['segments'])
            / (3 * (dp['stored_control_vectors'] - 8))
        )
        span_delta = 5 * (dp['segments'] - count['segments'])
        control_delta = (
            3 * qbytes * (dp['stored_control_vectors'] - count['stored_control_vectors'])
        )
        explanation += [
            f"Relative to count DP, byte DP changes span records by **{span_delta:+d} bytes** and controls by **{control_delta:+d} bytes**, for **{span_delta+control_delta:+d} pre-entropy bytes** overall.",
            '',
        ]
        lines[at:at] = explanation
    counter = summary.get('compressed_counterexample')
    if counter:
        at = lines.index('## Authored bbsolver comparison')
        lines[at:at] = [
            f"A post-Zstd counterexample at 0.05% is **{counter['sample_id']}**: greedy-linear stores **{counter['comparator_bytes']:,} complete bytes**, while byte-DP-linear stores **{counter['optimizer_bytes']:,}**. Pre-entropy optimality does not imply the smallest final packet.",
            '',
        ]
    (output / 'README.md').write_text('\n'.join(lines))


def plot(summary, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            'font.family': 'DejaVu Sans',
            'font.size': 10,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.titleweight': 'bold',
            'svg.hashsalt': 'trajectory-round2-v1',
            'svg.fonttype': 'none',
            'savefig.facecolor': 'white',
        }
    )
    colors = {
        DIRECT: '#687782',
        PREVIOUS: '#24826b',
        'PFPL': '#3b72b4',
        'SPERR': '#9157a1',
        'Mix-Piece': '#cf8b2c',
        ORACLE: '#122f4c',
    }
    labels = {DIRECT: 'Direct MDZ', PREVIOUS: 'Previous 5-family', ORACLE: 'Enlarged oracle*'}
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.7))
    mid = str(MIDDLE)
    f = summary['full_field']
    ax = axes[0, 0]
    names = list(f)
    y = np.arange(len(names))
    valid = [
        a[mid]['complete_bytes'] / 1e6 for a in f.values() if a[mid]['complete_bytes'] is not None
    ]
    maxv = max(valid) * 1.3
    for i, name in enumerate(names):
        a = f[name][mid]
        if a['complete_bytes'] is not None:
            v = a['complete_bytes'] / 1e6
            ax.barh(i, v, color=colors[name], height=0.65)
            ax.text(v + maxv * 0.012, i, f'{v:.3f} MB', va='center', fontsize=9)
        else:
            ax.scatter([maxv * 0.025], [i], marker='x', color='#b64644')
            ax.text(
                maxv * 0.065,
                i,
                f'unavailable ({a["passing"]}/6 pass)',
                va='center',
                fontsize=9,
                color='#a13f3d',
            )
    ax.set_yticks(y, [labels.get(n, n) for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, maxv)
    ax.set_xlabel('Complete geometry archive, six clips (decimal MB)')
    ax.set_title('A  Storage at maximum error / D0 = 0.05%', loc='left', pad=12)
    ax.grid(axis='x', alpha=0.15)
    ax.set_axisbelow(True)
    ax = axes[0, 1]
    unchanged_oracle = not any(w['new_family_won'] for w in summary['experimental_oracle_winners'])
    for name, a in f.items():
        if name == ORACLE and unchanged_oracle:
            continue
        points = [
            (a[str(r)]['normalized_rms_percent'], a[str(r)]['complete_bytes'] / 1e6)
            for r in RATIOS
            if a[str(r)]['complete_bytes'] is not None
        ]
        if points:
            xx, yy = zip(*points)
            ax.plot(
                xx,
                yy,
                'o-',
                color=colors[name],
                label=(
                    'Portfolio = oracle*'
                    if name == PREVIOUS and unchanged_oracle
                    else labels.get(name, name)
                ),
                lw=1.8,
                ms=5,
            )
    ax.set_xlabel('Measured RMS / D0 (%)')
    ax.set_ylabel('Complete six-clip archive (MB)')
    ax.set_title('B  Actual measured rate–distortion', loc='left', pad=12)
    ax.grid(alpha=0.15)
    ax.legend(fontsize=8.5, ncol=2, loc='upper right')
    ax.text(
        0.02,
        0.03,
        'Three requested bounds per series; lines guide the eye.',
        transform=ax.transAxes,
        fontsize=8,
        color='#53616c',
    )
    ax = axes[1, 0]
    profiles = list(summary['native_allocation'])
    y = np.arange(len(profiles))
    width = 0.37
    pre = [summary['native_allocation'][p][mid]['preentropy_bytes'] for p in profiles]
    complete = [summary['native_allocation'][p][mid]['complete_bytes'] for p in profiles]
    for values, offset, color, label in [
        (pre, -width / 2, '#96b1cb', 'Pre-entropy arrays'),
        (complete, width / 2, '#244d75', 'Complete Zstd3 packet'),
    ]:
        ax.bar(
            y + offset,
            [v / 1024 if v is not None else 0 for v in values],
            width=width,
            color=color,
            label=label,
        )
        for x, v in zip(y + offset, values):
            if v is None:
                ax.text(x, 0.05, '×', ha='center', color='#b64644')
    ax.set_xticks(
        y,
        [
            'Uniform\nlinear',
            'Greedy\nlinear',
            'DP\nlinear',
            'Uniform\nmixed',
            'Greedy\nmixed',
            'DP\nmixed',
            'DP\ncount',
        ],
    )
    ax.set_ylabel('Six diagnostic packets (KiB)')
    ax.set_title('C  Allocation at 0.05%: 8 tracks × 64 frames/clip', loc='left', pad=12)
    ax.legend(fontsize=8.5)
    ax.grid(axis='y', alpha=0.15)
    ax.set_axisbelow(True)
    ax = axes[1, 1]
    a = [x for x in summary['selector_replay']['aggregates'] if x['epsilon_ratio'] == MIDDLE]
    if a:
        yy = np.arange(len(a))
        maximum = (
            max(max(x['charged_process_wall_seconds'], x['known_cpu_seconds']) for x in a) * 1.6
        )
        for i, x in enumerate(a):
            ax.barh(
                i - 0.17,
                x['charged_process_wall_seconds'],
                height=0.31,
                color='#244d75',
                label='Full-trial process wall' if i == 0 else None,
            )
            ax.barh(
                i + 0.17,
                x['known_cpu_seconds'],
                height=0.31,
                color='#96b1cb',
                hatch='//' if x['unknown_cpu_attempts'] else None,
                label='Measured CPU (known part)' if i == 0 else None,
            )
            label = (
                mb(x['complete_bytes']) + ' MB'
                if x['complete_bytes'] is not None
                else 'no complete result'
            ) + f'; {x["attempts"]} attempts, {x["failed_attempts"]} failed'
            if x['unknown_cpu_attempts']:
                label += f'; CPU unknown ×{x["unknown_cpu_attempts"]}'
            ax.text(0, i - 0.38, label, fontsize=8, color='#47535d')
        ax.set_yticks(yy, ['Fixed: 1/case', 'Bounded: ≤2/case', 'Finite oracle: ≤3/case'])
        ax.invert_yaxis()
        ax.set_xlim(0, maximum)
        ax.set_xlabel('Charged seconds, six evaluation clips at 0.05%')
        ax.legend(fontsize=8.2, loc='upper right')
        ax.grid(axis='x', alpha=0.15)
        ax.set_axisbelow(True)
    else:
        ax.text(0.5, 0.5, 'No eligible calibrated family', ha='center', transform=ax.transAxes)
    ax.set_title('D  Selector storage–cost tradeoff (replayed attempts)', loc='left', pad=12)
    fig.suptitle(
        'Dense trajectories: independent author codecs and discrete allocation',
        fontsize=17,
        fontweight='bold',
        y=0.985,
    )
    fig.text(
        0.5,
        0.945,
        'Full-field raw geometry: 63.674 MB · Same six development clips · Exact clock/topology · Fresh source-f32 error audits',
        ha='center',
        fontsize=10,
        color='#47535d',
    )
    fig.text(
        0.02,
        0.022,
        '* Enlarged oracle adds new saved candidates to the previous five-family winners; no production integration or unseen-data claim.\nAllocation panel is a 3,072-vector diagnostic, not a full-field storage result. CPU-unknown attempts remain unknown; failed trials have no byte ratio.',
        fontsize=9,
        color='#47535d',
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.925), h_pad=3.1, w_pad=3.3)
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    fig.savefig(
        figures / 'round2.png',
        dpi=160,
        metadata={'Software': 'trajectory-encoder-agent saved-evidence report'},
    )
    fig.savefig(
        figures / 'round2.svg',
        metadata={'Date': None, 'Creator': 'trajectory-encoder-agent saved-evidence report'},
    )
    plt.close(fig)
    svg = figures / 'round2.svg'
    svg.write_text(re.sub(r'[ \t]+(?=\r?$)', '', svg.read_text(), flags=re.MULTILINE))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('codec-study', 'knot-study', 'previous-summary', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--validation-supplement', type=Path)
    parser.add_argument('--mixpiece-runtime-study', type=Path)
    args = parser.parse_args()
    signal.alarm(60)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (768 << 20, 768 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 << 20, 32 << 20))
    for name in (
        'OPENBLAS_NUM_THREADS',
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS',
        'NUMBA_NUM_THREADS',
        'NUMEXPR_NUM_THREADS',
        'OMP_THREAD_LIMIT',
    ):
        os.environ[name] = '1'
    loaded = [load(p) for p in (args.codec_study, args.knot_study, args.previous_summary)]
    summary = build_summary(*(v[0] for v in loaded), [v[1] for v in loaded])
    if args.validation_supplement:
        supplement, digest = load(args.validation_supplement)
        add_supplement(summary, supplement, digest, loaded[1][0])
    if args.mixpiece_runtime_study:
        followup, digest = load(args.mixpiece_runtime_study)
        add_runtime_followup(summary, followup, digest, loaded[0][0])
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_readme(summary, output)
    plot(summary, output)
    summary['artifact_sha256'] = {
        str(p.relative_to(output)): sha(p.read_bytes())
        for p in [
            output / 'README.md',
            output / 'figures/round2.png',
            output / 'figures/round2.svg',
        ]
    }
    (output / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + '\n'
    )
    print(
        json.dumps(
            dict(
                output=str(output),
                full_field_bytes_at_middle={
                    k: v[str(MIDDLE)]['complete_bytes'] for k, v in summary['full_field'].items()
                },
                allocation_checks=summary['allocation_comparisons']['verified'],
                failed_trials=len(summary['failed_trials']),
            )
        )
    )


if __name__ == '__main__':
    main()
