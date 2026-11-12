#!/usr/bin/env python3
"""Render a frozen unified study. This command never reads trajectory arrays.

Aggregate timings are sums of per-clip medians. The displayed range sums the
per-clip minima and maxima; it is an observed envelope, not a confidence interval.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import html
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import zipfile

LABELS = {
    'mdz': 'MDZ',
    'hrtc': 'HRTC',
    'pfpl': 'PFPL',
    'sperr': 'SPERR',
    'mixpiece': 'Mix-Piece',
    'native-auto': 'Native temporal, legacy packing',
    'native-bitplanes': 'Native temporal, bit planes',
    'mdz-lattice': 'Lattice + MDZ',
    'mdz-morton': 'Morton + MDZ',
    'mdz-combined': 'Morton + lattice + MDZ',
    'sperr-lattice': 'Morton + lattice + SPERR',
    'portfolio': 'Measured four-way MDZ selector',
    'selector-four': 'Measured four-way MDZ selector',
}
SHORT = {
    'mdz': 'MDZ',
    'hrtc': 'HRTC',
    'pfpl': 'PFPL',
    'sperr': 'SPERR',
    'mixpiece': 'Mix-Piece',
    'native-auto': 'Native old',
    'native-bitplanes': 'Native packed',
    'mdz-lattice': 'Lattice/MDZ',
    'mdz-morton': 'Morton/MDZ',
    'mdz-combined': 'Both/MDZ',
    'sperr-lattice': 'Lattice/SPERR',
    'portfolio': 'Selector',
    'selector-four': 'Selector',
}
SELECTORS = ('selector-four', 'portfolio')
BRANCHES = ('mdz', 'mdz-lattice', 'mdz-morton', 'mdz-combined')
MAX_REPORT_BYTES = 64 << 20
MAX_METADATA_BYTES = 64 << 20
MAX_PHASE_FILE_BYTES = 16 << 20
MAX_AGENT_SUMMARY_BYTES = 12 << 10


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(1 << 20):
            value.update(block)
    return value.hexdigest()


def identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    ).hexdigest()


def sha256_value(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def segment_records(report):
    segments = report.get('execution_segments', [])
    if not isinstance(segments, list):
        raise ValueError('Invalid execution segment inventory')
    seen = set()
    for segment in segments:
        name = segment.get('id')
        if (
            not isinstance(name, str)
            or re.fullmatch(r'[A-Za-z0-9_.-]+', name) is None
            or name in seen
            or not isinstance(segment.get('study_dir'), str)
        ):
            raise ValueError('Unsafe or duplicate execution segment identity')
        seen.add(name)
    return segments


def phase_folder(study, row, phase, report=None):
    process = row.get(phase + '_process') or {}
    name = process.get('trial_id')
    if not isinstance(name, str) or re.fullmatch(r'[A-Za-z0-9_.-]+', name) is None:
        raise ValueError('Invalid supervised phase-record identity')
    explicit = row.get('phase_paths', {}).get(phase)
    if explicit is not None:
        folder = Path(explicit)
        segments = segment_records(report or {})
        matching = [
            segment
            for segment in segments
            if folder == Path(segment['study_dir']) / 'trials' / name
        ]
        if len(matching) != 1:
            raise ValueError('Explicit phase path is outside its declared execution segment')
        portable = Path(study) / 'segments' / matching[0]['id'] / 'trials' / name
        if portable.is_dir():
            folder = portable
    else:
        folder = Path(study) / 'trials' / name
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError('Missing retained supervised phase records')
    return folder


def load_study(study):
    """Attach source-free decoder certificates from immutable raw phase files.

    The first harness version kept the decoder's warmup digest in result.json
    while its compact merged row retained only the three timed digests. Reading
    that witness here avoids rewriting any measured source or original report.
    """
    study = Path(study)
    report = read(study / 'report.json')
    if report.get('status') != 'complete':
        raise ValueError('A complete frozen study is required for a final report')
    protocol = report['protocol']
    entries = phase_metadata(study, report) + frozen_config_inputs(study, protocol)
    total = sum((study / name).stat().st_size for name in ('report.json', 'protocol.json'))
    if total + sum(path.stat().st_size for _, path, _, _ in entries) > MAX_METADATA_BYTES:
        raise MemoryError('Aggregate metadata exceeds its 64 MiB input cap')
    samples = {s['id']: s for s in protocol['samples']}
    for row in report['rows']:
        if row['status'] != 'pass':
            continue
        certificates = {}
        for phase in ('encode', 'decode'):
            folder = phase_folder(study, row, phase, report)
            paths = {name: folder / name for name in ('request.json', 'result.json', 'row.json')}
            if any(p.is_symlink() or not p.is_file() for p in paths.values()):
                raise ValueError('Missing immutable request/result/supervised phase witness')
            request, result, supervised = (
                read(paths[name]) for name in ('request.json', 'result.json', 'row.json')
            )
            if (
                supervised.get('status') != 'pass'
                or supervised.get('process_returncode') != 0
                or supervised.get('supervisor_timeout') is True
                or result.get('status') != 'pass'
            ):
                raise ValueError('Passing case did not have a normal supervised phase exit')
            if (
                request.get('phase') != phase
                or request.get('method') != row['method']
                or request.get('epsilon_ratio') != row['epsilon_ratio']
                or request.get('epsilon') != row['epsilon']
                or request.get('sample') != samples.get(row['sample_id'])
                or request.get('definition') != protocol['methods'][row['method']]
                or request.get('source_sha256') != protocol.get('source_sha256')
            ):
                raise ValueError('Raw phase request differs from the frozen method/source plan')
            if any(
                request.get('evidence_sha256', {}).get(path) != value
                for path, value in protocol.get('evidence_sha256', {}).items()
            ):
                raise ValueError(
                    'Raw phase request changed the frozen data/decoder evidence identity'
                )
            for key, value in row[phase + '_process'].items():
                if supervised.get(key) != value:
                    raise ValueError('Merged phase resources differ from the supervised record')
            fields = ('archive_sha256', 'complete_bytes', phase + '_repetitions')
            if phase == 'decode':
                fields += ('independent_audit', 'source_loaded_after_all_decode_timers')
            if any(
                result.get(key) != row.get(key) or supervised.get(key) != row.get(key)
                for key in fields
            ):
                raise ValueError('Merged timing/quality differs from its raw phase witness')
            certificates[phase] = {name: digest(path) for name, path in paths.items()}
            if phase == 'decode':
                if result.get('phase') != 'post-timing-source-audit':
                    raise ValueError('Decoder source audit was not the final measured worker phase')
                row['warmup_decoded_sha256'] = result.get('warmup_decoded_sha256')
        row['phase_certificate'] = certificates
    validate(report)
    return report


def read(path):
    path = Path(path)
    if path.stat().st_size > MAX_REPORT_BYTES:
        raise MemoryError('Saved report exceeds the rendering metadata cap')
    data = path.read_bytes()
    if path.suffix == '.gz':
        with gzip.GzipFile(fileobj=__import__('io').BytesIO(data)) as stream:
            data = stream.read(MAX_REPORT_BYTES + 1)
    if len(data) > MAX_REPORT_BYTES:
        raise MemoryError('Uncompressed report exceeds the rendering metadata cap')
    return json.loads(data)


def finite(value, *, positive=False):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and (value > 0 if positive else value >= 0)
    )


def timing(rows, field, key, repeats):
    """A missing repetition makes the complete pooled timing unavailable."""
    values = []
    for row in rows:
        repetitions = row.get(field, [])
        if len(repetitions) != repeats or any(
            not finite(r.get(key), positive=True) for r in repetitions
        ):
            return None
        values.append([r[key] for r in repetitions])
    if not values:
        return None
    return dict(
        median=sum(statistics.median(v) for v in values),
        minimum=sum(min(v) for v in values),
        maximum=sum(max(v) for v in values),
        per_index_pooled_seconds=[sum(v[i] for v in values) for i in range(repeats)],
        statistic='sum of per-clip medians; range is sum of per-clip minima/maxima',
    )


def audit_pass(row, expected_samples=None):
    audit = row.get('independent_audit', {})
    return (
        audit.get('audit_passed') is True
        and audit.get('full_coverage') is True
        and audit.get('exact_original_timestamps') is True
        and audit.get('exact_original_identities') is True
        and type(audit.get('visible_samples')) is int
        and audit['visible_samples'] > 0
        and (expected_samples is None or audit['visible_samples'] == expected_samples)
        and finite(audit.get('rms_error'))
        and finite(audit.get('max_error'))
        and finite(row.get('epsilon'), positive=True)
        and audit['max_error'] <= row['epsilon']
    )


def validate(report):
    if report.get('status') != 'complete':
        raise ValueError('A complete frozen study is required for a final report')
    for flag in ('source_unchanged', 'evidence_unchanged'):
        if report.get(flag) is not True:
            raise ValueError(f'Study {flag} check failed')
    protocol = report['protocol']
    if not sha256_value(report.get('protocol_sha256')) or report['protocol_sha256'] != identity(
        protocol
    ):
        raise ValueError('Frozen protocol identity differs from its recorded SHA-256')
    samples = {s['id']: s for s in protocol['samples'] if s['split'] == 'evaluation'}
    if len(samples) != sum(s['split'] == 'evaluation' for s in protocol['samples']):
        raise ValueError('Duplicate evaluation sample identity')
    if not samples or any(
        not finite(s.get('initial_bbox_diagonal'), positive=True)
        or type(s.get('raw_geometry_bytes')) is not int
        or s['raw_geometry_bytes'] <= 0
        or not isinstance(s.get('shape'), list)
        or len(s['shape']) != 3
        or s['shape'][2] != 3
        or any(type(v) is not int or v <= 0 for v in s['shape'])
        for s in samples.values()
    ):
        raise ValueError('Invalid evaluation scope or normalization')
    methods = protocol['methods']
    if not isinstance(methods, dict) or not methods:
        raise ValueError('Need the frozen finite method catalogue')
    ratios = protocol.get('ratios', protocol.get('evaluation_epsilon_ratios'))
    if (
        not isinstance(ratios, list)
        or len(set(ratios)) != len(ratios)
        or any(not finite(r, positive=True) for r in ratios)
    ):
        raise ValueError('Invalid frozen error bounds')
    repeats = protocol['repeats']
    if type(repeats) is not int or repeats < 2 or repeats > 10:
        raise ValueError('Invalid repetition count')
    if protocol.get('diagnostic_subset') is True:
        raise ValueError('A diagnostic subset cannot become the final unified report')
    required = {
        (method, sample, ratio) for method in methods for sample in samples for ratio in ratios
    }
    plan = protocol.get('planned_cases', [])
    planned = [(r['method'], r['sample_id'], r['epsilon_ratio']) for r in plan]
    if len(planned) != len(set(planned)) or set(planned) != required:
        raise ValueError('Frozen plan does not cover the complete finite catalogue')
    if (
        report.get('expected_cases') != len(required)
        or report.get('finished_cases') != len(report['rows'])
        or report.get('failed_cases') != sum(r['status'] != 'pass' for r in report['rows'])
        or report.get('all_cases_passed') is not all(r['status'] == 'pass' for r in report['rows'])
    ):
        raise ValueError('Completed case counts differ from the recorded plan and outcomes')
    seen = set()
    for row in report['rows']:
        key = (row['method'], row['sample_id'], row['epsilon_ratio'])
        if key in seen:
            raise ValueError('Duplicate unified trial')
        seen.add(key)
        if key[0] not in methods or key[1] not in samples or key[2] not in ratios:
            raise ValueError('Trial is outside the frozen evaluation plan')
        if row.get('epsilon') != samples[key[1]]['initial_bbox_diagonal'] * key[2]:
            raise ValueError('Trial changed the frozen absolute tolerance')
        if row['status'] not in ('pass', 'failed'):
            raise ValueError('Unknown completed case status')
        expected_samples = samples[key[1]]['shape'][0] * samples[key[1]]['shape'][1]
        if row['status'] == 'pass':
            if (
                not audit_pass(row, expected_samples)
                or type(row.get('complete_bytes')) is not int
                or row['complete_bytes'] <= 0
            ):
                raise ValueError('Passing trial lacks complete source-audited storage')
            if not sha256_value(row.get('archive_sha256')):
                raise ValueError('Passing trial lacks a valid complete archive SHA-256')
            for name in ('encode_repetitions', 'decode_repetitions'):
                if len(row.get(name, [])) != repeats:
                    raise ValueError('Passing trial lacks the declared repetitions')
            if row.get('source_loaded_after_all_decode_timers') is not True:
                raise ValueError('Passing decoder lacks the source-free timing certificate')
            for repeat in row['encode_repetitions']:
                if type(repeat.get('complete_bytes')) is not int or repeat['complete_bytes'] <= 0:
                    raise ValueError('Encoding repetition lacks complete storage')
                if not audit_pass(
                    dict(independent_audit=repeat.get('audit', {}), epsilon=row['epsilon']),
                    expected_samples,
                ):
                    raise ValueError('Encoding repetition failed its original-source audit')
                if not sha256_value(repeat.get('archive_sha256')):
                    raise ValueError('Encoding repetition lacks a valid complete archive SHA-256')
            first = row['encode_repetitions'][0]
            if first['complete_bytes'] != row['complete_bytes'] or first.get(
                'archive_sha256'
            ) != row.get('archive_sha256'):
                raise ValueError('Representative packet must be the first encoding repetition')
            if not timing(
                [row], 'encode_repetitions', 'verified_encode_seconds', repeats
            ) or not timing([row], 'decode_repetitions', 'decode_seconds', repeats):
                raise ValueError('Passing trial lacks complete finite timing observations')
            decoded = [r.get('decoded_sha256') for r in row['decode_repetitions']]
            warm = row.get('warmup_decoded_sha256')
            if not sha256_value(warm) or any(not sha256_value(v) or v != warm for v in decoded):
                raise ValueError(
                    'Repeated decoder digests differ from the source-validated warmup witness'
                )
        elif row.get('complete_bytes') is not None:
            raise ValueError('A failed complete case cannot contribute partial archive bytes')
    if seen != required:
        raise ValueError('Completed rows do not match the complete frozen plan')
    segments = segment_records(report)
    if segments:
        if any(not finite(s.get('elapsed_seconds'), positive=True) for s in segments):
            raise ValueError('Execution segment elapsed time is missing')
        elapsed = sum(s['elapsed_seconds'] for s in segments)
        if not finite(report.get('summed_segment_elapsed_seconds')) or not math.isclose(
            elapsed, report['summed_segment_elapsed_seconds'], rel_tol=1e-12, abs_tol=1e-9
        ):
            raise ValueError('Execution segment elapsed totals differ')
    return samples, methods, ratios, repeats


def process_value(row, phase, key):
    process = row.get(phase + '_process') or {}
    value = process.get(key)
    return value if finite(value) else None


def process_total(rows, phase, key):
    values = [process_value(row, phase, key) for row in rows]
    return sum(values) if values and all(x is not None for x in values) else None


def aggregate(report):
    samples, methods, ratios, repeats = validate(report)
    result = []
    rows = report['rows']
    expected = set(samples)
    for method in methods:
        for ratio in ratios:
            group = [r for r in rows if r['method'] == method and r['epsilon_ratio'] == ratio]
            complete = (
                {r['sample_id'] for r in group} == expected
                and len(group) == len(expected)
                and all(r['status'] == 'pass' for r in group)
            )
            size = sum(r['complete_bytes'] for r in group) if complete else None
            raw = sum(s['raw_geometry_bytes'] for s in samples.values())
            count = (
                sum(r['independent_audit']['visible_samples'] for r in group) if complete else None
            )
            rms = (
                (
                    100
                    * math.sqrt(
                        sum(
                            r['independent_audit']['visible_samples']
                            * (
                                r['independent_audit']['rms_error']
                                / samples[r['sample_id']]['initial_bbox_diagonal']
                            )
                            ** 2
                            for r in group
                        )
                        / count
                    )
                )
                if complete
                else None
            )
            encode = (
                timing(group, 'encode_repetitions', 'verified_encode_seconds', repeats)
                if complete
                else None
            )
            decode = (
                timing(group, 'decode_repetitions', 'decode_seconds', repeats) if complete else None
            )
            size_range = (
                dict(
                    minimum=sum(
                        min(v['complete_bytes'] for v in r['encode_repetitions']) for r in group
                    ),
                    maximum=sum(
                        max(v['complete_bytes'] for v in r['encode_repetitions']) for r in group
                    ),
                )
                if complete
                else None
            )
            processes = [(row, phase) for row in group for phase in ('encode', 'decode')]
            cpu = [process_value(row, phase, 'cpu_seconds') for row, phase in processes]
            rss = [
                process_value(row, phase, 'max_individual_process_rss_mib')
                for row, phase in processes
            ]
            wall = [process_value(row, phase, 'process_wall_seconds') for row, phase in processes]
            result.append(
                dict(
                    method=method,
                    label=LABELS.get(method, method),
                    epsilon_ratio=ratio,
                    comparison_complete=complete,
                    complete_bytes=size,
                    raw_bytes=raw,
                    repeated_complete_bytes_range=size_range,
                    variable_packet_hash_clips=sum(
                        len({v.get('archive_sha256') for v in r.get('encode_repetitions', [])}) > 1
                        for r in group
                    ),
                    variable_packet_size_clips=sum(
                        len({v.get('complete_bytes') for v in r.get('encode_repetitions', [])}) > 1
                        for r in group
                    ),
                    raw_to_complete_ratio=raw / size if size else None,
                    rms_percent_D0=rms,
                    max_over_epsilon=max(
                        r['independent_audit']['max_error'] / r['epsilon'] for r in group
                    )
                    if complete
                    else None,
                    visible_samples=count,
                    verified_encode_seconds=encode,
                    decode_seconds=decode,
                    encode_million_samples_per_second=count / encode['median'] / 1e6
                    if count and encode
                    else None,
                    decode_million_samples_per_second=count / decode['median'] / 1e6
                    if count and decode
                    else None,
                    expected_clips=len(expected),
                    passing_clips=sum(r['status'] == 'pass' for r in group),
                    attempted_clips=len(group),
                    failed_clips=sum(r['status'] != 'pass' for r in group),
                    total_known_trial_cpu_seconds=sum(x for x in cpu if x is not None),
                    total_trial_cpu_seconds=sum(cpu)
                    if cpu and all(x is not None for x in cpu)
                    else None,
                    unknown_process_cpu_count=sum(x is None for x in cpu),
                    max_individual_process_rss_mib=max(rss)
                    if rss and all(x is not None for x in rss)
                    else None,
                    known_max_individual_process_rss_mib=max(
                        (x for x in rss if x is not None), default=None
                    ),
                    unknown_process_rss_count=sum(x is None for x in rss),
                    known_total_process_wall_seconds=sum(x for x in wall if x is not None),
                    total_process_wall_seconds=sum(wall)
                    if wall and all(x is not None for x in wall)
                    else None,
                    encode_setup_seconds=process_total(group, 'encode', 'setup_seconds'),
                    encode_warmup_seconds=process_total(group, 'encode', 'warmup_seconds'),
                    decode_setup_seconds=process_total(group, 'decode', 'setup_seconds'),
                    decode_warmup_seconds=process_total(group, 'decode', 'warmup_seconds'),
                )
            )
    return result


def frontier(points, keys):
    """Descriptive strict Pareto frontier among measured, complete points."""
    good = [p for p in points if all(finite(p.get(k)) for k in keys)]
    return [
        p['method']
        for p in good
        if not any(
            all(other[k] <= p[k] for k in keys) and any(other[k] < p[k] for k in keys)
            for other in good
            if other is not p
        )
    ]


def selector_comparison(report, aggregates):
    samples, methods, ratios, _ = validate(report)
    selector = next((m for m in SELECTORS if m in methods), None)
    if selector is None:
        return []
    by = {(a['method'], a['epsilon_ratio']): a for a in aggregates}
    out = []
    for ratio in ratios:
        rows = [r for r in report['rows'] if r['epsilon_ratio'] == ratio]
        fixed = {(r['method'], r['sample_id']): r for r in rows if r['method'] in BRANCHES}
        actual = by[selector, ratio]
        complete = actual['comparison_complete'] and all(
            (method, sample_id) in fixed and fixed[method, sample_id]['status'] == 'pass'
            for method in BRANCHES
            for sample_id in samples
        )
        oracle = (
            sum(
                min(fixed[method, sample_id]['complete_bytes'] for method in BRANCHES)
                for sample_id in samples
            )
            if complete
            else None
        )
        fixed_best = min(
            (
                by[method, ratio]
                for method in BRANCHES
                if (method, ratio) in by and by[method, ratio]['comparison_complete']
            ),
            key=lambda a: a['complete_bytes'],
            default=None,
        )
        candidate_counts = []
        repeated_candidate_counts = []
        selected = {}
        for row in rows:
            if row['method'] != selector:
                continue
            metrics = row.get('metrics', {})
            candidates = row.get('candidates', metrics.get('candidates'))
            if isinstance(candidates, list):
                candidate_counts.append(len(candidates))
            repeated_candidate_counts.extend(
                v['candidate_attempts']
                for v in row.get('encode_repetitions', [])
                if type(v.get('candidate_attempts')) is int
            )
            label = row.get('selected_label', metrics.get('selected_label', 'unknown'))
            selected[label] = selected.get(label, 0) + 1
        out.append(
            dict(
                epsilon_ratio=ratio,
                comparison_complete=complete,
                selector_complete_bytes=actual['complete_bytes'],
                finite_oracle_complete_bytes=oracle,
                selector_minus_oracle_bytes=actual['complete_bytes'] - oracle if complete else None,
                best_single_fixed_method=fixed_best['method'] if fixed_best else None,
                best_single_fixed_bytes=fixed_best['complete_bytes'] if fixed_best else None,
                candidate_counts=candidate_counts,
                selected_labels=selected,
                repeated_candidate_attempts=sum(repeated_candidate_counts),
                repeated_candidate_attempt_counts=repeated_candidate_counts,
                scope='Fresh measured four-way selector versus descriptive per-case storage envelope of its four separately measured branches',
            )
        )
    return out


def combined_storage_breakdown(report):
    """First-packet serialized sizes, not CPU phases or raw coefficient counts."""
    samples, methods, ratios, _ = validate(report)
    if 'mdz-combined' not in methods:
        return []
    out = []
    for ratio in ratios:
        rows = [
            r
            for r in report['rows']
            if r['method'] == 'mdz-combined' and r['epsilon_ratio'] == ratio
        ]
        complete = (
            len(rows) == len(samples)
            and {r['sample_id'] for r in rows} == set(samples)
            and all(r['status'] == 'pass' for r in rows)
        )
        cases = []
        for row in rows if complete else []:
            metrics = row.get('metrics', {}).get('inner_metrics', {})
            model, stream = metrics.get('model_bytes'), metrics.get('author_stream_bytes')
            if model is None or stream is None:
                break
            if (
                type(model) is not int
                or type(stream) is not int
                or model <= 0
                or stream <= 0
                or model + stream > row['complete_bytes']
            ):
                raise ValueError('Serialized model/correction byte decomposition is invalid')
            cases.append(
                dict(
                    sample_id=row['sample_id'],
                    complete_bytes=row['complete_bytes'],
                    model_bytes=model,
                    author_correction_stream_bytes=stream,
                    remainder_bytes=row['complete_bytes'] - model - stream,
                )
            )
        available = complete and len(cases) == len(samples)
        total = sum(r['complete_bytes'] for r in cases) if available else None
        values = {
            key: sum(r[key] for r in cases) if available else None
            for key in ('model_bytes', 'author_correction_stream_bytes', 'remainder_bytes')
        }
        out.append(
            dict(
                method='mdz-combined',
                epsilon_ratio=ratio,
                available=available,
                complete_bytes=total,
                **values,
                component_percent={key: 100 * value / total for key, value in values.items()}
                if available
                else None,
                cases=cases if available else [],
                definition='Sum across every evaluation clip of first-packet metrics.inner_metrics.model_bytes and author_stream_bytes; remainder is complete minus both. No trajectory arrays or encoding times are decomposed.',
            )
        )
    return out


def summarize(report):
    groups = aggregate(report)
    samples, methods, ratios, repeats = validate(report)
    fronts = {}
    for ratio in ratios:
        points = [
            dict(
                a,
                encode=a['verified_encode_seconds']['median'],
                decode=a['decode_seconds']['median'],
            )
            for a in groups
            if a['epsilon_ratio'] == ratio
            and a['comparison_complete']
            and a['verified_encode_seconds']
            and a['decode_seconds']
        ]
        fronts[str(ratio)] = dict(
            size_encode_decode=frontier(points, ('complete_bytes', 'encode', 'decode')),
            size_measured_rms=frontier(points, ('complete_bytes', 'rms_percent_D0')),
        )
    by = {(a['method'], a['epsilon_ratio']): a for a in groups}
    comparisons = []
    for before, after in (
        ('native-auto', 'native-bitplanes'),
        ('mdz', 'mdz-lattice'),
        ('mdz', 'mdz-morton'),
        ('mdz', 'mdz-combined'),
        ('sperr', 'sperr-lattice'),
        ('mdz-combined', 'selector-four'),
        ('mdz', 'selector-four'),
    ):
        for ratio in ratios:
            a, b = by.get((before, ratio)), by.get((after, ratio))
            if not a or not b:
                continue
            complete = a['comparison_complete'] and b['comparison_complete']
            change = lambda key: (
                100 * (b[key]['median'] / a[key]['median'] - 1)
                if complete and a[key] and b[key]
                else None
            )
            comparisons.append(
                dict(
                    before=before,
                    after=after,
                    epsilon_ratio=ratio,
                    comparison_complete=complete,
                    bytes_reduction_percent=100 * (1 - b['complete_bytes'] / a['complete_bytes'])
                    if complete
                    else None,
                    verified_encode_increase_percent=change('verified_encode_seconds'),
                    decode_increase_percent=change('decode_seconds'),
                    verified_encode_factor=1 + change('verified_encode_seconds') / 100
                    if change('verified_encode_seconds') is not None
                    else None,
                    decode_factor=1 + change('decode_seconds') / 100
                    if change('decode_seconds') is not None
                    else None,
                    decode_seconds_before=a['decode_seconds']['median']
                    if a['decode_seconds']
                    else None,
                    decode_seconds_after=b['decode_seconds']['median']
                    if b['decode_seconds']
                    else None,
                    rms_before_percent_D0=a['rms_percent_D0'],
                    rms_after_percent_D0=b['rms_percent_D0'],
                )
            )
    return dict(
        schema=1,
        methods=list(methods),
        ratios=ratios,
        repeats=repeats,
        raw_geometry_bytes=sum(s['raw_geometry_bytes'] for s in samples.values()),
        source_visible_samples=sum(s['shape'][0] * s['shape'][1] for s in samples.values()),
        evaluation_clips=len(samples),
        aggregates=groups,
        selector=selector_comparison(report, groups),
        combined_storage_breakdown=combined_storage_breakdown(report),
        pareto=fronts,
        comparisons=comparisons,
        execution_segments=report.get('execution_segments', []),
        summed_segment_elapsed_seconds=report.get('summed_segment_elapsed_seconds'),
        execution_costs=report.get('execution_costs'),
        decoder_certificates=[
            dict(
                method=r['method'],
                sample_id=r['sample_id'],
                epsilon_ratio=r['epsilon_ratio'],
                decoded_sha256=r['warmup_decoded_sha256'],
                phase_files=r.get('phase_certificate'),
            )
            for r in report['rows']
            if r['status'] == 'pass'
        ],
        failed_trials=[r for r in report['rows'] if r['status'] != 'pass'],
        timing_statistic='Sum of per-clip medians; displayed range sums per-clip minima/maxima. Three repeats describe local variation, not statistical generalization.',
        scope='Same already-seen cloth corpus; all original float32 vertices, 240 frames, exact clocks and lossless static topology. No evaluation retuning.',
        complete_jobs=sum(r['status'] == 'pass' for r in report['rows']),
        attempted_jobs=len(report['rows']),
        expected_jobs=len(methods) * len(samples) * len(ratios),
    )


def compact_summary(result):
    """Small discovery projection; detailed repetitions/resources stay on demand."""
    middle = 0.0005 if 0.0005 in result['ratios'] else result['ratios'][len(result['ratios']) // 2]
    full = [a for a in result['aggregates'] if a['epsilon_ratio'] == middle]

    def t(value):
        return (
            {'median': value['median'], 'min': value['minimum'], 'max': value['maximum']}
            if value
            else None
        )

    rows = [
        dict(
            method=a['method'],
            complete_bytes=a['complete_bytes'],
            rms_percent_D0=a['rms_percent_D0'],
            max_over_epsilon=a['max_over_epsilon'],
            encode_seconds=t(a['verified_encode_seconds']),
            decode_seconds=t(a['decode_seconds']),
            passed=a['passing_clips'],
            failed=a['failed_clips'],
        )
        for a in full
    ]
    comparison_keys = (
        'before',
        'after',
        'bytes_reduction_percent',
        'verified_encode_increase_percent',
        'decode_increase_percent',
    )
    comparisons = [
        {k: a[k] for k in comparison_keys}
        for a in result['comparisons']
        if a['epsilon_ratio'] == middle
    ]
    selector_keys = (
        'epsilon_ratio',
        'comparison_complete',
        'selector_complete_bytes',
        'finite_oracle_complete_bytes',
        'best_single_fixed_method',
        'best_single_fixed_bytes',
        'repeated_candidate_attempts',
        'selected_labels',
    )
    selectors = [{k: a[k] for k in selector_keys} for a in result['selector']]
    return dict(
        schema=1,
        scope=result['scope'],
        timing_statistic=result['timing_statistic'],
        middle_epsilon_ratio=middle,
        raw_bytes=result['raw_geometry_bytes'],
        source_visible_samples=result['source_visible_samples'],
        expected_clips=result['evaluation_clips'],
        repeats=result['repeats'],
        middle_bound=rows,
        middle_bound_comparisons=comparisons,
        selector=selectors,
        pareto=result['pareto'],
        execution_segments=len(result['execution_segments']),
        summed_segment_elapsed_seconds=result['summed_segment_elapsed_seconds'],
        details='summary.json',
        report='README.md',
        evidence='evidence/manifest.json',
    )


def compact_json(result):
    text = json.dumps(compact_summary(result), indent=2, sort_keys=True) + '\n'
    if len(text.encode()) > MAX_AGENT_SUMMARY_BYTES:
        raise MemoryError('Compact discovery summary exceeds its 12 KiB context budget')
    return text


def number(value, digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def seconds(value):
    if value is None:
        return '—'
    return f"{value['median']:.3f} [{value['minimum']:.3f}, {value['maximum']:.3f}]"


def results_table(groups, *, ranges=True):
    lines = [
        '| Method | Complete MB | Raw/archive | RMS / D0 (%) | max / ε | Verified encode s | Decode s | Pass / clips |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for a in groups:
        time = seconds if ranges else lambda v: number(v['median'] if v else None)
        lines.append(
            '| '
            + ' | '.join(
                (
                    a['label'],
                    number(a['complete_bytes'] / 1e6 if a['complete_bytes'] else None),
                    number(a['raw_to_complete_ratio'], 2) + '×'
                    if a['raw_to_complete_ratio']
                    else '—',
                    number(a['rms_percent_D0'], 5),
                    number(a['max_over_epsilon']),
                    time(a['verified_encode_seconds']),
                    time(a['decode_seconds']),
                    f"{a['passing_clips']}/{a['expected_clips']}",
                )
            )
            + ' |'
        )
    return '\n'.join(lines)


def resource_table(groups):
    lines = [
        '| Method | Encode M vertex-frames/s | Decode M vertex-frames/s | Peak individual RSS MiB |',
        '| --- | ---: | ---: | ---: |',
    ]
    for a in groups:
        lines.append(
            '| '
            + ' | '.join(
                (
                    a['label'],
                    number(a['encode_million_samples_per_second']),
                    number(a['decode_million_samples_per_second']),
                    number(a['max_individual_process_rss_mib'], 1),
                )
            )
            + ' |'
        )
    return '\n'.join(lines)


def process_table(groups):
    lines = [
        '| Method | Worker CPU s, all repetitions | Worker process wall s | Encode import/setup s | Common encode warmup s | Decode import/setup s | Decoder warmup s |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for a in groups:
        lines.append(
            '| '
            + ' | '.join(
                (
                    a['label'],
                    number(a['total_trial_cpu_seconds']),
                    number(a['total_process_wall_seconds']),
                    number(a['encode_setup_seconds']),
                    number(a['encode_warmup_seconds']),
                    number(a['decode_setup_seconds']),
                    number(a['decode_warmup_seconds']),
                )
            )
            + ' |'
        )
    return '\n'.join(lines)


def breakdown_table(rows):
    lines = [
        '| Maximum error / D0 | Complete MB | Packed model MB (%) | MDZ correction streams MB (%) | Remaining MB (%) |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:

        def component(key):
            return (
                f"{row[key]/1e6:.3f} ({row['component_percent'][key]:.2f}%)"
                if row['available']
                else '—'
            )

        lines.append(
            '| '
            + ' | '.join(
                (
                    f"{row['epsilon_ratio']*100:.2f}%",
                    number(row['complete_bytes'] / 1e6 if row['complete_bytes'] else None),
                    component('model_bytes'),
                    component('author_correction_stream_bytes'),
                    component('remainder_bytes'),
                )
            )
            + ' |'
        )
    return '\n'.join(lines)


def render_figure(summary, directory):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'svg.fonttype': 'none'})
    groups = summary['aggregates']
    methods = summary['methods']
    palette = [
        '#243b53',
        '#8395a7',
        '#e0a11b',
        '#9467bd',
        '#a65735',
        '#92a8d1',
        '#007f8b',
        '#3f9142',
        '#4279b5',
        '#da5b46',
        '#ad669e',
        '#1a1a1a',
    ]
    colors = {m: palette[i % len(palette)] for i, m in enumerate(methods)}
    markers = {
        m: ('s' if m in SELECTORS else 'D' if m in ('mdz-combined', 'native-bitplanes') else 'o')
        for m in methods
    }
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.4))
    fig.subplots_adjust(left=0.065, right=0.975, top=0.94, bottom=0.20, wspace=0.31, hspace=0.40)
    ax = axes[0, 0]
    for method in methods:
        rows = [a for a in groups if a['method'] == method and a['comparison_complete']]
        if rows:
            ax.plot(
                [a['rms_percent_D0'] for a in rows],
                [a['complete_bytes'] / 1e6 for a in rows],
                marker=markers[method],
                color=colors[method],
                lw=1.5,
                ms=4,
            )
    ax.set_xscale('log')
    ax.set_xlabel('Measured RMS / D0 (%)')
    ax.set_ylabel('Complete archive MB')
    ax.set_title('A  Actual measured rate–distortion')
    middle = (
        0.0005 if 0.0005 in summary['ratios'] else summary['ratios'][len(summary['ratios']) // 2]
    )
    selected = [a for a in groups if a['epsilon_ratio'] == middle and a['comparison_complete']]
    for ax, key, title, label in (
        (
            axes[0, 1],
            'verified_encode_seconds',
            'B  Storage versus accepted-output latency',
            'Verified encoding seconds',
        ),
        (axes[0, 2], 'decode_seconds', 'C  Storage versus isolated decoding', 'Decoding seconds'),
    ):
        for a in selected:
            t = a[key]
            if not t:
                continue
            m = a['method']
            x = t['median']
            y = a['complete_bytes'] / 1e6
            ax.errorbar(
                x,
                y,
                xerr=[[max(0, x - t['minimum'])], [max(0, t['maximum'] - x)]],
                marker=markers[m],
                color=colors[m],
                ms=6,
                capsize=2,
                lw=1,
            )
            offset = (4, 5 if methods.index(m) % 2 else -10)
            alignment = 'left'
            if key == 'decode_seconds':
                offset, alignment = {
                    'mdz-morton': ((-6, 6), 'right'),
                    'selector-four': ((-6, 4), 'right'),
                    'portfolio': ((-6, 4), 'right'),
                    'mdz-combined': ((7, -10), 'left'),
                }.get(m, (offset, alignment))
            ax.annotate(
                SHORT.get(m, m),
                (x, y),
                xytext=offset,
                textcoords='offset points',
                fontsize=7,
                color=colors[m],
                ha=alignment,
            )
        ax.set_xscale('log')
        ax.set_xlabel(label)
        ax.set_ylabel('Complete archive MB')
        ax.set_title(title)
    ax = axes[1, 0]
    for a in selected:
        if a['encode_million_samples_per_second'] and a['decode_million_samples_per_second']:
            m = a['method']
            ax.scatter(
                a['encode_million_samples_per_second'],
                a['decode_million_samples_per_second'],
                marker=markers[m],
                c=colors[m],
                s=42,
            )
            ax.annotate(
                SHORT.get(m, m),
                (a['encode_million_samples_per_second'], a['decode_million_samples_per_second']),
                xytext=(4, -10) if m == 'mdz-combined' else (4, 3),
                textcoords='offset points',
                fontsize=7,
                color=colors[m],
            )
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Verified encode M vertex-frames/s')
    ax.set_ylabel('Decode M vertex-frames/s')
    ax.set_title('D  Throughput tradeoff at the middle bound')
    ax = axes[1, 1]
    fixed = [a for a in selected if a['method'] in BRANCHES]
    selectors = [a for a in selected if a['method'] in SELECTORS]
    draw = fixed + selectors
    labels = [SHORT.get(a['method'], a['method']) for a in draw]
    for i, a in enumerate(draw):
        t = a['verified_encode_seconds']
        if t:
            ax.barh(
                i,
                t['median'],
                color=colors[a['method']],
                alpha=0.9,
                xerr=[[max(0, t['median'] - t['minimum'])], [max(0, t['maximum'] - t['median'])]],
                capsize=2,
            )
            ax.text(t['median'], i, f"  {a['complete_bytes']/1e6:.3f} MB", va='center', fontsize=8)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel('Verified encoding seconds')
    ax.set_title('E  Charge the complete selector call')
    if draw:
        ax.set_xlim(
            right=max(
                a['verified_encode_seconds']['maximum']
                for a in draw
                if a['verified_encode_seconds']
            )
            * 1.32
        )
    ax = axes[1, 2]
    observed = [a for a in selected if a['max_individual_process_rss_mib'] is not None]
    ax.barh(
        range(len(observed)),
        [a['max_individual_process_rss_mib'] for a in observed],
        color=[colors[a['method']] for a in observed],
    )
    ax.set_yticks(
        range(len(observed)), [SHORT.get(a['method'], a['method']) for a in observed], fontsize=8
    )
    ax.invert_yaxis()
    ax.set_xlabel('Peak individual-process RSS (MiB)')
    ax.set_title('F  Benchmark peaks, including setup')
    for ax in axes.ravel():
        ax.grid(True, alpha=0.18)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    handles = [
        Line2D([0], [0], color=colors[m], marker=markers[m], lw=1.4, label=LABELS.get(m, m))
        for m in methods
    ]
    fig.legend(
        handles=handles,
        loc='lower center',
        ncol=4,
        bbox_to_anchor=(0.5, 0.035),
        frameon=False,
        fontsize=8.5,
    )
    fig.suptitle(
        'Unified trajectory compression: complete storage, verified encoding and isolated decoding',
        fontsize=14,
    )
    fig.text(
        0.5,
        0.005,
        'Same six already-seen cloth clips · all 240 frames · strict coverage · one CPU · three local repetitions\n'
        'B–F: ε/D0 = 0.05%. Times sum per-clip medians; whiskers sum minima/maxima. No equal-RMS interpolation.',
        ha='center',
        va='bottom',
        fontsize=8.5,
        color='#435466',
    )
    directory.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(directory / f'unified.{ext}', dpi=180)
    path = directory / 'unified.svg'
    path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines()) + '\n')
    plt.close(fig)


def markdown(summary, report):
    middle = (
        0.0005 if 0.0005 in summary['ratios'] else summary['ratios'][len(summary['ratios']) // 2]
    )
    selected = [a for a in summary['aggregates'] if a['epsilon_ratio'] == middle]
    methods = {a['method']: a for a in selected}
    comparison = next((r for r in summary['selector'] if r['epsilon_ratio'] == middle), None)
    paired = {
        (r['before'], r['after']): r
        for r in summary['comparisons']
        if r['epsilon_ratio'] == middle and r['comparison_complete']
    }
    decomposition = next(
        (
            r
            for r in summary['combined_storage_breakdown']
            if r['epsilon_ratio'] == middle and r['available']
        ),
        None,
    )
    hardware = report['protocol'].get('hardware', {})
    limits = report['protocol'].get('limits', {})
    lines = [
        '# Unified size, encoding and decoding benchmark',
        '',
        '![Measured rate–distortion, verified encoding, isolated decoding, selection cost and memory](figures/unified.png)',
        '',
        'This study measures complete archives and the time to produce an independently accepted result. '
        'It then decodes each stored archive in a separate process. Every original float32 vertex and all 240 frames '
        'are retained, with exact float64 clocks and lossless static connectivity.',
        '',
        f"The report contains **{summary['complete_jobs']}/{summary['expected_jobs']} passing method/clip/bound jobs**, "
        f"each with **{summary['repeats']} timed encoding and decoding repetitions**. "
        'The clips are the same already-seen development corpus. Historical calibration choices are frozen; '
        'these measurements establish neither unseen-data performance nor a general codec ranking.',
        '',
        '[Self-contained HTML](report.html) · [machine-readable summary](summary.json) · '
        '[raw frozen evidence](evidence/manifest.json) · [reproduction and timing contract](../../../cookbook/report.md#evidence)',
        '',
        f"Measured host: **{hardware.get('cpu_model', 'recorded in the frozen protocol')}**; "
        f"Python {hardware.get('python', 'unknown')}. Numerical work uses one CPU and one library thread, "
        f"serial jobs, a {limits.get('max_work_bytes', 0)/(1<<20):.0f} MiB declared workspace, "
        f"{limits.get('worker_hard_address_space_bytes', 0)/(1<<20):.0f} MiB worker address-space cap "
        f"and {limits.get('author_child_address_space_bytes', 0)/(1<<20):.0f} MiB author-child cap. "
        'The complete dependency versions, inherited affinity and process/deadline/disk ceilings are frozen in the protocol.',
        '',
        '## Middle maximum-error budget',
        '',
        f"`epsilon = {middle} × D0`, where `D0` is the complete initial-frame mesh bounding-box diagonal. "
        'All methods use original world units. Scalar references receive a conservative per-coordinate allowance; '
        'the final source-dtype Euclidean position audit determines acceptance. The same error ceiling permits '
        'different actual RMS errors, which are reported separately.',
        '',
        results_table(selected),
        '',
        'Times are **sums of the six per-clip medians**. Brackets sum the per-clip minima and maxima. '
        'They describe local timing variation and are not confidence intervals. A dash means a complete comparison '
        'is unavailable; failed and missing jobs receive no winning storage or throughput value.',
        '',
        'Storage and measured distortion use the **first encoding repetition** of every case, retained before '
        'later repetitions. This avoids choosing the smallest of repeated outputs. Packet-size/hash variation '
        'is recorded in summary.json; valid nondeterministic packets are not classified as codec failures.',
        '',
        '## How to read the timings',
        '',
        '**Verified encoding** encloses the complete public encoder call and a common fresh decode/source audit. '
        'It includes representation fitting, quantization, packing, internal candidate search, mandatory nested '
        'verification, and the common acceptance check. No winner-only timer substitutes for selector latency. '
        'Existing internal validations remain charged because they are part of the APIs being measured.',
        '',
        'Every encoder worker invokes the same tiny native-codec warmup in a dedicated helper process before timing. This is artificial '
        'benchmark preconditioning, not a production requirement for the author codecs. The timing comparison '
        'therefore describes warmed accepted-output throughput; it does not measure first-use application latency.',
        '',
        '**Isolated decoding** uses a different worker from encoding. It loads the stored packet and decoder '
        'dependencies, performs one declared untimed complete decode, and measures three complete decodes. '
        'It does not load the original source arrays before the timed phase. Subsequent source validation is '
        'outside the decoder timer. File input, interpreter/library imports and the declared warmup are excluded '
        'from these steady-state phase times and remain visible in process costs. This is not random-access '
        'playback latency or a cold-start measurement.',
        '',
        'These are **desktop CPU native-archive measurements**. Optional MDZ/HRTC/PFPL/SPERR/Mix-Piece '
        'decoders require their pinned external executables or runtime dependencies. Installed decoder software '
        'is outside per-archive storage, with its identity preserved in the evidence. Browser-portable transport, '
        'download bytes, WebGL frame rate and stored-spline playback are separate measurements; full-array '
        'CPU decoding does not establish browser playback performance.',
        '',
        resource_table(selected),
        '',
        'RSS is the largest observed individual-process peak across encoder/decoder workers. It is not the '
        'simultaneous sum of coordinator, worker and author subprocess memory; the frozen protocol records those '
        'separate hard ceilings. Encoder-phase peaks also include the artificial warmup helper, so these are '
        'complete benchmark-phase peaks, not isolated codec-RAM rankings. Throughput counts original vertex–frame '
        'XYZ vectors, not scalar coordinates.',
        '',
        process_table(selected),
        '',
        'Worker CPU and process-wall totals charge both phases, every timed repetition and the untimed work. '
        'The import/setup entries begin after the worker has entered its preflight, so they do not account for '
        'every interpreter-startup instruction. Common warmup and decoder warmup are measured separately; '
        'these setup values must not be added to one median and labeled cold application latency.',
        '',
        '## Selection and the finite catalogue',
        '',
        'The measured four-way selector actually runs direct MDZ, lattice + MDZ, Morton + MDZ and their joint '
        'composition under one complete call. All attempts, failures and audits are charged. It retains the smallest '
        'passing packet with no extra portfolio wrapper. Optional author dependencies are required. This explicit '
        'mesh experiment is separate from the generic streaming trajectory profiles.',
        '',
    ]
    if ('mdz-combined', 'selector-four') in paired and ('mdz', 'selector-four') in paired:
        fixed = paired['mdz-combined', 'selector-four']
        direct = paired['mdz', 'selector-four']
        index = lines.index('## How to read the timings')
        lines[index:index] = [
            f"At the middle error ceiling, the **live selector saves {direct['bytes_reduction_percent']:.2f}% "
            f"versus direct MDZ**, using **{direct['verified_encode_factor']:.2f}× verified encoding time**. "
            f"Its isolated decode is **{direct['decode_seconds_after']:.3f} s**, compared with "
            f"**{direct['decode_seconds_before']:.3f} s** for direct MDZ. Relative to the fixed Morton–lattice–MDZ "
            f"composition, selection saves another **{fixed['bytes_reduction_percent']:.2f}%** while requiring "
            f"**{fixed['verified_encode_factor']:.2f}×** verified encoding time; isolated decoding changes from "
            f"**{fixed['decode_seconds_before']:.3f} s to {fixed['decode_seconds_after']:.3f} s**. "
            'These are same-ceiling storage/latency comparisons; actual RMS is shown in the table.',
            '',
        ]
    if summary['execution_segments']:
        index = lines.index('## Middle maximum-error budget')
        notice = [
            f"This record combines **{len(summary['execution_segments'])} separately bounded execution segments** "
            f"with **{summary['summed_segment_elapsed_seconds']:.1f} seconds** of summed coordinator elapsed time. "
            'It is not a single 45-minute run. A separately recorded metadata-only continuation executes pending '
            'cases/phases using the same frozen numerical source, methods, data, bounds and per-phase caps. '
            'Original segment reports remain unchanged; completed failed cases are not retried.',
            '',
            'The per-method process tables cover their retained case phases. The separate execution_costs record '
            'in summary.json accounts for all segment attempts, including unmerged/orphan phases and unknown '
            'resource totals. Missing measurements are not assigned zero cost.',
            '',
        ]
        lines[index:index] = notice
    if comparison:
        lines += [
            '| Quantity at the middle bound | Value |',
            '| --- | ---: |',
            f"| Measured selector archive MB | {number(comparison['selector_complete_bytes']/1e6 if comparison['selector_complete_bytes'] else None)} |",
            f"| Per-case four-branch storage envelope MB | {number(comparison['finite_oracle_complete_bytes']/1e6 if comparison['finite_oracle_complete_bytes'] else None)} |",
            f"| Best single fixed branch pooled MB | {number(comparison['best_single_fixed_bytes']/1e6 if comparison['best_single_fixed_bytes'] else None)} |",
            '',
            f"All timed selector repetitions at this bound record **{comparison['repeated_candidate_attempts']} internal candidate attempts** "
            'across the six clips. First-repetition selected labels and every candidate count remain in summary.json.',
            '',
            'The envelope is a descriptive lower envelope of separately measured packets. It has no independent '
            'encoding-time advantage: discovering it requires paying for the attempted branches. The best fixed '
            'branch above is selected retrospectively on these evaluation clips, so it is a descriptive comparator, '
            'not a deployment policy learned on fresh data.',
            '',
        ]
    if summary['combined_storage_breakdown']:
        lines += [
            '## What occupies the joint archive?',
            '',
            'This table sums **all six first retained packets** of fixed Morton + lattice + MDZ. '
            'The packed model uses `metrics.inner_metrics.model_bytes`; correction streams use '
            '`metrics.inner_metrics.author_stream_bytes`. The remainder is complete archive bytes '
            'minus those two components. These are serialized storage counts, not raw coefficients '
            'or timing attribution.',
            '',
            breakdown_table(summary['combined_storage_breakdown']),
            '',
        ]
        if decomposition:
            p = decomposition['component_percent']
            lines += [
                f"At the middle bound, **{decomposition['model_bytes']:,} B ({p['model_bytes']:.2f}%)** "
                f"stores the model, **{decomposition['author_correction_stream_bytes']:,} B "
                f"({p['author_correction_stream_bytes']:.2f}%)** stores authored MDZ corrections, and "
                f"**{decomposition['remainder_bytes']:,} B ({p['remainder_bytes']:.2f}%)** remains for "
                'topology, clocks, permutation, headers and nested framing. This pooled result must not be '
                'replaced by the share from a single clip.',
                '',
                f"Shrinking only the model while holding every correction and other byte fixed has a "
                f"**{p['model_bytes']:.2f}% storage-reduction ceiling**, even in the impossible limiting case "
                'of a free model. Joint model/correction changes can alter the much larger correction payload. '
                'That supports investigating joint allocation, but this accounting does not show that a new '
                'joint optimizer is effective or novel.',
                '',
            ]
    lines += ['## All three budgets', '']
    for ratio in summary['ratios']:
        lines += [
            f'### Maximum error / D0 = {100*ratio:.2f}%',
            '',
            results_table([a for a in summary['aggregates'] if a['epsilon_ratio'] == ratio]),
            '',
        ]
    lines += [
        '## What this establishes',
        '',
        'Complete-byte savings, measured error, accepted-output latency and isolated decoding are independent '
        'axes. A component can help storage while increasing work. A selector should expose that tradeoff rather '
        'than present the smallest packet as the fastest codec. The Pareto sets in summary.json are descriptive '
        'frontiers among these measured points, with no equal-distortion interpolation or uncertainty claim.',
        '',
        'The current whole-field native temporal branch uses greedy allocation. Its performance does not establish '
        'a whole-field benefit from discrete DP. The separate [controlled allocation study](../../../cookbook/report.md#evidence) '
        'and [bounded packet reranker](../../../cookbook/report.md#evidence) retain their eight-track, 64-frame scope. '
        'Additive shortest-path optimality applies to the admitted finite quantized candidate graph; '
        'it does not imply minimum final entropy-coded bytes or a continuously optimal spline.',
        '',
        'The engineering contribution is a bounded implementation with explicit observation/storage semantics, '
        'source-free decoding, independent acceptance audits, reproducible measurements and composable predictors. '
        'Author algorithms remain attributed to their original publications; AI-assisted development is provenance, '
        'not evidence of numerical novelty.',
        '',
        '## Where another improvement round should focus',
        '',
        'A useful next round should target measured overhead or a representation limitation. Faster packed-control '
        'decoding is a separate task from better temporal allocation. Predictor fitting and serialized model cost '
        'are separate from the correction codec. Selection overhead is a separate task from winning packet size. '
        'The comparisons in summary.json report these changes independently instead of attributing every gain to '
        'the portfolio as a whole.',
        '',
        'One specific speed follow-up is to scan candidate endpoints in descending order in the native greedy '
        'allocator and stop at the first feasible endpoint. The current ascending scan keeps the farthest feasible '
        'endpoint. With the same degree ordering and independent arc fit, the reversed scan makes the same choice '
        'without assuming feasibility is monotone. By induction it should preserve every endpoint, degree and '
        'stored control. Its queries are a subset of the current scan, while static resource upper bounds can '
        'remain unchanged. This is a source-level equivalence argument, not a measured speedup or a new DP '
        'algorithm. The next isolated test should compare exact packet bytes and three repeated timings on '
        'the same six clips and three bounds after this frozen study.',
        '',
        'The other direct tests are: cache/reuse shared work across selector branches while preserving exact '
        'candidate contracts; separate mandatory position/identity acceptance from optional descriptive '
        'normal diagnostics; audit the native temporal encoder/decoder bottlenecks; and run a full-field, '
        'same-grammar allocation ablation before increasing DP search. A possible research direction is jointly '
        'allocating temporal representation and spatial predictor/correction budgets, but these measurements '
        'do not establish novelty or effectiveness of that unimplemented direction.',
        '',
        'A matching future knot-allocation baseline is the '
        '[2025 SPOP paper](https://eurasip.org/Proceedings/Eusipco/Eusipco2025/pdfs/0002687.pdf) '
        'and the authors’ [SplineOP implementation](https://github.com/nicolascecchi/splineop). '
        'It studies fixed-segment-count, L2 fitting with C1 quadratic pieces and a dynamic program over '
        'discretized knot values/initial velocity. Its objective and representation differ from our maximum '
        'Euclidean error, quantized mixed-degree byte objective, so a shared-constraint comparison needs an '
        'explicit adapter. It is not an added engine or measured result in this frozen benchmark.',
        '',
        '## Observed runtime interaction',
        '',
        'Before the final source snapshot was frozen, a harness smoke test initialized native parallel warmup '
        'and then invoked author subprocesses in the same Python worker. It produced valid producer results '
        'but hung during C-level interpreter shutdown until the fixed supervisor deadline. Faulthandler had '
        'no Python frame at that point. The supplementary diagnostic also hit the address-space cap while '
        'creating an extra diagnostic thread, which limits causal interpretation. The observed Numba '
        'threading layer was TBB with one configured thread; '
        'the exact underlying library cause is not established. Those outcomes are retained as harness '
        'diagnostics, not counted as authored numerical-accuracy failures or substituted into this study.',
        '',
        'Moving common warmup into a dedicated bounded helper resolved the observed smoke failure. Passing '
        'cases in this report also require normal supervisor exits. The live benchmark uses no native witness. '
        'The optional `native_witness` path in the MDZ portfolio decodes native data before author calls and '
        'could exercise a different mixed-runtime path; this four-way benchmark does not certify that optional '
        'five-way path or arbitrary in-process mixtures. Future mixtures should use clean bounded worker '
        'isolation and normal-exit checks. This is an observed integration limitation, not a universal TBB '
        'diagnosis or a claim that every production path is broken. '
        '[Preserved runtime diagnostics](../../../development/validation/unified/runtime-diagnostics.zip).',
        '',
        '## Limits and next evidence',
        '',
        '- Three local repetitions measure short-run variation, not hardware or dataset generalization.',
        '- Every clip has informed development. A frozen live policy needs genuinely fresh fields to establish generalization.',
        '- These bounded complete meshes do not establish million-track field throughput or random-access playback latency.',
        '- Source-frame position bounds do not guarantee derivative accuracy, intermediate-time fidelity, contact or topology quality.',
        '- A full-field temporal allocation ablation must keep prediction, quantization, layout, packet width and the admitted curve grammar fixed.',
        '',
        '## Attribution',
        '',
        'Authored references are MDZ ([Zhao et al., ICDE 2022](https://doi.org/10.1109/ICDE53745.2022.00007)), '
        'HRTC ([Huwald, Richter, Ibrahim and Dittrich, Journal of Computational Chemistry 2016](https://doi.org/10.1002/jcc.24405)), '
        'PFPL ([Fallin et al., IPDPS 2025](https://doi.org/10.1109/IPDPS64566.2025.00083)), '
        'SPERR ([Li et al., IPDPS 2023](https://doi.org/10.1109/IPDPS54959.2023.00104)) and '
        'Mix-Piece ([Kitsios et al., VLDB Journal 2024](https://doi.org/10.1007/s00778-024-00862-z)). '
        'The [reference adapter documentation](../../../../benchmarks/reference_drivers/README.md) and '
        '[round-two protocol](../../../cookbook/report.md#evidence) retain source pins, driver scope and notices. '
        'First-party lattice prediction, permutations, packing and transport remain distinct from those numerical engines.',
        '',
    ]
    return '\n'.join(lines)


def html_report(summary, markdown_text, figure):
    """A dependency-free single-file companion, with the complete Markdown text."""
    png = base64.b64encode(Path(figure).read_bytes()).decode('ascii')
    title = 'Unified trajectory compression benchmark'

    def inline(value):
        value = html.escape(value)
        value = re.sub(r'`([^`]+)`', r'<code>\1</code>', value)
        value = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', value)

        def link(match):
            label, target = match.groups()
            if ':' in target and not target.startswith(('https://', 'http://')):
                return label
            return '<a href="' + target + '">' + label + '</a>'

        return re.sub(r'\[([^\]]+)\]\(([^)]+)\)', link, value)

    # Keep exact prose/tables as searchable text; native table DOM improves scanning.
    sections = []
    for block in markdown_text.split('\n\n'):
        if block.startswith('!['):
            continue
        if block.startswith('|'):
            rows = [line.strip().strip('|').split('|') for line in block.splitlines()]
            if len(rows) >= 2:
                head = (
                    '<thead><tr>'
                    + ''.join('<th>' + inline(x.strip()) + '</th>' for x in rows[0])
                    + '</tr></thead>'
                )
                body = (
                    '<tbody>'
                    + ''.join(
                        '<tr>'
                        + ''.join('<td>' + inline(x.strip()) + '</td>' for x in row)
                        + '</tr>'
                        for row in rows[2:]
                    )
                    + '</tbody>'
                )
                sections.append('<div class="table-wrap"><table>' + head + body + '</table></div>')
                continue
        if block.startswith('#'):
            level = min(len(block) - len(block.lstrip('#')), 3)
            if level != 1:
                sections.append(f'<h{level}>' + inline(block.lstrip('#').strip()) + f'</h{level}>')
        elif block.startswith('- '):
            sections.append(
                '<ul>'
                + ''.join('<li>' + inline(line[2:]) + '</li>' for line in block.splitlines())
                + '</ul>'
            )
        else:
            sections.append('<p>' + inline(block).replace('\n', '<br>') + '</p>')
    return f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
:root{{color-scheme:light}}body{{max-width:1180px;margin:32px auto;padding:0 24px;color:#243b53;background:#fff;font:16px/1.6 system-ui,sans-serif}}
h1,h2,h3{{line-height:1.25;color:#172b4d}}h2{{margin-top:2.1em}}img{{width:100%;height:auto}}
.table-wrap{{overflow:auto;margin:1.3em 0}}table{{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}}
th,td{{border-bottom:1px solid #d9e2ec;padding:8px 10px;text-align:right}}th:first-child,td:first-child{{text-align:left}}
thead{{background:#eef4f8}}p{{max-width:95ch}}.notice{{padding:14px 18px;background:#eef6f6;border-left:4px solid #007f8b}}
</style><body><h1>{title}</h1><p class="notice">Complete archives; verified encoder latency; isolated, warmed decoding. Same already-seen cloth corpus. Three local repetitions. This report contains no trajectory arrays.</p>
<img alt="Unified rate distortion, encoding, decoding, selection and memory measurements" src="data:image/png;base64,{png}">
{''.join(sections)}</body></html>'''


def frozen_config_inputs(study, protocol):
    """Resolve original or portable calibration metadata without decoder binaries."""
    expected = protocol['methods_config_sha256']
    candidates = [Path(study) / 'methods.json']
    candidates.extend(
        Path(path) for path, value in protocol['evidence_sha256'].items() if value == expected
    )
    config = next(
        (
            path
            for path in candidates
            if path.is_file()
            and not path.is_symlink()
            and path.stat().st_size <= MAX_REPORT_BYTES
            and digest(path) == expected
        ),
        None,
    )
    if config is None:
        raise ValueError('Need the original or portable frozen methods.json configuration')
    value = read(config)
    prior = value.get('calibration_evidence_sha256')
    if not isinstance(prior, dict) or not prior:
        raise ValueError('Frozen configuration lacks previous calibration evidence')
    entries = [('methods.json', config, expected, 'method configuration')]
    total = config.stat().st_size
    seen = set()
    for path, sha in sorted(prior.items()):
        if not sha256_value(sha) or protocol['evidence_sha256'].get(path) != sha:
            raise ValueError('Prior calibration identity differs from the frozen evidence')
        original = Path(path)
        portable = Path(study) / 'calibration' / f'{sha}.json'
        found = next(
            (
                p
                for p in (portable, original)
                if p.is_file()
                and not p.is_symlink()
                and p.stat().st_size <= MAX_REPORT_BYTES
                and digest(p) == sha
            ),
            None,
        )
        if found is None:
            raise ValueError('Need original or portable previous-calibration metadata')
        if sha not in seen:
            total += found.stat().st_size
            if total > MAX_METADATA_BYTES:
                raise MemoryError(
                    'Portable configuration/calibration metadata exceeds its 64 MiB input cap'
                )
            entries.append((f'calibration/{sha}.json', found, sha, path))
            seen.add(sha)
    return entries


def phase_metadata(study, report=None):
    """All direct phase JSON/log/text witnesses; no archives, cache or scratch."""
    entries = []
    total = 0
    study = Path(study)
    segments = segment_records(report or {})
    roots = []
    if segments:
        for segment in segments:
            prefix = 'segments/' + segment['id']
            portable = study / prefix
            root = portable if portable.is_dir() else Path(segment['study_dir'])
            roots.append((prefix, root, segment))
    else:
        roots.append(('', study, None))

    def add(member, path, origin):
        nonlocal total
        if path.is_symlink() or not path.is_file():
            raise ValueError('Unsafe or missing retained metadata file')
        if path.stat().st_size > MAX_PHASE_FILE_BYTES:
            raise MemoryError('A phase metadata/log file exceeds its 16 MiB cap')
        total += path.stat().st_size
        if total > MAX_METADATA_BYTES:
            raise MemoryError('Phase metadata exceeds its 64 MiB input cap')
        entries.append((member, path, digest(path), origin))

    for prefix, root, segment in roots:
        trials = root / 'trials'
        if not trials.is_dir() or trials.is_symlink():
            raise ValueError('Need the complete retained phase-record tree')
        if segment is not None:
            expected_source = segment.get('measured_source_zip_sha256', segment.get('sourcezipsha'))
            if expected_source is not None:
                source = root / 'measured-source.zip'
                if not source.is_file():
                    source = study / 'measured-source.zip'
                if digest(source) != expected_source:
                    raise ValueError('Retained segment measured-source ZIP differs')
            for name in ('report.json', 'protocol.json'):
                path = root / name
                add(prefix + '/' + name, path, 'original execution segment metadata')
                expected = segment.get(
                    'report_sha256' if name == 'report.json' else 'protocol_file_sha256'
                )
                if expected is not None and digest(path) != expected:
                    raise ValueError(
                        'Retained segment report/protocol differs from its recorded identity'
                    )
                if (
                    name == 'protocol.json'
                    and segment.get('protocol_sha256') is not None
                    and identity(read(path)) != segment['protocol_sha256']
                ):
                    raise ValueError('Retained segment protocol identity differs')
            driver = segment.get('driver_path')
            if driver is not None:
                portable = root / 'driver.py'
                path = portable if portable.is_file() else Path(driver)
                if (
                    not sha256_value(segment.get('driver_sha256'))
                    or digest(path) != segment['driver_sha256']
                ):
                    raise ValueError('Continuation driver differs from its recorded identity')
                add(prefix + '/driver.py', path, 'metadata-only continuation driver')
        for folder in sorted(trials.iterdir()):
            if folder.is_symlink() or not folder.is_dir():
                raise ValueError('Unsafe entry in retained phase-record tree')
            for path in sorted(folder.iterdir()):
                if path.is_symlink():
                    raise ValueError('Symlink is not allowed in retained phase metadata')
                if not path.is_file() or path.suffix not in ('.json', '.log', '.txt'):
                    continue
                member = str(path.relative_to(root))
                add(prefix + '/' + member if prefix else member, path, 'supervised phase record')
    assembly = (report or {}).get('assembly_driver_path')
    if assembly is not None:
        portable = study / 'assembly-driver.py'
        path = portable if portable.is_file() else Path(assembly)
        expected = report.get('assembly_driver_sha256')
        if not sha256_value(expected) or digest(path) != expected:
            raise ValueError('Metadata-only assembly driver differs from its recorded identity')
        add('assembly-driver.py', path, 'metadata-only segment assembly driver')
    if not entries or len(entries) > 10000:
        raise MemoryError('Phase metadata inventory is missing or exceeds 10,000 files')
    return entries


def archive_evidence(study, output, report):
    destination = output / 'evidence'
    destination.mkdir(parents=True, exist_ok=True)
    records = {}
    if read(study / 'protocol.json') != report['protocol']:
        raise ValueError('Separate frozen protocol differs from the measured report')
    portable = frozen_config_inputs(study, report['protocol'])
    phases = phase_metadata(study, report)
    metadata_bytes = sum((study / name).stat().st_size for name in ('report.json', 'protocol.json'))
    metadata_bytes += sum(path.stat().st_size for _, path, _, _ in portable + phases)
    if metadata_bytes > MAX_METADATA_BYTES:
        raise MemoryError(
            'Aggregate report/configuration/phase metadata exceeds its 64 MiB input cap'
        )
    names = ['report.json', 'protocol.json']
    for filename in names:
        source = study / filename
        if not source.is_file():
            raise ValueError(f'Missing frozen evidence: {filename}')
        target = destination / (filename + '.gz')
        target.write_bytes(gzip.compress(source.read_bytes(), mtime=0))
        records[filename] = dict(
            path=target.name, uncompressed_sha256=digest(source), stored_sha256=digest(target)
        )
    for name, entries in (('phase-records.zip', phases), ('configuration.zip', portable)):
        inventory = []
        target = destination / name
        with zipfile.ZipFile(
            target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as archive:
            for member, source, expected, origin in entries:
                if digest(source) != expected:
                    raise ValueError('Frozen metadata changed before evidence packing')
                archive.write(source, member)
                if digest(source) != expected:
                    raise ValueError('Frozen metadata changed during evidence packing')
                inventory.append(
                    dict(path=member, bytes=source.stat().st_size, sha256=expected, origin=origin)
                )
            raw = json.dumps(dict(schema=1, files=inventory), indent=2, sort_keys=True) + '\n'
            archive.writestr(name.removesuffix('.zip') + '-manifest.json', raw)
        records[name] = dict(
            path=name,
            sha256=digest(target),
            uncompressed_input_bytes=sum(row['bytes'] for row in inventory),
            files=len(inventory),
        )
    source = study / 'measured-source.zip'
    if not source.is_file():
        raise ValueError('Missing measured source snapshot')
    if source.stat().st_size > 8 << 20:
        raise MemoryError('Source snapshot exceeds evidence cap')
    expected = report['protocol'].get('measured_source_zip_sha256')
    if expected is not None and digest(source) != expected:
        raise ValueError('Measured source ZIP differs from the frozen identity')
    with zipfile.ZipFile(source) as archive:
        if sum(f.file_size for f in archive.infolist()) > 32 << 20:
            raise MemoryError('Uncompressed source snapshot exceeds evidence cap')
        sources = report['protocol'].get('source_sha256')
        if sources is not None:
            if len(archive.namelist()) != len(set(archive.namelist())) or set(
                archive.namelist()
            ) != set(sources):
                raise ValueError('Measured source ZIP does not contain exactly the frozen sources')
            if any(
                hashlib.sha256(archive.read(name)).hexdigest() != value
                for name, value in sources.items()
            ):
                raise ValueError('Measured source bytes differ from the frozen inventory')
    shutil.copyfile(source, destination / source.name)
    records['source'] = dict(path=source.name, sha256=digest(source))
    result = dict(
        schema=1,
        files=records,
        aggregate_metadata_input_bytes=metadata_bytes,
        limits=dict(
            metadata_input_bytes=MAX_METADATA_BYTES,
            phase_file_bytes=MAX_PHASE_FILE_BYTES,
            phase_files=10000,
            source_zip_bytes=8 << 20,
            source_uncompressed_bytes=32 << 20,
        ),
        external_dependencies='Decoder binaries/JARs and source arrays remain external; identities and portable configuration/calibration contents are preserved.',
    )
    (destination / 'manifest.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    study = args.study_dir.resolve(strict=True)
    report = load_study(study)
    result = summarize(report)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    result['evidence'] = archive_evidence(study, output, report)
    result['input_report_sha256'] = digest(study / 'report.json')
    result['builder_sha256'] = digest(__file__)
    (output / 'summary.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    render_figure(result, output / 'figures')
    text = markdown(result, report)
    (output / 'README.md').write_text(text)
    (output / 'report.html').write_text(html_report(result, text, output / 'figures/unified.png'))
    (output / 'agent-summary.json').write_text(compact_json(result))
    print(
        json.dumps(
            dict(
                output=str(output),
                jobs=result['attempted_jobs'],
                passes=result['complete_jobs'],
                failed=len(result['failed_trials']),
                input_sha256=result['input_report_sha256'],
            )
        )
    )


if __name__ == '__main__':
    main()
