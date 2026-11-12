"""Rebuild the shared-knot holdout report from bounded saved metadata only.

No original numerical arrays, compressed trajectory binaries or decoder are
loaded. Numerical plotting libraries are imported only by ``build_figures``.
The standalone evidence bundle can be extracted as another --study-dir.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import statistics
import time
import zipfile

METHODS = (
    'independent-greedy',
    'independent-dp',
    'shared-additive',
    'shared-entropy',
    'mdz',
    'selector-four',
)
LABELS = dict(
    zip(
        METHODS,
        (
            'Independent greedy',
            'Independent byte DP',
            'Shared additive DP',
            'Shared packet reranking',
            'MDZ author core',
            '★ Shipped MDZ selector',
        ),
    )
)
RATIOS = (0.0001, 0.0005, 0.001)
COLORS = ('#7b8791', '#4f77a2', '#bc8a31', '#008e83', '#8b5baa', '#cb4d43')
MAX_JSON = 64 << 20
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    ).hexdigest()


def read(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= MAX_JSON:
        raise ValueError('Need bounded regular JSON metadata: ' + str(path))
    return json.loads(path.read_text())


def digest(value):
    return (
        isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)
    )


def number(value, *, positive=False):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and (value > 0 if positive else value >= 0)
    )


def integer(value, *, positive=False):
    return type(value) is int and (value > 0 if positive else value >= 0)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def validate_source_snapshot(path, protocol):
    _check(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 16 << 20,
        'Missing or oversize measured source snapshot',
    )
    _check(sha(path) == protocol['measured_source_zip_sha256'], 'Measured source ZIP changed')
    expected = protocol.get('source_sha256')
    _check(
        isinstance(expected, dict)
        and 1 <= len(expected) <= 256
        and all(digest(value) for value in expected.values()),
        'Invalid measured-source inventory',
    )
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        _check(
            len(names) == len(set(names)) and set(names) == set(expected),
            'Source ZIP inventory changed',
        )
        _check(
            sum(row.file_size for row in archive.infolist()) <= 16 << 20,
            'Source ZIP uncompressed cap exceeded',
        )
        for name in names:
            _check(
                not Path(name).is_absolute()
                and '..' not in Path(name).parts
                and archive.getinfo(name).file_size <= 8 << 20,
                'Unsafe source ZIP entry',
            )
            _check(
                hashlib.sha256(archive.read(name)).hexdigest() == expected[name],
                'Measured source module changed: ' + name,
            )


def validate_protocol(protocol):
    _check(
        protocol.get('schema') == 1 and protocol.get('study') == 'shared-knots-unseen',
        'Unsupported shared-knot study',
    )
    _check(
        set(protocol.get('methods', {})) == set(METHODS)
        and protocol.get('ratios') == list(RATIOS)
        and protocol.get('expected_cases') == 72
        and protocol.get('repeats') == 1
        and protocol.get('decode_repeats') == 3,
        'Finite method/bound/repetition contract changed',
    )
    samples = protocol.get('samples')
    _check(
        isinstance(samples, list)
        and len(samples) == 4
        and len({s.get('id') for s in samples}) == 4,
        'Need four distinct complete fields',
    )
    for sample in samples:
        shape = sample.get('shape')
        _check(
            isinstance(shape, list)
            and len(shape) == 3
            and shape[2] == 3
            and all(integer(n, positive=True) for n in shape)
            and sample.get('dtype') in ('<f4', 'float32')
            and sample.get('split') == 'evaluation'
            and number(sample.get('initial_bbox_diagonal'), positive=True)
            and integer(sample.get('raw_geometry_bytes'), positive=True)
            and sample.get('all_vertices_and_frames_retained') is True,
            'Invalid complete source identity',
        )
    for method in METHODS[:4]:
        row = protocol['methods'][method]
        options = row.get('options', {})
        _check(
            row.get('module') == 'trajectory_codec.native.shared_temporal'
            and options.get('group_size') == 32
            and options.get('max_span') == 16
            and options.get('quantization_ratio') == 0.5
            and options.get('threads') == 1
            and options.get('max_work_bytes') == 256 << 20
            and options.get('wall_seconds') == 88,
            'Matched temporal controls changed',
        )
        if method.startswith('shared-'):
            _check(
                options.get('k_paths') == 8
                and options.get('max_sample_evaluations') == 2_000_000_000,
                'Shared entropy/work profile changed',
            )
    planned = protocol.get('planned_cases')
    keys = [(s['id'], ratio, method) for s in samples for ratio in RATIOS for method in METHODS]
    _check(
        isinstance(planned, list)
        and len(planned) == 72
        and {(p.get('sample_id'), p.get('epsilon_ratio'), p.get('method')) for p in planned}
        == set(keys),
        'Predeclared case inventory changed',
    )
    limits = protocol.get('limits', {})
    _check(
        limits.get('one_cpu') is True
        and limits.get('max_work_bytes') == 256 << 20
        and limits.get('worker_hard_address_space_bytes') == 768 << 20
        and limits.get('author_child_address_space_bytes') == 768 << 20
        and limits.get('parent_soft_address_space_bytes') == 384 << 20
        and limits.get('trial_wall_seconds') == 120
        and limits.get('trial_cpu_upper_bound_seconds') == 120
        and limits.get('study_wall_seconds') == 3600
        and limits.get('study_disk_cap_bytes') == 2 << 30,
        'Approved resource profile changed',
    )
    hardware = protocol.get('hardware', {})
    _check(
        len(hardware.get('affinity', [])) == 1
        and all(
            hardware.get('thread_environment', {}).get(k) == '1'
            for k in (
                'OPENBLAS_NUM_THREADS',
                'OMP_NUM_THREADS',
                'MKL_NUM_THREADS',
                'NUMBA_NUM_THREADS',
                'NUMEXPR_NUM_THREADS',
                'OMP_THREAD_LIMIT',
            )
        ),
        'Study did not retain its one-CPU/thread runtime',
    )
    return {s['id']: s for s in samples}


def _timing(summary, values):
    _check(
        isinstance(summary, dict) and values and all(number(x) for x in values),
        'Invalid timing samples',
    )
    _check(
        summary.get('samples') == values
        and summary.get('median') == statistics.median(values)
        and summary.get('minimum') == min(values)
        and summary.get('maximum') == max(values),
        'Timing summary differs from original samples',
    )
    return statistics.median(values)


def validate_pass(row, sample):
    count = math.prod(sample['shape'][:2])
    _check(
        integer(row.get('complete_bytes'), positive=True) and digest(row.get('archive_sha256')),
        'Passing case lacks complete packet identity',
    )
    _check(
        row.get('source_loaded_after_all_decode_timers') is True
        and row.get('stable_packet_hashes') is True
        and row.get('stable_complete_bytes') is True,
        'Passing case lacks source-free timing/packet stability evidence',
    )
    fingerprints = [
        row.get(k) for k in ('encode_decoded_sha256', 'decoded_sha256', 'warmup_decoded_sha256')
    ]
    _check(
        all(digest(v) for v in fingerprints) and len(set(fingerprints)) == 1,
        'Decoded source-free output identity changed',
    )
    audit = row.get('independent_audit', {})
    _check(
        all(
            audit.get(k) is True
            for k in (
                'audit_passed',
                'full_coverage',
                'exact_original_identities',
                'exact_original_timestamps',
            )
        )
        and audit.get('visible_samples') == count
        and audit.get('decoded_sha256') == fingerprints[0]
        and number(audit.get('max_error'))
        and number(audit.get('rms_error'))
        and audit['rms_error'] <= audit['max_error'] <= row['epsilon'],
        'Original-source hard-error/identity/coverage audit failed',
    )
    encodes, decodes = row.get('encode_repetitions', []), row.get('decode_repetitions', [])
    _check(len(encodes) == 1 and len(decodes) == 3, 'Wrong E/D repetitions')
    one = encodes[0]
    _check(
        one.get('archive_sha256') == row['archive_sha256']
        and one.get('complete_bytes') == row['complete_bytes']
        and one.get('audit') == audit
        and all(d.get('decoded_sha256') == fingerprints[0] for d in decodes),
        'Encode/decode repetition witnesses disagree',
    )
    encode = _timing(row.get('encode_seconds'), [one.get('verified_encode_seconds')])
    decode = _timing(row.get('decode_seconds'), [d.get('decode_seconds') for d in decodes])
    for phase in ('encode', 'decode'):
        process = row.get(phase + '_process', {})
        _check(
            process.get('status') == 'pass'
            and process.get('process_returncode') == 0
            and process.get('supervisor_timeout') is not True
            and number(process.get('cpu_seconds'))
            and number(process.get('max_individual_process_rss_mib'))
            and number(process.get('process_wall_seconds'))
            and process['process_wall_seconds'] <= 120
            and process['cpu_seconds'] <= 120,
            'Passing case has abnormal or unknown resource totals',
        )
    metrics = row.get('metrics', {})
    _check(
        metrics.get('complete_bytes') == row['complete_bytes']
        and metrics.get('audit_passed') is True
        and metrics.get('full_coverage') is True,
        'Producer metrics differ from independent outer acceptance',
    )
    return encode, decode


def temporal_diagnostics(row, sample):
    result = dict(
        stored_control_vectors=None,
        stored_piece_records=None,
        shared_boundary_records=None,
        groups=None,
        nonzero_rank_groups=None,
        seed_inner_field_bytes=None,
        inner_field_bytes=None,
        field_fallback=None,
        fitted_track_intervals=None,
        conservative_fit_error_sample_visits=None,
    )
    if row['method'] not in METHODS[:4] or row['status'] != 'pass':
        return result
    metrics = row['metrics']
    groups = metrics.get('groups')
    _check(
        metrics.get('group_size') == 32
        and isinstance(groups, list)
        and len(groups) == (sample['shape'][0] + 31) // 32
        and digest(metrics.get('field_sha256')),
        'Temporal field/group identity changed',
    )
    _check(integer(metrics.get('inner_field_bytes'), positive=True), 'Missing temporal field bytes')
    result.update(groups=len(groups), inner_field_bytes=metrics['inner_field_bytes'])
    if row['method'].startswith('independent-'):
        _check(
            metrics.get('decoder_method') == 'dp-mixed'
            and metrics.get('storage_layout') == 'absolute',
            'Independent allocation has a different decoder or packing profile',
        )
        polynomial = all(g.get('native_format') == 'polynomial-runs' for g in groups)
        if polynomial:
            _check(
                all(integer(g.get('pieces')) and integer(g.get('control_vectors')) for g in groups),
                'Invalid native control counts',
            )
            result.update(
                stored_control_vectors=sum(g['control_vectors'] for g in groups),
                stored_piece_records=sum(g['pieces'] for g in groups),
            )
        return result
    controls = pieces = boundaries = changed = 0
    fallback = metrics.get('field_fallback')
    _check(
        type(fallback) is bool
        and digest(metrics.get('additive_field_sha256'))
        and integer(metrics.get('additive_complete_bytes'), positive=True)
        and metrics['inner_field_bytes'] <= metrics['additive_complete_bytes'],
        'Shared field does not retain an eligible complete additive witness',
    )
    for index, group in enumerate(groups):
        G = min(32, sample['shape'][0] - index * 32)
        candidates = group.get('candidates')
        _check(
            isinstance(candidates, list)
            and 1 <= len(candidates) <= 8
            and all(
                c.get('rank') == r
                and integer(c.get('complete_bytes'), positive=True)
                and integer(c.get('additive_bytes'))
                and integer(c.get('shared_spans'))
                and digest(c.get('archive_sha256'))
                for r, c in enumerate(candidates)
            ),
            'Invalid bounded complete-packet path catalogue',
        )
        rank = group.get('selected_rank')
        _check(integer(rank) and rank < len(candidates), 'Invalid selected path rank')
        _check(
            rank == min(range(len(candidates)), key=lambda k: candidates[k]['complete_bytes'])
            and group.get('seed_complete_bytes') == candidates[0]['complete_bytes']
            and group.get('seed_packet_sha256') == candidates[0]['archive_sha256']
            and group.get('selected_packet_sha256') == candidates[rank]['archive_sha256']
            and group.get('complete_bytes') == candidates[rank]['complete_bytes'],
            'Reranking did not use the stable complete-byte objective and exact seed',
        )
        if row['method'] == 'shared-additive':
            _check(
                rank == 0 and len(candidates) == 1, 'Additive control performed entropy reranking'
            )
        selected = candidates[0 if fallback else rank]
        spans = selected['shared_spans']
        cost = selected['additive_bytes']
        width = {'<i4': 4, '<i8': 8}.get(group.get('integer_dtype'))
        _check(
            width is not None
            and cost >= (4 + G) * spans
            and (cost - (4 + G) * spans) % (3 * width) == 0,
            'Shared arc cost/control count disagree',
        )
        controls += G + (cost - (4 + G) * spans) // (3 * width)
        pieces += G * spans
        boundaries += spans
        changed += int(rank > 0 and not fallback)
    result.update(
        stored_control_vectors=controls,
        stored_piece_records=pieces,
        shared_boundary_records=boundaries,
        nonzero_rank_groups=changed,
        field_fallback=fallback,
        seed_inner_field_bytes=metrics['additive_complete_bytes'],
        fitted_track_intervals=metrics.get('fitted_track_intervals'),
        conservative_fit_error_sample_visits=metrics.get('conservative_fit_error_sample_visits'),
    )
    return result


def normalize_rows(protocol, rows):
    samples = validate_protocol(protocol)
    found = {}
    for row in rows:
        key = (row.get('sample_id'), row.get('epsilon_ratio'), row.get('method'))
        _check(
            key not in found and key[0] in samples and key[1] in RATIOS and key[2] in METHODS,
            'Duplicate or unplanned field/method/bound row',
        )
        _check(
            row.get('epsilon') == key[1] * samples[key[0]]['initial_bbox_diagonal'],
            'Absolute epsilon differs from the declared common ceiling',
        )
        _check(
            row.get('status') == 'pass' or row.get('complete_bytes') is None,
            'Failed/partial case has winning bytes',
        )
        found[key] = row
    cases = []
    for sample in protocol['samples']:
        for ratio in RATIOS:
            for method in METHODS:
                row = found.get((sample['id'], ratio, method))
                status = row['status'] if row else 'missing'
                passed = status == 'pass'
                E, D = validate_pass(row, sample) if passed else (None, None)
                quality = row['independent_audit'] if passed else {}
                cases.append(
                    dict(
                        sample_id=sample['id'],
                        method=method,
                        label=LABELS[method],
                        epsilon_ratio=ratio,
                        epsilon=ratio * sample['initial_bbox_diagonal'],
                        status=status,
                        complete_bytes=row['complete_bytes'] if passed else None,
                        visible_samples=math.prod(sample['shape'][:2]),
                        rms_error=quality.get('rms_error'),
                        rms_percent_D0=100 * quality['rms_error'] / sample['initial_bbox_diagonal']
                        if passed
                        else None,
                        max_over_epsilon=quality['max_error'] / row['epsilon'] if passed else None,
                        verified_encode_seconds=E,
                        isolated_decode_seconds=D,
                        archive_sha256=row.get('archive_sha256') if row else None,
                        decoded_sha256=row.get('decoded_sha256') if row else None,
                        failure_phase=row.get('failure_phase') if row else None,
                        selected_label=row.get('selected_label') if row else None,
                        **temporal_diagnostics(
                            row or dict(method=method, status='missing'), sample
                        ),
                    )
                )
    # Exact seeds bind the shared additive/entropy comparison, independently of
    # a coincidentally equal byte count or a decoder-equivalent alternative.
    for sample in protocol['samples']:
        for ratio in RATIOS:
            a = found.get((sample['id'], ratio, 'shared-additive'))
            e = found.get((sample['id'], ratio, 'shared-entropy'))
            if a and e and a['status'] == e['status'] == 'pass':
                am, em = a['metrics'], e['metrics']
                _check(
                    em['additive_field_sha256'] == am['field_sha256']
                    and em['additive_complete_bytes'] == am['inner_field_bytes']
                    and e['complete_bytes'] <= a['complete_bytes']
                    and len(am['groups']) == len(em['groups'])
                    and all(
                        g['seed_packet_sha256'] == h['selected_packet_sha256']
                        for g, h in zip(em['groups'], am['groups'])
                    ),
                    'Entropy seed is not the separately measured exact additive witness',
                )
    return cases


def aggregate(protocol, cases):
    samples = {s['id']: s for s in protocol['samples']}
    points = []
    raw = sum(s['raw_geometry_bytes'] for s in samples.values())
    visible = sum(math.prod(s['shape'][:2]) for s in samples.values())
    diagnostics = (
        'stored_control_vectors',
        'stored_piece_records',
        'shared_boundary_records',
        'groups',
        'nonzero_rank_groups',
    )
    for method in METHODS:
        for ratio in RATIOS:
            group = [r for r in cases if r['method'] == method and r['epsilon_ratio'] == ratio]
            passed = [r for r in group if r['status'] == 'pass']
            complete = len(group) == len(samples) == len(passed)
            size = sum(r['complete_bytes'] for r in passed) if complete else None
            rms = (
                math.sqrt(
                    math.fsum(r['visible_samples'] * r['rms_error'] ** 2 for r in passed) / visible
                )
                if complete
                else None
            )
            normalized = (
                math.sqrt(
                    math.fsum(
                        r['visible_samples']
                        * (r['rms_error'] / samples[r['sample_id']]['initial_bbox_diagonal']) ** 2
                        for r in passed
                    )
                    / visible
                )
                if complete
                else None
            )
            p = dict(
                method=method,
                label=LABELS[method],
                epsilon_ratio=ratio,
                comparison_complete=complete,
                passing=len(passed),
                expected_fields=len(samples),
                complete_bytes=size,
                raw_geometry_bytes=raw,
                visible_samples=visible,
                bits_per_observed_position=8 * size / visible if complete else None,
                raw_to_complete_ratio=raw / size if complete else None,
                rms_error=rms,
                rms_percent_D0=100 * normalized if complete else None,
                max_over_epsilon=max(r['max_over_epsilon'] for r in passed) if complete else None,
                verified_encode_seconds=math.fsum(r['verified_encode_seconds'] for r in passed)
                if complete
                else None,
                isolated_decode_seconds=math.fsum(r['isolated_decode_seconds'] for r in passed)
                if complete
                else None,
            )
            for key in diagnostics:
                p[key] = (
                    sum(r[key] for r in passed)
                    if complete and all(r.get(key) is not None for r in passed)
                    else None
                )
            points.append(p)
    return points


def comparisons(points):
    by = {(r['method'], r['epsilon_ratio']): r for r in points}
    rows = []
    gates = []
    for ratio in RATIOS:
        candidate = by['shared-entropy', ratio]
        for reference in (
            'shared-additive',
            'independent-dp',
            'independent-greedy',
            'mdz',
            'selector-four',
        ):
            control = by[reference, ratio]
            complete = candidate['comparison_complete'] and control['comparison_complete']
            saving = (
                1 - candidate['complete_bytes'] / control['complete_bytes'] if complete else None
            )
            E = (
                candidate['verified_encode_seconds'] / control['verified_encode_seconds']
                if complete and control['verified_encode_seconds'] > 0
                else None
            )
            rows.append(
                dict(
                    epsilon_ratio=ratio,
                    candidate='shared-entropy',
                    reference=reference,
                    comparison_complete=complete,
                    complete_byte_saving_fraction=saving,
                    verified_encode_time_ratio=E,
                    isolated_decode_time_ratio=candidate['isolated_decode_seconds']
                    / control['isolated_decode_seconds']
                    if complete and control['isolated_decode_seconds'] > 0
                    else None,
                )
            )
            if reference == 'selector-four':
                gates.append(
                    dict(
                        epsilon_ratio=ratio,
                        comparison_complete=complete,
                        complete_byte_saving_fraction=saving,
                        verified_encode_time_ratio=E,
                        gate_met=(saving >= 0.05 and E <= 2)
                        if complete and E is not None
                        else None,
                        required_byte_saving_fraction=0.05,
                        maximum_verified_encode_time_ratio=2,
                    )
                )
    return rows, gates


def validate_trials(study, protocol, raw_rows):
    """Check source/profile/request/normal-exit and replay bindings, not arrays."""
    files = {}
    samples = {s['id']: s for s in protocol['samples']}
    planned = {
        (p['sample_id'], p['epsilon_ratio'], p['method']): i
        for i, p in enumerate(protocol['planned_cases'])
    }
    for row in raw_rows:
        index = planned[row['sample_id'], row['epsilon_ratio'], row['method']]
        for phase, offset in (('encode', 0), ('decode', 1)):
            process = row.get(phase + '_process')
            if process is None:
                _check(row['status'] != 'pass', 'Passing case has missing decoder process')
                continue
            trial = process.get('trial_id')
            _check(
                isinstance(trial, str)
                and '/' not in trial
                and '\\' not in trial
                and '..' not in trial
                and trial.startswith(f'{2*index+offset:03d}-')
                and trial.endswith('-' + phase),
                'Trial identity differs from predeclared execution order',
            )
            folder = study / 'trials' / trial
            request = read(folder / 'request.json')
            outcome = read(folder / 'row.json')
            _check(
                request.get('method') == row['method']
                and request.get('phase') == phase
                and request.get('definition') == protocol['methods'][row['method']]
                and request.get('authors') == protocol['authors']
                and request.get('sample') == samples[row['sample_id']]
                and request.get('epsilon_ratio') == row['epsilon_ratio']
                and request.get('epsilon') == row['epsilon']
                and request.get('source_sha256') == protocol['source_sha256'],
                'Worker request differs from frozen field/profile/source identity',
            )
            evidence = request.get('evidence_sha256', {})
            _check(
                all(evidence.get(k) == value for k, value in protocol['evidence_sha256'].items()),
                'Worker request lost original data/author/configuration bindings',
            )
            extras = {k: v for k, v in evidence.items() if k not in protocol['evidence_sha256']}
            _check(
                len(extras) == 2
                and {Path(k).name for k in extras} == {'protocol.json', 'measured-source.zip'}
                and all(v == sha(study / Path(k).name) for k, v in extras.items()),
                'Worker request changed its protocol/source snapshot',
            )
            _check(
                outcome.get('trial_id') == trial
                and outcome.get('method') == row['method']
                and outcome.get('sample_id') == row['sample_id']
                and outcome.get('epsilon_ratio') == row['epsilon_ratio']
                and outcome.get('process_returncode') == process.get('process_returncode')
                and outcome.get('status') == process.get('status'),
                'Supervised phase row changed',
            )
            if row['status'] == 'pass':
                result = read(folder / 'result.json')
                _check(
                    result.get('status') == outcome.get('status') == 'pass'
                    and outcome.get('source_unchanged') is True
                    and outcome.get('evidence_unchanged') is True
                    and result.get('complete_bytes') == row['complete_bytes']
                    and result.get('archive_sha256') == row['archive_sha256']
                    and result.get('independent_audit') == row['independent_audit'],
                    'Normal worker/source-audit/packet receipt differs from accepted case',
                )
                if phase == 'encode':
                    _check(
                        result.get('metrics') == row['metrics']
                        and result.get('encode_repetitions') == row['encode_repetitions'],
                        'Encoding diagnostics changed after measurement',
                    )
                    warm = result.get('warmup_report', {})
                    _check(
                        warm.get('process_returncode') == 0
                        and warm.get('observed', {}).get('status') == 'pass'
                        and warm.get('observed', {}).get('numba_threads') == 1
                        and number(warm.get('seconds'))
                        and warm['seconds'] <= 60,
                        'Common bounded synthetic warmup was not certified',
                    )
                else:
                    _check(
                        result.get('decode_repetitions') == row['decode_repetitions']
                        and result.get('source_loaded_after_all_decode_timers') is True
                        and result.get('matches_encoded_output') is True
                        and request.get('archive_sha256') == row['archive_sha256']
                        and request.get('complete_bytes') == row['complete_bytes']
                        and request.get('encode_decoded_sha256') == row['decoded_sha256'],
                        'Source-free replay request/result changed',
                    )
            for name in (
                'request.json',
                'result.json',
                'row.json',
                'process.log',
                'warmup-process.log',
            ):
                path = folder / name
                if path.exists():
                    _check(
                        path.is_file()
                        and not path.is_symlink()
                        and path.stat().st_size <= MAX_JSON,
                        'Oversize or unsafe raw trial metadata',
                    )
                    files[path.relative_to(study).as_posix()] = path
    return files


def input_metadata(study, protocol):
    required = {
        protocol[k]
        for k in (
            'holdout_manifest_sha256',
            'holdout_receipt_sha256',
            'preparation_review_sha256',
            'round_plan_sha256',
            'premeasurement_budget_sha256',
        )
    }
    inventory = protocol.get('evidence_sha256', {})
    selected = {
        value
        for key, value in inventory.items()
        if value in required or Path(key).name == 'methods.json'
    }
    _check(required <= selected, 'Frozen input proof inventory is incomplete')
    result = {}
    for value in selected:
        _check(digest(value), 'Invalid frozen proof hash')
        bundled = study / 'input-metadata' / (value + '.json')
        originals = [
            Path(k) for k, h in inventory.items() if h == value and Path(k).suffix == '.json'
        ]
        candidates = [bundled] + originals
        source = next((p for p in candidates if p.is_file() and not p.is_symlink()), None)
        _check(
            source is not None and source.stat().st_size <= MAX_JSON and sha(source) == value,
            'Missing or changed original frozen JSON proof: ' + value,
        )
        result['input-metadata/' + value + '.json'] = source
    return result


def load_study(study, scientific_review=None):
    study = Path(study).resolve(strict=True)
    report = read(study / 'report.json')
    protocol = read(study / 'protocol.json')
    _check(
        report.get('protocol') == protocol and report.get('protocol_sha256') == identity(protocol),
        'Report and preserved protocol differ',
    )
    _check(
        report.get('status') in ('complete', 'incomplete', 'running')
        and report.get('expected_cases') == 72
        and isinstance(report.get('rows'), list)
        and report.get('finished_cases') == len(report['rows']),
        'Invalid report progress inventory',
    )
    validate_source_snapshot(study / 'measured-source.zip', protocol)
    cases = normalize_rows(protocol, report['rows'])
    if report['status'] == 'complete':
        _check(
            len(report['rows']) == 72
            and report.get('source_unchanged') is True
            and report.get('evidence_unchanged') is True,
            'Complete study lost source/evidence identity',
        )
    _check(
        report.get('failed_cases') == sum(r['status'] != 'pass' for r in report['rows']),
        'Failure count changed',
    )
    if 'all_cases_passed' in report:
        _check(
            report['all_cases_passed']
            == (len(report['rows']) == 72 and all(r['status'] == 'pass' for r in report['rows'])),
            'All-cases status contradicts recorded observations',
        )
    points = aggregate(protocol, cases)
    pairs, gates = comparisons(points)
    files = {
        'report.json': study / 'report.json',
        'protocol.json': study / 'protocol.json',
        'measured-source.zip': study / 'measured-source.zip',
    }
    files.update(validate_trials(study, protocol, report['rows']))
    proofs = input_metadata(study, protocol)
    files.update(proofs)
    review_path = (
        Path(scientific_review)
        if scientific_review is not None
        else study / 'input-metadata/scientific-review.json'
    )
    review_sha = None
    if review_path.exists():
        reviewed = read(review_path)
        _check(
            reviewed.get('status') == 'pass'
            and reviewed.get('study_report_sha256') == sha(study / 'report.json')
            and reviewed.get('protocol_sha256') == sha(study / 'protocol.json')
            and reviewed.get('source_snapshot_sha256') == protocol['measured_source_zip_sha256']
            and reviewed.get('cases_checked') == len(report['rows']),
            'Independent scientific review does not bind this exact study',
        )
        files['input-metadata/scientific-review.json'] = review_path
        review_sha = sha(review_path)
    proof_json = {name: read(path) for name, path in proofs.items()}
    holdout = next(
        j
        for name, j in proof_json.items()
        if name == 'input-metadata/' + protocol['holdout_receipt_sha256'] + '.json'
    )
    plan = next(
        j
        for name, j in proof_json.items()
        if name == 'input-metadata/' + protocol['round_plan_sha256'] + '.json'
    )
    _check(
        holdout.get('status') == 'pass'
        and holdout.get('compression_results_used_for_selection') is False
        and holdout.get('geometry_arrays_loaded') is False
        and {r.get('id') for r in holdout.get('selected', [])}
        == {s['id'] for s in protocol['samples']},
        'Holdout selection lacks pre-result, whole-source exclusion proof',
    )
    gate = plan.get('engineering_gate', {})
    _check(
        gate.get('shared_entropy_vs_shipped_selector_minimum_complete_byte_saving') == 0.05
        and gate.get('shared_entropy_vs_shipped_selector_maximum_verified_encode_time_ratio') == 2,
        'Predeclared practical gate changed',
    )
    processes = [
        r.get(p + '_process')
        for r in report['rows']
        for p in ('encode', 'decode')
        if r.get(p + '_process')
    ]
    peaks = [
        p.get('max_individual_process_rss_mib')
        for p in processes
        if number(p.get('max_individual_process_rss_mib'))
    ]
    choices = {}
    for case in cases:
        if case['method'] == 'selector-four' and case['status'] == 'pass':
            choice = case['selected_label']
            _check(
                choice in ('MDZ', 'model', 'ordering', 'combined'), 'Unknown live selector branch'
            )
            choices[choice] = choices.get(choice, 0) + 1
    summary = dict(
        schema=1,
        title='Shared temporal knots on unseen complete fields',
        study_status=report['status'],
        expected_cases=72,
        recorded_cases=len(report['rows']),
        passing_cases=sum(r['status'] == 'pass' for r in cases),
        failed_cases=sum(r['status'] not in ('pass', 'missing') for r in cases),
        missing_cases=sum(r['status'] == 'missing' for r in cases),
        methods=list(METHODS),
        epsilon_ratios=list(RATIOS),
        samples=protocol['samples'],
        visible_samples=sum(math.prod(s['shape'][:2]) for s in protocol['samples']),
        points=points,
        cases=cases,
        comparisons=pairs,
        engineering_gate=gates,
        engineering_gate_met_ceilings=sum(g['gate_met'] is True for g in gates),
        engineering_gate_unknown_ceilings=sum(g['gate_met'] is None for g in gates),
        live_selector_choices=choices,
        limits=protocol['limits'],
        hardware=protocol['hardware'],
        elapsed_study_seconds=report.get('elapsed_seconds'),
        maximum_measured_individual_rss_mib=max(peaks) if peaks else None,
        holdout_scope=holdout.get('recipe', {}).get(
            'limitation',
            'Subject-disjoint within the recorded project/workspace evidence, not every possible external activity',
        ),
        protocol_sha256=report['protocol_sha256'],
        independent_study_review_sha256=review_sha,
        measured_source_zip_sha256=protocol['measured_source_zip_sha256'],
    )
    return summary, files


def write_bundle(path, files):
    _check(
        sum(p.stat().st_size for p in files.values()) <= 128 << 20 and len(files) <= 1024,
        'Portable metadata bundle exceeds128MiB/1024-entry bounds',
    )
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, source in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, source.read_bytes(), compresslevel=6)


def csv_table(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits=3):
    if value is None:
        return '—'
    return f'{value:,.{digits}f}'


def table(headers, rows):
    return '\n'.join(
        ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
        + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]
    )


def findings(summary):
    met = summary['engineering_gate_met_ceilings']
    unknown = summary.get('engineering_gate_unknown_ceilings', 0)
    text = (
        f'The predeclared practical target is met at {met}/3 ceilings.'
        if met or unknown
        else 'This fixed original-row grouping misses the predeclared practical target at all three ceilings.'
    )
    reranking = [
        c
        for c in summary.get('comparisons', [])
        if c['reference'] == 'shared-additive' and c['comparison_complete']
    ]
    selectors = [
        c
        for c in summary.get('comparisons', [])
        if c['reference'] == 'selector-four' and c['comparison_complete']
    ]
    if len(reranking) == len(selectors) == 3:
        saving = [100 * c['complete_byte_saving_fraction'] for c in reranking]
        size = [1 - c['complete_byte_saving_fraction'] for c in selectors]
        text += (
            f' Packet reranking saves {min(saving):.3f}–{max(saving):.3f}% versus shared additive allocation, '
            f'while the resulting archives use {min(size):.2f}–{max(size):.2f}× the shipped selector’s bytes at the same hard ceilings.'
        )
    return text + ' The codec remains experimental.'


def readme(summary):
    lines = [
        '# Shared temporal knots on unseen complete fields',
        '',
        f"**{summary['passing_cases']}/{summary['expected_cases']} cases pass**; study status: `{summary['study_status']}`. "
        f"Four subject-disjoint complete DT4D fields contain **{summary['visible_samples']:,} original XYZ observations**. "
        'All original vertices, frames, row identities, source dtype, canonical frame-index clocks and faces remain in scope.',
        '',
        findings(summary),
        '',
        '![Actual distortion, complete rate and verified encoder/decoder cost.](figures/rd-performance.png)',
        '',
        '[Standalone report](report.html) · [Aggregate CSV](aggregate.csv) · [Every field/case](cases.csv) · '
        '[Paired comparisons](comparisons.csv) · [Normalized evidence](summary.json)',
        '',
        '## Complete storage and speed at the common hard ceilings',
        '',
        'Each row sums all four complete fields at one maximum-error ceiling. RMS is observation-weighted after source-dtype decoding. '
        'E sums one verified encode per field; D sums three-replay source-free decode medians. '
        'A failed or missing field makes that aggregate ineligible; partial bytes and timings are not credited. '
        'These are current end-to-end adapter/format timings, not intrinsic MDZ kernel speeds or isolated shared-knot effects: '
        'MDZ decoding includes authored process launch and temporary I/O, while the native formats/layouts and decoder loops differ.',
        '',
    ]
    rows = []
    for p in summary['points']:
        rows.append(
            [
                p['label'],
                f"{100*p['epsilon_ratio']:.2g}%",
                f"{p['passing']}/4",
                f"{p['complete_bytes']:,}" if p['complete_bytes'] is not None else '—',
                fmt(p['bits_per_observed_position']),
                fmt(p['rms_percent_D0'], 6),
                fmt(p['verified_encode_seconds']),
                fmt(p['isolated_decode_seconds'], 4),
            ]
        )
    lines += [
        table(
            [
                'Method',
                'ε / D0',
                'Pass',
                'Complete B',
                'bits / XYZ',
                'RMS / D0 (%)',
                'Verified E (s)',
                'Isolated D (s)',
            ],
            rows,
        ),
        '',
        '## Does it meet the predeclared practical target?',
        '',
        'The target is at least **5% fewer complete bytes** than the live shipped selector, at **at most 2× verified encoding time**, '
        'at the same hard ceiling and full coverage. This is an engineering gate, not a statistical-significance test. '
        f"It is met at **{summary['engineering_gate_met_ceilings']}/3 ceilings**; "
        f"{summary['engineering_gate_unknown_ceilings']} are unknown because a required complete comparison is absent.",
        '',
    ]
    lines.append(
        table(
            ['ε / D0', 'Shared entropy vs selector: byte saving', 'Encoding ratio', 'Gate met'],
            [
                [
                    f"{100*r['epsilon_ratio']:.2g}%",
                    fmt(100 * r['complete_byte_saving_fraction'], 2) + '%'
                    if r['complete_byte_saving_fraction'] is not None
                    else '—',
                    fmt(r['verified_encode_time_ratio'], 2) + '×'
                    if r['verified_encode_time_ratio'] is not None
                    else '—',
                    'unknown' if r['gate_met'] is None else 'yes' if r['gate_met'] else 'no',
                ]
                for r in summary['engineering_gate']
            ],
        )
    )
    lines += [
        '',
        '## What sharing and entropy reranking contribute',
        '',
        '![Controlled temporal storage, packet-reranking gains and stored controls.](figures/allocation-ablation.png)',
        '',
        'The four temporal arms share groups of 32 original rows, the existing admitted interval family with `max_span=16`, '
        '`q = epsilon / (2 sqrt(3))`, quantized endpoint-constrained LS proposals, absolute integer records, Zstd3 and the same field/topology framing. '
        'Independent greedy/DP use unchanged native fitting kernels and allocator-neutral decoder headers. '
        'Shared intervals additionally constrain all rows to common boundaries and change necessary breakpoint-record storage. '
        'Consequently shared-versus-independent differences are representation-plus-allocation results, rather than a pure boundary-count effect.',
        '',
        'Entropy versus shared-additive is the clean reranking ablation: up to eight additive paths compete using actual complete group packet bytes. '
        'Exact rank-zero packet and additive field SHA witnesses bind the separately measured additive arm. '
        'The complete additive field remains eligible; final framing also has a fallback. Allocator names and search diagnostics are outside stored decoder metadata. '
        'This is a finite packet-reranking heuristic with no global entropy-byte guarantee.',
        '',
    ]
    rows = []
    by = {(p['method'], p['epsilon_ratio']): p for p in summary['points']}
    for ratio in RATIOS:
        paired = next(
            r
            for r in summary['comparisons']
            if r['reference'] == 'shared-additive' and r['epsilon_ratio'] == ratio
        )
        a, e = by['shared-additive', ratio], by['shared-entropy', ratio]
        rows.append(
            [
                f'{100*ratio:.2g}%',
                fmt(100 * paired['complete_byte_saving_fraction'], 3) + '%'
                if paired['complete_byte_saving_fraction'] is not None
                else '—',
                f"{e['nonzero_rank_groups']}/{e['groups']}" if e['groups'] is not None else '—',
                f"{a['stored_control_vectors']:,}"
                if a['stored_control_vectors'] is not None
                else '—',
                f"{e['stored_control_vectors']:,}"
                if e['stored_control_vectors'] is not None
                else '—',
            ]
        )
    lines += [
        table(
            [
                'ε / D0',
                'Entropy byte saving vs additive',
                'Groups using nonzero rank',
                'Additive XYZ controls',
                'Entropy XYZ controls',
            ],
            rows,
        ),
        '',
        'Stored-control counts include each row seed and every interior/end control. They are not retained original-sample counts. '
        'Equal maximum-error ceilings allow different attained RMS. Complete original-time Euclidean error is certified; '
        'general tangent accuracy, derivative continuity and between-sample accuracy are outside this experiment.',
        '',
        '## Fields, provenance and bounded execution',
        '',
        table(
            [
                'Original subject/animation',
                'Vertices',
                'Frames',
                'Observed XYZ',
                'D0 (source units)',
            ],
            [
                [
                    s['id'],
                    f"{s['shape'][0]:,}",
                    s['shape'][1],
                    f"{math.prod(s['shape'][:2]):,}",
                    fmt(s['initial_bbox_diagonal'], 7),
                ]
                for s in summary['samples']
            ],
        ),
        '',
        str(summary['holdout_scope']),
        '',
        'Selection used original-source identity and headers before coordinate decoding/compression: first four eligible unseen subjects, '
        'then the shortest complete animation per subject with lexical ties. This is one subject-disjoint corpus holdout, '
        'with no claim about unrecorded external use or other trajectory domains.',
        '',
        'Numerical work is serial on one CPU/thread, with 256 MiB declared work, 768 MiB worker and optional serial authored-child '
        'address-space caps, a 384 MiB soft controller cap, 120-second phase CPU/wall caps, an 88-second library request cap, '
        '60-second synthetic warmup cap, 3,600-second study wall budget and 2 GiB study disk cap including a 272 MiB reserve. '
        'The shared search caps are 20 million fitting calls and two billion conservative sample visits, including path regeneration. '
        f"Recorded maximum individual-process RSS is **{fmt(summary['maximum_measured_individual_rss_mib'], 2)} MiB**; "
        'this is not a summed process-tree peak. Failed cases and resource exhaustion remain visible. '
        'No completed scientific case is retried or tuned from its outcome.',
        '',
        'The standalone HTML embeds its figures/data and needs no server, numerical arrays or decoder. '
        'The report builder loads metadata only, verifies the frozen source ZIP and raw worker/request/replay bindings, '
        'then recomputes every point. [Input/output hashes](source-manifest.json) and '
        '[portable original metadata/source bundle](evidence/study-metadata.zip) preserve the exact evidence. '
        'Packet binaries remain in their original local study directories and are identified by their saved hashes.',
        '',
        'To rebuild without refitting, extract the metadata bundle to a fresh directory:',
        '',
        '```sh',
        'python -m zipfile -e docs/benchmarks/shared-temporal-knots/evidence/study-metadata.zip /path/to/shared-metadata',
        'python scripts/build_shared_knots_report.py --study-dir /path/to/shared-metadata --output-dir /path/to/new-report',
        '```',
        '',
        '[Mathematical method and primary references](../../cookbook/report.md#temporal-allocation) · '
        '[Experimental library/decoder guide](../../cookbook/report.md#temporal-allocation) · '
        '[Independent validation](../../development/validation/shared-knots/README.md)',
        '',
        'MDZ prediction/quantization/coding remains the pinned authored algorithm; Morton/lattice wrappers and the finite selector '
        'retain their existing attribution. DP segmentation, temporal sparsification and joint segment-storage ideas have prior work. '
        'The method note cites Cox, SPOP/SplineOP, Sim-Piece/Mix-Piece and MDZ. '
        'This experiment adds evidence about shared partitions and bounded packet reranking; it does not establish universal SOTA '
        'or promote the new codec into default portfolios.',
        '',
    ]
    return '\n'.join(lines)


def build_figures(summary, output):
    """Only this rendering function imports the plotting/numerical stack."""
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update(
        {
            'font.family': 'DejaVu Sans',
            'font.size': 10,
            'svg.hashsalt': 'shared-temporal-knots-v1',
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.titlesize': 13,
            'axes.labelsize': 11,
        }
    )
    output.mkdir(parents=True, exist_ok=True)
    by = {(p['method'], p['epsilon_ratio']): p for p in summary['points']}
    paths = []

    def save(fig, name):
        for suffix in ('png', 'svg'):
            path = output / (name + '.' + suffix)
            options = dict(dpi=170, facecolor='white')
            options['metadata'] = (
                {'Software': 'Trajectory Encoder Agent'}
                if suffix == 'png'
                else {'Date': None, 'Creator': 'Trajectory Encoder Agent'}
            )
            fig.savefig(path, **options)
            if suffix == 'svg':
                # Matplotlib leaves spaces at some XML line ends. Keep the
                # exact artwork while emitting canonical LF text for Git.
                clean = '\n'.join(line.rstrip() for line in path.read_text().splitlines())
                path.write_text(clean.rstrip() + '\n')
            paths.append(path)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(17, 6.1))
    handles = []
    for method, color in zip(METHODS, COLORS):
        group = [by[method, r] for r in RATIOS]
        rate = [
            p['bits_per_observed_position'] if p['comparison_complete'] else math.nan for p in group
        ]
        marker = '*' if method == 'selector-four' else 's' if method == 'mdz' else 'o'
        style = dict(
            color=color,
            marker=marker,
            markersize=11 if marker == '*' else 5.5,
            linewidth=2.3 if marker == '*' else 1.7,
        )
        (line,) = axes[0].plot(
            [p['rms_percent_D0'] if p['comparison_complete'] else math.nan for p in group],
            rate,
            label=LABELS[method],
            **style,
        )
        handles.append(line)
        for axis, key in zip(axes[1:], ('verified_encode_seconds', 'isolated_decode_seconds')):
            axis.plot(
                [p[key] if p['comparison_complete'] else math.nan for p in group], rate, **style
            )
    titles = (
        'Actual rate–distortion',
        'Complete verified encoding cost',
        'Source-free decoding cost',
    )
    labels = (
        'Observed RMS / D0 (%)',
        'Sum verified encoding seconds\n(one encode per field)',
        'Sum isolated decode seconds\n(three-replay median per field)',
    )
    for index, (axis, title, label) in enumerate(zip(axes, titles, labels)):
        axis.set(title=title, xlabel=label, ylabel='Complete bits per observed XYZ')
        axis.set_yscale('log')
        axis.grid(True, which='both', alpha=0.17)
        if index:
            key = 'verified_encode_seconds' if index == 1 else 'isolated_decode_seconds'
            if all(p[key] is None or p[key] > 0 for p in summary['points']):
                axis.set_xscale('log')
        else:
            axis.set_xlim(left=0)
    fig.suptitle(
        'Shared temporal knots: unseen complete DT4D fields',
        x=0.055,
        ha='left',
        fontsize=21,
        fontweight='bold',
    )
    fig.text(
        0.055,
        0.91,
        'Every original vertex/frame and all decoder side information count. Lower rate is better; ★ marks the live shipped selector.',
        color='#415463',
    )
    fig.legend(
        handles=handles,
        loc='lower center',
        ncol=3,
        bbox_to_anchor=(0.5, 0.075),
        frameon=False,
        fontsize=10.5,
    )
    fig.text(
        0.055,
        0.050,
        'Three measured ceilings; straight segments are visual guides. Equal hard error bounds permit different attained RMS. Timings include the finite searches.',
        fontsize=9.5,
        color='#415463',
    )
    fig.text(
        0.055,
        0.022,
        'Current adapter/format costs: MDZ decoding includes process launch and temporary I/O; native formats/layouts and decoder loops differ.',
        fontsize=9.5,
        color='#415463',
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.81, bottom=0.31, wspace=0.31)
    save(fig, 'rd-performance')

    fig, axes = plt.subplots(1, 3, figsize=(17, 6.1))
    positions = list(range(3))
    width = 0.18
    for index, (method, color) in enumerate(zip(METHODS[:4], COLORS[:4])):
        group = [by[method, r] for r in RATIOS]
        values = [
            p['complete_bytes'] / 1e6 if p['comparison_complete'] else math.nan for p in group
        ]
        axes[0].bar(
            [x + (index - 1.5) * width for x in positions],
            values,
            width=width,
            color=color,
            label=LABELS[method],
        )
        axes[2].plot(
            positions,
            [
                p['stored_control_vectors'] if p['stored_control_vectors'] is not None else math.nan
                for p in group
            ],
            color=color,
            marker='o',
            label=LABELS[method],
            linewidth=1.8,
        )
    saves = [
        next(
            c
            for c in summary['comparisons']
            if c['reference'] == 'shared-additive' and c['epsilon_ratio'] == r
        )
        for r in RATIOS
    ]
    values = [
        100 * c['complete_byte_saving_fraction'] if c['comparison_complete'] else math.nan
        for c in saves
    ]
    bars = axes[1].bar(positions, values, width=0.5, color=COLORS[3])
    for bar, value in zip(bars, values):
        if math.isfinite(value):
            axes[1].annotate(
                f'{value:.3f}%',
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha='center',
                va='bottom',
                xytext=(0, 5),
                textcoords='offset points',
                fontsize=10,
            )
    axes[0].set(title='Complete temporal mesh archives', ylabel='Complete MB (four fields)')
    axes[1].set(title='Reranking alone: byte saving', ylabel='Saving vs shared additive (%)')
    axes[2].set(
        title='Stored polynomial XYZ controls', ylabel='Seeds + all interior/end control vectors'
    )
    for axis in axes:
        axis.set_xticks(positions, [f'{100*r:.2g}%' for r in RATIOS])
        axis.set_xlabel('Common maximum error ε / D0')
        axis.grid(True, axis='y', alpha=0.17)
        axis.set_axisbelow(True)
    axes[1].margins(y=0.25)
    fig.suptitle(
        'Controlled temporal ablation: sharing and packet reranking',
        x=0.055,
        ha='left',
        fontsize=21,
        fontweight='bold',
    )
    fig.text(
        0.055,
        0.91,
        'Same quantized proposals, groups32, span16, absolute integer layout, Zstd3 and outer framing. Allocator labels do not enter stored metadata.',
        color='#415463',
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc='lower center',
        ncol=2,
        bbox_to_anchor=(0.5, 0.085),
        frameon=False,
        fontsize=10.5,
    )
    fig.text(
        0.055,
        0.025,
        'Sharing also changes the partition constraint and necessary index layout. Reranking uses at most eight complete packets/group; the exact additive witness stays eligible.',
        fontsize=9.5,
        color='#415463',
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.81, bottom=0.30, wspace=0.34)
    save(fig, 'allocation-ablation')
    return paths


def standalone_html(summary, figures):
    def image(name, alt):
        encoded = base64.b64encode((figures / (name + '.svg')).read_bytes()).decode()
        return f'<img alt="{html.escape(alt)}" src="data:image/svg+xml;base64,{encoded}">'

    def html_table(headers, rows, *, row_attributes=None):
        head = (
            '<thead><tr>'
            + ''.join('<th>' + html.escape(str(v)) + '</th>' for v in headers)
            + '</tr></thead>'
        )
        body = []
        for index, row in enumerate(rows):
            attributes = '' if row_attributes is None else row_attributes[index]
            body.append(
                '<tr'
                + attributes
                + '>'
                + ''.join('<td>' + html.escape(str(v)) + '</td>' for v in row)
                + '</tr>'
            )
        return '<table>' + head + '<tbody>' + ''.join(body) + '</tbody></table>'

    gate_rows = [
        [
            f'{100*g["epsilon_ratio"]:.2g}%',
            fmt(100 * g['complete_byte_saving_fraction'], 2) + '%'
            if g['complete_byte_saving_fraction'] is not None
            else '—',
            fmt(g['verified_encode_time_ratio'], 2) + '×'
            if g['verified_encode_time_ratio'] is not None
            else '—',
            'unknown' if g['gate_met'] is None else 'yes' if g['gate_met'] else 'no',
        ]
        for g in summary['engineering_gate']
    ]
    aggregate_rows = [
        [
            p['label'],
            f'{100*p["epsilon_ratio"]:.2g}%',
            f'{p["passing"]}/4',
            f'{p["complete_bytes"]:,}' if p['complete_bytes'] is not None else '—',
            fmt(p['bits_per_observed_position']),
            fmt(p['rms_percent_D0'], 6),
            fmt(p['verified_encode_seconds']),
            fmt(p['isolated_decode_seconds'], 4),
        ]
        for p in summary['points']
    ]
    case_rows = [
        [
            c['sample_id'],
            c['label'],
            f'{100*c["epsilon_ratio"]:.2g}%',
            c['status'],
            f'{c["complete_bytes"]:,}' if c['complete_bytes'] is not None else '—',
            fmt(c['rms_percent_D0'], 6),
            fmt(c['max_over_epsilon'], 5),
            fmt(c['verified_encode_seconds']),
            fmt(c['isolated_decode_seconds'], 4),
            '—' if c['stored_control_vectors'] is None else f'{c["stored_control_vectors"]:,}',
            '—'
            if c['nonzero_rank_groups'] is None
            else f'{c["nonzero_rank_groups"]}/{c["groups"]}',
        ]
        for c in summary['cases']
    ]
    case_attributes = [f' data-ratio="{c["epsilon_ratio"]}"' for c in summary['cases']]
    data = json.dumps(summary, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    conclusion = findings(summary)
    return (
        '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Shared temporal knots: unseen-field experiment</title><style>
:root{font-family:system-ui,sans-serif;color:#183443;background:#f4f7fa}body{margin:0}main{max-width:1400px;margin:32px auto;padding:0 22px 60px}h1{font-size:2.4rem;line-height:1.15;max-width:1050px}h2{margin-top:0}p{line-height:1.6;max-width:1100px}section{background:white;padding:24px;border:1px solid #d8e2e8;border-radius:12px;margin:24px 0}.eyebrow{font-size:.8rem;letter-spacing:.12em;text-transform:uppercase;font-weight:700;color:#667f89}.notice{padding:15px 18px;background:#e8f4f1;border-left:4px solid #008e83;border-radius:5px}.small{font-size:.85rem;color:#4e6572}img{width:100%;height:auto;display:block}.scroll{overflow:auto;max-height:620px}table{border-collapse:collapse;width:100%;font-size:.86rem}th,td{padding:9px 10px;border-bottom:1px solid #e1e7eb;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#edf3f7;position:sticky;top:0}a{color:#07756f}select{padding:7px 10px;margin:0 8px 14px;border:1px solid #b7c8cf;border-radius:5px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:22px}@media(max-width:800px){h1{font-size:1.9rem}.grid{grid-template-columns:1fr}section{padding:15px}}
</style><main><div class="eyebrow">Trajectory Encoder Agent · frozen holdout experiment</div>
<h1>Do shared temporal knots and packet-byte allocation improve compression?</h1>
<p>Four subject-disjoint complete DeformingThings4D fields; six fixed methods; three common maximum-error ceilings. Every original position, clock, row identity and face remains in scope. Lower rate and lower cost are better.</p>
<p class="notice">'''
        + html.escape(conclusion)
        + '''</p>
<section><h2>Rate–distortion and practical cost</h2>'''
        + image(
            'rd-performance',
            'Measured actual RMS, complete bits per observed XYZ, encoding cost and source-free decoding cost',
        )
        + '''
<p class="small">All points are measured complete-field sums. The x-axis uses actual observation-weighted RMS/D0; ε is a maximum-error ceiling. Equal ceilings permit different RMS. Lines are visual guides, not unmeasured intermediate codecs. Timings describe current adapters/formats: MDZ decoding includes process launch and temporary I/O; native formats/layouts and decoder loops differ. They do not isolate shared-knot causality or intrinsic MDZ kernel speed.</p>
<div class="scroll">'''
        + html_table(
            [
                'Method',
                'ε / D0',
                'Pass',
                'Complete B',
                'bits / XYZ',
                'RMS / D0 (%)',
                'Verified E s',
                'Isolated D s',
            ],
            aggregate_rows,
        )
        + '''</div></section>
<section><h2>Predeclared engineering target</h2><p>At least 5% fewer complete bytes than the live shipped selector, with at most twice its verified encoding time, at unchanged hard error, coverage and resource limits. This is an engineering target, not statistical significance.</p>'''
        + html_table(
            ['ε / D0', 'Byte saving vs selector', 'Encoding ratio', 'Target met'], gate_rows
        )
        + '''</section>
<section><h2>Separate sharing from entropy reranking</h2>'''
        + image(
            'allocation-ablation',
            'Controlled temporal archive sizes, entropy savings and stored polynomial controls',
        )
        + '''
<p>Independent greedy and DP retain unchanged native quantized proposals. All four temporal arms use original-row groups32, max_span16, q=ε/(2√3), absolute integer records, Zstd3 and identical field/topology framing. Sharing additionally changes the partition constraint and necessary index records.</p>
<p>Shared entropy compares at most eight actual complete group packets and retains exact additive group/field SHA witnesses. Allocator names stay outside stored metadata. The final field also retains the additive witness. This finite reranking has no global compressed-byte guarantee.</p>
<p class="small">Controls include seeds and all interior/end polynomial control vectors; they are not a retained-sample count. Source-sample position acceptance does not establish tangent or between-sample accuracy.</p></section>
<section><h2>All 72 planned cases</h2><label for="case-ratio">Error ceiling</label><select id="case-ratio"><option value="all">All three bounds</option>'''
        + ''.join(f'<option value="{r}">{100*r:.2g}% of D0</option>' for r in RATIOS)
        + '''</select><span id="case-count" class="small">72 planned cases</span>
<div class="scroll" id="case-table">'''
        + html_table(
            [
                'Original field',
                'Method',
                'ε / D0',
                'Status',
                'Complete B',
                'RMS / D0 (%)',
                'Max / ε',
                'Verified E s',
                'Isolated D s',
                'XYZ controls',
                'Nonzero-rank groups',
            ],
            case_rows,
            row_attributes=case_attributes,
        )
        + '''</div></section>
<section><h2>Evidence, scope and resources</h2><p>'''
        + html.escape(str(summary['holdout_scope']))
        + '''</p>
<p>Header/source-identity selection preceded coordinate decoding and compression. Complete originals were retained; the clock is exact float64 frame indices, not physical seconds. One encode and three source-free timed decodes are recorded per successful case. All decoder timers finish before source arrays enter the decoder worker.</p>
<p>Numerical work is serial on one CPU/thread with 256 MiB declared work, 768 MiB per worker/optional authored child, a 384 MiB soft controller cap, 120-second phase CPU/wall deadlines, 88-second library request caps, and explicit study/disk limits. Maximum recorded individual RSS: <strong>'''
        + html.escape(fmt(summary['maximum_measured_individual_rss_mib'], 2))
        + ''' MiB</strong>; this is not a summed process-tree peak. Failed and missing cases cannot win.</p>
<p>MDZ retains the pinned authored numerical core. Existing spatial wrappers and the live selector retain their original attribution. DP, temporal sparsification and related segment-storage ideas have prior work; this holdout experiment does not establish universal SOTA.</p>
<p><a href="README.md">Full scope and reproduction</a> · <a href="aggregate.csv">Aggregate CSV</a> · <a href="cases.csv">All cases CSV</a> · <a href="comparisons.csv">Paired comparisons</a> · <a href="summary.json">Normalized evidence</a> · <a href="source-manifest.json">Input/output hashes</a></p></section>
<script type="application/json" id="shared-knots-data">'''
        + data
        + '''</script><script>
const filter=document.getElementById('case-ratio');filter.addEventListener('change',()=>{let count=0;document.querySelectorAll('#case-table tbody tr').forEach(row=>{row.hidden=filter.value!=='all'&&row.dataset.ratio!==filter.value;if(!row.hidden)count++;});document.getElementById('case-count').textContent=count+' planned cases';});
</script></main></html>
'''
    )


def build(study, output, scientific_review=None):
    began = time.monotonic()
    study = Path(study).resolve(strict=True)
    output = Path(output).resolve()
    _check(
        output != study and not output.is_relative_to(study),
        'Report output cannot modify measured evidence',
    )
    summary, inputs = load_study(study, scientific_review)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'evidence').mkdir(exist_ok=True)
    write_bundle(output / 'evidence/study-metadata.zip', inputs)
    (output / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + '\n'
    )
    csv_table(output / 'aggregate.csv', summary['points'])
    csv_table(output / 'cases.csv', summary['cases'])
    csv_table(output / 'comparisons.csv', summary['comparisons'])
    (output / 'README.md').write_text(readme(summary))
    figures = build_figures(summary, output / 'figures')
    (output / 'report.html').write_text(standalone_html(summary, output / 'figures'))
    products = [
        output / name
        for name in (
            'README.md',
            'aggregate.csv',
            'cases.csv',
            'comparisons.csv',
            'summary.json',
            'report.html',
            'evidence/study-metadata.zip',
        )
    ] + figures
    manifest = dict(
        schema=1,
        builder_sha256=sha(Path(__file__)),
        scope='Metadata-only regeneration; no original arrays, trajectory archive binaries, fits or decodes loaded',
        inputs={
            name: dict(sha256=sha(path), bytes=path.stat().st_size)
            for name, path in sorted(inputs.items())
        },
        outputs={
            p.relative_to(output).as_posix(): dict(sha256=sha(p), bytes=p.stat().st_size)
            for p in products
        },
        protocol_sha256=summary['protocol_sha256'],
        measured_source_zip_sha256=summary['measured_source_zip_sha256'],
    )
    (output / 'source-manifest.json').write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n'
    )
    return dict(
        status='pass',
        aggregate_points=len(summary['points']),
        cases=len(summary['cases']),
        passing=summary['passing_cases'],
        gate_met_ceilings=summary['engineering_gate_met_ceilings'],
        elapsed_seconds=time.monotonic() - began,
        metadata_only=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--scientific-review', type=Path)
    args = parser.parse_args(argv)
    import fcntl
    import resource
    import signal
    import tempfile

    with open('/tmp/trajectory-baseline-one-build.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        for key in (
            'OPENBLAS_NUM_THREADS',
            'OMP_NUM_THREADS',
            'MKL_NUM_THREADS',
            'NUMBA_NUM_THREADS',
            'NUMEXPR_NUM_THREADS',
            'OMP_THREAD_LIMIT',
        ):
            os.environ[key] = '1'
        resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
        signal.alarm(120)
        with tempfile.TemporaryDirectory(prefix='shared-knots-report-') as cache:
            for key, folder in (('MPLCONFIGDIR', 'mpl'), ('XDG_CACHE_HOME', 'xdg')):
                path = Path(cache) / folder
                path.mkdir()
                os.environ[key] = str(path)
            result = build(args.study_dir, args.output_dir, args.scientific_review)
        result['max_individual_process_rss_mib'] = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        )
        result.update(one_cpu=True, address_space_bytes=512 << 20)
        print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
