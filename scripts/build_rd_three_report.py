#!/usr/bin/env python3
"""Build complete finite-grid RD evidence without encoders or source arrays.

Old three-bound mesh anchors and two new mesh bounds form a five-point grid.
GrowFields is a fresh five-bound plain/compact sweep. Numerical timing cohorts
stay separate. All fields must pass before a method's aggregate point exists.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import csv
import gzip
import hashlib
import html
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
import zipfile

from build_matched_three_report import LABELS, validate as validate_anchor

CORPORA = ('growfields', 'cloth', 'dt4d')
TITLES = dict(growfields='GrowFields', cloth='Cloth', dt4d='DeformingThings4D')
MESH_GRID = (0.0001, 0.0002, 0.0005, 0.00075, 0.001)
MESH_NEW = (0.0002, 0.00075)
GROW_GRID = (0.125, 0.25, 0.5, 1.0, 2.0)
MESH_METHODS = (
    'mdz',
    'hrtc',
    'pfpl',
    'sperr',
    'mixpiece',
    'native-auto',
    'native-bitplanes',
    'mdz-lattice',
    'mdz-morton',
    'mdz-combined',
    'sperr-lattice',
    'selector-four',
)
GROW_METHODS = (
    'lossless',
    'delta',
    'delta2',
    'temporal',
    'grouped-motion',
    'grouped-plas',
    'affine',
    'rigid',
    'mdz',
    'hrtc',
    'pfpl',
    'sperr',
    'mixpiece',
)
CHOICES = ('MDZ', 'model', 'ordering', 'combined')
CHOICE_LABELS = {
    'MDZ': 'Direct MDZ',
    'model': 'Lattice + MDZ',
    'ordering': 'Morton + MDZ',
    'combined': 'Morton + lattice + MDZ',
    'failed': 'No accepted choice',
}
CHOICE_COLORS = {
    'MDZ': '#4f78a8',
    'model': '#9165b4',
    'ordering': '#188e88',
    'combined': '#d09128',
    'failed': '#aab2bb',
}
COLORS = {
    'mdz': '#0072b2',
    'hrtc': '#cc79a7',
    'pfpl': '#009e73',
    'sperr': '#d55e00',
    'mixpiece': '#a87b00',
    'selector-four': '#ce900a',
    'mdz-lattice': '#8a67a9',
    'mdz-morton': '#4d728b',
    'mdz-combined': '#b66c4d',
    'sperr-lattice': '#9a9291',
    'native-auto': '#26959b',
    'native-bitplanes': '#076970',
    'lossless': '#59616a',
    'delta': '#9c8b75',
    'delta2': '#b6aaa0',
    'temporal': '#076970',
    'grouped-motion': '#6c65ad',
    'grouped-plas': '#9b8abd',
    'affine': '#53917a',
    'rigid': '#7a9d3c',
}
MARKERS = {
    'mdz': 'o',
    'hrtc': 'D',
    'pfpl': 's',
    'sperr': '^',
    'mixpiece': 'v',
    'selector-four': '*',
    'lossless': 'X',
}
CORE_EXCLUSIONS = {
    'trajectory_codec/temporal_lp.py',
    'trajectory_common/capabilities.py',
    'benchmarks/growfields_study.py',
}
MAX_METADATA = 64 << 20


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    ).hexdigest()


def read(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= MAX_METADATA:
        raise ValueError('Need bounded regular metadata: ' + str(path))
    with gzip.open(path, 'rb') if path.suffix == '.gz' else path.open('rb') as f:
        raw = f.read(MAX_METADATA + 1)
    if len(raw) > MAX_METADATA:
        raise ValueError('Decompressed metadata exceeds cap')
    return json.loads(raw)


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n')


def check_snapshot(raw, protocol):
    if (
        len(raw) > 16 << 20
        or hashlib.sha256(raw).hexdigest() != protocol['measured_source_zip_sha256']
    ):
        raise ValueError('Measured source ZIP identity differs')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        infos = z.infolist()
        if (
            len(infos) != len(protocol['source_sha256'])
            or {i.filename for i in infos} != set(protocol['source_sha256'])
            or sum(i.file_size for i in infos) > 8 << 20
        ):
            raise ValueError('Measured source inventory differs/exceeds cap')
        for i in infos:
            if hashlib.sha256(z.read(i)).hexdigest() != protocol['source_sha256'][i.filename]:
                raise ValueError('Measured source entry differs')


def selection(row):
    """Use recorded decisions and verify their actual stable tie policy."""
    if row['status'] != 'pass':
        return None
    label = row.get('selected_label', row.get('metrics', {}).get('selected_label'))
    ledger = row.get('candidates') or row.get('metrics', {}).get('candidates')
    if label not in CHOICES or not isinstance(ledger, list):
        raise ValueError('Shipped selector has no recorded bounded decision')
    passed = [q for q in ledger if q.get('status') == 'pass']
    if not passed:
        raise ValueError('Selected pipeline lacks an accepted member')
    winner = min(enumerate(passed), key=lambda pair: (pair[1]['complete_bytes'], pair[0]))[1]
    if winner['label'] != label or winner['complete_bytes'] != row['complete_bytes']:
        raise ValueError('Selected label/complete bytes violate recorded stable tie rule')
    if row.get('metrics', {}).get('selected_label') not in (None, label):
        raise ValueError('Recorded selector labels disagree')
    for candidate in ledger:
        if candidate.get('status') == 'dominated':
            if (
                candidate.get('complete_bytes') is not None
                or not 0 < candidate['byte_limit'] <= candidate['lower_bound']
            ):
                raise ValueError('Invalid unverified byte-dominance receipt')
    repetitions = row.get('encode_repetitions', [])
    rep_labels = [q.get('selected_label') for q in repetitions]
    return dict(
        selected_label=label,
        selected_pipeline=CHOICE_LABELS[label],
        profile=row.get('metrics', {}).get('profile'),
        model_storage=row.get('metrics', {}).get('model_storage'),
        repeated_choice_labels=rep_labels,
        choice_stable_across_encode_repeats=len(set(rep_labels)) <= 1 if rep_labels else None,
    )


def check_quality(audit, sample, epsilon, grow):
    expected = sample['visible_positions'] if grow else math.prod(sample['shape'][:2])
    if (
        audit.get('audit_passed') is not True
        or audit.get('full_coverage') is not True
        or audit.get('visible_samples') != expected
        or audit.get('exact_original_timestamps') is not True
        or audit.get('exact_original_identities') is not True
        or not math.isfinite(audit['rms_error'])
        or not 0 <= audit['max_error'] <= epsilon
        or audit['rms_error'] < 0
    ):
        raise ValueError('Changed source identities/coverage/error acceptance')
    if grow and any(
        audit.get(k) is not True
        for k in (
            'exact_original_visibility',
            'exact_original_organ_labels',
            'hidden_samples_are_nan',
        )
    ):
        raise ValueError('GrowFields mask/label identity changed')


def check_process(receipt, exit_codes=(0,)):
    """Passing points need measured final resources, not producer snapshots."""
    if receipt.get('process_returncode') not in exit_codes or receipt.get('supervisor_timeout'):
        raise ValueError('Abnormal worker cannot supply winning bytes')
    caps = {
        'cpu_seconds': 90.0,
        'max_individual_process_rss_mib': 768.0,
        'elapsed_seconds': 90.0,
        'process_wall_seconds': 91.0,
    }
    # The extra second is supervisor collection overhead, not extra worker
    # execution allowance: the worker's own elapsed time is capped at 90 s.
    for name, cap in caps.items():
        value = receipt.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= cap:
            raise ValueError('Missing or out-of-bounds final process resource: ' + name)


def normalize(row, sample, dataset, cohort, repeats):
    passing = row['status'] == 'pass'
    out = dict(
        dataset=dataset,
        sample_id=row['sample_id'],
        method=row['method'],
        label=LABELS.get(row['method'], row['method']),
        epsilon=row['epsilon'],
        epsilon_ratio=row['epsilon_ratio'],
        initial_bbox_diagonal=sample['initial_bbox_diagonal'],
        expected_visible_samples=sample['visible_positions']
        if dataset == 'growfields'
        else math.prod(sample['shape'][:2]),
        status=row['status'],
        cohort=cohort,
        encode_repeats=repeats,
        complete_bytes=None,
        compact=None,
        selection=None,
    )
    if not passing:
        if row.get('complete_bytes') is not None:
            raise ValueError('Failed rows have no winning bytes')
        out['failure'] = row.get('error', row.get('error_type', 'Recorded failure'))
    repetitions = row.get('encode_repetitions', [])
    if passing:
        check_quality(row['independent_audit'], sample, row['epsilon'], dataset == 'growfields')
        if (
            row.get('source_loaded_after_all_decode_timers') is not True
            or type(row['complete_bytes']) is not int
            or row['complete_bytes'] <= 0
            or len(row['encode_seconds']['samples']) != repeats
            or len(row['decode_seconds']['samples']) != 3
            or len(row.get('decode_repetitions', [])) != 3
        ):
            raise ValueError('Changed timing/packet/source-free acceptance')
        if len(repetitions) != repeats or repetitions[0]['complete_bytes'] != row['complete_bytes']:
            raise ValueError('Point must retain its first accepted packet witness')
        if repetitions[0]['archive_sha256'] != row['archive_sha256']:
            raise ValueError('First accepted packet SHA differs')
        digest = row.get('encode_decoded_sha256', row.get('warmup_decoded_sha256'))
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or row.get('warmup_decoded_sha256') != digest
            or any(r.get('decoded_sha256') != digest for r in row['decode_repetitions'])
        ):
            raise ValueError('Source-free replay output identities differ')
        for process in ('encode_process', 'decode_process'):
            receipt = row.get(process) or {}
            check_process(receipt)
        for rep in repetitions:
            check_quality(rep['audit'], sample, row['epsilon'], dataset == 'growfields')
        audit = row['independent_audit']
        out.update(
            complete_bytes=row['complete_bytes'],
            archive_sha256=row['archive_sha256'],
            visible_samples=audit['visible_samples'],
            rms_error=audit['rms_error'],
            max_error=audit['max_error'],
            rms_percent_D0=100 * audit['rms_error'] / sample['initial_bbox_diagonal'],
            max_over_epsilon=audit['max_error'] / row['epsilon'],
            verified_encode_seconds=row['encode_seconds']['median'],
            isolated_decode_seconds=row['decode_seconds']['median'],
        )
        if row['method'] == 'selector-four':
            out['selection'] = selection(row)
    if dataset == 'growfields' and row.get('compact') is not None:
        c = row['compact']
        out['compact'] = dict(status=c['status'], complete_bytes=None)
        if c['status'] == 'pass':
            check_quality(c['independent_audit'], sample, row['epsilon'], True)
            if len(repetitions) != repeats:
                raise ValueError('Compact point lacks accepted encoded inner witness')
            encoded_audit = repetitions[0]['audit']
            check_quality(encoded_audit, sample, row['epsilon'], True)
            decoded_hash = c.get('decoded_sha256')
            if (
                c.get('original_archive_sha256') != row['archive_sha256']
                or c.get('exact_inner_bytes') is not True
                or c.get('matches_encoded_output') is not True
                or not isinstance(decoded_hash, str)
                or len(decoded_hash) != 64
                or decoded_hash != encoded_audit.get('decoded_sha256')
                or c.get('warmup_decoded_sha256') != decoded_hash
                or any(
                    r.get('decoded_sha256') != decoded_hash for r in c.get('decode_repetitions', [])
                )
                or passing
                and c.get('decoded_bitwise_equal') is not True
                or c.get('source_loaded_after_all_decode_timers') is not True
                or len(c.get('decode_repetitions', [])) != 3
                or c['independent_audit']['rms_error'] != encoded_audit['rms_error']
                or c['independent_audit']['max_error'] != encoded_audit['max_error']
                or type(c['complete_bytes']) is not int
                or c['complete_bytes'] <= 0
            ):
                raise ValueError('Compact point changed accepted reconstruction/inner identity')
            process = row.get('decode_process') or {}
            check_process(process, (0, 2))
            process = row.get('encode_process') or {}
            check_process(process)
            if process.get('status') != 'pass':
                raise ValueError('Compact point has no normally accepted encoded inner witness')
            qa = c['independent_audit']
            out['compact'].update(
                complete_bytes=c['complete_bytes'],
                archive_sha256=c['archive_sha256'],
                visible_samples=qa['visible_samples'],
                rms_error=qa['rms_error'],
                max_error=qa['max_error'],
                rms_percent_D0=100 * qa['rms_error'] / sample['initial_bbox_diagonal'],
                max_over_epsilon=qa['max_error'] / row['epsilon'],
                isolated_decode_seconds=c['decode_seconds']['median'],
                wrapper_seconds=c['wrapper_seconds']['median'],
                paired_plain_decode_passed=passing,
                encoded_output_sha256=decoded_hash,
            )
        elif c.get('complete_bytes') is not None:
            raise ValueError('Failed compact point advertises bytes')
    return out


def load_anchor(path):
    """Normalize old anchors sequentially; keep no full report after this call."""
    result = {}
    protocols = {}
    if Path(path).stat().st_size > MAX_METADATA:
        raise ValueError('Anchor archive exceeds cap')
    with zipfile.ZipFile(path) as z:
        if sum(i.file_size for i in z.infolist()) > 128 << 20:
            raise ValueError('Anchor ZIP exceeds cap')
        for dataset in CORPORA:
            report = json.loads(z.read(dataset + '/report.json'))
            p = validate_anchor(report, dataset)
            if json.loads(z.read(dataset + '/protocol.json')) != p:
                raise ValueError('Anchor protocol differs')
            check_snapshot(z.read(dataset + '/measured-source.zip'), p)
            protocols[dataset] = p
            samples = {s['id']: s for s in p['samples']}
            if dataset != 'growfields':
                result[dataset] = [
                    normalize(
                        r,
                        samples[r['sample_id']],
                        dataset,
                        'mesh baseline: first witness, 3 encodes',
                        3,
                    )
                    for r in report['rows']
                ]
            del report
    return result, protocols


def load_extension(folder, dataset, old_protocol=None):
    folder = Path(folder)
    report = read(folder / 'report.json')
    p = report['protocol']
    if (
        report.get('status') != 'complete'
        or report.get('source_unchanged') is not True
        or report.get('evidence_unchanged') is not True
        or report.get('protocol_sha256') != identity(p)
        or report.get('finished_cases') != report.get('expected_cases')
        or len(report['rows']) != report['expected_cases']
        or p.get('corpus') != dataset
        or p.get('repeats') != 1
        or p.get('decode_repeats', 3) != 3
        or read(folder / 'protocol.json') != p
    ):
        raise ValueError('Incomplete/changed RD extension: ' + dataset)
    check_snapshot((folder / 'measured-source.zip').read_bytes(), p)
    approved_limits = dict(
        max_work_bytes=256 << 20,
        trial_wall_seconds=90,
        trial_cpu_upper_bound_seconds=90,
        parent_soft_address_space_bytes=384 << 20,
        worker_soft_address_space_bytes=768 << 20,
        worker_hard_address_space_bytes=768 << 20,
        author_child_address_space_bytes=768 << 20,
        study_wall_seconds=900 if dataset == 'growfields' else 1500,
        study_disk_cap_bytes=1 << 30,
        trial_disk_reserve_bytes=272 << 20,
        one_cpu=True,
    )
    if any(p['limits'].get(k) != v for k, v in approved_limits.items()):
        raise ValueError('Changed approved CPU, memory, deadline or disk limits')
    samples = {s['id']: s for s in p['samples']}
    methods = MESH_METHODS if dataset != 'growfields' else GROW_METHODS
    if len(samples) != (6 if dataset != 'growfields' else 1) or set(p['methods']) != set(methods):
        raise ValueError('Changed complete field/method scope')
    expected_count = 144 if dataset != 'growfields' else 65
    if len(report['rows']) != expected_count:
        raise ValueError('Incomplete RD point grid')
    expected = {
        (s, e, m)
        for s in samples
        for e in (MESH_NEW if dataset != 'growfields' else GROW_GRID)
        for m in methods
    }
    key = lambda r: (
        r['sample_id'],
        r['epsilon_ratio'] if dataset != 'growfields' else r['epsilon'],
        r['method'],
    )
    if {key(r) for r in report['rows']} != expected or len(expected) != len(report['rows']):
        raise ValueError('Missing/duplicate/unplanned extension point')
    planned = [(r['sample_id'], r['epsilon_ratio'], r['method']) for r in p['planned_cases']]
    if len(planned) != len(set(planned)) or set(planned) != {
        (r['sample_id'], r['epsilon_ratio'], r['method']) for r in report['rows']
    }:
        raise ValueError('Protocol plan and completed case grid disagree')
    if dataset == 'growfields' and tuple(p.get('absolute_epsilons', ())) != GROW_GRID:
        raise ValueError('GrowFields absolute error grid changed')
    if old_protocol is not None:
        old_samples = {s['id']: s for s in old_protocol['samples']}
        if (
            set(samples) != set(old_samples)
            or p['methods'] != old_protocol['methods']
            or p['authors'] != old_protocol['authors']
        ):
            raise ValueError('Extension changed field identities or encoder configurations')
        for name, sample in samples.items():
            old = old_samples[name]
            fields = (
                (
                    'shape',
                    'initial_bbox_diagonal',
                    'visible_positions',
                    'source_files',
                    'total_positions',
                    'visibility_context',
                )
                if dataset == 'growfields'
                else (
                    'shape',
                    'source_dtype',
                    'initial_bbox_diagonal',
                    'positions_path',
                    'times_path',
                    'triangles_path',
                    'prepared_files',
                )
            )
            for field in fields:
                if sample.get(field) != old.get(field):
                    raise ValueError('Extension changed original field: ' + field)
    seen = set()
    for row in report['rows']:
        sample = samples[row['sample_id']]
        if row['epsilon'] != row['epsilon_ratio'] * sample['initial_bbox_diagonal']:
            raise ValueError('Changed original error normalization')
        if key(row) in seen:
            raise ValueError('Repeated case')
        seen.add(key(row))
    failed = sum(r['status'] != 'pass' for r in report['rows'])
    if report.get('failed_cases') != failed:
        raise ValueError('Failure count differs')
    if dataset == 'growfields' and report.get('failed_compact_cases') != sum(
        (r.get('compact') or {}).get('status') != 'pass' for r in report['rows']
    ):
        raise ValueError('Compact failure count differs')
    rows = [
        normalize(r, samples[r['sample_id']], dataset, 'RD extension: 1 encode', 1)
        for r in report['rows']
    ]
    return (
        rows,
        p,
        dict(
            status=report['status'],
            expected_cases=expected_count,
            failed_cases=failed,
            failed_compact_cases=report.get('failed_compact_cases'),
            elapsed_seconds=report.get('elapsed_seconds'),
        ),
    )


def core_parity(old, new, proof):
    """Independently compare all shared old files except two unused experiments."""
    if proof.get('status') != 'pass':
        raise ValueError('Need passing numerical-core parity evidence')
    evidence = proof['source_parity']
    if (
        evidence['legacy_inventory'] != old['source_sha256']
        or any(new['source_sha256'].get(n) != h for n, h in evidence['current_hashes'].items())
        or proof['grow_native_packing']['all_normalized_expressions_equal'] is not True
    ):
        raise ValueError('Recorded source-parity inventory does not bind these snapshots')
    shared = set(old['source_sha256']) & set(new['source_sha256'])
    changed = {n for n in shared if old['source_sha256'][n] != new['source_sha256'][n]}
    if not changed <= CORE_EXCLUSIONS:
        raise ValueError('Reused mesh anchors have changed numerical code: ' + str(changed))
    if shared != set(old['source_sha256']):
        raise ValueError('An old source module disappeared')
    for key in ('python', 'runtime_versions'):
        if old['hardware'].get(key) != new['hardware'].get(key):
            raise ValueError('Numerical runtime changed across RD cohorts')
    if old.get('authors') != new.get('authors'):
        raise ValueError('Pinned reference source/binary configuration changed')
    return dict(
        shared_files=len(shared),
        identical_files=len(shared) - len(changed),
        excluded_changed_files=sorted(changed),
        excluded_reason='Experimental LP/static discovery are not used by this catalogue; Grow transport delegates to the product wrapper and is freshly measured, not reused as a mesh anchor',
    )


def runtime_parity(old_protocols, new_protocols, proof, baseline_sha):
    if (
        proof.get('status') != 'pass'
        or proof.get('recorded_runtime_fields_equal') is not True
        or proof.get('legacy_bundle_sha256') != baseline_sha
    ):
        raise ValueError('Need matching recorded-runtime parity proof')
    for dataset, p in new_protocols.items():
        if p['hardware'] != proof['current']:
            raise ValueError('New study changed recorded runtime/hardware fields')
    for dataset, p in old_protocols.items():
        if p['hardware'] != proof['legacy'][dataset] or p['hardware'] != proof['current']:
            raise ValueError('Old mesh anchor runtime differs')
    return dict(status='pass', scope=proof['scope'], current=proof['current'])


def grow_anchor_check(path, cases):
    with zipfile.ZipFile(path) as z:
        old = json.loads(z.read('growfields/report.json'))
    old_rows = {r['method']: r for r in old['rows']}
    result = []
    for row in cases:
        if row['epsilon'] != 0.5:
            continue
        previous = old_rows[row['method']]
        native = row['method'] not in ('mdz', 'hrtc', 'pfpl', 'sperr', 'mixpiece')
        equal = (
            row['status'] == 'pass'
            and previous['status'] == 'pass'
            and row['archive_sha256'] == previous['archive_sha256']
            and row['complete_bytes'] == previous['complete_bytes']
        )
        same_error = (
            row['status'] == 'pass'
            and previous['status'] == 'pass'
            and row['rms_error'] == previous['independent_audit']['rms_error']
            and row['max_error'] == previous['independent_audit']['max_error']
        )
        result.append(
            dict(
                method=row['method'],
                native=native,
                exact_archive_equal=equal,
                exact_error_equal=same_error,
                old_complete_bytes=previous['complete_bytes'],
                fresh_complete_bytes=row['complete_bytes'],
                old_rms_error=previous['independent_audit']['rms_error'],
                fresh_rms_error=row.get('rms_error'),
                old_max_error=previous['independent_audit']['max_error'],
                fresh_max_error=row.get('max_error'),
                anchor_status=('equal' if equal and same_error else 'changed-needs-investigation')
                if native and row['status'] == 'pass'
                else ('unavailable' if row['status'] != 'pass' else 'descriptive'),
                scope='Native transport diagnostic; fresh RD is independently audited'
                if native
                else 'Descriptive authored-output comparison; source audit is authoritative',
            )
        )
    if len(result) != 13 or sum(r['native'] for r in result) != 8:
        raise ValueError('Grow half-unit anchor comparison is incomplete')
    return result


def aggregate(cases, dataset, transport='plain'):
    methods = MESH_METHODS if dataset != 'growfields' else GROW_METHODS
    grid = MESH_GRID if dataset != 'growfields' else GROW_GRID
    expected_fields = 6 if dataset != 'growfields' else 1
    points = []
    for method in methods:
        for ceiling in grid:
            rows = [
                r
                for r in cases
                if r['method'] == method
                and (r['epsilon_ratio'] if dataset != 'growfields' else r['epsilon']) == ceiling
            ]
            if len(rows) != expected_fields:
                raise ValueError('Curve lacks a declared original field')
            passing = [
                r
                for r in rows
                if (
                    r['status'] == 'pass'
                    if transport == 'plain'
                    else (r.get('compact') or {}).get('status') == 'pass'
                )
            ]
            p = dict(
                dataset=dataset,
                method=method,
                label=LABELS[method],
                transport=transport,
                ceiling=ceiling,
                ceiling_scope='epsilon/D0' if dataset != 'growfields' else 'absolute source units',
                fields=len(rows),
                passing=len(passing),
                complete=len(passing) == len(rows),
                complete_bytes=None,
                bits_per_observed_position=None,
                rms_percent_D0=None,
                rms_error=None,
                max_over_epsilon=None,
                verified_encode_seconds=None,
                isolated_decode_seconds=None,
                wrapper_seconds=None,
                cohort=rows[0]['cohort'],
                encode_repeats=rows[0]['encode_repeats'],
            )
            if p['complete']:
                qualities = rows if transport == 'plain' else [r['compact'] for r in rows]
                count = sum(r['visible_samples'] for r in qualities)
                size = sum(
                    r['complete_bytes'] if transport == 'plain' else r['compact']['complete_bytes']
                    for r in rows
                )
                p.update(
                    complete_bytes=size,
                    visible_samples=count,
                    bits_per_observed_position=size * 8 / count,
                    rms_percent_D0=math.sqrt(
                        sum(r['rms_percent_D0'] ** 2 * r['visible_samples'] for r in qualities)
                        / count
                    ),
                    rms_error=math.sqrt(
                        sum(r['rms_error'] ** 2 * r['visible_samples'] for r in qualities) / count
                    ),
                    max_over_epsilon=max(r['max_over_epsilon'] for r in qualities),
                    verified_encode_seconds=sum(r['verified_encode_seconds'] for r in rows)
                    if transport == 'plain'
                    else None,
                    isolated_decode_seconds=sum(
                        r['isolated_decode_seconds']
                        if transport == 'plain'
                        else r['compact']['isolated_decode_seconds']
                        for r in rows
                    ),
                    wrapper_seconds=sum(r['compact']['wrapper_seconds'] for r in rows)
                    if transport == 'compact'
                    else None,
                )
            points.append(p)
    return points


def choice_summary(cases):
    records = []
    for dataset in ('cloth', 'dt4d'):
        for row in cases[dataset]:
            if row['method'] != 'selector-four':
                continue
            records.append(
                dict(
                    dataset=dataset,
                    sample_id=row['sample_id'],
                    epsilon=row['epsilon'],
                    epsilon_ratio=row['epsilon_ratio'],
                    cohort=row['cohort'],
                    encode_repeats=row['encode_repeats'],
                    complete_bytes=row['complete_bytes'],
                    **(
                        row['selection']
                        or dict(selected_label='failed', selected_pipeline='No accepted choice')
                    ),
                )
            )
    if (
        len(records) != 60
        or len({(r['dataset'], r['sample_id'], r['epsilon_ratio']) for r in records}) != 60
    ):
        raise ValueError('Expected sixty one-vote mesh decisions')
    groups = {}
    for scope in ('cloth', 'dt4d', 'pooled-mesh'):
        rows = [r for r in records if scope == 'pooled-mesh' or r['dataset'] == scope]
        counts = Counter(r['selected_label'] for r in rows)
        accepted = sum(counts.get(k, 0) for k in CHOICES)
        best = max(CHOICES, key=lambda k: counts.get(k, 0)) if accepted else None
        groups[scope] = dict(
            decisions=len(rows),
            accepted_decisions=accepted,
            counts={k: counts.get(k, 0) for k in (*CHOICES, 'failed')},
            most_frequent=best,
            most_frequent_count=counts.get(best, 0) if best else 0,
            most_frequent_percent=100 * counts.get(best, 0) / len(rows) if best else 0,
            strict_majority=counts.get(best, 0) > len(rows) / 2 if best else False,
        )
    return dict(
        records=records,
        groups=groups,
        scope='One recorded shipped-selector decision per original mesh field and error ceiling; repetitions are not additional votes',
    )


def catalogue_minima(points):
    result = []
    for transport in ('plain', 'compact'):
        for epsilon in GROW_GRID:
            rows = [
                r
                for r in points
                if r['dataset'] == 'growfields'
                and r['transport'] == transport
                and r['ceiling'] == epsilon
            ]
            passing = [r for r in rows if r['complete']]
            if len(passing) != len(GROW_METHODS):
                result.append(
                    dict(
                        transport=transport,
                        epsilon=epsilon,
                        complete=False,
                        passing=len(passing),
                        expected=len(GROW_METHODS),
                    )
                )
                continue
            winner = min(
                passing, key=lambda r: (r['complete_bytes'], GROW_METHODS.index(r['method']))
            )
            result.append(
                dict(
                    transport=transport,
                    epsilon=epsilon,
                    complete=True,
                    method=winner['method'],
                    label=winner['label'],
                    complete_bytes=winner['complete_bytes'],
                    rms_percent_D0=winner['rms_percent_D0'],
                    rms_error=winner['rms_error'],
                    role='Post-hoc measured catalogue minimum; not a deployed thirteen-way selector',
                )
            )
    return result


def method_style(method):
    return dict(
        color=COLORS[method],
        marker=MARKERS.get(method, 'o'),
        linewidth=2.3
        if method == 'selector-four'
        else (1.4 if method in ('mdz', 'hrtc', 'pfpl', 'sperr', 'mixpiece') else 1.0),
        markersize=9 if method == 'selector-four' else 4.5,
        linestyle='none'
        if method == 'lossless'
        else '-'
        if method in ('selector-four', 'mdz', 'hrtc', 'pfpl', 'sperr', 'mixpiece')
        else '--',
    )


def curve_series(rows):
    """Keep ceiling order and explicit missing-point gaps, not RMS-sorted fits."""
    ordered = sorted(rows, key=lambda p: p['ceiling'])
    return (
        ordered,
        [p['rms_percent_D0'] if p['complete'] else math.nan for p in ordered],
        [p['bits_per_observed_position'] if p['complete'] else math.nan for p in ordered],
    )


def draw_rd_axis(ax, points, dataset, transport='plain'):
    methods = MESH_METHODS if dataset != 'growfields' else GROW_METHODS
    for method in methods:
        rows = [
            p
            for p in points
            if p['dataset'] == dataset and p['transport'] == transport and p['method'] == method
        ]
        rows, x, y = curve_series(rows)
        style = method_style(method)
        if method == 'lossless':
            style['clip_on'] = False
        ax.plot(x, y, label=LABELS[method], zorder=7 if method == 'selector-four' else 3, **style)
    ax.set_title(
        TITLES[dataset] + (' / compact envelope' if transport == 'compact' else ''),
        fontweight='bold',
        fontsize=13,
    )
    ax.set_xlabel('Actual observed RMS / D0 (%)', fontsize=11)
    ax.set_ylabel('Complete bits per observed XYZ position', fontsize=11)
    ax.set_xlim(left=0)
    ax.set_yscale('log')
    ax.grid(alpha=0.2, which='both')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(labelsize=10)


def figure_build(summary, out):
    """Scientific plots; axes and segments retain all measured finite points."""
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    plt.rcParams.update(
        {
            'font.size': 10,
            'font.family': 'DejaVu Sans',
            'svg.fonttype': 'none',
            'svg.hashsalt': 'trajectory-rd-three-v1',
            'axes.unicode_minus': False,
        }
    )
    figure_dir = out / 'figures'
    figure_dir.mkdir(exist_ok=True)

    def save(fig, name):
        fig.savefig(figure_dir / (name + '.png'), dpi=150, bbox_inches='tight')
        fig.savefig(figure_dir / (name + '.svg'), bbox_inches='tight', metadata={'Date': None})
        plt.close(fig)
        p = figure_dir / (name + '.svg')
        p.write_text('\n'.join(x.rstrip() for x in p.read_text().splitlines()) + '\n')

    for dataset in CORPORA:
        for transport in ('plain', 'compact') if dataset == 'growfields' else ('plain',):
            fig, ax = plt.subplots(figsize=(9.4, 6.7))
            draw_rd_axis(ax, summary['points'], dataset, transport)
            handles, labels = ax.get_legend_handles_labels()
            fig.subplots_adjust(left=0.12, right=0.97, top=0.90, bottom=0.32)
            fig.legend(
                handles,
                labels,
                loc='lower center',
                bbox_to_anchor=(0.5, 0.035),
                ncol=3,
                frameon=False,
                fontsize=9.5,
                columnspacing=1.3,
            )
            fig.text(
                0.12,
                0.015,
                'Five measured ceilings; straight segments are visual guides. Missing aggregate points break the line.',
                fontsize=8,
                color='#50616f',
            )
            save(fig, dataset + '-' + transport)
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 7.8))
    for ax, dataset in zip(axes, CORPORA):
        draw_rd_axis(ax, summary['points'], dataset)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.83, bottom=0.35, wspace=0.25)
    fig.suptitle(
        'Measured rate-distortion across three trajectory datasets',
        x=0.065,
        y=0.98,
        ha='left',
        fontsize=21,
        fontweight='bold',
    )
    fig.text(
        0.065,
        0.925,
        'All observations and complete decoder side information count. ★ is the shipped mesh selector; GrowFields has no shipped thirteen-way selector.',
        fontsize=10.5,
        color='#425563',
    )
    union = list(dict.fromkeys((*GROW_METHODS, *MESH_METHODS)))
    handles = [Line2D([], [], label=LABELS[m], **method_style(m)) for m in union]
    fig.legend(
        handles=handles,
        loc='lower center',
        bbox_to_anchor=(0.52, 0.045),
        ncol=4,
        frameon=False,
        fontsize=11,
        columnspacing=1.7,
        labelspacing=0.65,
    )
    fig.text(
        0.065,
        0.018,
        'Actual RMS is on a linear axis, including true-zero lossless markers. Lines join measured points in error-ceiling order; no fitted or simulated intermediate results.',
        fontsize=9,
        color='#425563',
    )
    save(fig, 'rd-overview')
    choices = summary['choices']
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, key in enumerate(('cloth', 'dt4d', 'pooled-mesh')):
        group = choices['groups'][key]
        offset = 0
        for label in (*CHOICES, 'failed'):
            count = group['counts'][label]
            if not count:
                continue
            ax.barh(i, count, left=offset, color=CHOICE_COLORS[label], height=0.58)
            if count >= 2:
                ax.text(
                    offset + count / 2,
                    i,
                    str(count),
                    ha='center',
                    va='center',
                    color='white',
                    fontweight='bold',
                )
            offset += count
        ax.text(offset + 0.7, i, f"{group['decisions']} cases", va='center', fontsize=9)
    ax.set_yticks(range(3), ['Cloth', 'DeformingThings4D', 'Pooled mesh cases'])
    ax.invert_yaxis()
    ax.set_xlim(0, 66)
    ax.set_xlabel('Recorded shipped-selector choices (one field × ceiling = one vote)')
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.grid(axis='x', alpha=0.18)
    ax.set_axisbelow(True)
    frequency_labels = (
        (*CHOICES, 'failed') if choices['groups']['pooled-mesh']['counts']['failed'] else CHOICES
    )
    handles = [
        Line2D(
            [],
            [],
            marker='s',
            linestyle='none',
            color=CHOICE_COLORS[k],
            label=CHOICE_LABELS[k],
            markersize=8,
        )
        for k in frequency_labels
    ]
    fig.subplots_adjust(left=0.19, right=0.97, top=0.86, bottom=0.28)
    fig.legend(
        handles=handles,
        loc='lower center',
        bbox_to_anchor=(0.5, 0.04),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        'Which pipeline does the shipped mesh selector choose?',
        fontsize=15,
        fontweight='bold',
        y=0.98,
    )
    save(fig, 'selection-frequency')
    winner = choices['groups']['pooled-mesh']['most_frequent']
    if winner is None:
        fig, ax = plt.subplots(figsize=(13.5, 3.3))
        ax.axis('off')
        ax.text(
            0.5,
            0.6,
            'No accepted shipped-selector branch',
            ha='center',
            fontsize=18,
            fontweight='bold',
        )
        ax.text(
            0.5,
            0.4,
            'All measured selector cases failed acceptance. No winner or decoder path can be assigned.',
            ha='center',
            fontsize=11,
            color='#415865',
        )
        save(fig, 'most-frequent-pipeline')
        return
    if winner == 'ordering':
        boxes = [
            'Original XYZ\nvertex trajectories',
            'Lossless Morton order\nfrom initial XYZ',
            'Authored MDZ adp-full\npredict / quantize\nentropy code',
            'Store MDZ stream +\npermutation / clock / faces',
            'MDZ decode +\nrestore original IDs',
        ]
    elif winner == 'combined':
        boxes = [
            'Original XYZ\nvertex trajectories',
            'Lossless Morton order\nfrom initial XYZ',
            'Decode fitted lattice;\nform float32 correction',
            'MDZ correction + model\npermutation / clock / faces',
            'Decode correction + model;\nrestore original IDs',
        ]
    elif winner == 'model':
        boxes = [
            'Original XYZ\nvertex trajectories',
            'Fit lattice motion\nfrom initial XYZ',
            'Serialize/decode model;\nform float32 correction',
            'MDZ correction + model\nclock / faces',
            'Decode correction + model;\nrestore original IDs',
        ]
    else:
        boxes = [
            'Original XYZ\nvertex trajectories',
            'Original scalar planes\n(T, N)',
            'Authored MDZ adp-full\npredict / quantize\nentropy code',
            'Store MDZ stream +\nclock / faces',
            'MDZ decode;\noriginal row IDs',
        ]
    fig, ax = plt.subplots(figsize=(13.5, 3.3))
    ax.axis('off')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    width = 0.172
    xs = [0.01 + i * 0.199 for i in range(5)]
    for i, (x, text) in enumerate(zip(xs, boxes)):
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.39),
                width,
                0.33,
                boxstyle='round,pad=0.01,rounding_size=.025',
                facecolor='#edf6f5' if i in (1, 2) else '#f1f4f7',
                edgecolor='#71929a',
                linewidth=1.1,
            )
        )
        ax.text(x + width / 2, 0.555, text, ha='center', va='center', fontsize=10.5)
        if i < 4:
            ax.add_patch(
                FancyArrowPatch(
                    (x + width + 0.004, 0.555),
                    (xs[i + 1] - 0.012, 0.555),
                    arrowstyle='-|>',
                    mutation_scale=11,
                    color='#50717b',
                )
            )
    group = choices['groups']['pooled-mesh']
    name = CHOICE_LABELS.get(winner, 'No accepted mode')
    fig.text(
        0.03,
        0.94,
        f"Most frequent measured mesh pipeline: {name}",
        fontsize=16,
        fontweight='bold',
        va='top',
    )
    fig.text(
        0.03,
        0.83,
        f"{group['most_frequent_count']}/{group['decisions']} field × ceiling choices ({group['most_frequent_percent']:.1f}%). This grid frequency is not a universal best-pipeline claim.",
        fontsize=10,
        color='#415865',
    )
    ax.text(
        0.5,
        0.21,
        'Returned branch after bounded four-candidate search: source-audit potential winners, then select the smallest accepted complete packet.',
        ha='center',
        fontsize=10,
        color='#415865',
    )
    ax.text(
        0.5,
        0.09,
        'After source-free decoding, encoder acceptance checks source-dtype Euclidean L2 error ≤ ε at every original observed time. No temporal-knot DP.',
        ha='center',
        fontsize=10,
        color='#415865',
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.77, bottom=0.06)
    save(fig, 'most-frequent-pipeline')


def markdown_table(headers, rows):
    return '\n'.join(
        ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
        + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]
    )


def tables(summary, out):
    rows = []
    for p in summary['points']:
        rows.append(
            [
                TITLES[p['dataset']],
                p['transport'],
                p['label'],
                f"{p['ceiling']:g}",
                f"{p['passing']}/{p['fields']}",
                f"{p['complete_bytes']:,}" if p['complete'] else '—',
                f"{p['bits_per_observed_position']:.5f}" if p['complete'] else '—',
                f"{p['rms_percent_D0']:.7f}" if p['complete'] else '—',
                f"{p['rms_error']:.7g}" if p['complete'] else '—',
                p['cohort'],
            ]
        )
    (out / 'rd-table.md').write_text(
        markdown_table(
            [
                'Dataset',
                'Transport',
                'Method',
                'Ceiling¹',
                'Pass',
                'Complete B',
                'bits / XYZ',
                'RMS / D0 (%)',
                'RMS units',
                'Cohort',
            ],
            rows,
        )
        + '\n\n¹ Mesh ceilings are epsilon/D0; GrowFields ceilings are absolute source units.\n'
    )
    with (out / 'rd-points.csv').open('w', newline='') as f:
        fields = list(summary['points'][0])
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(summary['points'])
    with (out / 'selector-choices.csv').open('w', newline='') as f:
        fields = [
            'dataset',
            'sample_id',
            'epsilon',
            'epsilon_ratio',
            'cohort',
            'encode_repeats',
            'complete_bytes',
            'selected_label',
            'selected_pipeline',
            'profile',
            'model_storage',
            'repeated_choice_labels',
            'choice_stable_across_encode_repeats',
        ]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(summary['choices']['records'])


def readme(summary):
    group = summary['choices']['groups']['pooled-mesh']
    best = group['most_frequent']
    native_anchors = [r for r in summary['growfields_half_unit_anchor'] if r['native']]
    native_equal = sum(r['exact_archive_equal'] and r['exact_error_equal'] for r in native_anchors)
    anchor_note = (
        f"At the overlapping GrowFields half-unit ceiling, all {len(native_anchors)} native packets reproduce the preserved archive hashes and error audits exactly."
        if native_equal == len(native_anchors)
        else f"**Anchor diagnostic: {native_equal}/{len(native_anchors)} native half-unit packets reproduce both preserved archive hashes and error audits. Changed valid fresh packets need investigation; this report does not claim old/new native equivalence.**"
    )
    frequency = markdown_table(
        ['Scope', 'Most frequent recorded pipeline', 'Choices', 'Share'],
        [
            [
                TITLES.get(scope, 'Pooled mesh cases'),
                CHOICE_LABELS.get(g['most_frequent'], 'None'),
                f"{g['most_frequent_count']}/{g['decisions']}",
                f"{g['most_frequent_percent']:.1f}%",
            ]
            for scope, g in summary['choices']['groups'].items()
        ],
    )
    grow_rows = [
        [
            r['transport'],
            f"{r['epsilon']:g}",
            r.get('label', 'Incomplete catalogue'),
            f"{r['complete_bytes']:,}" if r.get('complete') else '—',
            f"{r['rms_error']:.6g}" if r.get('complete') else '—',
        ]
        for r in summary['growfields_catalogue_minima']
    ]
    return f'''# Five-point rate-distortion curves across three datasets

The curves cover every predeclared method at every ceiling on the complete original GrowFields bake, six cloth fields and six DeformingThings4D fields. They use actual decoded observation RMS and complete bytes, including clocks, visibility, labels, permutations, models and topology where applicable. These are development-known inputs.

![Measured RD across GrowFields, cloth and DeformingThings4D.](figures/rd-overview.png)

[Interactive standalone report](report.html) · [All measured aggregate points](rd-table.md) · [CSV points](rd-points.csv) · [Selector case decisions](selector-choices.csv) · [Machine-readable summary](summary.json)

Individual vector figures: [GrowFields plain](figures/growfields-plain.svg) · [GrowFields compact](figures/growfields-compact.svg) · [Cloth](figures/cloth-plain.svg) · [DeformingThings4D](figures/dt4d-plain.svg).

## Which pipeline is chosen most often?

{frequency}

The pooled most frequent branch is **{CHOICE_LABELS.get(best,'unavailable')}**, selected in **{group['most_frequent_count']}/{group['decisions']}** original mesh-field × ceiling cases. This is a {'majority' if group['strict_majority'] else 'plurality'}, not a universal best method. Repeated encodes are not additional votes. Dataset-specific choices matter: the aggregate does not replace either dataset's own result.

![Pipeline choice counts.](figures/selection-frequency.png)

![The most frequent recorded pipeline and decoder path.](figures/most-frequent-pipeline.png)

The shipped selector performs bounded searches of direct MDZ, lattice + MDZ, Morton + MDZ and Morton + lattice + MDZ. It freshly decodes and source-audits every potential winner before selecting the smallest accepted complete packet; exact byte bounds can stop already dominated private work. The diagram shows the branch returned after that search, not a classifier preselecting a codec before encoding. Its archive is the selected existing member packet; no selector wrapper is added. Morton ordering uses initial/first-visible XYZ and preserves every row through an exact permutation. The lattice branch serializes and decodes the fitted model before forming float32 corrections. MDZ's predictor, quantization and entropy coding belong to the unchanged pinned author core. The recorded branch is read from `selected_label` and checked against the accepted candidate ledger and stable tie rule, not guessed from separately timed component sizes.

These branches do not imply temporal sparsification or our discrete knot allocator. The [separate temporal-allocation evidence](../../cookbook/report.md#evidence) and [negative LP follow-up](../../cookbook/report.md#evidence) retain their own scopes.

## The complete finite RD grid

- Meshes: `epsilon / D0 = 0.0001, 0.0002, 0.0005, 0.00075, 0.001`; twelve methods and six complete fields per dataset.
- GrowFields: absolute `epsilon = 0.125, 0.25, 0.5, 1, 2` source units; thirteen methods on the complete original bake.
- The main curves use plain complete archives. A separate GrowFields compact-envelope view applies the same lossless envelope to every accepted inner archive at every ceiling.

The campaign adds **353 new field × method × ceiling encode cases**: 144 cloth, 144 DeformingThings4D and 65 GrowFields. Together with 432 preserved mesh anchor cases, the finite grid has **785 plain records plus 65 compact transports**, yielding **250 aggregate RD points**. These are outer cases, not a count of nested numerical subtrials; compacting an accepted inner packet is not a new fit.

The x-axis is visible-sample-weighted `100 sqrt(sum n_i (RMS_i / D0_i)^2 / sum n_i)`. The y-axis is `8 sum complete_bytes_i / sum observed_XYZ_positions_i`. This is bits per observed **XYZ vector**, not per scalar. Absolute GrowFields RMS is also in the table. Mesh topology and GrowFields masks/labels count in their respective bytes; corpus byte totals are not pooled.

Every method retains all original observations, source dtype, exact clock and original identities. Source-dtype maximum Euclidean error is checked at every original observed time. Actual RMS differs across methods despite equal maximum-error ceilings. Curves preserve all accepted measured points, including dominated points and nonmonotone/self-crossing segments. Lines are straight visual guides in ceiling order; they are not fitted intermediate results or a continuous optimal RD frontier. A missing field prevents the aggregate point from receiving bytes, and the curve breaks at that ceiling. True-zero GrowFields lossless points remain at x=0; no artificial log-axis offset is used.

## GrowFields minima are not shipped-selector decisions

{markdown_table(['Transport','Absolute epsilon','Measured catalogue minimum','Complete B','RMS units'],grow_rows)}

These are post-hoc minima across the measured thirteen-method catalogue at each ceiling, not a deployed thirteen-way selector and not votes in the mesh choice count. Tied byte counts use the fixed report catalogue order recorded in `summary.json`, rather than rotated execution order. Plain and compact minima are separate objectives. Compact decoding must recover the exact original inner bytes and bitwise-identical decoded fields, followed by a fresh original-source audit. Wrapper-only time is not whole encoding time. The shipped GrowFields browser bundle has its own format and is not relabeled as this native/author transport.

{anchor_note} Authored codec packet sizes may vary between accepted independent encodes; the fresh five-point GrowFields cohort supplies all plotted GrowFields points. Its half-unit MDZ packet is not claimed to reproduce the historical MDZ byte count. The complete anchor comparison remains in `summary.json`.

## Cohorts, resources and reproduction

The three original mesh ceilings reuse the preserved matched-study first packet witnesses (three independently accepted encodes per case). The two added mesh ceilings and all five GrowFields ceilings are fresh one-encode RD measurements with three source-free timed decodes. The builder verifies source snapshots and unchanged applicable numerical modules, original input identities, method profiles and pinned author identities before combining geometry/bytes into a curve. Timing samples from the old three-encode cohort and new one-encode cohort are labeled separately in tables and hover details; their medians are not pooled into a new timing claim.

All original identities, masks, labels, clocks and topology remain in scope. New numerical work runs serially with one CPU and one numerical-library thread under per-process memory, workspace, phase, disk and study deadlines. Failed/partial cases are retained with null winning bytes. The original matched reports and accepted archives are unchanged; this report has its own input and source fingerprints.

The builder is metadata-only and runs no encoders or source-array loads. Extract the bundled new metadata into a fresh directory, then rebuild from the included source/runtime receipts:

```sh
python -m zipfile -e \\
  docs/benchmarks/rd-three/evidence/new-source-metadata.zip \\
  /path/to/rd-metadata
python scripts/build_rd_three_report.py \\
  --baseline-metadata docs/benchmarks/rd-three/evidence/baseline-source-metadata.zip \\
  --studies-dir /path/to/rd-metadata \\
  --parity-proof docs/benchmarks/rd-three/evidence/source-parity.json \\
  --output-dir /path/to/new-rd-report
```

Use a fresh output directory for independent regeneration. [Input provenance](source-manifest.json) records every report, protocol, snapshot and parity-proof hash. The [standalone HTML](report.html) contains the normalized point data and needs no network service, external JavaScript library or original trajectory file.

To repeat numerical measurements instead, retain the complete original arrays, prepared matched-study folders and pinned author executables/configuration, and run each corpus serially into a fresh study directory:

```sh
for corpus in growfields cloth dt4d; do
  python -m benchmarks.rd_sweep \\
    --corpus "$corpus" \\
    --reference-study "/path/to/original-matched/$corpus" \\
    --methods /path/to/pinned-methods.json \\
    --parity-receipt /path/to/source-parity.json \\
    --runtime-parity-receipt /path/to/runtime-parity.json \\
    --output-dir "/path/to/new-studies/$corpus"
done
```

The harness fixes the five-bound GrowFields grid and two added mesh bounds, one encode and three timed source-free decodes per case, with its approved CPU/RAM/disk/deadline limits. Reusing the historical mesh anchors requires the recorded numerical-source and runtime parity; changed numerical code/runtime needs a new explicit evidence cohort. [Validation scripts and receipts](../../development/validation/rd-three/README.md) retain the independent reviews. Encoded packet hashes and original paths are in the evidence; local packet witnesses stay in the study folders and are not copied into Git.

## References and interpretation

The five reference codecs retain their original attribution: MDZ, HRTC, SPERR, Mix-Piece and PFPL. The [MDZ composition attribution](../../demos/cloth/mdz-hybrids/attribution.md) distinguishes the unchanged authored numerical core from our Morton/lattice wrappers; the [matched benchmark contract](../../cookbook/report.md#evidence) explains complete storage and original-observation guarantees. This report measures practical encoder choices on the declared finite grid; it does not claim universal SOTA or attribute temporal-knot savings to an MDZ-selected mesh branch.
'''


def html_report(summary, out):
    """One self-contained file: inline data, SVG interaction and SVG diagrams."""
    data = json.dumps(summary, sort_keys=True, separators=(',', ':'), allow_nan=False).replace(
        '<', '\\u003c'
    )
    config = json.dumps(
        dict(
            methods={'growfields': GROW_METHODS, 'cloth': MESH_METHODS, 'dt4d': MESH_METHODS},
            titles=TITLES,
            colors=COLORS,
            labels=LABELS,
        ),
        separators=(',', ':'),
    ).replace('<', '\\u003c')

    def encoded_svg(name):
        value = base64.b64encode((out / 'figures' / name).read_bytes()).decode()
        return 'data:image/svg+xml;base64,' + value

    group = summary['choices']['groups']['pooled-mesh']
    winner = html.escape(CHOICE_LABELS.get(group['most_frequent'], 'No accepted pipeline'))
    native_anchors = [r for r in summary['growfields_half_unit_anchor'] if r['native']]
    exact = sum(r['exact_archive_equal'] and r['exact_error_equal'] for r in native_anchors)
    anchor_note = (
        f"All {exact} native half-unit packets reproduce the preserved archive hashes and error audits exactly."
        if exact == len(native_anchors)
        else f"Anchor diagnostic: {exact}/{len(native_anchors)} native half-unit packets reproduce preserved archive hashes and error audits. Valid changes need investigation; native old/new equivalence is not claimed."
    )
    # Tables are built from controlled report values and escaped cell text.
    freq_rows = ''.join(
        '<tr>' + ''.join('<td>' + html.escape(str(c)) + '</td>' for c in row) + '</tr>'
        for row in [
            [
                TITLES.get(scope, 'Pooled mesh'),
                CHOICE_LABELS.get(g['most_frequent'], 'None'),
                f"{g['most_frequent_count']}/{g['decisions']}",
                f"{g['most_frequent_percent']:.1f}%",
            ]
            for scope, g in summary['choices']['groups'].items()
        ]
    )
    template = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Trajectory compression: measured RD and pipeline choices</title>
<style>
:root{color-scheme:light;font-family:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#203849;background:#f6f8fa}*{box-sizing:border-box}body{margin:0}main{max-width:1260px;margin:0 auto;padding:30px 24px 60px}h1{font-size:clamp(26px,3.4vw,42px);line-height:1.14;max-width:950px;margin:8px 0 14px;color:#142f42}h2{margin:30px 0 12px;font-size:25px}p{line-height:1.6;max-width:110ch}.kicker{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:#57717d;font-weight:700}.lede{font-size:17px;color:#496370}.card{background:white;border:1px solid #dce4ea;border-radius:12px;padding:20px;margin:22px 0;box-shadow:0 3px 15px #20384905}.controls{display:flex;flex-wrap:wrap;gap:14px;align-items:end}.controls label{display:flex;flex-direction:column;gap:5px;font-size:13px;font-weight:650}select,button{font:inherit;font-size:14px;border:1px solid #b9cbd5;border-radius:6px;background:white;color:#203849;padding:8px 12px}button{cursor:pointer}button:hover{background:#edf5f5}.note{font-size:13px;color:#516c7c}.status{padding:10px 12px;border-radius:6px;background:#edf6f5;color:#215d55;font-size:13px}.status.warning{background:#fff3d5;color:#705119}.legend{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:8px 14px;margin:18px 0 4px}.legend label{display:flex;align-items:center;gap:7px;font-size:12px;cursor:pointer}.swatch{display:inline-block;width:23px;border-top:3px solid}.legend input{accent-color:#197f83}.chart{position:relative;width:100%;margin-top:10px}.chart svg{display:block;width:100%;height:auto;background:white}.tooltip{position:absolute;z-index:5;pointer-events:none;max-width:330px;padding:11px 13px;background:#173548f2;color:white;border-radius:6px;box-shadow:0 4px 20px #0002;font-size:12px;line-height:1.6;display:none}.tooltip strong{color:white}.table-wrap{overflow:auto;max-height:590px;border:1px solid #e3e9ee;border-radius:7px;margin-top:16px}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:12px}th,td{padding:8px 10px;text-align:right;border-bottom:1px solid #e2e8ed}th:first-child,td:first-child{text-align:left}thead{background:#edf2f6;position:sticky;top:0}tr.shipped{background:#fff8de}tr.failed{color:#8b6c49;background:#fff9ef}.figure{width:100%;height:auto;display:block}.choice-table{max-height:none}.links a{margin-right:18px}a{color:#087e87;text-decoration-thickness:1px;text-underline-offset:3px}.badge{display:inline-block;background:#e7f2f1;border-radius:5px;padding:3px 7px;font-size:12px;font-weight:650;color:#176760}.grid-two{display:grid;grid-template-columns:1fr 1fr;gap:18px}.grid-two .card{margin:0}.small{font-size:12px}details{margin:14px 0}summary{cursor:pointer;font-weight:650}.scroll{max-height:400px;overflow:auto}code{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:.92em}.footer{border-top:1px solid #dce4ea;margin-top:30px;padding-top:18px;color:#5b7280;font-size:12px}@media(max-width:760px){main{padding:22px 12px}.card{padding:14px}.grid-two{grid-template-columns:1fr}h2{font-size:22px}.legend{grid-template-columns:repeat(auto-fill,minmax(180px,1fr))}}
</style>
<main>
<div class="kicker">Trajectory Encoder Agent · finite measured evidence</div>
<h1>Rate-distortion curves and the pipelines we actually choose</h1>
<p class="lede">All three datasets, all predeclared methods, five error ceilings. Actual decoded RMS versus complete bits per observed XYZ position. Lower and farther left is better.</p>
<p class="note">★ identifies the shipped mesh selector. GrowFields catalogue minima are post-hoc comparisons, not a deployed thirteen-way selector. Straight segments are guides between measured points; no fitted or simulated intermediate results.</p>
<section class="card" aria-label="Interactive rate-distortion plot">
<div class="controls"><label>Dataset<select id="dataset"><option value="growfields">GrowFields</option><option value="cloth">Cloth</option><option value="dt4d">DeformingThings4D</option></select></label>
<label>Archive transport<select id="transport"><option value="plain">Plain complete archives</option><option value="compact">Same lossless envelope, GrowFields</option></select></label>
<label>Rate axis<select id="rate"><option value="bits">Complete bits / observed XYZ</option><option value="megabytes">Complete archive MB</option></select></label>
<button id="all">Show all methods</button><button id="references">Author cores + shipped selector</button></div>
<div id="status" class="status" style="margin-top:14px"></div>
<div id="legend" class="legend"></div>
<div class="chart"><svg id="chart" viewBox="0 0 1000 530" role="img" aria-label="Measured rate-distortion points"></svg><div id="tooltip" class="tooltip"></div></div>
<p class="note">Hover or focus a point for exact bytes, actual RMS, error ceiling, coverage and timing cohort. The x-axis is linear and includes true-zero lossless points; the rate axis is logarithmic. Missing whole-field aggregates break their curve.</p>
<div class="table-wrap"><table><thead><tr><th>Method</th><th>Ceiling¹</th><th>Pass</th><th>Complete B</th><th>bits / XYZ</th><th>RMS / D0 %</th><th>RMS units²</th><th>Max / ε</th><th>Verified E s</th><th>Isolated D s</th><th>Wrapper ms</th><th>Cohort</th></tr></thead><tbody id="points"></tbody></table></div>
<p class="note">¹ Mesh ceiling = ε/D0; GrowFields ceiling = absolute source units. ² Absolute RMS is directly useful for the single GrowFields bake; normalized RMS is the primary multi-field axis. Old mesh anchors use first accepted packets and three-encode medians; new RD points use one encode. These timing cohorts are never pooled into a new speed claim. Compact wrapper-only time is not whole encoding time.</p>
</section>
<section class="card"><span class="badge">Recorded decisions, not inferred winners</span><h2>The most frequent mesh pipeline is __WINNER__</h2>
<p>It accounts for <strong>__COUNT__/__TOTAL__</strong> field × error-ceiling choices. Each original field and ceiling contributes one vote; timing repetitions do not add votes. Dataset-specific frequencies remain visible and a plurality is not a universal best-pipeline claim.</p>
<img class="figure" src="__FREQUENCY__" alt="Recorded pipeline choices for cloth, DeformingThings4D and the pooled mesh cases">
<div class="table-wrap choice-table"><table><thead><tr><th>Scope</th><th>Most frequent recorded pipeline</th><th>Cases</th><th>Share</th></tr></thead><tbody>__FREQROWS__</tbody></table></div>
<img class="figure" src="__PIPELINE__" alt="Stages and decoder path of the most frequent measured pipeline">
<details><summary>All sixty mesh selector decisions</summary><div class="scroll"><table><thead><tr><th>Dataset</th><th>Original field</th><th>ε/D0</th><th>Recorded choice</th><th>Complete B</th><th>Cohort</th></tr></thead><tbody id="choices"></tbody></table></div></details>
<p class="note">The diagram shows the branch returned after the bounded four-candidate search: encode and source-audit potential winners, then choose the smallest accepted packet. Morton ordering is lossless and stores an exact permutation; decoding restores original vertex and face IDs. Lattice branches serialize and decode their fitted predictor before forming corrections. MDZ's numerical core is the unchanged authored method. These mesh branches do not imply a temporal-knot allocation stage.</p></section>
<section class="card"><h2>GrowFields catalogue minima are a separate question</h2><p>Each row chooses the smallest passing complete archive among the thirteen measured candidates at one tolerance. Plain and compact transports have different byte objectives. No GrowFields entry is counted as a shipped mesh-selector decision. Equal byte counts use the fixed report catalogue order in the normalized evidence.</p><div class="table-wrap choice-table"><table><thead><tr><th>Transport</th><th>Absolute ε</th><th>Catalogue minimum</th><th>Complete B</th><th>RMS units</th></tr></thead><tbody id="growmin"></tbody></table></div><p class="note">Compact results use the same accepted plain inner archive, not a new fit. Exact unwrapping and encoded-output identity are checked before fresh original-source acceptance. The shipped browser bundle has its own format and is not relabeled here.</p><p class="note">__ANCHORNOTE__ Authored packet sizes can vary across accepted independent encodes; all plotted GrowFields points come from the fresh five-point cohort.</p></section>
<div class="grid-two"><section class="card"><h2>What the axes count</h2><p>Distortion is the observed-position-weighted RMS after source-dtype decoding, normalized by each field's initial bounding-box diagonal D0. Rate includes the complete archive: models, permutations, clocks, masks, labels and topology wherever required.</p><p class="small"><code>distortion = 100 √[Σ nᵢ (RMSᵢ/D0ᵢ)² / Σ nᵢ]</code><br><code>rate = 8 Σ archive_bytesᵢ / Σ observed_XYZᵢ</code></p><p class="note">One rate observation is one XYZ vector, not one coordinate scalar. Equal maximum-error ceilings permit different attained RMS. The error guarantee concerns original observed timestamps, not an unknown continuous trajectory between them.</p></section>
<section class="card"><h2>Evidence and limits</h2><p>Cloth and DT4D each use six complete development-known fields. GrowFields uses one original 2,981-track bake with births and visibility. Original observation coverage and identities are preserved.</p><p class="note">New work is serial and bounded in CPU, workspace, process address space, phase duration, total study time and disk. Failed cases have no winning bytes. Mesh anchors retain their historical source snapshots; applicable numerical-source and recorded-runtime parity are checked before reusing them.</p><p class="note">The report is self-contained and needs no network, original arrays or decoder binary. Its diagrams and normalized data were built from preserved metadata only.</p></section></div>
<footer class="footer"><p class="links"><a href="README.md">Full method and scope</a><a href="rd-table.md">All points</a><a href="rd-points.csv">CSV points</a><a href="selector-choices.csv">Decision CSV</a><a href="summary.json">Normalized evidence</a><a href="source-manifest.json">Provenance</a></p><p>References and attribution: MDZ, HRTC, SPERR, Mix-Piece and PFPL remain credited to their authors. Our contributions here are bounded transport, compositions, selection and matched measurement; this finite development-known grid does not establish universal SOTA.</p></footer>
</main>
<script id="evidence" type="application/json">__DATA__</script><script id="config" type="application/json">__CONFIG__</script>
<script>
'use strict';
const D=JSON.parse(document.getElementById('evidence').textContent),C=JSON.parse(document.getElementById('config').textContent);
const $=id=>document.getElementById(id),NS='http://www.w3.org/2000/svg',hidden=new Set();
const escape=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(n,d=5)=>n===null||n===undefined?'—':Number(n).toLocaleString(undefined,{maximumSignificantDigits:d});
const number=n=>n===null||n===undefined?'—':Number(n).toLocaleString();
function svg(tag,attrs={},text){const e=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))e.setAttribute(k,String(v));if(text!==undefined)e.textContent=text;return e;}
function setLegend(){const ds=$('dataset').value,box=$('legend');box.replaceChildren();for(const m of C.methods[ds]){const label=document.createElement('label');label.dataset.method=m;const input=document.createElement('input');input.type='checkbox';input.checked=!hidden.has(m);input.addEventListener('change',()=>{input.checked?hidden.delete(m):hidden.add(m);draw();});const swatch=document.createElement('span');swatch.className='swatch';swatch.style.borderTopColor=C.colors[m];const text=document.createElement('span');text.textContent=C.labels[m];if(m==='selector-four')text.style.fontWeight='750';label.append(input,swatch,text);label.addEventListener('pointerenter',()=>highlight(m));label.addEventListener('pointerleave',()=>highlight(null));box.append(label);}}
function highlight(method){for(const e of $('chart').querySelectorAll('[data-method]'))e.style.opacity=method&&e.dataset.method!==method?'.14':'1';}
function draw(){const ds=$('dataset').value;const isGrow=ds==='growfields';$('transport').disabled=!isGrow;if(!isGrow)$('transport').value='plain';const tp=$('transport').value,rate=$('rate').value;const all=D.points.filter(p=>p.dataset===ds&&p.transport===tp),shown=all.filter(p=>!hidden.has(p.method)),pass=shown.filter(p=>p.complete);const broken=all.filter(p=>!p.complete).length;
$('status').textContent=C.titles[ds]+' · five measured ceilings · '+(isGrow?'one complete bake':'six complete fields per aggregate')+' · '+tp+' archives'+(broken?' · '+broken+' incomplete method/ceiling points; curves break there':' · all method/ceiling aggregates accepted');$('status').className='status'+(broken?' warning':'');
const root=$('chart');root.replaceChildren();const W=1000,H=530,L=88,R=30,T=24,B=74;const yvalue=p=>rate==='bits'?p.bits_per_observed_position:p.complete_bytes/1e6;
if(!pass.length){root.append(svg('text',{x:W/2,y:H/2,'text-anchor':'middle',fill:'#637987'},'No accepted visible points. Select a method or inspect the evidence table.'));table(shown);return;}
const xmax=Math.max(...pass.map(p=>p.rms_percent_D0),.000001)*1.08;let low=Math.log10(Math.min(...pass.map(yvalue))),high=Math.log10(Math.max(...pass.map(yvalue)));if(high-low<.1){low-=.08;high+=.08;}else{low-=.06*(high-low);high+=.06*(high-low);}const X=v=>L+v/xmax*(W-L-R),Y=v=>H-B-(Math.log10(v)-low)/(high-low)*(H-T-B);
for(let i=0;i<=5;i++){const v=xmax*i/5,x=X(v);root.append(svg('line',{x1:x,y1:T,x2:x,y2:H-B,stroke:'#e4eaf0'}),svg('text',{x,y:H-B+25,'text-anchor':'middle',fill:'#526b7b','font-size':13},fmt(v,3)));}
for(let exponent=Math.floor(low);exponent<=Math.ceil(high);exponent++)for(const multiple of[1,2,5]){const v=multiple*10**exponent;if(Math.log10(v)<low||Math.log10(v)>high)continue;const y=Y(v);root.append(svg('line',{x1:L,y1:y,x2:W-R,y2:y,stroke:'#e4eaf0'}),svg('text',{x:L-12,y:y+4,'text-anchor':'end',fill:'#526b7b','font-size':13},fmt(v,3)));}
root.append(svg('line',{x1:L,y1:H-B,x2:W-R,y2:H-B,stroke:'#6a7f8e'}),svg('line',{x1:L,y1:T,x2:L,y2:H-B,stroke:'#6a7f8e'}),svg('text',{x:(L+W-R)/2,y:H-15,'text-anchor':'middle',fill:'#29485b','font-size':16},'Actual observed RMS / D0 (%)'),svg('text',{x:22,y:(T+H-B)/2,transform:'rotate(-90 22 '+((T+H-B)/2)+')','text-anchor':'middle',fill:'#29485b','font-size':15},rate==='bits'?'Complete bits per observed XYZ position':'Complete archive MB'));
const authors=new Set(['mdz','hrtc','pfpl','sperr','mixpiece']);for(const m of C.methods[ds]){if(hidden.has(m))continue;const points=shown.filter(p=>p.method===m).sort((a,b)=>a.ceiling-b.ceiling);let d='',started=false;for(const p of points){if(!p.complete){started=false;continue;}d+=(started?' L ':' M ')+X(p.rms_percent_D0)+' '+Y(yvalue(p));started=true;}if(m!=='lossless')root.append(svg('path',{d,fill:'none',stroke:C.colors[m],'stroke-width':m==='selector-four'?3.4:authors.has(m)?2:1.5,'stroke-dasharray':authors.has(m)||m==='selector-four'?'':'5 4','data-method':m}));
for(const p of points){if(!p.complete)continue;const x=X(p.rms_percent_D0),y=Y(yvalue(p));let marker;if(m==='selector-four'){let points=[];for(let k=0;k<10;k++){const a=-Math.PI/2+k*Math.PI/5,r=k%2?4.5:11;points.push((x+r*Math.cos(a))+','+(y+r*Math.sin(a)));}marker=svg('polygon',{points:points.join(' '),fill:C.colors[m],stroke:'#6a5017','stroke-width':.8});}else marker=svg('circle',{cx:x,cy:y,r:m==='lossless'?6.5:5,fill:m==='lossless'?'white':C.colors[m],stroke:m==='lossless'?C.colors[m]:'white','stroke-width':m==='lossless'?2:1});marker.setAttribute('data-method',m);marker.setAttribute('tabindex','0');marker.setAttribute('aria-label',p.label+', ceiling '+p.ceiling+', '+number(p.complete_bytes)+' bytes, RMS/D0 '+fmt(p.rms_percent_D0)+' percent');marker.append(svg('title',{},p.label+' | ceiling '+p.ceiling+' | '+number(p.complete_bytes)+' B | RMS/D0 '+fmt(p.rms_percent_D0)+'%'));
const show=event=>{highlight(m);const tip=$('tooltip');tip.innerHTML='<strong>'+escape(p.label)+'</strong><br>Ceiling: '+fmt(p.ceiling)+' '+(isGrow?'source units':'× D0')+'<br>Complete: '+number(p.complete_bytes)+' B<br>Rate: '+fmt(p.bits_per_observed_position)+' bits / XYZ<br>Actual RMS/D0: '+fmt(p.rms_percent_D0)+'%<br>Absolute RMS: '+fmt(p.rms_error)+'<br>Max / ε: '+fmt(p.max_over_epsilon)+'<br>Coverage: '+p.passing+'/'+p.fields+' complete fields<br>'+escape(p.cohort);tip.style.display='block';const rect=root.parentElement.getBoundingClientRect();const clientX=Number.isFinite(event.clientX)?event.clientX:rect.left+x/1000*rect.width,clientY=Number.isFinite(event.clientY)?event.clientY:rect.top+y/1000*rect.width;tip.style.left=Math.max(0,Math.min(clientX-rect.left+12,rect.width-325))+'px';tip.style.top=Math.max(0,clientY-rect.top-18)+'px';};marker.addEventListener('pointerenter',show);marker.addEventListener('pointermove',show);marker.addEventListener('focus',show);const hide=()=>{$('tooltip').style.display='none';highlight(null);};marker.addEventListener('pointerleave',hide);marker.addEventListener('blur',hide);root.append(marker);}}
table(shown);}
function table(rows){$('points').innerHTML=rows.map(p=>'<tr class="'+(p.method==='selector-four'?'shipped ':'')+(!p.complete?'failed':'')+'"><td>'+escape(p.label)+'</td><td>'+fmt(p.ceiling)+'</td><td>'+p.passing+'/'+p.fields+'</td><td>'+number(p.complete_bytes)+'</td><td>'+fmt(p.bits_per_observed_position)+'</td><td>'+fmt(p.rms_percent_D0,7)+'</td><td>'+fmt(p.rms_error,7)+'</td><td>'+fmt(p.max_over_epsilon)+'</td><td>'+fmt(p.verified_encode_seconds)+'</td><td>'+fmt(p.isolated_decode_seconds)+'</td><td>'+fmt(p.wrapper_seconds===null?null:1000*p.wrapper_seconds)+'</td><td>'+escape(p.cohort)+'</td></tr>').join('');}
$('dataset').addEventListener('change',()=>{setLegend();draw();});$('transport').addEventListener('change',draw);$('rate').addEventListener('change',draw);$('all').addEventListener('click',()=>{for(const m of C.methods[$('dataset').value])hidden.delete(m);setLegend();draw();});$('references').addEventListener('click',()=>{const keep=new Set(['mdz','hrtc','pfpl','sperr','mixpiece','selector-four']);for(const m of C.methods[$('dataset').value])keep.has(m)?hidden.delete(m):hidden.add(m);setLegend();draw();});
$('choices').innerHTML=D.choices.records.map(r=>'<tr><td>'+escape(C.titles[r.dataset])+'</td><td>'+escape(r.sample_id)+'</td><td>'+fmt(r.epsilon_ratio)+'</td><td>'+escape(r.selected_pipeline)+'</td><td>'+number(r.complete_bytes)+'</td><td>'+escape(r.cohort)+'</td></tr>').join('');
$('growmin').innerHTML=D.growfields_catalogue_minima.map(r=>'<tr><td>'+escape(r.transport)+'</td><td>'+fmt(r.epsilon)+'</td><td>'+escape(r.complete?r.label:'Incomplete catalogue ('+r.passing+'/'+r.expected+')')+'</td><td>'+number(r.complete_bytes)+'</td><td>'+fmt(r.rms_error,7)+'</td></tr>').join('');
setLegend();draw();
</script></html>'''
    replacements = {
        '__DATA__': data,
        '__CONFIG__': config,
        '__WINNER__': winner,
        '__COUNT__': str(group['most_frequent_count']),
        '__TOTAL__': str(group['decisions']),
        '__ANCHORNOTE__': html.escape(anchor_note),
        '__FREQUENCY__': encoded_svg('selection-frequency.svg'),
        '__PIPELINE__': encoded_svg('most-frequent-pipeline.svg'),
        '__FREQROWS__': freq_rows,
    }
    for token, value in replacements.items():
        template = template.replace(token, value)
    return template


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--baseline-metadata',
        type=Path,
        default=ROOT / 'docs/benchmarks/matched-three-dataset/evidence/source-metadata.zip',
    )
    parser.add_argument('--studies-dir', type=Path, required=True)
    parser.add_argument('--parity-proof', type=Path, required=True)
    parser.add_argument('--runtime-parity-proof', type=Path)
    parser.add_argument(
        '--post-run-receipts-dir',
        type=Path,
        help='Optional independent audit receipts; defaults to the parity-proof directory',
    )
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    # All limits precede Matplotlib/numerical imports. The caller serializes
    # this presentation build with numerical studies when required.
    import os, resource, signal

    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for name in (
        'OPENBLAS_NUM_THREADS',
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS',
        'NUMEXPR_NUM_THREADS',
    ):
        os.environ[name] = '1'
    cache = tempfile.TemporaryDirectory(prefix='trajectory-rd-plot-cache-')
    os.environ['MPLCONFIGDIR'] = cache.name
    os.environ['XDG_CACHE_HOME'] = cache.name
    for what, requested in ((resource.RLIMIT_AS, 512 << 20), (resource.RLIMIT_CPU, 90)):
        _, hard = resource.getrlimit(what)
        value = requested if hard == resource.RLIM_INFINITY else min(requested, hard)
        resource.setrlimit(what, (value, value))
    signal.signal(
        signal.SIGALRM,
        lambda *_: (_ for _ in ()).throw(TimeoutError('RD presentation wall limit exceeded')),
    )
    signal.alarm(120)
    baseline = args.baseline_metadata.resolve(strict=True)
    proof_path = args.parity_proof.resolve(strict=True)
    runtime_path = (
        args.runtime_parity_proof or proof_path.with_name('runtime-parity.json')
    ).resolve(strict=True)
    proof = read(proof_path)
    runtime = read(runtime_path)
    if proof.get('legacy_bundle', {}).get('sha256') != sha(baseline):
        raise ValueError('Parity proof refers to another baseline bundle')
    cases, old = load_anchor(baseline)
    new = {}
    studies = {}
    parity = {}
    for dataset in CORPORA:
        rows, p, study = load_extension(args.studies_dir / dataset, dataset, old.get(dataset))
        if p.get('source_parity_receipt_sha256') != sha(proof_path) or p.get(
            'runtime_parity_receipt_sha256'
        ) != sha(runtime_path):
            raise ValueError('Measured study did not pin these parity receipts')
        new[dataset] = p
        studies[dataset] = study
        if dataset != 'growfields':
            parity[dataset] = core_parity(old[dataset], p, proof)
            cases[dataset].extend(rows)
        else:
            cases[dataset] = rows
    recorded_runtime = runtime_parity(old, new, runtime, sha(baseline))
    points = [
        p
        for dataset in CORPORA
        for transport in (('plain', 'compact') if dataset == 'growfields' else ('plain',))
        for p in aggregate(cases[dataset], dataset, transport)
    ]
    choices = choice_summary(cases)
    anchor = grow_anchor_check(baseline, cases['growfields'])
    post_run = {}
    for name in (
        'growfields-anchor.json',
        'growfields-complete-review.json',
        'cloth-complete-review.json',
        'dt4d-complete-review.json',
    ):
        path = (args.post_run_receipts_dir or proof_path.parent) / name
        if not path.exists():
            continue
        receipt = read(path)
        if receipt.get('status') != 'pass':
            raise ValueError('Post-run receipt did not pass: ' + name)
        if name.endswith('-complete-review.json'):
            dataset = name.removesuffix('-complete-review.json')
            if receipt.get('parity_receipt_sha256') != sha(proof_path) or receipt.get(
                'runtime_receipt_sha256'
            ) != sha(runtime_path):
                raise ValueError('Post-run review refers to another parity proof')
            bound = {Path(k).name: v for k, v in receipt['input_hashes'].items()}
            for item in ('report.json', 'protocol.json', 'measured-source.zip'):
                if bound.get(item) != sha(args.studies_dir / dataset / item):
                    raise ValueError('Post-run review refers to another ' + dataset + ' study')
        post_run[name] = dict(
            path=str(path), sha256=sha(path), status=receipt['status'], scope=receipt['scope']
        )
    summary = dict(
        schema=1,
        scope='Finite five-point complete-observation RD grid; development-known fields',
        points=points,
        choices=choices,
        growfields_catalogue_minima=catalogue_minima(points),
        growfields_catalogue_tie_order=list(GROW_METHODS),
        studies=studies,
        mesh_anchor_parity=parity,
        recorded_runtime_parity=recorded_runtime,
        growfields_half_unit_anchor=anchor,
        post_run_audit_receipts=post_run,
        grids=dict(mesh_ratios=list(MESH_GRID), grow_absolute_epsilons=list(GROW_GRID)),
        case_counts={d: len(rows) for d, rows in cases.items()},
        numerical_fits_run=False,
        source_arrays_loaded=False,
        all_plain_aggregates_complete=all(
            p['complete'] for p in points if p['transport'] == 'plain'
        ),
        all_compact_aggregates_complete=all(
            p['complete'] for p in points if p['transport'] == 'compact'
        ),
    )
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    write(out / 'summary.json', summary)
    tables(summary, out)
    figure_build(summary, out)
    (out / 'README.md').write_text(readme(summary))
    (out / 'report.html').write_text(html_report(summary, out))
    evidence = out / 'evidence'
    evidence.mkdir(exist_ok=True)
    shutil.copy2(baseline, evidence / 'baseline-source-metadata.zip')
    shutil.copy2(proof_path, evidence / 'source-parity.json')
    shutil.copy2(runtime_path, evidence / 'runtime-parity.json')
    inputs = {
        'baseline-source-metadata.zip': sha(baseline),
        'source-parity.json': sha(proof_path),
        'runtime-parity.json': sha(runtime_path),
    }
    for name, receipt in post_run.items():
        shutil.copy2(receipt['path'], evidence / name)
        inputs[name] = receipt['sha256']
    with zipfile.ZipFile(
        evidence / 'new-source-metadata.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for dataset in CORPORA:
            for name in ('report.json', 'protocol.json', 'measured-source.zip'):
                path = args.studies_dir / dataset / name
                key = dataset + '/' + name
                inputs[key] = sha(path)
                info = zipfile.ZipInfo(key, (1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, path.read_bytes())
    inputs['new-source-metadata.zip'] = sha(evidence / 'new-source-metadata.zip')
    write(
        out / 'source-manifest.json',
        dict(
            schema=1,
            builder_sha256=sha(Path(__file__)),
            inputs=inputs,
            outputs={
                str(p.relative_to(out)): sha(p)
                for p in sorted(out.rglob('*'))
                if p.is_file() and p.name != 'source-manifest.json'
            },
            numerical_fits_run=False,
            source_arrays_loaded=False,
        ),
    )
    signal.alarm(0)
    cache.cleanup()
    print(
        json.dumps(
            dict(
                status='complete',
                output_dir=str(out),
                aggregate_points=len(points),
                mesh_selector_decisions=len(choices['records']),
                most_frequent=choices['groups']['pooled-mesh'],
                all_plain_complete=summary['all_plain_aggregates_complete'],
                all_compact_complete=summary['all_compact_aggregates_complete'],
            ),
            sort_keys=True,
        )
    )


ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    main()
