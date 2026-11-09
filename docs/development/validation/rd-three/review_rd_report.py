#!/usr/bin/env python3
"""Independently audit the public finite-grid RD report from raw metadata.

Uses only Python's standard library. Does not import the report builder, a
numerical package or a codec, fit/decode any packet, or open source arrays.
Metadata/source ZIPs are inspected; numerical archive payloads are not opened.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
import statistics
import time
import zipfile


CORPORA = ('growfields', 'cloth', 'dt4d')
MESH_METHODS = ('mdz', 'hrtc', 'pfpl', 'sperr', 'mixpiece', 'native-auto',
                'native-bitplanes', 'mdz-lattice', 'mdz-morton', 'mdz-combined',
                'sperr-lattice', 'selector-four')
GROW_METHODS = ('lossless', 'delta', 'delta2', 'temporal', 'grouped-motion',
                'grouped-plas', 'affine', 'rigid', 'mdz', 'hrtc', 'pfpl', 'sperr', 'mixpiece')
OLD_GRID = (.0001, .0005, .001)
NEW_GRID = (.0002, .00075)
MESH_GRID = (.0001, .0002, .0005, .00075, .001)
GROW_GRID = (.125, .25, .5, 1., 2.)
CHOICES = ('MDZ', 'model', 'ordering', 'combined')
CHOICE_LABELS = {'MDZ': 'Direct MDZ', 'model': 'Lattice + MDZ',
                 'ordering': 'Morton + MDZ', 'combined': 'Morton + lattice + MDZ',
                 'failed': 'No accepted choice'}
LABELS = {'selector-four': '★ Shipped MDZ selector', 'mdz': 'MDZ', 'hrtc': 'HRTC',
          'pfpl': 'PFPL', 'sperr': 'SPERR', 'mixpiece': 'Mix-Piece',
          'temporal': 'Native temporal (greedy)', 'lossless': 'Native lossless',
          'delta': 'Native delta', 'delta2': 'Native delta2',
          'grouped-motion': 'Native grouped motion', 'grouped-plas': 'Native grouped PLAS-inspired',
          'affine': 'Native affine', 'rigid': 'Native rigid groups',
          'native-auto': 'Native temporal / auto packing',
          'native-bitplanes': 'Native temporal / bitplanes',
          'mdz-lattice': 'Lattice + MDZ', 'mdz-morton': 'Morton + MDZ',
          'mdz-combined': 'Morton + lattice + MDZ', 'sperr-lattice': 'Lattice + SPERR'}
TITLES = {'growfields': 'GrowFields', 'cloth': 'Cloth', 'dt4d': 'DeformingThings4D'}
SOURCE_EXCEPTIONS = {'benchmarks/growfields_study.py', 'trajectory_codec/temporal_lp.py',
                     'trajectory_common/capabilities.py'}
OLD_COHORT = 'mesh baseline: first witness, 3 encodes'
NEW_COHORT = 'RD extension: 1 encode'
MAX_METADATA = 64 << 20


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def identity(value):
    return digest(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def read(path):
    path = Path(path)
    need(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= MAX_METADATA,
         'Expected bounded regular metadata: ' + str(path))
    return json.loads(path.read_text())


def finite(value, minimum=0., maximum=math.inf):
    return type(value) in (int, float) and math.isfinite(value) and minimum <= value <= maximum


def equivalent(actual, expected, label):
    """Roundoff-only tolerance for independently accumulated weighted values."""
    if isinstance(expected, dict):
        need(isinstance(actual, dict) and set(actual) == set(expected), label + ': dictionary keys differ')
        for key in expected:
            equivalent(actual[key], expected[key], label + '.' + str(key))
    elif isinstance(expected, (list, tuple)):
        need(isinstance(actual, (list, tuple)) and len(actual) == len(expected), label + ': sequence differs')
        for index, (a, b) in enumerate(zip(actual, expected)):
            equivalent(a, b, label + '[' + str(index) + ']')
    elif type(expected) is float:
        need(finite(actual, -math.inf) and math.isclose(actual, expected, rel_tol=2e-12, abs_tol=1e-15),
             label + ': numerical value differs: ' + repr((actual, expected)))
    else:
        need(type(actual) is type(expected) and actual == expected, label + ': value differs')


def zip_entry(z, name, cap=MAX_METADATA):
    info = z.getinfo(name)
    need(0 < info.file_size <= cap, 'ZIP member exceeds metadata cap: ' + name)
    return z.read(info)


def snapshot(raw, protocol):
    need(len(raw) <= 16 << 20 and digest(raw) == protocol['measured_source_zip_sha256'], 'Source ZIP hash differs')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        need(len(names) == len(set(names)) == len(protocol['source_sha256'])
             and set(names) == set(protocol['source_sha256']), 'Source ZIP inventory differs')
        need(sum(info.file_size for info in z.infolist()) <= 8 << 20, 'Source ZIP expands beyond cap')
        for name, h in protocol['source_sha256'].items():
            need(digest(zip_entry(z, name, 2 << 20)) == h, 'Source module differs: ' + name)


def resources(process, old, compact=False):
    allowed = (0, 2) if compact else (0,)
    need(process.get('process_returncode') in allowed and not process.get('supervisor_timeout', False),
         'Abnormal process cannot supply an accepted transport')
    for field, cap in (('cpu_seconds', 90.), ('elapsed_seconds', 90.),
                       ('process_wall_seconds', 91.), ('max_individual_process_rss_mib', 768.)):
        need(finite(process.get(field), maximum=cap), 'Missing/unbounded process usage: ' + field)
    return process['max_individual_process_rss_mib']


def timing(summary, values):
    need(values and all(finite(x) for x in values), 'Invalid timing samples')
    need(summary['samples'] == values and summary['median'] == statistics.median(values)
         and summary['minimum'] == min(values) and summary['maximum'] == max(values),
         'Timing summary does not describe its retained samples')


def quality(q, sample, epsilon, grow):
    count = sample['visible_positions'] if grow else math.prod(sample['shape'][:2])
    need(all(q.get(k) is True for k in ('audit_passed', 'full_coverage', 'exact_original_timestamps',
                                      'exact_original_identities')), 'Source identity/error audit did not pass')
    need(q.get('visible_samples') == count and finite(q.get('max_error'), maximum=epsilon)
         and finite(q.get('rms_error'), maximum=epsilon), 'Error or original observation count differs')
    if 'p99_error' in q:
        need(finite(q['p99_error'], maximum=epsilon), 'Invalid retained p99 distortion')
    if grow:
        need(all(q.get(k) is True for k in ('exact_original_visibility', 'exact_original_organ_labels',
                                           'hidden_samples_are_nan')), 'GrowFields observation mask/labels changed')
        need(q.get('source_dtype') == 'float32', 'GrowFields output source dtype changed')


def audit_case(row, sample, corpus, old, max_rss):
    """Validate accepted first witnesses; never recompute their numerical outputs."""
    grow = corpus == 'growfields'
    repeats = 3 if old else 1
    if row['status'] != 'pass':
        need(row.get('complete_bytes') is None, 'A failed plain case advertises winning bytes')
    else:
        quality(row['independent_audit'], sample, row['epsilon'], grow)
        need(type(row['complete_bytes']) is int and row['complete_bytes'] > 0, 'Invalid complete packet bytes')
        need(row.get('source_loaded_after_all_decode_timers') is True, 'Source loaded inside D timing boundary')
        es = row['encode_repetitions']; ds = row['decode_repetitions']
        need(len(es) == repeats and len(ds) == 3, 'Changed E/D repetition cohort')
        need(es[0]['archive_sha256'] == row['archive_sha256']
             and es[0]['complete_bytes'] == row['complete_bytes'], 'Point is not its first accepted witness')
        output = row.get('encode_decoded_sha256', row['warmup_decoded_sha256'])
        need(isinstance(output, str) and len(output) == 64 and row['warmup_decoded_sha256'] == output
             and all(r['decoded_sha256'] == output for r in ds), 'Warm/timed D output witness differs')
        for rep in es:
            quality(rep['audit'], sample, row['epsilon'], grow)
        timing(row['encode_seconds'], [rep['verified_encode_seconds'] for rep in es])
        timing(row['decode_seconds'], [rep['decode_seconds'] for rep in ds])
        max_rss = max(max_rss, resources(row['encode_process'], old), resources(row['decode_process'], old))
    if not old and grow:
        c = row.get('compact') or {}
        need(isinstance(c.get('status'), str), 'Missing declared compact trial')
        if c['status'] == 'pass':
            quality(c['independent_audit'], sample, row['epsilon'], True)
            e = row['encode_repetitions'][0]
            quality(e['audit'], sample, row['epsilon'], True)
            output = e['audit']['decoded_sha256']
            need(c['exact_inner_bytes'] is True and c['matches_encoded_output'] is True
                 and c['original_archive_sha256'] == row['archive_sha256']
                 and c['decoded_sha256'] == c['warmup_decoded_sha256'] == output
                 and c['source_loaded_after_all_decode_timers'] is True,
                 'Compact transport changed the accepted encoded witness')
            if row['status'] == 'pass':
                need(c['decoded_bitwise_equal'] is True, 'Compact/plain reconstruction differs')
            need(all(c['independent_audit'][k] == e['audit'][k] for k in ('max_error', 'rms_error', 'p99_error')),
                 'Compact distortion differs from accepted encoded output')
            need(len(c['decode_repetitions']) == 3
                 and all(r['decoded_sha256'] == output for r in c['decode_repetitions']), 'Compact source-free D differs')
            timing(c['decode_seconds'], [rep['decode_seconds'] for rep in c['decode_repetitions']])
            timing(c['wrapper_seconds'], c['encoding']['wrapper_seconds']['samples'])
            need(type(c['complete_bytes']) is int and c['complete_bytes'] > 0, 'Invalid compact winning bytes')
            max_rss = max(max_rss, resources(row['encode_process'], False),
                          resources(row['decode_process'], False, True))
        else:
            need(c.get('complete_bytes') is None, 'A failed compact trial advertises winning bytes')
    return max_rss


def validate_study(report, corpus, old, protocol_bytes, snapshot_bytes):
    p = report['protocol']
    need(report['status'] == 'complete' and report['source_unchanged'] is True
         and report['evidence_unchanged'] is True, 'Study not complete or changed')
    need(report['protocol_sha256'] == identity(p) and json.loads(protocol_bytes) == p,
         'Protocol identity differs')
    count = (13 if corpus == 'growfields' else 216) if old else (65 if corpus == 'growfields' else 144)
    need(report['expected_cases'] == report['finished_cases'] == len(report['rows']) == count,
         'Incomplete original field/method grid')
    need(p['corpus'] == corpus and p['repeats'] == (3 if old else 1), 'Wrong corpus/E timing cohort')
    methods = GROW_METHODS if corpus == 'growfields' else MESH_METHODS
    need(set(p['methods']) == set(methods), 'Wrong encoder catalogue; no phantom lossless mesh method is allowed')
    samples = {s['id']: s for s in p['samples']}
    need(len(samples) == len(p['samples']) == (1 if corpus == 'growfields' else 6), 'Changed field scope')
    grid = (OLD_GRID if old else NEW_GRID) if corpus != 'growfields' else ((.5,) if old else GROW_GRID)
    actual = {(r['sample_id'], r['epsilon'] if corpus == 'growfields' else r['epsilon_ratio'], r['method']) for r in report['rows']}
    expected = {(sample, e, method) for sample in samples for e in grid for method in methods}
    need(actual == expected and len(actual) == count, 'Missing, duplicate or extra original case')
    planned = {(r['sample_id'], r['epsilon_ratio'], r['method']) for r in p['planned_cases']}
    need(len(planned) == len(p['planned_cases']) == count
         and planned == {(r['sample_id'], r['epsilon_ratio'], r['method']) for r in report['rows']},
         'Measured cases differ from predeclared plan')
    need(report['failed_cases'] == sum(r['status'] != 'pass' for r in report['rows']), 'Wrong failure count')
    need(report.get('all_cases_passed') is (report['failed_cases'] == 0), 'Whole-study acceptance flag differs')
    if not old and corpus == 'growfields':
        need(p['absolute_epsilons'] == list(GROW_GRID) and p['compact_transport'] is True
             and report['failed_compact_cases'] == sum((r.get('compact') or {}).get('status') != 'pass' for r in report['rows']),
             'Changed compact/Grow ceiling scope')
    limits = dict(author_child_address_space_bytes=768 << 20, concurrent_effective_address_space_bytes=1920 << 20,
                  max_work_bytes=256 << 20, one_cpu=True, parent_soft_address_space_bytes=384 << 20,
                  study_disk_cap_bytes=1 << 30, study_wall_seconds=2700 if old else (900 if corpus == 'growfields' else 1500),
                  trial_cpu_upper_bound_seconds=90, trial_disk_reserve_bytes=272 << 20, trial_wall_seconds=90,
                  worker_hard_address_space_bytes=768 << 20, worker_soft_address_space_bytes=768 << 20)
    need(p['limits'] == limits and finite(report['elapsed_seconds'], maximum=limits['study_wall_seconds']),
         'Approved resource ceilings or study deadline changed')
    snapshot(snapshot_bytes, p)
    max_rss = 0.
    for row in report['rows']:
        sample = samples[row['sample_id']]
        need(row['epsilon'] == row['epsilon_ratio'] * sample['initial_bbox_diagonal'], 'Error normalization changed')
        max_rss = audit_case(row, sample, corpus, old, max_rss)
    return samples, max_rss


def expected_point(rows, corpus, method, ceiling, transport):
    grow = corpus == 'growfields'
    selected = [(r, s, old) for r, s, old in rows if r['method'] == method
                and (r['epsilon'] if grow else r['epsilon_ratio']) == ceiling]
    need(len(selected) == (1 if grow else 6), 'Aggregate is missing an original field')
    transport_rows = [r if transport == 'plain' else r['compact'] for r, _, _ in selected]
    passed = [r for r in transport_rows if r['status'] == 'pass']
    old = selected[0][2]
    need(all(o == old for _, _, o in selected), 'An aggregate pools old/new E timing cohorts')
    p = dict(dataset=corpus, method=method, label=LABELS[method], transport=transport, ceiling=ceiling,
             ceiling_scope='absolute source units' if grow else 'epsilon/D0', fields=len(selected), passing=len(passed),
             complete=len(passed) == len(selected), complete_bytes=None, bits_per_observed_position=None,
             rms_percent_D0=None, rms_error=None, max_over_epsilon=None, verified_encode_seconds=None,
             isolated_decode_seconds=None, wrapper_seconds=None, cohort=OLD_COHORT if old else NEW_COHORT,
             encode_repeats=3 if old else 1)
    if p['complete']:
        # Independently combine sums of squared errors, never unweighted mean
        # RMS or a mean of per-field compression ratios.
        n = [r['independent_audit']['visible_samples'] for r in transport_rows]
        total = sum(n)
        byte_count = sum(r['complete_bytes'] for r in transport_rows)
        rms_sq = [r['independent_audit']['rms_error'] ** 2 for r in transport_rows]
        normalized_sq = [v / s['initial_bbox_diagonal'] ** 2 for v, (_, s, _) in zip(rms_sq, selected)]
        p.update(visible_samples=total, complete_bytes=byte_count,
                 bits_per_observed_position=8 * byte_count / total,
                 rms_percent_D0=100 * math.sqrt(math.fsum(w * e for w, e in zip(n, normalized_sq)) / total),
                 rms_error=math.sqrt(math.fsum(w * e for w, e in zip(n, rms_sq)) / total),
                 max_over_epsilon=max(r['independent_audit']['max_error'] / original['epsilon']
                                      for r, (original, _, _) in zip(transport_rows, selected)),
                 verified_encode_seconds=math.fsum(r['encode_seconds']['median'] for r in transport_rows) if transport == 'plain' else None,
                 isolated_decode_seconds=math.fsum(r['decode_seconds']['median'] for r in transport_rows),
                 wrapper_seconds=math.fsum(r['wrapper_seconds']['median'] for r in transport_rows) if transport == 'compact' else None)
    return p


def expected_choices(records):
    result = []
    for corpus in ('cloth', 'dt4d'):
        for row, _, old in records[corpus]:
            if row['method'] != 'selector-four':
                continue
            base = dict(dataset=corpus, sample_id=row['sample_id'], epsilon=row['epsilon'], epsilon_ratio=row['epsilon_ratio'],
                        cohort=OLD_COHORT if old else NEW_COHORT, encode_repeats=3 if old else 1,
                        complete_bytes=row['complete_bytes'])
            if row['status'] != 'pass':
                base.update(selected_label='failed', selected_pipeline=CHOICE_LABELS['failed'])
            else:
                ledger = row.get('candidates') or row.get('metrics', {}).get('candidates')
                need(isinstance(ledger, list) and [c['label'] for c in ledger] == list(CHOICES), 'Selector candidate order changed')
                accepted = [(i, c) for i, c in enumerate(ledger) if c['status'] == 'pass']
                need(accepted, 'Selector has no accepted candidate')
                winner = min(accepted, key=lambda q: (q[1]['complete_bytes'], q[0]))[1]
                label = row.get('selected_label', row.get('metrics', {}).get('selected_label'))
                need(winner['label'] == label and winner['complete_bytes'] == row['complete_bytes'], 'Selector violated complete-byte/stable-tie rule')
                for c in ledger:
                    if c['status'] == 'dominated':
                        need(c.get('complete_bytes') is None and 0 < c['byte_limit'] <= c['lower_bound'], 'Invalid byte-dominance certificate')
                repetitions = [r.get('selected_label') for r in row['encode_repetitions']]
                base.update(selected_label=label, selected_pipeline=CHOICE_LABELS[label],
                            profile=row.get('metrics', {}).get('profile'), model_storage=row.get('metrics', {}).get('model_storage'),
                            repeated_choice_labels=repetitions,
                            choice_stable_across_encode_repeats=len(set(repetitions)) <= 1 if repetitions else None)
            result.append(base)
    need(len(result) == len({(r['dataset'], r['sample_id'], r['epsilon_ratio']) for r in result}) == 60,
         'Shipped selection is not exactly sixty one-vote field/ceiling decisions')
    groups = {}
    for scope in ('cloth', 'dt4d', 'pooled-mesh'):
        subset = [r for r in result if scope == 'pooled-mesh' or r['dataset'] == scope]
        counts = Counter(r['selected_label'] for r in subset)
        accepted = sum(counts[c] for c in CHOICES)
        winner = max(CHOICES, key=lambda c: counts[c]) if accepted else None
        groups[scope] = dict(decisions=len(subset), accepted_decisions=accepted,
                             counts={c: counts[c] for c in (*CHOICES, 'failed')}, most_frequent=winner,
                             most_frequent_count=counts[winner] if winner else 0,
                             most_frequent_percent=100 * counts[winner] / len(subset) if winner else 0,
                             strict_majority=counts[winner] > len(subset) / 2 if winner else False)
    return result, groups


def csv_value(value):
    return '' if value is None else str(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, required=True)
    parser.add_argument('--report-dir', type=Path, required=True)
    parser.add_argument('--studies-dir', type=Path, required=True)
    parser.add_argument('--parity', type=Path, required=True)
    parser.add_argument('--runtime-parity', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('rd-report-review.json'))
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (384 << 20, 384 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Metadata review wall deadline')))
    signal.alarm(120)
    began = time.monotonic()
    out = args.report_dir.resolve(strict=True)
    evidence = out / 'evidence'
    manifest_path = out / 'source-manifest.json'
    manifest = read(manifest_path)
    watched = {str(manifest_path): sha(manifest_path)}
    inventory = {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file() and p.name != 'source-manifest.json'}
    need(manifest['outputs'] == inventory, 'Public output file inventory/hash differs from manifest')
    need(manifest['numerical_fits_run'] is False and manifest['source_arrays_loaded'] is False,
         'Presentation unexpectedly invokes numerical work')
    need(manifest['builder_sha256'] == sha(args.repo_root / 'scripts/build_rd_three_report.py'), 'Published builder source differs')
    for name, h in inventory.items():
        need(not (out / name).is_symlink(), 'Public artifact is a symlink')
        watched[str(out / name)] = h
    proof = read(evidence / 'source-parity.json')
    runtime = read(evidence / 'runtime-parity.json')
    need(sha(evidence / 'source-parity.json') == sha(args.parity)
         and sha(evidence / 'runtime-parity.json') == sha(args.runtime_parity), 'Packaged preflight receipts differ')
    need(proof['status'] == runtime['status'] == 'pass' and runtime['recorded_runtime_fields_equal'] is True,
         'Missing passing source/runtime proof')
    baseline = evidence / 'baseline-source-metadata.zip'
    need(sha(baseline) == proof['legacy_bundle']['sha256'] == runtime['legacy_bundle_sha256']
         == sha(args.repo_root / 'docs/benchmarks/matched-three-dataset/evidence/source-metadata.zip'),
         'Original evidence bundle was replaced')
    records = {c: [] for c in CORPORA}
    old_protocols = {}
    old_report_hashes = {}
    old_grow_rows = {}
    max_rss = 0.
    input_hashes = {'baseline-source-metadata.zip': sha(baseline), 'source-parity.json': sha(evidence / 'source-parity.json'),
                    'runtime-parity.json': sha(evidence / 'runtime-parity.json')}
    with zipfile.ZipFile(baseline) as z:
        for corpus in CORPORA:
            raw = zip_entry(z, corpus + '/report.json')
            report = json.loads(raw)
            old_report_hashes[corpus] = digest(raw)
            samples, rss = validate_study(report, corpus, True, zip_entry(z, corpus + '/protocol.json'),
                                          zip_entry(z, corpus + '/measured-source.zip', 16 << 20))
            max_rss = max(max_rss, rss)
            old_protocols[corpus] = report['protocol']
            need(report['protocol']['source_sha256'] == proof['source_parity']['legacy_inventory'], 'Old source inventory differs from parity proof')
            need(report['protocol']['hardware'] == runtime['legacy'][corpus] == runtime['current'], 'Original runtime/hardware changed')
            if corpus == 'growfields':
                old_grow_rows = {r['method']: r for r in report['rows']}
            else:
                records[corpus].extend((r, samples[r['sample_id']], True) for r in report['rows'])
    old_count = sum(len(v) for v in records.values())
    need(old_count == 432, 'Must reuse exactly 432 original mesh anchors and no old GrowFields points')
    new_study_reports = {}
    matched_inputs = set()
    matched_calibration = set()
    with zipfile.ZipFile(evidence / 'new-source-metadata.zip') as z:
        need(len(z.namelist()) == len(set(z.namelist())) == 9, 'New evidence ZIP inventory differs')
        for corpus in CORPORA:
            for filename in ('report.json', 'protocol.json', 'measured-source.zip'):
                name = corpus + '/' + filename
                local = args.studies_dir / name
                raw = zip_entry(z, name, 16 << 20 if filename.endswith('.zip') else MAX_METADATA)
                need(digest(raw) == sha(local), 'Public evidence differs from actual completed study: ' + name)
                input_hashes[name] = digest(raw)
            report = json.loads(zip_entry(z, corpus + '/report.json'))
            p = report['protocol']
            samples, rss = validate_study(report, corpus, False, zip_entry(z, corpus + '/protocol.json'),
                                          zip_entry(z, corpus + '/measured-source.zip', 16 << 20))
            max_rss = max(max_rss, rss)
            oldp = old_protocols[corpus]
            need(p['methods'] == oldp['methods'] and p['authors'] == oldp['authors'] and p['samples'] == oldp['samples'],
                 'Original data, encoder profile, or authored dependency scope changed')
            need(p['reference_protocol_sha256'] == identity(oldp), 'New study references another old protocol')
            need(p['reference_report_sha256'] == old_report_hashes[corpus], 'New study references another old report')
            need(p['source_parity_receipt_sha256'] == sha(args.parity)
                 and p['runtime_parity_receipt_sha256'] == sha(args.runtime_parity)
                 and p['hardware'] == runtime['current'], 'New study changed pinned source/runtime proof')
            for name, h in proof['source_parity']['current_hashes'].items():
                need(p['source_sha256'].get(name) == h, 'New source snapshot differs from preflight: ' + name)
            changed = {name for name, h in oldp['source_sha256'].items() if p['source_sha256'].get(name) != h}
            need(changed == set(proof['source_parity']['changed']) == SOURCE_EXCEPTIONS, 'Unexpected old numerical source change')
            for name in proof['source_parity']['explicit_participating_modules_byte_equal']:
                need(p['source_sha256'][name] == oldp['source_sha256'][name], 'Participating numerical source changed')
            for path, h in p['evidence_sha256'].items():
                if path in proof['verified_input_dependency_sha256']:
                    need(h == proof['verified_input_dependency_sha256'][path], 'Original source/dependency evidence changed')
                    matched_inputs.add(path)
                if path in proof['calibration_evidence_sha256']:
                    need(h == proof['calibration_evidence_sha256'][path], 'Calibration profile evidence changed')
                    matched_calibration.add(path)
            records[corpus].extend((r, samples[r['sample_id']], False) for r in report['rows'])
            new_study_reports[corpus] = report
            study_disk = sum(pth.stat().st_size for pth in (args.studies_dir / corpus).rglob('*') if pth.is_file())
            need(study_disk + p['limits']['trial_disk_reserve_bytes'] <= p['limits']['study_disk_cap_bytes'],
                 'Study disk plus reserved next-trial capacity exceeds cap')
    need(matched_inputs == set(proof['verified_input_dependency_sha256']) and len(matched_inputs) == 61,
         'New protocols omit an original data/dependency hash binding')
    need(matched_calibration == set(proof['calibration_evidence_sha256']) and len(matched_calibration) == 7,
         'New protocols omit an original calibration evidence hash binding')
    need(sum(len(v) for v in records.values()) == 785, 'Expected 785 plain cases: 432 old + 353 new')
    input_hashes['new-source-metadata.zip'] = sha(evidence / 'new-source-metadata.zip')
    summary = read(out / 'summary.json')
    need(summary['numerical_fits_run'] is False and summary['source_arrays_loaded'] is False, 'Summary mislabeled presentation work')
    need(summary['case_counts'] == {'growfields': 65, 'cloth': 360, 'dt4d': 360}
         and summary['grids'] == {'mesh_ratios': list(MESH_GRID), 'grow_absolute_epsilons': list(GROW_GRID)}, 'Wrong public complete grid')
    need(summary['growfields_catalogue_tie_order'] == list(GROW_METHODS), 'Post-hoc tie order changed')
    expected_points = []
    for corpus in CORPORA:
        for transport in (('plain', 'compact') if corpus == 'growfields' else ('plain',)):
            for method in (GROW_METHODS if corpus == 'growfields' else MESH_METHODS):
                for ceiling in (GROW_GRID if corpus == 'growfields' else MESH_GRID):
                    expected_points.append(expected_point(records[corpus], corpus, method, ceiling, transport))
    need(len(expected_points) == len(summary['points']) == 250, 'Expected 250 complete finite-grid aggregate entries')
    equivalent(summary['points'], expected_points, 'summary.points')
    for transport, key in (('plain', 'all_plain_aggregates_complete'), ('compact', 'all_compact_aggregates_complete')):
        need(summary[key] is all(p['complete'] for p in expected_points if p['transport'] == transport), 'Public completeness flag differs')
    zero_points = [p for p in expected_points if p['method'] == 'lossless']
    need(len(zero_points) == 10 and all(p['dataset'] == 'growfields' and p['rms_error'] == p['rms_percent_D0'] == 0 for p in zero_points),
         'Lossless points must remain at true x=0 and occur only in GrowFields')
    choice_records, choice_groups = expected_choices(records)
    equivalent(summary['choices']['records'], choice_records, 'summary.choices.records')
    equivalent(summary['choices']['groups'], choice_groups, 'summary.choices.groups')
    expected_minima = []
    for transport in ('plain', 'compact'):
        for epsilon in GROW_GRID:
            candidates = [p for p in expected_points if p['dataset'] == 'growfields' and p['transport'] == transport and p['ceiling'] == epsilon]
            passed = [p for p in candidates if p['complete']]
            if len(passed) != 13:
                expected_minima.append(dict(transport=transport, epsilon=epsilon, complete=False, passing=len(passed), expected=13))
            else:
                winner = min(passed, key=lambda p: (p['complete_bytes'], GROW_METHODS.index(p['method'])))
                expected_minima.append(dict(transport=transport, epsilon=epsilon, complete=True, method=winner['method'], label=LABELS[winner['method']],
                                             complete_bytes=winner['complete_bytes'], rms_percent_D0=winner['rms_percent_D0'], rms_error=winner['rms_error'],
                                             role='Post-hoc measured catalogue minimum; not a deployed thirteen-way selector'))
    equivalent(summary['growfields_catalogue_minima'], expected_minima, 'summary.growfields_catalogue_minima')
    anchor_rows = {r['method']: r for r in summary['growfields_half_unit_anchor']}
    need(set(anchor_rows) == set(GROW_METHODS), 'Public half-unit anchor diagnostic incomplete')
    fresh_half = {r['method']: r for r, _, _ in records['growfields'] if r['epsilon'] == .5}
    for method, diagnostic in anchor_rows.items():
        old = old_grow_rows[method]
        fresh = fresh_half[method]
        same_archive = fresh['status'] == old['status'] == 'pass' and fresh['archive_sha256'] == old['archive_sha256'] and fresh['complete_bytes'] == old['complete_bytes']
        same_error = fresh['status'] == old['status'] == 'pass' and all(fresh['independent_audit'][k] == old['independent_audit'][k] for k in ('rms_error', 'max_error'))
        need(diagnostic['exact_archive_equal'] is same_archive and diagnostic['exact_error_equal'] is same_error, 'Public anchor comparison differs')
        for key, expected in (('old_complete_bytes', old['complete_bytes']), ('fresh_complete_bytes', fresh['complete_bytes']),
                              ('old_rms_error', old['independent_audit']['rms_error']), ('fresh_rms_error', fresh['independent_audit']['rms_error']),
                              ('old_max_error', old['independent_audit']['max_error']), ('fresh_max_error', fresh['independent_audit']['max_error'])):
            need(diagnostic[key] == expected, 'Public anchor byte/error comparison differs: ' + key)
    for filename in ('growfields-anchor.json', 'growfields-complete-review.json'):
        receipt_path = evidence / filename
        receipt = read(receipt_path)
        need(receipt['status'] == 'pass', 'Post-run witness did not pass')
        input_hashes[filename] = sha(receipt_path)
        need(summary['post_run_audit_receipts'][filename]['sha256'] == sha(receipt_path), 'Summary post-run receipt hash differs')
        if filename == 'growfields-complete-review.json':
            need(receipt['parity_receipt_sha256'] == sha(args.parity) and receipt['runtime_receipt_sha256'] == sha(args.runtime_parity), 'Full Grow audit proof binding differs')
            for path, h in receipt['input_hashes'].items():
                need(input_hashes['growfields/' + Path(path).name] == h, 'Full Grow audit binds another completed study')
            need(receipt['cases'] == 65 and receipt['transports'] == 130 and receipt['source_free_decode_calls'] == 520
                 and receipt['timed_source_free_decode_calls'] == 390 and receipt['exact_plain_compact_encoded_output_pairs'] == 65,
                 'Full Grow audit observation/transport scope differs')
            need(len(receipt['archive_witnesses']) == 130 and
                 {(v['method'], v['epsilon'], v['transport']) for v in receipt['archive_witnesses'].values()}
                 == {(m, e, t) for m in GROW_METHODS for e in GROW_GRID for t in ('plain', 'compact')},
                 'Full Grow audit packet witness catalogue differs')
            for path, witness in receipt['archive_witnesses'].items():
                row = next(r for r, _, _ in records['growfields'] if r['method'] == witness['method'] and r['epsilon'] == witness['epsilon'])
                entry = row if witness['transport'] == 'plain' else row['compact']
                need(entry['complete_bytes'] == witness['bytes'] and entry['archive_sha256'] == witness['sha256'], 'Grow packet audit differs from actual raw row')
        else:
            need(receipt['legacy_bundle_sha256'] == sha(baseline) and receipt['native_cases'] == receipt['native_exact_legacy_matches'] == 8
                 and receipt['compact_cases_passed'] == 13 and receipt['all_author_fresh_valid'] is True, 'Half-unit post-run native anchor proof differs')
            need(receipt['old_report_sha256'] == old_report_hashes['growfields']
                 and len(receipt['comparisons']) == 13 and {c['method'] for c in receipt['comparisons']} == set(GROW_METHODS),
                 'Half-unit anchor proof has another historical source/catalogue')
            snapshot_path = Path(receipt['anchor_input_snapshot']['path'])
            need(sha(snapshot_path) == receipt['anchor_input_snapshot']['sha256'], 'Immutable anchor input snapshot differs')
            anchor_snapshot = read(snapshot_path)
            need(anchor_snapshot['protocol'] == new_study_reports['growfields']['protocol']
                 and {r['method']: r for r in anchor_snapshot['anchor_rows']} == fresh_half,
                 'Anchored half-unit rows differ from completed fresh study')
            for comparison in receipt['comparisons']:
                row = fresh_half[comparison['method']]
                c = row['compact']
                need(comparison['plain_complete_bytes'] == row['complete_bytes']
                     and comparison['plain_archive_sha256'] == row['archive_sha256']
                     and comparison['compact_bytes'] == c['complete_bytes']
                     and comparison['compact_archive_sha256'] == c['archive_sha256']
                     and comparison['fresh_decoded_sha256'] == row['encode_decoded_sha256']
                     and comparison['fresh_errors'] == {k: row['independent_audit'][k] for k in ('max_error', 'rms_error')},
                     'Half-unit anchor proof binds another fresh witness')
    for corpus in ('cloth', 'dt4d'):
        filename = corpus + '-complete-review.json'
        receipt_path = evidence / filename
        receipt = read(receipt_path)
        input_hashes[filename] = sha(receipt_path)
        need(receipt['status'] == 'pass' and receipt['corpus'] == corpus
             and receipt['parity_receipt_sha256'] == sha(args.parity)
             and receipt['runtime_receipt_sha256'] == sha(args.runtime_parity),
             'Full mesh audit binds another parity/corpus')
        need(summary['post_run_audit_receipts'][filename]['sha256'] == sha(receipt_path),
             'Summary mesh post-run receipt hash differs')
        for path, h in receipt['input_hashes'].items():
            need(input_hashes[corpus + '/' + Path(path).name] == h, 'Full mesh audit binds another completed study')
        need(receipt['cases'] == receipt['verified_packet_hashes'] == 144
             and receipt['worker_phases'] == receipt['full_original_shape_clock_and_topology_audit_receipts'] == 288
             and receipt['source_free_decode_calls'] == 576 and receipt['timed_source_free_decode_calls'] == 432
             and receipt['participating_mesh_modules_equal_to_anchors'] == 37,
             'Full mesh audit observation/transport/module scope differs')
        fresh = {(r['sample_id'], r['epsilon_ratio'], r['method']): r for r, _, old in records[corpus] if not old}
        archive_keys = {(w['sample_id'], w['epsilon_ratio'], w['method']) for w in receipt['archives'].values()}
        need(len(receipt['archives']) == len(archive_keys) == 144 and archive_keys == set(fresh),
             'Full mesh audit packet witness catalogue differs')
        for witness in receipt['archives'].values():
            row = fresh[(witness['sample_id'], witness['epsilon_ratio'], witness['method'])]
            need(row['complete_bytes'] == witness['bytes'] and row['archive_sha256'] == witness['sha256']
                 and row['warmup_decoded_sha256'] == witness['decoded_sha256'],
                 'Full mesh packet audit differs from actual raw row')
        fresh_votes = Counter(r['selected_label'] for r in choice_records
                              if r['dataset'] == corpus and r['epsilon_ratio'] in NEW_GRID)
        need(dict(fresh_votes) == receipt['selector_votes'], 'Mesh post-run receipt selector votes differ')
    need(manifest['inputs'] == input_hashes, 'Public input manifest inventory/hash differs')
    with (out / 'rd-points.csv').open(newline='') as f:
        csv_points = list(csv.DictReader(f))
    need(len(csv_points) == 250, 'Public points CSV count differs')
    expected_columns = set().union(*(p.keys() for p in summary['points']))
    for row, point in zip(csv_points, summary['points']):
        need(set(row) == expected_columns and row == {k: csv_value(point.get(k)) for k in row},
             'Public points CSV value differs from audited summary')
    with (out / 'selector-choices.csv').open(newline='') as f:
        csv_choices = list(csv.DictReader(f))
    need(len(csv_choices) == 60, 'Public selector CSV must contain sixty one-vote decisions')
    for row, point in zip(csv_choices, choice_records):
        need(row == {k: csv_value(point.get(k)) for k in row}, 'Public selector CSV value differs')
    markdown = (out / 'rd-table.md').read_text().splitlines()
    table_rows = [line for line in markdown if line.startswith('|')][2:]
    need(len(table_rows) == 250, 'Public Markdown RD table incomplete')
    for line, p in zip(table_rows, summary['points']):
        expected = [TITLES[p['dataset']], p['transport'], p['label'], f"{p['ceiling']:g}",
                    f"{p['passing']}/{p['fields']}", f"{p['complete_bytes']:,}" if p['complete'] else '—',
                    f"{p['bits_per_observed_position']:.5f}" if p['complete'] else '—',
                    f"{p['rms_percent_D0']:.7f}" if p['complete'] else '—',
                    f"{p['rms_error']:.7g}" if p['complete'] else '—', p['cohort']]
        need([value.strip() for value in line.strip('|').split('|')] == expected, 'Public Markdown RD value differs')
    html_report = (out / 'report.html').read_text()
    for name, expected in (('evidence', summary),):
        match = re.search(r'<script\s+id="' + name + r'"\s+type="application/json">(.*?)</script>', html_report, re.S)
        need(match is not None and json.loads(match.group(1)) == expected, 'Standalone HTML embeds different measurement data')
    config = re.search(r'<script\s+id="config"\s+type="application/json">(.*?)</script>', html_report, re.S)
    need(config is not None, 'Standalone HTML lacks chart catalogue')
    config = json.loads(config.group(1))
    need(config['methods'] == {'growfields': list(GROW_METHODS), 'cloth': list(MESH_METHODS), 'dt4d': list(MESH_METHODS)},
         'Standalone HTML chart catalogue differs')
    need("X=v=>L+v/xmax*(W-L-R)" in html_report and "m!=='lossless'" in html_report,
         'HTML true-zero linear RMS axis/lossless marker semantics changed')
    need(not re.search(r'<(?:script|link)[^>]+(?:src|href)=["\']https?://', html_report), 'Standalone report unexpectedly needs network assets')
    for path, h in watched.items():
        need(sha(path) == h, 'Public evidence mutated during review: ' + path)
    result = dict(schema=1, status='pass', scope='Independent public finite-grid RD aggregation, selection, provenance and displayed-data audit',
                  old_mesh_first_packet_cases=432, new_cases=353, plain_cases=785, compact_cases=65, transport_cases=850,
                  aggregate_entries=250, complete_aggregate_entries=sum(p['complete'] for p in expected_points),
                  selector_decisions=60, selector_groups=choice_groups,
                  growfields_catalogue_minima=expected_minima, growfields_true_zero_lossless_entries=10,
                  numerical_imports=False, numerical_fits=False, decodes_run=False, source_arrays_loaded=False,
                  numerical_archives_opened=False, original_source_arrays_or_author_binary_files_opened=False,
                  metadata_and_source_zips_inspected=True,
                  all_public_csv_markdown_and_inline_html_data_match=True,
                  max_individual_process_rss_mib=max_rss, checked_manifest_outputs=len(inventory),
                  original_recorded_runtime_equal=True, applicable_mesh_source_parity=True,
                  original_data_dependency_hash_bindings=61, calibration_evidence_hash_bindings=7,
                  source_exceptions=sorted(SOURCE_EXCEPTIONS),
                  input_hashes={str(manifest_path): sha(manifest_path), str(args.parity): sha(args.parity),
                                str(args.runtime_parity): sha(args.runtime_parity)},
                  public_output_hashes=inventory, review_seconds=time.monotonic() - began)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
    signal.alarm(0)
    print(json.dumps({k: result[k] for k in ('status', 'plain_cases', 'compact_cases', 'aggregate_entries', 'complete_aggregate_entries',
                                           'selector_decisions', 'max_individual_process_rss_mib', 'checked_manifest_outputs', 'review_seconds')}, indent=2))


if __name__ == '__main__':
    main()
