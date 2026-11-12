"""Metadata-only RD/report contracts; no codec, arrays or plotting imports."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest
import zipfile

_before = set(sys.modules)
_spec = importlib.util.spec_from_file_location(
    'shared_knots_report',
    Path(__file__).resolve().parents[1] / 'scripts/build_shared_knots_report.py',
)
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)
_imported = set(sys.modules) - _before


def hashed(text):
    return hashlib.sha256(text.encode()).hexdigest()


def timing(values):
    return dict(
        samples=values,
        median=sorted(values)[len(values) // 2],
        minimum=min(values),
        maximum=max(values),
    )


def fixture():
    samples = [
        dict(
            id=chr(65 + i),
            shape=[4 + 2 * i, 4, 3],
            dtype='<f4',
            split='evaluation',
            corpus='dt4d',
            initial_bbox_diagonal=float(i + 1),
            raw_geometry_bytes=(4 + 2 * i) * 4 * 3 * 4 + 100,
            all_vertices_and_frames_retained=True,
        )
        for i in range(4)
    ]
    options = dict(
        group_size=32,
        max_span=16,
        quantization_ratio=0.5,
        threads=1,
        max_work_bytes=256 << 20,
        wall_seconds=88,
    )
    methods = {
        m: dict(module='trajectory_codec.native.shared_temporal', options=dict(options))
        for m in report.METHODS[:4]
    }
    for method in report.METHODS[2:4]:
        methods[method]['options'].update(k_paths=8, max_sample_evaluations=2_000_000_000)
    methods.update(
        mdz=dict(module='trajectory_codec.author.reference_mdz'),
        **{'selector-four': dict(module='trajectory_codec.author.reference_mdz_pipeline')},
    )
    limits = dict(
        one_cpu=True,
        max_work_bytes=256 << 20,
        worker_hard_address_space_bytes=768 << 20,
        author_child_address_space_bytes=768 << 20,
        parent_soft_address_space_bytes=384 << 20,
        trial_wall_seconds=120,
        trial_cpu_upper_bound_seconds=120,
        study_wall_seconds=3600,
        study_disk_cap_bytes=2 << 30,
    )
    protocol = dict(
        schema=1,
        study='shared-knots-unseen',
        samples=samples,
        methods=methods,
        ratios=list(report.RATIOS),
        expected_cases=72,
        repeats=1,
        decode_repeats=3,
        limits=limits,
        hardware=dict(
            affinity=[0],
            thread_environment={
                k: '1'
                for k in (
                    'OPENBLAS_NUM_THREADS',
                    'OMP_NUM_THREADS',
                    'MKL_NUM_THREADS',
                    'NUMBA_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS',
                    'OMP_THREAD_LIMIT',
                )
            },
        ),
        planned_cases=[
            dict(sample_id=s['id'], epsilon_ratio=r, method=m)
            for s in samples
            for r in report.RATIOS
            for m in report.METHODS
        ],
    )
    rows = []
    for sample in samples:
        G = sample['shape'][0]
        for ratio in report.RATIOS:
            prefix = sample['id'] + str(ratio)
            seed_group_hash = hashed(prefix + 'seed-group')
            selected_group_hash = hashed(prefix + 'selected-group')
            seed_field_hash = hashed(prefix + 'seed-field')
            entropy_field_hash = hashed(prefix + 'entropy-field')
            for index, method in enumerate(report.METHODS):
                epsilon = ratio * sample['initial_bbox_diagonal']
                size = [450, 420, 400, 390, 300, 250][index]
                decoded = hashed(prefix + method + 'decoded')
                archive = hashed(prefix + method + 'archive')
                audit = dict(
                    audit_passed=True,
                    full_coverage=True,
                    exact_original_identities=True,
                    exact_original_timestamps=True,
                    visible_samples=G * 4,
                    max_error=0.9 * epsilon,
                    rms_error=0.4 * epsilon,
                    decoded_sha256=decoded,
                )
                group = dict(native_format='polynomial-runs', control_vectors=2 * G, pieces=G)
                metrics = dict(
                    complete_bytes=size,
                    audit_passed=True,
                    full_coverage=True,
                    group_size=32,
                    groups=[group],
                    inner_field_bytes=size - 200,
                    field_sha256=hashed(prefix + method + 'field'),
                    decoder_method='dp-mixed',
                    storage_layout='absolute',
                )
                if method.startswith('shared-'):
                    candidates = [
                        dict(
                            rank=0,
                            additive_bytes=4 + 13 * G,
                            complete_bytes=100,
                            shared_spans=1,
                            archive_sha256=seed_group_hash,
                        )
                    ]
                    rank = int(method == 'shared-entropy')
                    if rank:
                        candidates.append(
                            dict(
                                rank=1,
                                additive_bytes=8 + 14 * G,
                                complete_bytes=90,
                                shared_spans=2,
                                archive_sha256=selected_group_hash,
                            )
                        )
                    group = dict(
                        candidates=candidates,
                        selected_rank=rank,
                        seed_complete_bytes=100,
                        seed_packet_sha256=seed_group_hash,
                        selected_packet_sha256=selected_group_hash if rank else seed_group_hash,
                        complete_bytes=candidates[rank]['complete_bytes'],
                        integer_dtype='<i4',
                    )
                    metrics.update(
                        groups=[group],
                        field_fallback=False,
                        additive_complete_bytes=200,
                        additive_field_sha256=seed_field_hash,
                        field_sha256=entropy_field_hash if rank else seed_field_hash,
                    )
                process = dict(
                    status='pass',
                    process_returncode=0,
                    cpu_seconds=1.0,
                    process_wall_seconds=2.0,
                    max_individual_process_rss_mib=100.0,
                )
                row = dict(
                    sample_id=sample['id'],
                    method=method,
                    epsilon_ratio=ratio,
                    epsilon=epsilon,
                    status='pass',
                    complete_bytes=size,
                    archive_sha256=archive,
                    source_loaded_after_all_decode_timers=True,
                    stable_packet_hashes=True,
                    stable_complete_bytes=True,
                    encode_decoded_sha256=decoded,
                    decoded_sha256=decoded,
                    warmup_decoded_sha256=decoded,
                    independent_audit=audit,
                    metrics=metrics,
                    encode_process=process,
                    decode_process=process,
                    encode_repetitions=[
                        dict(
                            archive_sha256=archive,
                            complete_bytes=size,
                            audit=audit,
                            verified_encode_seconds=0.2,
                        )
                    ],
                    decode_repetitions=[
                        dict(decode_seconds=x, decoded_sha256=decoded) for x in (0.02, 0.03, 0.01)
                    ],
                    encode_seconds=timing([0.2]),
                    decode_seconds=timing([0.02, 0.03, 0.01]),
                    selected_label='ordering' if method == 'selector-four' else None,
                )
                rows.append(row)
    return protocol, rows


class SharedKnotReportContracts(unittest.TestCase):
    def test_no_numerical_or_codec_imports_for_metadata(self):
        forbidden = ('numpy', 'scipy', 'numba', 'matplotlib', 'trajectory_codec', 'benchmarks')
        self.assertFalse([n for n in _imported if n.split('.')[0] in forbidden])

    def test_complete_case_counts_and_true_observation_weighting(self):
        protocol, rows = fixture()
        changed = next(
            r
            for r in rows
            if r['sample_id'] == 'A' and r['method'] == 'mdz' and r['epsilon_ratio'] == 0.0005
        )
        changed['independent_audit']['rms_error'] = 0.1 * changed['epsilon']
        cases = report.normalize_rows(protocol, rows)
        points = report.aggregate(protocol, cases)
        self.assertEqual(len(cases), 72)
        self.assertEqual(len(points), 18)
        p = next(p for p in points if p['method'] == 'mdz' and p['epsilon_ratio'] == 0.0005)
        n = [math.prod(s['shape'][:2]) for s in protocol['samples']]
        expected = 100 * math.sqrt(
            (n[0] * (0.1 * 0.0005) ** 2 + sum(n[1:]) * (0.4 * 0.0005) ** 2) / sum(n)
        )
        self.assertAlmostEqual(p['rms_percent_D0'], expected)
        self.assertEqual(p['complete_bytes'], 1200)
        self.assertEqual(p['verified_encode_seconds'], 0.8)
        self.assertEqual(p['isolated_decode_seconds'], 0.08)
        self.assertAlmostEqual(p['bits_per_observed_position'], 8 * 1200 / sum(n))

    def test_failed_or_missing_field_never_gets_partial_rate_or_cost(self):
        protocol, rows = fixture()
        rows[0].update(status='failed', complete_bytes=None, failure_phase='encode')
        rows.pop(7)
        points = report.aggregate(protocol, report.normalize_rows(protocol, rows))
        first = next(
            p
            for p in points
            if p['method'] == 'independent-greedy' and p['epsilon_ratio'] == 0.0001
        )
        self.assertFalse(first['comparison_complete'])
        self.assertEqual(first['passing'], 3)
        for key in (
            'complete_bytes',
            'bits_per_observed_position',
            'rms_percent_D0',
            'verified_encode_seconds',
            'isolated_decode_seconds',
        ):
            self.assertIsNone(first[key])

    def test_duplicate_unplanned_and_wrong_ceiling_rows_are_rejected(self):
        protocol, rows = fixture()
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            report.normalize_rows(protocol, rows + [copy.deepcopy(rows[0])])
        rows[0]['epsilon'] *= 1.01
        with self.assertRaisesRegex(ValueError, 'epsilon'):
            report.normalize_rows(protocol, rows)

    def test_fresh_acceptance_timing_and_replay_hashes_are_required(self):
        protocol, rows = fixture()
        for mutate in (
            lambda r: r.update(source_loaded_after_all_decode_timers=False),
            lambda r: r['independent_audit'].update(full_coverage=False),
            lambda r: r['independent_audit'].update(max_error=2 * r['epsilon']),
            lambda r: r['decode_repetitions'][0].update(decoded_sha256='0' * 64),
            lambda r: r['encode_seconds'].update(median=123.0),
        ):
            changed = copy.deepcopy(rows)
            mutate(changed[0])
            with self.assertRaises(ValueError):
                report.normalize_rows(protocol, changed)

    def test_entropy_seed_identity_needs_hash_not_only_equal_bytes(self):
        protocol, rows = fixture()
        entropy = next(r for r in rows if r['method'] == 'shared-entropy')
        entropy['metrics']['additive_field_sha256'] = 'f' * 64
        with self.assertRaisesRegex(ValueError, 'separately measured exact additive'):
            report.normalize_rows(protocol, rows)

    def test_shared_control_count_includes_seed_and_selected_rank(self):
        protocol, rows = fixture()
        cases = report.normalize_rows(protocol, rows)
        a = next(c for c in cases if c['sample_id'] == 'A' and c['method'] == 'shared-additive')
        e = next(c for c in cases if c['sample_id'] == 'A' and c['method'] == 'shared-entropy')
        self.assertEqual(a['stored_control_vectors'], 8)
        self.assertEqual(e['stored_control_vectors'], 8)
        self.assertEqual(a['shared_boundary_records'], 1)
        self.assertEqual(e['shared_boundary_records'], 2)
        self.assertEqual(e['nonzero_rank_groups'], 1)
        bad = next(r for r in rows if r['method'] == 'shared-additive')
        bad['metrics']['groups'][0]['candidates'][0]['additive_bytes'] += 1
        with self.assertRaisesRegex(ValueError, 'cost/control'):
            report.normalize_rows(protocol, rows)

    def test_predeclared_engineering_gate_handles_exact_boundary_and_unknown(self):
        protocol, rows = fixture()
        points = report.aggregate(protocol, report.normalize_rows(protocol, rows))
        for p in points:
            if p['method'] == 'selector-four':
                p.update(complete_bytes=100, verified_encode_seconds=1.0)
            if p['method'] == 'shared-entropy':
                p.update(complete_bytes=95, verified_encode_seconds=2.0)
        _, gates = report.comparisons(points)
        self.assertTrue(all(g['gate_met'] for g in gates))
        next(p for p in points if p['method'] == 'shared-entropy')['comparison_complete'] = False
        _, gates = report.comparisons(points)
        self.assertIsNone(gates[0]['gate_met'])

    def test_source_snapshot_checks_exact_inventory_and_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'measured-source.zip'
            content = b'unchanged source\n'
            with zipfile.ZipFile(path, 'w') as z:
                z.writestr('trajectory_codec/example.py', content)
            protocol = dict(
                measured_source_zip_sha256=report.sha(path),
                source_sha256={'trajectory_codec/example.py': hashlib.sha256(content).hexdigest()},
            )
            report.validate_source_snapshot(path, protocol)
            protocol['source_sha256']['trajectory_codec/example.py'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'module changed'):
                report.validate_source_snapshot(path, protocol)

    def test_csv_is_lf_and_html_preserves_exact_embedded_data(self):
        protocol, rows = fixture()
        cases = report.normalize_rows(protocol, rows)
        points = report.aggregate(protocol, cases)
        pairs, gates = report.comparisons(points)
        summary = dict(
            points=points,
            cases=cases,
            engineering_gate=gates,
            engineering_gate_met_ceilings=0,
            holdout_scope='safe <tag> identity',
            maximum_measured_individual_rss_mib=123.0,
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ('rd-performance', 'allocation-ablation'):
                (root / (name + '.svg')).write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg"></svg>'
                )
            page = report.standalone_html(summary, root)
            embedded = re.search(r'id="shared-knots-data">(.*?)</script>', page, re.S).group(1)
            self.assertEqual(json.loads(embedded), summary)
            self.assertNotIn('<tag>', page)
            self.assertNotRegex(page, r'<script[^>]+src=')
            report.csv_table(root / 'cases.csv', cases)
            self.assertNotIn(b'\r', (root / 'cases.csv').read_bytes())


if __name__ == '__main__':
    unittest.main()
