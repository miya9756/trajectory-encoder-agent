"""Hard-error experiment boundaries and source-free timing contracts."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from benchmarks import shared_knots_study as study, unified


class SharedKnotStudyContracts(unittest.TestCase):
    def samples(self):
        return [dict(id='field' + str(i), split='evaluation', corpus='dt4d') for i in range(4)]

    def test_finite_plan_covers_all_six_arms_and_three_original_bounds(self):
        plan = study.finite_plan(self.samples())
        self.assertEqual(len(plan), 72)
        self.assertEqual(len({(s['id'], r, m) for s, r, m in plan}), 72)
        self.assertEqual({r for _, r, _ in plan}, {0.0001, 0.0005, 0.001})
        for ratio in study.RATIOS:
            orders = [
                [m for s, r, m in plan if s['id'] == sample['id'] and r == ratio]
                for sample in self.samples()
            ]
            self.assertEqual(orders[0], orders[1][::-1])
            self.assertEqual(orders[2], orders[3][::-1])

    def test_partial_field_or_missing_method_cannot_shrink_declared_comparison(self):
        with self.assertRaises(ValueError):
            study.finite_plan(self.samples()[:3])
        methods = study.definitions()
        methods.pop('independent-dp')
        with self.assertRaises(ValueError):
            study.finite_plan(self.samples(), methods)

    def test_pinned_reference_and_temporal_control_definitions_are_independent(self):
        original = unified.definitions()
        first = study.definitions()
        self.assertEqual(first['selector-four'], original['selector-four'])
        self.assertEqual(first['mdz'], original['mdz'])
        for name in study.TEMPORAL_METHODS:
            opts = first[name]['options']
            self.assertEqual(
                (opts['group_size'], opts['max_span'], opts['quantization_ratio']), (32, 16, 0.5)
            )
            self.assertEqual(opts['max_work_bytes'], 256 << 20)
        first['selector-four']['options']['model_profile'] = 'changed'
        first['shared-entropy']['options']['group_size'] = 1
        self.assertEqual(study.definitions()['selector-four'], original['selector-four'])
        self.assertEqual(study.definitions()['shared-entropy']['options']['group_size'], 32)
        self.assertEqual(unified.LIMITS['trial_wall_seconds'], 90)
        self.assertEqual(study.LIMITS['trial_wall_seconds'], 120)

    def prepared(self, folder):
        rows = []
        for item in self.samples():
            directory = folder / item['id']
            directory.mkdir()
            files = {}
            for name in ('X.npy', 'times.npy', 'triangles.npy'):
                target = directory / name
                target.write_bytes((item['id'] + name).encode())
                files[name] = dict(
                    bytes=target.stat().st_size,
                    sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                )
            rows.append(
                dict(
                    item,
                    shape=[3, 4, 3],
                    dtype='<f4',
                    initial_bbox_diagonal=2.0,
                    raw_geometry_bytes=188,
                    sourceidentity=dict(
                        id=item['id'], sha256='a' * 64, path='/original/' + item['id']
                    ),
                    positions_path=str(directory / 'X.npy'),
                    times_path=str(directory / 'times.npy'),
                    triangles_path=str(directory / 'triangles.npy'),
                    prepared_files=files,
                    all_vertices_and_frames_retained=True,
                )
            )
        return dict(schema=1, status='frozen', holdout_receipt_sha256='receipt', samples=rows)

    def test_prepared_witness_change_and_audit_hash_mismatch_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = self.prepared(Path(tmp))
            samples, evidence = study.validate_manifest(manifest, 'receipt')
            self.assertEqual(len(samples), 4)
            self.assertEqual(len(evidence), 12)
            with self.assertRaises(ValueError):
                study.validate_manifest(manifest, 'another-receipt')
            Path(samples[0]['positions_path']).write_bytes(b'modified')
            with self.assertRaises(ValueError):
                study.validate_manifest(manifest, 'receipt')

    def test_symlink_alias_cannot_replace_prepared_regular_witness(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = self.prepared(Path(tmp))
            sample = manifest['samples'][0]
            path = Path(sample['positions_path'])
            original = path.with_name('saved.npy')
            path.rename(original)
            path.symlink_to(original)
            with self.assertRaises(ValueError):
                study.prepared_evidence([sample])

    def test_loader_uses_the_prepared_hypot_normalization_bit_for_bit(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            # Sequential hypot and a dot-product norm can differ by one ULP.
            # The source preparation contract defines the former exactly.
            initial = np.array([[0, 0, 0], [1, 0, 1], [0, 1, 0]], np.float32)
            x = np.repeat(initial[:, None, :], 4, axis=1)
            clock = np.array([0.0, 0.1, 0.2, 0.3], np.float64)
            faces = np.array([[0, 1, 2]], np.uint32)
            files = {}
            for name, value in [('X.npy', x), ('times.npy', clock), ('triangles.npy', faces)]:
                path = folder / name
                np.save(path, value, allow_pickle=False)
                files[name] = dict(
                    bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
                )
            sample = dict(
                shape=list(x.shape),
                prepared_files=files,
                positions_path=str(folder / 'X.npy'),
                times_path=str(folder / 'times.npy'),
                triangles_path=str(folder / 'triangles.npy'),
                raw_geometry_bytes=int(x.nbytes + clock.nbytes + faces.nbytes),
                initial_bbox_diagonal=float(
                    np.hypot.reduce(
                        initial.astype(np.float64).max(axis=0)
                        - initial.astype(np.float64).min(axis=0)
                    )
                ),
            )
            restored = study.load_source(sample)
            for expected, actual in zip((x, clock, faces), restored):
                np.testing.assert_array_equal(expected, actual)

    def decoding(self, folder):
        blob = b'accepted-packet'
        path = folder / 'archive.bin'
        path.write_bytes(blob)
        record = SimpleNamespace(
            positions=np.zeros((3, 4, 3), np.float32),
            times=np.arange(4, dtype=np.float64),
            triangles=np.array([[0, 1, 2]], np.uint32),
        )
        q = dict(
            archive_path=str(path),
            complete_bytes=len(blob),
            archive_sha256=hashlib.sha256(blob).hexdigest(),
            encode_decoded_sha256=unified.decoded_digest(record),
            definition={},
            authors={},
            sample={},
            epsilon=0.001,
        )
        return q, record

    def test_all_four_decodes_finish_before_original_array_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            q, record = self.decoding(Path(tmp))
            events = []

            def decode(*args):
                self.assertNotIn('source', events)
                events.append('decode')
                return record

            def load(*args):
                self.assertEqual(events, ['decode'] * 4)
                events.append('source')
                return ()

            with mock.patch.object(study, 'decode_call', side_effect=decode), mock.patch.object(
                study, 'load_source', side_effect=load
            ), mock.patch.object(study, 'audit_source', return_value=dict(audit_passed=True)):
                result = study.decode_phase(q)
            self.assertEqual(events, ['decode'] * 4 + ['source'])
            self.assertTrue(result['source_loaded_after_all_decode_timers'])
            self.assertTrue(result['matches_encoded_output'])
            self.assertEqual(len(result['decode_repetitions']), 3)
            self.assertTrue(
                all(
                    r['decoded_sha256'] == q['encode_decoded_sha256']
                    for r in result['decode_repetitions']
                )
            )

    def test_changed_decoder_output_never_gets_repaired_from_originals(self):
        with tempfile.TemporaryDirectory() as tmp:
            q, record = self.decoding(Path(tmp))
            q['encode_decoded_sha256'] = 'different'
            with mock.patch.object(study, 'decode_call', return_value=record), mock.patch.object(
                study, 'load_source'
            ) as source:
                with self.assertRaisesRegex(ValueError, 'accepted encoded output'):
                    study.decode_phase(q)
            source.assert_not_called()

    def test_modified_archive_fails_before_any_decode_or_source_array_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            q, record = self.decoding(Path(tmp))
            Path(q['archive_path']).write_bytes(b'different-packet')
            with mock.patch.object(study, 'decode_call') as decode, mock.patch.object(
                study, 'load_source'
            ) as source:
                with self.assertRaises(ValueError):
                    study.decode_phase(q)
            decode.assert_not_called()
            source.assert_not_called()

    def passed_pair(self):
        a = dict(
            method='shared-entropy',
            sample_id='field',
            epsilon_ratio=0.0005,
            epsilon=0.001,
            status='pass',
            complete_bytes=11,
            archive_sha256='archive',
            encode_decoded_sha256='decoded',
            metrics={},
            encode_repetitions=[],
            encode_seconds=unified.summary([0.1]),
        )
        b = dict(
            status='pass',
            complete_bytes=11,
            archive_sha256='archive',
            decoded_sha256='decoded',
            warmup_decoded_sha256='decoded',
            decode_repetitions=[],
            decode_seconds=unified.summary([0.01]),
            independent_audit=dict(audit_passed=True),
            source_loaded_after_all_decode_timers=True,
        )
        return a, b

    def test_failed_or_mismatched_phase_cannot_contribute_winning_bytes(self):
        a, b = self.passed_pair()
        self.assertEqual(study.merge_case(a, b)['complete_bytes'], 11)
        for key, value in [
            ('archive_sha256', 'other'),
            ('complete_bytes', 12),
            ('decoded_sha256', 'other'),
            ('source_loaded_after_all_decode_timers', False),
        ]:
            changed = dict(b, **{key: value})
            result = study.merge_case(a, changed)
            self.assertEqual(result['status'], 'failed')
            self.assertIsNone(result['complete_bytes'])
        self.assertIsNone(study.merge_case(a, None)['complete_bytes'])
        self.assertIsNone(
            study.merge_case(dict(a, status='budget_failure', complete_bytes=None), None)[
                'complete_bytes'
            ]
        )

    def test_producer_flags_never_substitute_for_fresh_complete_source_audit(self):
        events = []

        def encode():
            events.append('encode')
            return b'packet', dict(complete_bytes=6)

        def decode(blob):
            self.assertEqual(blob, b'packet')
            events.append('decode')
            return 'record'

        def audit(record):
            self.assertEqual(record, 'record')
            events.append('audit')
            return dict(audit_passed=True, full_coverage=True, max_error=0.1, rms_error=0.05)

        blob, metrics, quality, seconds = study.verified_encode(encode, decode, audit)
        self.assertEqual(events, ['encode', 'decode', 'audit'])
        self.assertEqual(blob, b'packet')
        self.assertTrue(metrics['audit_passed'])
        with self.assertRaises(ValueError):
            study.verified_encode(
                lambda: (b'packet', dict(complete_bytes=6, audit_passed=True)),
                decode,
                lambda record: dict(audit_passed=False, full_coverage=True),
            )

    def test_budget_supplement_rejects_a_larger_cap_or_changed_field_inventory(self):
        manifest = dict(
            holdout_plan_sha256='holdout',
            samples=[dict(s, shape=[3, 4, 3]) for s in self.samples()],
        )
        budget = dict(
            schema=1,
            status='frozen-before-holdout-compression',
            round_plan_sha256='plan',
            holdout_plan_sha256='holdout',
            max_sample_evaluations=2_000_000_000,
            max_candidate_evaluations=20_000_000,
            warmup_helper_wall_seconds=60,
            library_wall_seconds=88,
            phase_cpu_seconds=120,
            phase_wall_seconds=120,
            work_bytes=256 << 20,
            worker_address_space_bytes=768 << 20,
            one_cpu=True,
            numerical_threads=1,
            bounds=[
                dict(
                    id=s['id'],
                    shape=s['shape'],
                    all_track_admission_probe_upper_bound=100,
                    all_track_admission_sample_visit_upper_bound=500,
                    eight_rank_selected_path_regeneration_sample_visit_upper_bound=50,
                )
                for s in manifest['samples']
            ],
        )
        study.validate_budget_supplement(budget, manifest, 'plan')
        for key, value in [
            ('max_sample_evaluations', 3_000_000_000),
            ('warmup_helper_wall_seconds', 121),
            ('phase_wall_seconds', 121),
        ]:
            with self.assertRaises(ValueError):
                study.validate_budget_supplement(dict(budget, **{key: value}), manifest, 'plan')
        wrong = copy.deepcopy(budget)
        wrong['bounds'][0]['shape'] = [3, 3, 3]
        with self.assertRaises(ValueError):
            study.validate_budget_supplement(wrong, manifest, 'plan')


if __name__ == '__main__':
    unittest.main()
