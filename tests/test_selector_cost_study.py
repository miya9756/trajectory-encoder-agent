"""Metadata-only paired scope, old-source isolation and equality contracts."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from benchmarks import selector_cost_study as study


def references(scope='primary'):
    names = ('cloth', 'dt4d') if scope == 'primary' else ('dt4d',)
    return {
        name: dict(
            protocol=dict(
                samples=[dict(id=name + '-dev', split='development')]
                + [dict(id=name + '-' + str(i), split='evaluation') for i in range(6)]
            )
        )
        for name in names
    }


def passing_row():
    audit = dict(
        audit_passed=True,
        full_coverage=True,
        visible_samples=100,
        exact_original_timestamps=True,
        exact_original_identities=True,
        max_error=0.0009,
        rms_error=0.0001,
    )
    return dict(
        status='pass',
        complete_bytes=100,
        archive_sha256='a' * 64,
        warmup_decoded_sha256='b' * 64,
        epsilon=0.001,
        independent_audit=audit,
        source_loaded_after_all_decode_timers=True,
        metrics={'selected_label': 'MDZ', 'candidates': [{'status': 'pass'}]},
        encode_repetitions=[dict(complete_bytes=100, archive_sha256='a' * 64) for _ in range(3)],
        decode_repetitions=[dict(decoded_sha256='b' * 64) for _ in range(3)],
    )


class PairedStudyContracts(unittest.TestCase):
    def test_primary_has_36_pairs_all_evaluation_fields_and_balanced_arm_order(self):
        pairs = study.make_pairs('primary', references())
        self.assertEqual(len(pairs), 36)
        self.assertEqual(sum(pair['arm_order'] == ['old', 'new'] for pair in pairs), 18)
        self.assertEqual({pair['corpus'] for pair in pairs}, {'cloth', 'dt4d'})
        self.assertTrue(all('dev' not in pair['sample_id'] for pair in pairs))
        for corpus in ('cloth', 'dt4d'):
            self.assertEqual(
                len({(p['sample_id'], p['epsilon_ratio']) for p in pairs if p['corpus'] == corpus}),
                18,
            )
            for ratio in study.unified.RATIOS:
                rows = [p for p in pairs if p['corpus'] == corpus and p['epsilon_ratio'] == ratio]
                self.assertEqual(sum(p['arm_order'] == ['old', 'new'] for p in rows), 3)

    def test_sequence_counterbalances_both_policy_and_arm_order(self):
        pairs = study.make_pairs('sequence', references('sequence'))
        self.assertEqual(len(pairs), 36)
        for method in ('sequence-whole', 'sequence-b64'):
            rows = [p for p in pairs if p['method'] == method]
            self.assertEqual(len(rows), 18)
            self.assertEqual(sum(p['arm_order'] == ['old', 'new'] for p in rows), 9)
            for ratio in study.unified.RATIOS:
                rows = [p for p in pairs if p['method'] == method and p['epsilon_ratio'] == ratio]
                self.assertEqual(sum(p['arm_order'] == ['old', 'new'] for p in rows), 3)

    def test_exact_winner_can_skip_losing_work_but_not_change_any_packet(self):
        old = passing_row()
        new = copy.deepcopy(old)
        new['metrics']['candidates'] = [{'status': 'dominated', 'bound': 1000}]
        self.assertTrue(study.compare_rows(old, new, copy.deepcopy(old))['all_equal'])
        new['encode_repetitions'][2]['archive_sha256'] = 'c' * 64
        result = study.compare_rows(old, new, copy.deepcopy(old))
        self.assertFalse(result['all_equal'])
        self.assertFalse(result['checks']['new_all_encode_packets'])

    def test_decoded_quality_choice_and_historical_witness_are_independently_checked(self):
        old = passing_row()
        for target in ('decoded', 'quality', 'choice', 'historical'):
            new = copy.deepcopy(old)
            prior = copy.deepcopy(old)
            if target == 'decoded':
                new['warmup_decoded_sha256'] = 'c' * 64
            if target == 'quality':
                new['independent_audit']['max_error'] = 0.0008
            if target == 'choice':
                new['metrics']['selected_label'] = 'ordering'
            if target == 'historical':
                prior['archive_sha256'] = 'c' * 64
            with self.subTest(target=target):
                self.assertFalse(study.compare_rows(old, new, prior)['all_equal'])
        new = copy.deepcopy(old)
        new.update(status='failed', complete_bytes=None)
        self.assertEqual(study.compare_rows(old, new, old)['status'], 'failed')

    def test_sequence_frame_hashes_and_block_choices_must_match(self):
        old = passing_row()
        old['metrics'] = {'selection': {'selected_counts': {'ordering': 2}}}
        old['frame_queries'] = [
            dict(
                frame=2,
                expected_full_decode_frame_sha256='d' * 64,
                repetitions=[dict(frame_sha256='d' * 64) for _ in range(3)],
            )
        ]
        new = copy.deepcopy(old)
        new['frame_queries'][0]['repetitions'][2]['frame_sha256'] = 'e' * 64
        result = study.compare_rows(old, new, old)
        self.assertFalse(result['checks']['new_frames'])

    def test_old_tree_must_match_every_frozen_file_without_new_coordinator(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / 'benchmarks'
            folder.mkdir()
            source = folder / 'old.py'
            source.write_text('x=1\n')
            sources = {'benchmarks/old.py': hashlib.sha256(source.read_bytes()).hexdigest()}
            archive = root / 'source.zip'
            with zipfile.ZipFile(archive, 'w') as packet:
                packet.write(source, 'benchmarks/old.py')
            reference = {
                'protocol': dict(
                    source_sha256=sources, measured_source_zip_sha256=study.runtime.sha(archive)
                )
            }
            self.assertEqual(study.verify_old_source(root, reference, archive), sources)
            (folder / 'new_coordinator.py').write_text('x=2\n')
            with self.assertRaisesRegex(ValueError, 'complete frozen'):
                study.verify_old_source(root, reference, archive)

    def test_raw_and_supervised_choice_witnesses_must_match_merged_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            row = passing_row()
            for phase in ('encode', 'decode'):
                row[phase + '_process'] = {'trial_id': phase}
                folder = root / 'trials' / phase
                folder.mkdir(parents=True)
                result = dict(row, process_returncode=0)
                for name in ('result.json', 'row.json'):
                    (folder / name).write_text(json.dumps(result))
            study.attach_witness(root, row)
            path = root / 'trials/encode/row.json'
            value = json.loads(path.read_text())
            value['metrics'] = {'selected_label': 'ordering'}
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'supervised'):
                study.attach_witness(root, row)


if __name__ == '__main__':
    unittest.main()
