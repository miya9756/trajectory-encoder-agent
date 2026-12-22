"""Observation domains and additive trial accounting without codec imports."""

import copy
import unittest
from trajectory_common.contracts import (
    CONTRACTS,
    MESH_CONTRACT,
    POINTS_CONTRACT,
    KNOT_PILOT_CONTRACT,
    PRIMITIVES_BOUNDED_CONTRACT,
    PRIMITIVES_CONTRACT,
    SPLATS_CONTRACT,
    attach_trial_result,
    describe_contract,
    normalize_trial_result,
)


class SharedContractTests(unittest.TestCase):
    def test_domains_remain_distinct_and_descriptions_cannot_mutate_registry(self):
        self.assertEqual(
            set(CONTRACTS),
            {
                MESH_CONTRACT,
                POINTS_CONTRACT,
                KNOT_PILOT_CONTRACT,
                PRIMITIVES_CONTRACT,
                PRIMITIVES_BOUNDED_CONTRACT,
                SPLATS_CONTRACT,
            },
        )
        self.assertEqual(describe_contract(POINTS_CONTRACT)['dimensions'], (2, 3))
        self.assertNotEqual(
            describe_contract(MESH_CONTRACT)['topology'],
            describe_contract(KNOT_PILOT_CONTRACT)['topology'],
        )
        d = describe_contract(MESH_CONTRACT)
        d['visibility'] = 'drop silently'
        self.assertNotEqual(describe_contract(MESH_CONTRACT)['visibility'], 'drop silently')
        with self.assertRaises(ValueError):
            describe_contract('unknown')

    def test_projection_preserves_legacy_and_uses_complete_generic_packet_bytes(self):
        row = dict(
            passed=True,
            complete_packet_bytes=42,
            partial_packet_bytes=42,
            cpu_seconds=0.0,
            encode_seconds=0.2,
        )
        old = copy.deepcopy(row)
        new = attach_trial_result(row, contract_id=POINTS_CONTRACT, origin='selector')
        self.assertEqual(row, old)
        self.assertEqual(new['complete_packet_bytes'], 42)
        result = new['trial_result']
        self.assertEqual(result['complete_bytes'], 42)
        self.assertIs(result['raw_status'], True)
        self.assertEqual(result['raw_status_field'], 'passed')
        self.assertTrue(result['resources']['cpu_seconds']['known'])
        self.assertEqual(result['resources']['cpu_seconds']['value'], 0)
        missing = result['resources']['max_individual_process_rss_mib']
        self.assertFalse(missing['known'])
        self.assertIsNone(missing['value'])
        self.assertEqual(missing['missing_reason'], 'producer_did_not_record')

    def test_packet_aggregation_and_explicit_coverage_budget_are_not_erased(self):
        row = dict(passed=True, complete_packet_bytes=42, tiles=[], requested_max_drop_fraction=0.1)
        result = normalize_trial_result(row, contract_id=POINTS_CONTRACT)
        self.assertIn('sampled', result['observation_scope'])
        self.assertIn('excludes final-field', result['byte_scope'])
        self.assertIn(
            'explicit nonzero budget', describe_contract(POINTS_CONTRACT)['coverage_policy']
        )
        self.assertEqual(
            describe_contract(MESH_CONTRACT)['coverage_policy'], 'strict; no observations removed'
        )

    def test_explicit_loss_budget_and_retained_counts_survive_compact_projection(self):
        row = dict(
            passed=True,
            complete_packet_bytes=42,
            tiles=[],
            options=dict(drop_fraction=0.1),
            full_coverage=False,
            track_coverage=0.9,
            sample_coverage=0.5,
            source_nonempty_tracks=10,
            retained_nonempty_tracks=9,
            source_visible_samples=100,
            retained_visible_samples=50,
        )
        result = normalize_trial_result(row, contract_id=POINTS_CONTRACT)
        self.assertIn('retained', result['observation_scope'])
        coverage = result['coverage']
        self.assertEqual(coverage['requested_max_drop_fraction'], 0.1)
        self.assertEqual(coverage['drop_budget_source'], 'options.drop_fraction')
        self.assertEqual(coverage['track_coverage'], 0.9)
        self.assertEqual(coverage['sample_coverage'], 0.5)
        self.assertEqual(coverage['source_visible_samples'], 100)
        self.assertEqual(coverage['retained_visible_samples'], 50)
        self.assertFalse(coverage['full_coverage'])
        explicit = normalize_trial_result(
            dict(row, requested_max_drop_fraction=0.05), contract_id=POINTS_CONTRACT
        )
        self.assertEqual(explicit['coverage']['requested_max_drop_fraction'], 0.05)
        self.assertEqual(explicit['coverage']['drop_budget_source'], 'requested_max_drop_fraction')

    def test_legacy_retained_scope_does_not_invent_a_zero_drop_budget(self):
        row = dict(
            passed=True, complete_packet_bytes=4, tiles=[], error_scope='retained-original-samples'
        )
        result = normalize_trial_result(row, contract_id=POINTS_CONTRACT)
        self.assertIn('retained', result['observation_scope'])
        self.assertEqual(result['coverage']['reported_error_scope'], 'retained-original-samples')
        self.assertIsNone(result['coverage']['requested_max_drop_fraction'])
        self.assertEqual(result['coverage']['drop_budget_source'], 'not_recorded')
        self.assertEqual(result['coverage']['policy'], 'retained-budget-not-recorded')
        result = normalize_trial_result(
            dict(
                row,
                error_scope='unspecified',
                source_visible_samples=100,
                retained_visible_samples=50,
            ),
            contract_id=POINTS_CONTRACT,
        )
        self.assertIn('retained', result['observation_scope'])
        self.assertIsNone(result['coverage']['requested_max_drop_fraction'])

    def test_legacy_rss_alias_requires_explicit_individual_process_scope(self):
        row = dict(
            status='pass',
            complete_bytes=4,
            max_process_rss_mib=12.0,
            rss_scope='maximum observed individual-process peak',
        )
        result = normalize_trial_result(row, contract_id=MESH_CONTRACT)
        self.assertEqual(result['resources']['max_individual_process_rss_mib']['value'], 12.0)
        self.assertEqual(
            result['resources']['max_individual_process_rss_mib']['source_field'],
            'max_process_rss_mib',
        )
        row.pop('rss_scope')
        self.assertFalse(
            normalize_trial_result(row, contract_id=MESH_CONTRACT)['resources'][
                'max_individual_process_rss_mib'
            ]['known']
        )

    def test_partial_bytes_cannot_be_credited_to_failure(self):
        row = dict(
            passed=False,
            complete_packet_bytes=None,
            partial_packet_bytes=100,
            failure=dict(type='MemoryError', message='work budget', stage='encode'),
        )
        result = normalize_trial_result(row, contract_id=POINTS_CONTRACT)
        self.assertIsNone(result['complete_bytes'])
        self.assertEqual(result['failure']['cause'], 'memory_budget')
        self.assertEqual(result['failure']['phase'], 'encode')
        with self.assertRaises(ValueError):
            normalize_trial_result(
                dict(status='failed', complete_bytes=100), contract_id=MESH_CONTRACT
            )
        with self.assertRaises(ValueError):
            normalize_trial_result(
                dict(status='pass', complete_bytes=None), contract_id=MESH_CONTRACT
            )

    def test_runtime_message_evidence_is_not_a_blanket_runtime_error_classification(self):
        row = dict(
            status='failed',
            complete_bytes=None,
            error_type='RuntimeError',
            error='there is insufficient memory for the Java Runtime Environment to continue',
        )
        result = normalize_trial_result(row, contract_id=MESH_CONTRACT)
        self.assertEqual(result['raw_status'], 'failed')
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['failure']['cause'], 'memory_exhaustion')
        self.assertEqual(result['failure']['classification_evidence'], 'runtime_message')
        other = normalize_trial_result(
            dict(row, error='native author output invalid'), contract_id=MESH_CONTRACT
        )
        self.assertEqual(other['failure']['cause'], 'execution_error')

    def test_failed_null_metrics_have_default_scope_and_malformed_metrics_are_rejected(self):
        row = dict(status='failed', complete_bytes=None, metrics=None)
        self.assertIsNone(normalize_trial_result(row, contract_id=MESH_CONTRACT)['complete_bytes'])
        with self.assertRaisesRegex(ValueError, 'metrics'):
            normalize_trial_result(dict(row, metrics=[]), contract_id=MESH_CONTRACT)

    def test_leaf_trial_budget_is_distinct_from_wall_timeout(self):
        row = dict(
            passed=False,
            complete_packet_bytes=None,
            partial_packet_bytes=12,
            failure=dict(
                type='SearchLimitExceeded',
                message='Executed codec-API leaf trial limit exhausted',
                stage='encode',
            ),
        )
        result = normalize_trial_result(row, contract_id=POINTS_CONTRACT)
        self.assertEqual(result['status'], 'budget_failure')
        self.assertIs(result['raw_status'], False)
        self.assertEqual(result['failure']['cause'], 'leaf_trial_budget')
        self.assertEqual(result['failure']['raw_error_type'], 'SearchLimitExceeded')

    def test_supervisor_timeout_keeps_unknown_cpu_and_original_error(self):
        row = dict(
            status='budget_failure',
            complete_bytes=None,
            error='Process exit -9',
            supervisor_timeout=True,
            process_wall_seconds=1.0,
            resource_measurement_missing_reason='worker_exited_without_result',
        )
        result = normalize_trial_result(
            row, contract_id=KNOT_PILOT_CONTRACT, origin='process-supervisor'
        )
        self.assertEqual(result['failure']['cause'], 'time_budget')
        self.assertEqual(result['failure']['raw_error'], 'Process exit -9')
        self.assertEqual(
            result['resources']['cpu_seconds']['missing_reason'], 'worker_exited_without_result'
        )
        self.assertTrue(result['resources']['process_wall_seconds']['known'])


if __name__ == '__main__':
    unittest.main()
