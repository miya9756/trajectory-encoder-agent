"""Exact byte dominance never promotes an unverified private payload.

Transparent streams and tiny synthetic geometry exercise acceptance contracts;
they are not compression or timing evidence.
"""

import json
from pathlib import Path
import types
import unittest
import weakref
from unittest.mock import Mock, patch

import numpy as np
from trajectory_codec.author import reference_mdz_pipeline as pipeline
from trajectory_codec.author import reference_mdz as mdz
from trajectory_codec.mesh.mesh_archive import MeshRecord
from trajectory_codec.mesh import mesh_topology_envelope, mesh_identity
from trajectory_common.reference_encoding import DominatedPayload


MODULES = (
    'trajectory_codec.author.reference_mdz',
    'trajectory_codec.author.reference_mdz_models',
    'trajectory_codec.author.reference_mdz_ordered',
    'trajectory_codec.author.reference_mdz_ordered_models',
)


class ExactSelectorDominance(unittest.TestCase):
    def setUp(self):
        self.X = np.zeros((3, 2, 3), np.float32)
        self.clock = np.array([0.0, 1.0], np.float64)
        self.faces = np.array([[0, 1, 2]], np.uint32)
        self.calls = []

    def codec(self, label, size, *, corrupt=None, bound=None, invalid_bound=None):
        def build(X, clock, faces, epsilon, **options):
            self.calls.append((label, options['_max_bytes'], options['max_work_bytes']))
            if invalid_bound is not None:
                raise DominatedPayload(*invalid_bound)
            if bound is not None:
                options['_context'].check_bound(
                    bound, options['_max_bytes'], label + ' partial payload'
                )
            # Deliberately claim acceptance: the selector must ignore this and
            # obtain its own original-source witness for a potential winner.
            return label.encode() * size, dict(
                audit_passed=True,
                full_coverage=True,
                complete_bytes=size,
                max_error=0.0,
                rms_error=0.0,
            )

        def decode(blob, binary, digest, work, budget, **options):
            positions = self.X.copy()
            clock = self.clock.copy()
            faces = self.faces.copy()
            if corrupt == 'positions':
                positions += 0.5
            elif corrupt == 'clock':
                clock[0] = -0.0
            elif corrupt == 'faces':
                faces = faces[:, [0, 2, 1]].copy()
            elif corrupt == 'dtype':
                positions = positions.astype(np.float64)
            return MeshRecord(positions, clock, faces, {})

        return types.SimpleNamespace(
            test_label=label,
            PROFILES=('affine', 'motion', 'morton-lattice'),
            _encode_payload=Mock(side_effect=build),
            _decode=Mock(side_effect=decode),
        )

    def run_portfolio(self, codecs, **options):
        options.setdefault('normal_diagnostics', False)
        framing = options.pop('test_framing', lambda blob, faces, **kwargs: blob)

        def decode(blob, **kwargs):
            codec = next(c for c in codecs.values() if blob.startswith(c.test_label.encode()))
            return codec._decode(blob, Path('/fake'), 'a' * 64, kwargs['max_work_bytes'], None)

        # These fixtures model byte costs and corruption, not real containers.
        # The real finalizer still performs its independent exact source audit;
        # actual registered transport formats have separate roundtrip coverage.
        with patch.object(mdz, '_binary', return_value=(Path('/fake'), 'a' * 64)), patch.object(
            pipeline.importlib, 'import_module', side_effect=lambda name: codecs[name]
        ), patch.object(mesh_topology_envelope, 'wrap', side_effect=framing), patch.object(
            mesh_topology_envelope, 'decode_mesh', side_effect=decode
        ):
            return pipeline.encode_candidate(
                self.X, self.clock, self.faces, 0.01, binary='/fake', **options
            )

    def full_portfolio(self, codecs, **options):
        return self.run_portfolio(
            codecs,
            model_profile='affine',
            ordering_profile='motion',
            combined_profile='morton-lattice',
            **options,
        )

    def test_complete_byte_bound_skips_only_nonwinning_packet_decodes(self):
        codecs = {
            name: self.codec(label, size)
            for name, label, size in zip(MODULES, 'dmoj', (100, 150, 80, 120))
        }
        blob, row = self.full_portfolio(codecs)
        self.assertEqual(blob, b'o' * 80)
        self.assertEqual(row['selected_label'], 'ordering')
        self.assertEqual(
            [c['status'] for c in row['candidates']], ['pass', 'dominated', 'pass', 'dominated']
        )
        self.assertEqual([codecs[name]._decode.call_count for name in MODULES], [1, 0, 1, 0])
        self.assertEqual([c[1] for c in self.calls], [None, 100, 100, 80])
        self.assertEqual(row['execution_counters']['source_position_audits'], 2)
        for candidate in row['candidates']:
            if candidate['status'] == 'dominated':
                self.assertIsNone(candidate['complete_bytes'])
                self.assertFalse(candidate['audit_passed'])
                self.assertEqual(
                    candidate['bound_scope'], 'complete-transported-candidate-lower-bound'
                )
                self.assertEqual(candidate['byte_limit'], candidate['accepted_incumbent_bytes'])
                self.assertGreaterEqual(candidate['lower_bound'], candidate['byte_limit'])
                self.assertNotIn('metrics', candidate)
        json.dumps(row, allow_nan=False)

    def test_exact_byte_tie_preserves_earlier_candidate_without_new_audit(self):
        codecs = {MODULES[0]: self.codec('d', 20), MODULES[1]: self.codec('m', 20)}
        blob, row = self.run_portfolio(codecs, model_profile='affine')
        self.assertEqual(blob, b'd' * 20)
        self.assertEqual(row['selected_label'], 'MDZ')
        self.assertEqual(row['candidates'][1]['status'], 'dominated')
        self.assertEqual(codecs[MODULES[1]]._decode.call_count, 0)

    def test_complete_transported_bytes_can_reverse_inner_payload_ranking(self):
        self.faces = self.faces.astype('<i4')
        codecs = {MODULES[0]: self.codec('d', 50), MODULES[1]: self.codec('m', 60)}

        def frame(blob, faces, **options):
            target = 110 if blob.startswith(b'd') else 80
            return blob if len(blob) == target else blob + b'F' * (target - len(blob))

        blob, row = self.run_portfolio(codecs, model_profile='affine', test_framing=frame)
        self.assertEqual(row['selected_label'], 'model')
        self.assertEqual(len(blob), 80)
        self.assertEqual([r['complete_bytes'] for r in row['candidates']], [110, 80])
        self.assertEqual([r['metrics']['inner_bytes'] for r in row['candidates']], [50, 60])
        self.assertEqual(self.calls[1][1], 110)

    def test_complete_identity_framing_is_charged_before_dominance_audit(self):
        self.faces = self.faces.astype('<i4')
        codecs = {MODULES[0]: self.codec('d', 50), MODULES[1]: self.codec('m', 40)}

        def frame(blob, faces, **options):
            target = 110 if blob.startswith(b'd') else 120
            return blob if len(blob) == target else blob + b'F' * (target - len(blob))

        blob, row = self.run_portfolio(codecs, model_profile='affine', test_framing=frame)
        self.assertEqual(row['selected_label'], 'MDZ')
        self.assertEqual(len(blob), 110)
        self.assertEqual(row['candidates'][1]['status'], 'dominated')
        self.assertEqual(row['candidates'][1]['lower_bound'], 120)
        self.assertEqual(row['candidates'][1]['accepted_incumbent_bytes'], 110)
        self.assertEqual(codecs[MODULES[1]]._decode.call_count, 0)

    def test_smallest_unverified_packet_cannot_block_later_valid_winner(self):
        for corrupt in ('positions', 'clock', 'faces', 'dtype'):
            with self.subTest(corrupt=corrupt):
                self.calls.clear()
                codecs = {
                    MODULES[0]: self.codec('d', 100),
                    MODULES[1]: self.codec('m', 50, corrupt=corrupt),
                    MODULES[2]: self.codec('o', 80),
                }
                blob, row = self.run_portfolio(
                    codecs, model_profile='affine', ordering_profile='motion'
                )
                self.assertEqual(blob, b'o' * 80)
                self.assertEqual(row['candidates'][1]['status'], 'failed')
                self.assertIsNone(row['candidates'][1]['complete_bytes'])
                self.assertEqual([c[1] for c in self.calls], [None, 100, 100])
                self.assertEqual(
                    [codecs[name]._decode.call_count for name in MODULES[:3]], [1, 1, 1]
                )

    def test_partial_lower_bound_is_unaccepted_and_preserves_incumbent(self):
        codecs = {MODULES[0]: self.codec('d', 100), MODULES[1]: self.codec('m', 1, bound=110)}
        blob, row = self.run_portfolio(codecs, model_profile='affine')
        self.assertEqual(blob, b'd' * 100)
        skipped = row['candidates'][1]
        self.assertEqual(skipped['status'], 'dominated')
        self.assertEqual(skipped['lower_bound'], 110)
        self.assertEqual(skipped['byte_limit'], 100)
        self.assertEqual(row['execution_counters']['byte_bound_stops'], 1)
        self.assertEqual(codecs[MODULES[1]]._decode.call_count, 0)

    def test_invalid_or_unanchored_dominance_is_a_failure(self):
        codecs = {
            MODULES[0]: self.codec('d', 10, invalid_bound=(100, 100, 'unanchored')),
            MODULES[1]: self.codec('m', 20),
        }
        blob, row = self.run_portfolio(codecs, model_profile='affine')
        self.assertEqual(blob, b'm' * 20)
        self.assertEqual(row['candidates'][0]['status'], 'failed')
        codecs = {
            MODULES[0]: self.codec('d', 100),
            MODULES[1]: self.codec('m', 10, invalid_bound=(110, 80, 'untranslated nested limit')),
        }
        blob, row = self.run_portfolio(codecs, model_profile='affine')
        self.assertEqual(blob, b'd' * 100)
        self.assertEqual(row['candidates'][1]['status'], 'failed')
        self.assertIn('Invalid byte-dominance', row['candidates'][1]['error'])

    def test_memory_retry_releases_failed_traceback_and_keeps_original_deadline(self):
        codec = self.codec('d', 24)
        original = codec._encode_payload.side_effect
        attempts = []
        allocations = []

        def once(X, clock, faces, epsilon, **options):
            attempts.append((options['max_work_bytes'], options['wall_seconds']))
            if len(attempts) == 1:
                allocation = np.empty(1 << 20, np.uint8)
                allocations.append(weakref.ref(allocation))
                raise MemoryError('private builder workspace pressure')
            self.assertIsNone(allocations[0]())
            return original(X, clock, faces, epsilon, **options)

        codec._encode_payload.side_effect = once
        blob, row = self.run_portfolio({MODULES[0]: codec}, max_work_bytes=64 << 20)
        self.assertEqual(len(blob), 24)
        self.assertEqual(len(attempts), 2)
        self.assertLess(attempts[0][0], 64 << 20)
        self.assertEqual(attempts[1][0], (64 << 20) - row['source_identity_snapshot_bytes'])
        self.assertLessEqual(attempts[1][1], attempts[0][1])
        self.assertEqual(row['execution_counters']['cache_reservation_fallbacks'], 1)
        self.assertEqual(
            [a['status'] for a in row['candidates'][0]['attempts']], ['failed', 'pass']
        )

    def test_native_witness_must_pass_audit_before_its_size_bounds_builders(self):
        codecs = {MODULES[0]: self.codec('d', 100, bound=30)}
        checked = dict(
            complete_bytes=8, audit_passed=True, full_coverage=True, max_error=0.0, rms_error=0.0
        )
        with patch.object(
            pipeline, '_metadata', return_value={'kind': 'fixed-topology-mesh'}
        ), patch.object(pipeline, '_audit', return_value=checked) as audited:
            blob, row = self.run_portfolio(codecs, native_witness=bytes(8))
        audited.assert_called_once()
        self.assertEqual(blob, bytes(8))
        self.assertEqual(row['candidates'][1]['status'], 'dominated')
        self.assertEqual(codecs[MODULES[0]]._decode.call_count, 0)

    def test_final_diagnostic_audit_still_uses_original_winner_workspace(self):
        codecs = {MODULES[0]: self.codec('d', 100), MODULES[1]: self.codec('m', 120)}
        with patch.object(pipeline, '_audit', return_value=dict(normal_p95_degrees=0.0)) as final:
            blob, row = self.run_portfolio(codecs, model_profile='affine', normal_diagnostics=True)
        final.assert_called_once()
        self.assertEqual(
            final.call_args.args[7], (256 << 20) - row['source_identity_snapshot_bytes'] - len(blob)
        )
        self.assertTrue(row['normal_diagnostics_performed'])
        self.assertEqual(row['execution_counters']['source_position_audits'], 1)

    def test_pruning_switch_rejects_non_boolean_before_any_builder(self):
        for value in (0, 1, None, 'false', np.bool_(True)):
            with self.subTest(value=value), patch.object(
                mdz, '_binary', side_effect=AssertionError('must not inspect binary')
            ):
                with self.assertRaisesRegex(ValueError, 'prune_dominated'):
                    pipeline.encode_candidate(
                        self.X, self.clock, self.faces, 0.01, binary='/fake', prune_dominated=value
                    )

    def test_transparent_author_packet_and_selected_geometry_match_eager_path(self):
        import tempfile
        from trajectory_codec.native import ordering
        from tests.test_mdz_execution import PortfolioAuthor
        from tests.test_mdz_models import fixture

        X, clock, faces = fixture()
        permutation = np.array([8, 1, 10, 3, 6, 5, 0, 7, 4, 9, 2, 11], np.int32)
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary) / 'fixture'
            binary.write_bytes(b'test only')
            binary.chmod(0o755)
            packets = []
            results = []
            with patch.object(ordering, 'order', return_value=(permutation, {'mode': 'morton'})):
                for prune in (False, True):
                    with patch.object(mdz, '_run', side_effect=PortfolioAuthor()):
                        blob, row = pipeline.encode_candidate(
                            X,
                            clock,
                            faces,
                            0.005,
                            binary=binary,
                            model_profile='lattice',
                            ordering_profile='morton',
                            combined_profile='morton-lattice',
                            normal_diagnostics=False,
                            prune_dominated=prune,
                        )
                    packets.append(blob)
                    results.append(row)
            self.assertEqual(packets[0], packets[1])
            self.assertEqual(results[0]['selected_label'], results[1]['selected_label'])
            self.assertEqual(results[0]['max_error'], results[1]['max_error'])
            self.assertEqual(results[0]['rms_error'], results[1]['rms_error'])
            self.assertLess(
                results[1]['execution_counters']['source_position_audits'],
                results[0]['execution_counters']['source_position_audits'],
            )
            self.assertLessEqual(
                results[1]['execution_counters']['author_encode_streams'],
                results[0]['execution_counters']['author_encode_streams'],
            )


if __name__ == '__main__':
    unittest.main()
