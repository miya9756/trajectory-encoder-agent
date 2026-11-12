"""Execution-only optimizations: exact packets and mandatory source acceptance.

Transparent streams test transport contracts; their sizes/timings are not
compression evidence. No external executable is launched by this module.
"""

import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
import weakref
from unittest.mock import patch

import numpy as np
from trajectory_codec.author import reference_mdz as mdz
from trajectory_codec.author import reference_mdz_models as model
from trajectory_codec.author import reference_mdz_ordered as ordered
from trajectory_codec.author import reference_mdz_ordered_models as combined
from trajectory_codec.author import reference_mdz_pipeline as pipeline
from tests.test_mdz_models import fixture
from tests.test_mdz_reference import TransparentAuthor
from trajectory_codec import api
from trajectory_codec.mesh import mesh_metrics
from trajectory_codec.native import ordering
from trajectory_codec.mesh.mesh_archive import MeshRecord
from trajectory_common.reference_encoding import EncodingWork, MAX_CACHE_BYTES


class PortfolioAuthor(TransparentAuthor):
    def assert_encode(self, args, directory):
        if len(args) != 9 or args[-2:] != ['0', '-1']:
            raise AssertionError('All members retain the authored adaptive full profile')
        accepted = {
            math.nextafter(0.005 / math.sqrt(3), 0),
            math.nextafter(0.005 * 0.999 / math.sqrt(3), 0),
        }
        if float(args[6]) not in accepted:
            raise AssertionError('Unexpected source or residual scalar error budget')
        t, n = map(int, args[4:6])
        raw = Path(args[2]).read_bytes()
        if len(raw) != t * n * 4:
            raise AssertionError('Full plane dimensions changed')
        self.planes.append(np.frombuffer(raw, '<f4').reshape(t, n).copy())
        Path(args[3]).write_bytes(b'TESTONLY' + struct.pack('<QQ', t, n) + raw)


class ReferenceExecutionContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='reference execution ')
        self.addCleanup(self.tmp.cleanup)
        self.binary = Path(self.tmp.name) / 'test author'
        self.binary.write_bytes(b'contract fixture only')
        self.binary.chmod(0o755)
        self.X, self.clock, self.faces = fixture()
        self.permutation = np.array([8, 1, 10, 3, 6, 5, 0, 7, 4, 9, 2, 11], np.int32)

    def portfolio(self, **options):
        options.setdefault('prune_dominated', False)
        with patch.object(mdz, '_run', side_effect=PortfolioAuthor()):
            return pipeline.encode_candidate(
                self.X,
                self.clock,
                self.faces,
                0.005,
                binary=self.binary,
                model_profile='lattice',
                ordering_profile='morton',
                combined_profile='morton-lattice',
                **options,
            )

    def test_four_members_each_source_audit_and_only_final_normals(self):
        source = self.X.copy()
        faces = self.faces.copy()
        clock = self.clock.copy()
        with patch.object(
            ordering, 'order', return_value=(self.permutation, {'mode': 'morton'})
        ) as order, patch.object(api, 'audit', wraps=api.audit) as audit, patch.object(
            mesh_metrics, 'compare_mesh', wraps=mesh_metrics.compare_mesh
        ) as normals:
            blob, row = self.portfolio()
        self.assertEqual(audit.call_count, 5)
        self.assertEqual(normals.call_count, 1)
        self.assertEqual(order.call_count, 1)
        counter = row['execution_counters']
        self.assertEqual(counter['source_position_audits'], 5)
        self.assertEqual(counter['normal_diagnostic_audits'], 1)
        self.assertEqual(counter['author_encode_streams'], 12)
        self.assertEqual(counter['order_executions'], 1)
        self.assertEqual(counter['order_cache_hits'], 1)
        self.assertEqual(counter['topology_executions'], 2)
        self.assertEqual(counter['topology_cache_hits'], 2)
        self.assertLessEqual(counter['cache_peak_bytes'], row['cache_reserved_bytes'])
        self.assertLessEqual(row['cache_reserved_bytes'], MAX_CACHE_BYTES)
        self.assertTrue(row['normal_diagnostics_performed'])
        self.assertEqual(
            row['final_audit_work_bytes'],
            (256 << 20) - row['source_identity_snapshot_bytes'] - len(blob),
        )
        current_best = None
        for candidate in row['candidates']:
            attempt = candidate['attempts'][0]
            retained = 0 if current_best is None else current_best
            self.assertEqual(attempt['retained_packet_bytes'], retained)
            self.assertEqual(
                attempt['max_work_bytes'],
                (256 << 20)
                - row['source_identity_snapshot_bytes']
                - row['cache_reserved_bytes']
                - retained,
            )
            current_best = (
                min(current_best, candidate['complete_bytes'])
                if current_best is not None
                else candidate['complete_bytes']
            )
        for candidate in row['candidates']:
            metrics = candidate['metrics']
            self.assertTrue(metrics['audit_passed'])
            self.assertEqual(metrics['audit_status'], 'fresh-final-transported-source-audit')
            self.assertFalse(metrics['normal_diagnostics_performed'])
            self.assertIsNone(metrics['normal_metrics'])
        with patch.object(mdz, '_run', side_effect=PortfolioAuthor()):
            decoded = pipeline.decode_archive(blob, binary=self.binary)
        expected = mesh_metrics.compare_mesh(
            self.X, decoded.positions, self.faces, times=self.clock
        )
        self.assertEqual(row['normal_p95_degrees'], expected['normal_p95_degrees'])
        np.testing.assert_array_equal(self.X, source)
        np.testing.assert_array_equal(self.faces, faces)
        np.testing.assert_array_equal(self.clock, clock)

    def test_reuse_disabled_preserves_every_packet_and_all_candidate_quality(self):
        with patch.object(ordering, 'order', return_value=(self.permutation, {'mode': 'morton'})):
            cached, yes = self.portfolio()
            uncached, no = self.portfolio(reuse_work=False)
        self.assertEqual(cached, uncached)
        for first, second in zip(yes['candidates'], no['candidates']):
            self.assertEqual(first['complete_bytes'], second['complete_bytes'])
            self.assertEqual(first['metrics']['max_error'], second['metrics']['max_error'])
        self.assertEqual(no['execution_counters']['order_executions'], 2)
        self.assertEqual(no['execution_counters']['topology_executions'], 4)
        self.assertEqual(no['execution_counters']['order_cache_hits'], 0)
        self.assertEqual(no['execution_counters']['cache_peak_bytes'], 0)
        self.assertEqual(no['cache_reserved_bytes'], 0)

    def test_private_payloads_explicitly_unverified_and_complete_public_audit_once(self):
        context = EncodingWork((0, 0, 0), 0, 256 << 20)
        with patch.object(mdz, '_run', side_effect=PortfolioAuthor()):
            blob, raw = combined._encode_payload(
                self.X,
                self.clock,
                self.faces,
                0.005,
                binary=self.binary,
                profile='morton-lattice',
                _context=context,
            )
        metrics = raw
        for depth in range(3):
            self.assertFalse(metrics['audit_passed'])
            self.assertEqual(metrics['audit_status'], 'unverified-payload')
            self.assertIsNone(metrics['max_error'])
            self.assertIsNone(metrics['normal_metrics'])
            if depth < 2:
                metrics = metrics['inner_metrics']
        self.assertEqual(context.snapshot()['source_position_audits'], 0)
        self.assertEqual(context.snapshot()['normal_diagnostic_audits'], 0)
        engine = PortfolioAuthor()
        with patch.object(mdz, '_run', side_effect=engine):
            checked, result = combined.encode_candidate(
                self.X,
                self.clock,
                self.faces,
                0.005,
                binary=self.binary,
                profile='morton-lattice',
                normal_diagnostics=False,
            )
        self.assertEqual(blob, checked)
        self.assertEqual(len(engine.calls), 6)
        self.assertTrue(result['audit_passed'])
        self.assertEqual(result['execution_counters']['source_position_audits'], 1)
        self.assertEqual(result['execution_counters']['normal_diagnostic_audits'], 0)
        self.assertFalse(result['normal_diagnostics_performed'])

    def test_normals_disabled_still_rejects_position_clock_face_and_dtype_corruption(self):
        original = combined._decode

        def corrupted(kind):
            def decode(*args, **kwargs):
                restored = original(*args, **kwargs)
                positions = restored.positions.copy()
                clock = restored.times.copy()
                faces = restored.triangles.copy()
                if kind == 'position':
                    positions += 0.1
                elif kind == 'clock':
                    clock[0] = -0.0  # Numerically equal, different exact clock bits.
                elif kind == 'faces':
                    faces = faces[::-1].copy()
                else:
                    positions = positions.astype(np.float64)
                return MeshRecord(positions, clock, faces, restored.metadata)

            return decode

        for kind in ('position', 'clock', 'faces', 'dtype'):
            with self.subTest(kind=kind), patch.object(
                mdz, '_run', side_effect=PortfolioAuthor()
            ), patch.object(combined, '_decode', side_effect=corrupted(kind)), patch.object(
                mesh_metrics, 'compare_mesh', side_effect=AssertionError('normals disabled')
            ):
                with self.assertRaises(ValueError):
                    combined.encode_candidate(
                        self.X,
                        self.clock,
                        self.faces,
                        0.005,
                        binary=self.binary,
                        profile='morton-lattice',
                        normal_diagnostics=False,
                    )

    def test_cache_uses_content_identity_and_readonly_exact_arrays(self):
        work = EncodingWork(self.X.shape, len(self.faces), 256 << 20, reuse=True, ordering=True)
        with patch.object(
            ordering, 'order', return_value=(self.permutation, {'mode': 'morton'})
        ) as sorter:
            first = work.ordered(self.X, self.clock, self.faces, 'morton', work.member_work())
            second = work.ordered(self.X, self.clock, self.faces, 'morton', work.member_work())
            self.assertIs(first, second)
            for array in (first[0], first[2], first[3]):
                self.assertFalse(array.flags.writeable)
            np.testing.assert_array_equal(first[2], self.X[self.permutation])
            np.testing.assert_array_equal(first[3], np.argsort(self.permutation)[self.faces])
            self.X[0, 1, 0] += 0.001
            third = work.ordered(self.X, self.clock, self.faces, 'morton', work.member_work())
            self.assertIsNot(third, first)
            self.assertEqual(sorter.call_count, 2)
        large = EncodingWork((8192, 4096, 3), 16384, 256 << 20, reuse=True, ordering=True)
        self.assertFalse(large.enabled)
        self.assertEqual(large.member_work(), 256 << 20)
        self.assertEqual(large.reserved_bytes, 0)

    def test_memory_retry_releases_traceback_and_keeps_partial_work_and_original_budget(self):
        original = mdz.encode_candidate
        calls = []
        weak = []
        source = self.X.copy()

        def fail_after_payload(*args, **options):
            calls.append((options['max_work_bytes'], options['wall_seconds']))
            if len(calls) == 1:
                blob, raw = mdz._encode_payload(
                    *args, **{k: v for k, v in options.items() if k != 'normal_diagnostics'}
                )
                self.assertFalse(raw['audit_passed'])
                allocation = np.empty(1 << 20, np.uint8)
                weak.append(weakref.ref(allocation))
                raise MemoryError('simulated post-payload workspace pressure')
            self.assertIsNone(weak[0]())  # A retained failed traceback would keep it alive.
            return original(*args, **options)

        with patch.object(mdz, '_run', side_effect=PortfolioAuthor()), patch.object(
            mdz, 'encode_candidate', side_effect=fail_after_payload
        ):
            blob, row = pipeline.encode_candidate(
                self.X,
                self.clock,
                self.faces,
                0.005,
                binary=self.binary,
                normal_diagnostics=False,
                max_work_bytes=64 << 20,
                prune_dominated=False,
            )
        self.assertEqual(len(calls), 2)
        self.assertLess(calls[0][0], 64 << 20)
        self.assertEqual(calls[1][0], (64 << 20) - row['source_identity_snapshot_bytes'])
        self.assertLessEqual(calls[1][1], calls[0][1])
        self.assertEqual(row['execution_counters']['author_encode_streams'], 6)
        self.assertEqual(row['execution_counters']['source_position_audits'], 1)
        self.assertEqual(row['execution_counters']['cache_reservation_fallbacks'], 1)
        attempts = row['candidates'][0]['attempts']
        self.assertEqual([a['status'] for a in attempts], ['failed', 'pass'])
        self.assertEqual(attempts[0]['execution_counters']['source_position_audits'], 0)
        self.assertEqual(row['complete_bytes'], len(blob))
        json.dumps(row, allow_nan=False)  # No exceptions, tracebacks or nonfinite ledger values.
        np.testing.assert_array_equal(self.X, source)

    def test_native_witness_uses_original_work_before_any_cache_is_populated(self):
        requested = 64 << 20

        def marginal_witness(X, clock, faces, epsilon, blob, binary, budget, work, **options):
            # A reservation before any cached allocation must not exclude a
            # caller-owned witness that just fits the original audit workspace.
            self.assertEqual(work, requested - self.faces.nbytes * 2 - self.clock.nbytes)
            self.assertTrue(options['context'].enabled)
            self.assertEqual(options['context'].live_bytes, 0)
            if work < requested - self.faces.nbytes * 2 - self.clock.nbytes:
                raise MemoryError('marginal witness workspace')
            return dict(
                complete_bytes=len(blob),
                audit_passed=True,
                full_coverage=True,
                max_error=0.0,
                rms_error=0.0,
                normal_diagnostics_performed=False,
            )

        with patch.object(mdz, '_run', side_effect=PortfolioAuthor()), patch.object(
            pipeline, '_metadata', return_value={'kind': 'fixed-topology-mesh'}
        ), patch.object(pipeline, '_audit', side_effect=marginal_witness) as audit:
            blob, row = pipeline.encode_candidate(
                self.X,
                self.clock,
                self.faces,
                0.005,
                binary=self.binary,
                native_witness=bytes(8),
                normal_diagnostics=False,
                max_work_bytes=requested,
            )
        audit.assert_called_once()
        self.assertEqual(blob, bytes(8))
        self.assertEqual(row['selected_label'], 'native-witness')
        self.assertEqual(row['execution_counters']['cache_reservation_fallbacks'], 0)

    def test_public_execution_switches_are_strict_bools_before_author_work(self):
        for module, profile in (
            (mdz, 'adp-full'),
            (model, 'lattice'),
            (ordered, 'morton'),
            (combined, 'morton-lattice'),
        ):
            for value in (0, 1, None, 'false', np.bool_(True)):
                with self.subTest(module=module.__name__, value=value), patch.object(
                    mdz, '_run', side_effect=AssertionError('must not launch')
                ):
                    with self.assertRaisesRegex(ValueError, 'normal_diagnostics'):
                        module.encode_candidate(
                            self.X,
                            self.clock,
                            self.faces,
                            0.005,
                            binary=self.binary,
                            profile=profile,
                            normal_diagnostics=value,
                        )
        for key in ('normal_diagnostics', 'reuse_work', 'prune_dominated'):
            with patch.object(mdz, '_run', side_effect=AssertionError('must not launch')):
                with self.assertRaisesRegex(ValueError, key):
                    pipeline.encode_candidate(
                        self.X, self.clock, self.faces, 0.005, binary=self.binary, **{key: 1}
                    )


if __name__ == '__main__':
    unittest.main()
