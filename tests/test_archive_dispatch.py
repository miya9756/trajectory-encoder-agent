"""Common source-free decoding, explicit dispatch and observed framing contracts."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from trajectory_agent import archive
from trajectory_codec import api, container, observed_archive
from trajectory_codec.mesh import mesh_archive


class ArchiveDispatchContracts(unittest.TestCase):
    def setUp(self):
        self.clock = np.array([0.0, 0.1, 0.3, 0.8, 1.0], np.float64)
        self.X = (np.arange(6 * 5 * 3).reshape(6, 5, 3) / 20).astype(np.float32)
        self.mask = np.ones((6, 5), bool)
        self.mask[2:4, :2] = False
        self.mask[4, 2:4] = False
        self.ids = np.array([40, 3, 17, 2, 90, 8], np.uint32)
        self.labels = np.array([1, 1, 2, 2, 3, 3], np.uint32)

    def packet(self):
        return api.encode(self.X, self.clock, self.mask, 0.01, method='raw')

    def observed(self):
        return observed_archive.encode_candidate(
            self.X,
            self.clock,
            self.mask,
            0.01,
            method='raw',
            track_ids=self.ids,
            organ_labels=self.labels,
            batch_tracks=2,
        )

    def test_native_packet_keeps_original_record_and_does_not_invent_global_ids(self):
        blob = self.packet()
        original = api.decode(blob)
        restored = archive.decode_archive(blob)
        np.testing.assert_array_equal(restored.positions[self.mask], self.X[self.mask])
        np.testing.assert_array_equal(restored.times, self.clock)
        np.testing.assert_array_equal(restored.valid, self.mask)
        self.assertTrue(np.isnan(restored.positions[~self.mask]).all())
        self.assertEqual(type(restored), type(original))
        self.assertFalse(hasattr(restored, 'track_ids'))

    def test_typed_subset_coverage_fields_are_returned_without_normalization(self):
        record = api.TrajectoryRecord(
            self.X,
            self.clock,
            self.mask,
            {},
            retained_tracks=np.array([True, False, True, True, True, True]),
            source_valid=self.mask,
        )
        module = SimpleNamespace(decode=mock.Mock(return_value=record))
        blob = container.pack({}, dict(schema=1, method='coverage-subset'), compression='none')
        with mock.patch.object(archive.importlib, 'import_module', return_value=module):
            restored = archive.decode_archive(blob)
        self.assertIs(restored, record)
        self.assertIs(restored.retained_tracks, record.retained_tracks)
        self.assertIs(restored.source_valid, record.source_valid)

    def test_observed_native_preserves_births_gaps_original_ids_and_organs(self):
        blob, metrics = self.observed()
        restored = archive.decode_archive(blob)
        self.assertIsInstance(restored, observed_archive.ObservedRecord)
        self.assertEqual(metrics['complete_bytes'], len(blob))
        self.assertTrue(metrics['audit_passed'])
        np.testing.assert_array_equal(restored.positions[self.mask], self.X[self.mask])
        np.testing.assert_array_equal(restored.valid, self.mask)
        np.testing.assert_array_equal(restored.times, self.clock)
        np.testing.assert_array_equal(restored.track_ids, self.ids)
        np.testing.assert_array_equal(restored.organ_labels, self.labels)
        self.assertTrue(np.isnan(restored.positions[~self.mask]).all())

    def test_all_invisible_nonempty_fields_keep_clock_and_zero_rows_reject(self):
        blob, metrics = observed_archive.encode_candidate(
            self.X,
            self.clock,
            np.zeros_like(self.mask),
            0.01,
            method='raw',
            track_ids=self.ids,
            organ_labels=self.labels,
        )
        record = archive.decode_archive(blob)
        self.assertTrue(np.isnan(record.positions).all())
        self.assertFalse(record.valid.any())
        np.testing.assert_array_equal(record.times, self.clock)
        self.assertEqual(metrics['audit']['visible_samples'], 0)
        with self.assertRaises(ValueError):
            observed_archive.encode_candidate(
                self.X[:0],
                self.clock,
                self.mask[:0],
                0.01,
                method='raw',
                track_ids=self.ids[:0],
                organ_labels=self.labels[:0],
            )

    def test_fixed_mesh_keeps_original_topology_and_record_type(self):
        x = self.X[:3]
        packet = api.encode(x, self.clock, np.ones(x.shape[:2], bool), 0.01, method='raw')
        native = mesh_archive.native_archive([packet], x.shape, x.dtype, 128)
        faces = np.array([[0, 1, 2]], np.uint32)
        blob = mesh_archive.pack_mesh(native, faces)
        restored = archive.decode_archive(blob)
        self.assertIsInstance(restored, mesh_archive.MeshRecord)
        np.testing.assert_array_equal(restored.positions, x)
        np.testing.assert_array_equal(restored.times, self.clock)
        np.testing.assert_array_equal(restored.triangles, faces)

    def test_whitelisted_author_routes_only_use_caller_decoder_paths(self):
        cases = list(archive._AUTHOR_KINDS.items())
        cases += [
            ('observed-author-reference', ('trajectory_codec.author.reference_observed', 'hrtc'))
        ]
        for kind, (target, family) in cases:
            with self.subTest(kind=kind):
                meta = dict(schema=1, kind=kind, binary='/archive/cannot/choose/me')
                if kind == 'observed-author-reference':
                    meta['method'] = family
                blob = container.pack({}, meta, compression='none')
                record = object()
                module = SimpleNamespace(decode_archive=mock.Mock(return_value=record))
                with mock.patch.object(
                    archive.importlib, 'import_module', return_value=module
                ) as imported:
                    self.assertIs(
                        archive.decode_archive(
                            blob, decoder_binaries={family: Path('/installed/pinned')}
                        ),
                        record,
                    )
                imported.assert_called_once_with(target)
                args = module.decode_archive.call_args
                self.assertEqual(args.args, (blob,))
                self.assertEqual(args.kwargs['binary'], Path('/installed/pinned'))
                self.assertLess(args.kwargs['max_work_bytes'], archive.DEFAULT_WORK_BYTES)
                self.assertLessEqual(args.kwargs['wall_seconds'], 88)

    def test_grouped_temporal_routes_have_fixed_product_decoders_and_reserved_workspace(self):
        for kind, decoder_name in (
            ('grouped-temporal-field', 'decode'),
            ('grouped-temporal-mesh', 'decode_mesh'),
        ):
            with self.subTest(kind=kind):
                blob = container.pack(
                    {},
                    dict(schema=1, kind=kind, module='archive.cannot.choose.imports'),
                    compression='none',
                )
                record = object()
                module = SimpleNamespace(
                    decode=mock.Mock(return_value=record),
                    decode_mesh=mock.Mock(return_value=record),
                )
                with mock.patch.object(
                    archive.importlib, 'import_module', return_value=module
                ) as imported:
                    self.assertIs(archive.decode_archive(blob), record)
                imported.assert_called_once_with('trajectory_codec.native.shared_temporal')
                called = getattr(module, decoder_name)
                called.assert_called_once()
                self.assertEqual(called.call_args.args, (blob,))
                self.assertEqual(called.call_args.kwargs['threads'], 1)
                self.assertLess(
                    called.call_args.kwargs['max_work_bytes'], archive.DEFAULT_WORK_BYTES
                )
                getattr(
                    module, 'decode' if decoder_name == 'decode_mesh' else 'decode_mesh'
                ).assert_not_called()

    def test_unknown_kinds_missing_dependencies_invalid_options_and_checksum_fail_closed(self):
        unknown = container.pack(
            {},
            dict(schema=1, kind='arbitrary.module', module='os', executable='/bin/sh'),
            compression='none',
        )
        author = container.pack({}, dict(schema=1, kind='mdz-mesh-reference'), compression='none')
        observed_bad = container.pack(
            {},
            dict(schema=1, kind='observed-author-reference', method='os.system'),
            compression='none',
        )
        for blob in (
            unknown,
            author,
            observed_bad,
            b'TRCSTREAM1\nanything',
            b'MSEQ0001anything',
            b'BTRJ0001anything',
        ):
            with self.subTest(blob=blob[:20]), mock.patch.object(
                archive.importlib, 'import_module'
            ) as imported:
                with self.assertRaises(ValueError):
                    archive.decode_archive(blob)
                imported.assert_not_called()
        blob = self.packet()
        bad = bytearray(blob)
        bad[-1] ^= 1
        with mock.patch.object(archive.importlib, 'import_module') as imported:
            for options in (
                dict(threads=2),
                dict(threads=True),
                dict(max_work_bytes=512 << 20),
                dict(wall_seconds=0),
                dict(decoder_binaries={'untrusted': '/tmp/a'}),
            ):
                with self.assertRaises(ValueError):
                    archive.decode_archive(blob, **options)
            with self.assertRaises(ValueError):
                archive.decode_archive(bytes(bad))
            with self.assertRaises(MemoryError):
                archive.decode_archive(blob, max_work_bytes=1 << 20)
            imported.assert_not_called()

    def test_large_metadata_is_rejected_before_json_allocation(self):
        blob = container.pack(
            {}, dict(schema=1, kind='unknown', padding='x' * 600000), compression='none'
        )
        with mock.patch.object(archive.json, 'loads') as parsed:
            with self.assertRaises(MemoryError):
                archive.decode_archive(blob, max_work_bytes=1 << 20)
            parsed.assert_not_called()

    def test_one_wall_budget_and_envelope_copy_reservation_reach_inner_decoder(self):
        blob = container.pack({}, dict(schema=1, kind='mdz-mesh-reference'), compression='none')
        inner = SimpleNamespace(decode_archive=mock.Mock(return_value=object()))
        envelope = SimpleNamespace(
            unpack=mock.Mock(
                return_value=SimpleNamespace(inner=blob, metadata={}, workspace_bytes=8 << 20)
            ),
            is_envelope=lambda x: x.startswith(b'TRCENV01'),
        )

        def modules(name):
            return envelope if name == 'trajectory_codec.archive_envelope' else inner

        # Clock includes envelope/metadata work before the optional author call.
        with mock.patch.object(
            archive.importlib, 'import_module', side_effect=modules
        ), mock.patch.object(archive.time, 'monotonic', side_effect=[10.0, 12.0, 13.0, 14.0]):
            archive.decode_archive(
                b'TRCENV01opaque', decoder_binaries={'mdz': '/trusted'}, wall_seconds=9
            )
        self.assertEqual(inner.decode_archive.call_args.kwargs['wall_seconds'], 6.0)
        self.assertLess(inner.decode_archive.call_args.kwargs['max_work_bytes'], (256 - 8) << 20)
        envelope.unpack.assert_called_once_with(b'TRCENV01opaque', max_work_bytes=256 << 20)
        envelope.unpack.return_value.inner = b'TRCENV01recursive'
        with mock.patch.object(archive.importlib, 'import_module', return_value=envelope):
            with self.assertRaisesRegex(ValueError, 'Nested'):
                archive.decode_archive(b'TRCENV01opaque')

    def test_real_envelope_roundtrip_uses_the_same_source_free_record(self):
        from trajectory_codec import archive_envelope

        blob, _ = self.observed()
        wrapped = archive_envelope.compact(blob)
        restored = archive.decode_archive(wrapped)
        np.testing.assert_array_equal(restored.positions[self.mask], self.X[self.mask])
        np.testing.assert_array_equal(restored.valid, self.mask)
        np.testing.assert_array_equal(restored.track_ids, self.ids)
        np.testing.assert_array_equal(restored.organ_labels, self.labels)

    def test_observed_preflight_happens_before_finite_masks_and_rejects_coverage_controls(self):
        # A strided view represents an oversized caller-owned field cheaply;
        # rejection must precede api._inputs' dense validation mask allocation.
        oversized = np.lib.stride_tricks.as_strided(
            np.zeros(3, np.float32), shape=(1_048_577, 1, 3), strides=(0, 0, 4)
        )
        with mock.patch.object(api, '_inputs') as inputs:
            with self.assertRaises(ValueError):
                observed_archive.encode_candidate(
                    oversized,
                    self.clock,
                    self.mask,
                    0.01,
                    method='raw',
                    track_ids=self.ids,
                    organ_labels=self.labels,
                )
            with self.assertRaises(MemoryError):
                observed_archive.encode_candidate(
                    self.X,
                    self.clock,
                    self.mask,
                    0.01,
                    method='raw',
                    track_ids=self.ids,
                    organ_labels=self.labels,
                    max_work_bytes=1 << 20,
                )
            inputs.assert_not_called()
        for options in ({'drop_fraction': 0.1}, {'verify': False}):
            with self.assertRaises(ValueError):
                observed_archive.encode_candidate(
                    self.X,
                    self.clock,
                    self.mask,
                    0.01,
                    method='raw',
                    track_ids=self.ids,
                    organ_labels=self.labels,
                    options=options,
                )

    def test_product_benchmark_keeps_legacy_unwrapped_controls_by_delegation(self):
        from benchmarks import growfields_study

        definition = dict(profile='delta', options={})
        marker = object()
        with mock.patch.object(
            observed_archive, 'encode_candidate', return_value=marker
        ) as encoded:
            self.assertIs(
                growfields_study.encode_native(
                    definition, self.X, self.clock, self.mask, self.ids, self.labels, 0.5
                ),
                marker,
            )
        self.assertEqual(
            encoded.call_args.kwargs,
            dict(
                method='delta',
                options={},
                track_ids=self.ids,
                organ_labels=self.labels,
                batch_tracks=128,
                max_work_bytes=256 << 20,
            ),
        )
        with mock.patch.object(observed_archive, 'decode_archive', return_value=marker) as decoded:
            self.assertIs(growfields_study.decode_native(b'archive'), marker)
        decoded.assert_called_once_with(b'archive', max_work_bytes=256 << 20)


if __name__ == '__main__':
    unittest.main()
