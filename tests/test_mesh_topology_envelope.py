"""Final public mesh topology identity, static dispatch and byte accounting."""

import copy
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from trajectory_codec import container
from trajectory_codec.mesh import mesh_identity, mesh_topology_envelope as codec
from trajectory_common.archive_registry import decoder_route, MESH_TOPOLOGY_INNER_KINDS


def inner_packet(kind='fixed-topology-mesh', dtype='<f4', compression='none', **extra):
    return container.pack(
        dict(payload=np.arange(12, dtype=np.uint8)),
        dict(schema=1, kind=kind, shape=[4, 3, 3], dtype=dtype, full_coverage=True, **extra),
        compression=compression,
    )


class MeshTopologyEnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.faces = np.array([[0, 1, 2], [0, 2, 3]], dtype='<i4')
        self.positions = np.arange(36, dtype=np.float32).reshape(4, 3, 3)
        self.times = np.array([-0.0, 0.4, 2.0], dtype='<f8')
        self.inner = inner_packet()

    def record(self, dtype='<f4', triangles=None):
        return SimpleNamespace(
            positions=self.positions.astype(dtype),
            times=self.times,
            triangles=self.faces.astype('<u4') if triangles is None else triangles,
            metadata={},
        )

    def decoded(self, blob, record=None, **options):
        with mock.patch.object(
            codec, '_decode_inner', return_value=(record or self.record(), {}, (4, 3, 3))
        ):
            return codec.decode_archive(blob, **options)

    def repack(self, blob, change):
        arrays, metadata = container.unpack(blob)
        arrays = dict(arrays)
        metadata = copy.deepcopy(metadata)
        change(arrays, metadata)
        return container.pack(arrays, metadata, compression='none')

    def test_signed_unsigned_widths_and_endianness_restore_exact_source(self):
        for dtype in ('|i1', '|u1', '<i2', '<u2', '<i4', '<i8', '<u8', '>i4'):
            with self.subTest(dtype=dtype):
                faces = self.faces.astype(dtype)
                blob = codec.wrap(self.inner, faces)
                result = self.decoded(blob)
                self.assertEqual(result.triangles.dtype.str, faces.dtype.str)
                self.assertEqual(result.triangles.tobytes(), faces.tobytes())
                self.assertEqual(container.unpack(blob)[0]['inner'].tobytes(), self.inner)
                self.assertGreater(len(blob), len(self.inner))

    def test_float64_native_mesh_identity_is_supported(self):
        blob = codec.wrap(inner_packet(dtype='<f8'), self.faces)
        result = self.decoded(blob, self.record(dtype='<f8'))
        self.assertEqual(result.positions.dtype, np.dtype('<f8'))

    def test_canonical_and_already_exact_hevc_fast_paths_have_zero_overhead(self):
        self.assertIs(codec.wrap(self.inner, self.faces.astype('<u4')), self.inner)
        for kind in codec.EXACT_DTYPE_KINDS:
            inner = inner_packet(kind, triangles_dtype=self.faces.dtype.str)
            self.assertIs(codec.wrap(inner, self.faces), inner)

    def test_existing_new_and_legacy_matching_transports_are_idempotent(self):
        from trajectory_codec.mesh import mesh_dtype_envelope

        blob = codec.wrap(self.inner, self.faces)
        self.assertIs(codec.wrap(blob, self.faces), blob)
        legacy = mesh_dtype_envelope.wrap(
            inner_packet(mesh_dtype_envelope.INNER_KINDS[0]), self.faces
        )
        self.assertIs(codec.wrap(legacy, self.faces), legacy)
        with self.assertRaisesRegex(ValueError, 'different original'):
            codec.wrap(blob, self.faces.astype('<i8'))
        changed = self.faces.copy()
        changed[1] = [1, 2, 3]
        with self.assertRaisesRegex(ValueError, 'different original'):
            codec.wrap(blob, changed)

    def test_every_inner_route_is_fixed_mesh_and_family_derived_only_from_inner_kind(self):
        self.assertIs(codec.INNER_KINDS, MESH_TOPOLOGY_INNER_KINDS)
        for kind in codec.INNER_KINDS:
            with self.subTest(kind=kind):
                blob = codec.wrap(inner_packet(kind, compression='zstd'), self.faces)
                metadata = container.packet_info(blob)['metadata']
                metadata.update(module='os.system', binary='/untrusted')
                route = decoder_route(metadata)
                self.assertEqual(route.module, 'trajectory_codec.mesh.mesh_topology_envelope')
                self.assertEqual(route.family, decoder_route(dict(kind=kind)).family)
                self.assertEqual(route.record_scope, 'mesh')
                with self.assertRaises(ValueError):
                    decoder_route(metadata, scope='mesh-sequence-block')
        for kind in ('observed-native', 'observed-author-reference', codec.KIND, 'unknown'):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                codec.wrap(inner_packet(kind), self.faces)

    def test_missing_author_dependency_fails_before_import(self):
        blob = codec.wrap(inner_packet('mdz-mesh-reference'), self.faces)
        with mock.patch.object(codec.importlib, 'import_module') as imported:
            with self.assertRaisesRegex(ValueError, 'MDZ'):
                codec.decode_archive(blob)
            imported.assert_not_called()

    def test_common_authored_envelope_routes_trusted_caller_binary_for_each_family(self):
        from trajectory_agent import archive

        for kind in codec.INNER_KINDS:
            inner_route = decoder_route(dict(kind=kind))
            if inner_route.family is None:
                continue
            with self.subTest(kind=kind):
                inner = inner_packet(kind)
                blob = codec.wrap(inner, self.faces)
                target = inner_route.module + '.' + inner_route.entrypoint
                with mock.patch(target, return_value=self.record()) as decoded:
                    record = archive.decode_archive(
                        blob,
                        decoder_binaries={inner_route.family: '/trusted/' + inner_route.family},
                    )
                self.assertEqual(decoded.call_args.args[0], inner)
                self.assertEqual(
                    decoded.call_args.kwargs['binary'], '/trusted/' + inner_route.family
                )
                self.assertEqual(record.triangles.dtype.str, self.faces.dtype.str)
                with mock.patch.object(archive.importlib, 'import_module') as imported:
                    with self.assertRaisesRegex(ValueError, inner_route.family):
                        archive.decode_archive(blob)
                    imported.assert_not_called()

    def test_public_decoder_scope_cannot_be_widened_by_an_envelope(self):
        blob = codec.wrap(inner_packet('mdz-mesh-reference'), self.faces)
        with self.assertRaisesRegex(ValueError, 'public decoder scope'):
            self.decoded(blob, allowed_inner_kinds=('fixed-topology-mesh',))
        with self.assertRaises(ValueError):
            self.decoded(blob, allowed_inner_kinds=('observed-native',))

    def test_malformed_identity_hash_shape_fields_and_hidden_nesting_reject(self):
        blob = codec.wrap(self.inner, self.faces)
        changes = (
            lambda a, m: m.update(inner_kind='observed-native'),
            lambda a, m: m.update(shape=[5, 3, 3]),
            lambda a, m: m.update(inner_sha256='0' * 64),
            lambda a, m: m.update(topology_sha256='0' * 64),
            lambda a, m: m.update(original_topology_dtype='<f4'),
            lambda a, m: m.update(topology_shape=[16385, 3]),
            lambda a, m: m.update(module='os.system'),
            lambda a, m: a.update(extra=np.ones(1, np.uint8)),
        )
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.decoded(self.repack(blob, change))
        arrays, metadata = container.unpack(blob)
        nested = container.pack(
            dict(inner=np.frombuffer(blob, np.uint8)), metadata, compression='none'
        )
        with self.assertRaises(ValueError):
            self.decoded(nested)

    def test_integer_overflow_and_original_topology_hash_are_checked(self):
        blob = codec.wrap(self.inner, self.faces.astype('|i1'))
        changed = np.array([[0, 1, 2], [1, 2, 3]], '<u4')
        with self.assertRaisesRegex(ValueError, 'topology bytes'):
            self.decoded(blob, self.record(triangles=changed))
        # Invalid decoded vertex indices fail before any narrowing cast.
        changed[0, 0] = 200
        with self.assertRaisesRegex(ValueError, 'distinct original'):
            self.decoded(blob, self.record(triangles=changed))

    def test_frame_and_work_limits_precede_inner_decode(self):
        blob = codec.wrap(self.inner, self.faces)
        for broken in (blob[:-1], b'bad', blob + b'undeclared'):
            with self.subTest(blob=broken[:12]), self.assertRaises(ValueError):
                self.decoded(broken)
        with self.assertRaises(MemoryError):
            self.decoded(blob, max_work_bytes=1 << 20)
        for value in (True, 0, 9):
            with self.subTest(threads=value), self.assertRaises(ValueError):
                self.decoded(blob, threads=value)
        author = codec.wrap(inner_packet('mdz-mesh-reference'), self.faces)
        with self.assertRaisesRegex(ValueError, 'requires one'):
            codec.decode_archive(author, threads=2)

    def test_oversized_neutral_descriptors_reject_before_inner_allocation(self):
        blob = codec.wrap(self.inner, self.faces)
        for key, value in (('shape', [2**32, 4096, 3]), ('topology_shape', [1 << 50, 3])):
            forged = self.repack(blob, lambda a, m: m.update({key: value}))
            with self.subTest(key=key), mock.patch.object(codec, '_decode_inner') as decoded:
                with self.assertRaises(MemoryError):
                    codec.decode_archive(forged)
                decoded.assert_not_called()
        self.assertEqual(mesh_identity.work_bytes(9 << 30), 9 << 30)
        with self.assertRaises(ValueError):
            mesh_identity.work_bytes(2**63)

    def test_structural_audit_preserves_typed_source_clock_and_all_observations(self):
        record = self.record(triangles=self.faces.copy())
        result = mesh_identity.audit_record(self.positions, self.times, self.faces, 0.001, record)
        self.assertTrue(result['audit_passed'])
        record.triangles = self.faces.astype('<u4')
        with self.assertRaisesRegex(ValueError, 'topology dtype'):
            mesh_identity.audit_record(self.positions, self.times, self.faces, 0.001, record)
        record.triangles = self.faces.copy()
        record.times = self.times.copy()
        record.times[0] = 0.0
        with self.assertRaisesRegex(ValueError, 'exact clock'):
            mesh_identity.audit_record(self.positions, self.times, self.faces, 0.001, record)
        record.times = self.times
        record.positions = self.positions.copy()
        record.positions[-1, -1, 0] += 1
        with self.assertRaises(mesh_identity.MeshSourceError):
            mesh_identity.audit_record(self.positions, self.times, self.faces, 0.001, record)

    def test_source_hash_includes_face_dtype_and_capture_is_exact_frozen_copy(self):
        unsigned = self.faces.astype('<u4')
        self.assertEqual(unsigned.tobytes(), self.faces.tobytes())
        self.assertNotEqual(
            mesh_identity.source_identity(self.positions, self.times, unsigned),
            mesh_identity.source_identity(self.positions, self.times, self.faces),
        )
        frozen = mesh_identity.capture_faces(self.faces, 4)
        self.assertEqual(frozen.dtype, self.faces.dtype)
        self.assertFalse(frozen.flags.writeable)
        self.assertFalse(np.shares_memory(frozen, self.faces))

    def test_audit_counters_record_attempts_before_failed_position_acceptance(self):
        record = self.record(triangles=self.faces.copy())
        counters = []
        mesh_identity.audit_record(
            self.positions,
            self.times,
            self.faces,
            0.001,
            record,
            normal_diagnostics=True,
            audit_counter=counters.append,
        )
        self.assertEqual(counters, ['source_position_audits', 'normal_diagnostic_audits'])
        counters.clear()
        record.positions[0, 0, 0] += 1
        with self.assertRaises(mesh_identity.MeshSourceError):
            mesh_identity.audit_record(
                self.positions,
                self.times,
                self.faces,
                0.001,
                record,
                normal_diagnostics=True,
                audit_counter=counters.append,
            )
        self.assertEqual(counters, ['source_position_audits'])
        with self.assertRaisesRegex(ValueError, 'callable'):
            mesh_identity.audit_record(
                self.positions, self.times, self.faces, 0.001, record, audit_counter=1
            )
        with mock.patch.object(codec, 'decode_mesh') as decoded:
            with self.assertRaisesRegex(ValueError, 'callable'):
                mesh_identity.finalize(
                    self.inner, self.positions, self.times, self.faces, 0.001, audit_counter=1
                )
            decoded.assert_not_called()

    def test_real_native_public_pair_and_finalizer_count_full_transport(self):
        from trajectory_agent import archive, mesh
        from trajectory_codec.mesh import mesh_archive, mesh_graph

        for method in ('raw-zstd', 'mesh-graph'):
            for dtype in ('<i4', '>i4', '<u4'):
                with self.subTest(method=method, dtype=dtype):
                    faces = self.faces.astype(dtype)
                    blob, metrics = mesh.encode_candidate(
                        self.positions, self.times, faces, 0.01, method
                    )
                    restored = mesh_archive.unpack_mesh(blob)
                    mesh_identity.audit_record(self.positions, self.times, faces, 0.01, restored)
                    common = archive.decode_archive(blob)
                    self.assertEqual(common.triangles.tobytes(), faces.tobytes())
                    self.assertEqual(metrics['complete_bytes'], len(blob))
                    counters = []
                    final, accepted = mesh_identity.finalize(
                        blob, self.positions, self.times, faces, 0.01, audit_counter=counters.append
                    )
                    self.assertIs(final, blob)
                    self.assertEqual(accepted['complete_bytes'], len(blob))
                    self.assertEqual(counters, ['source_position_audits'])
                    if method == 'mesh-graph':
                        self.assertEqual(
                            mesh_graph.decode(blob).triangles.dtype.str, faces.dtype.str
                        )

    def test_real_grouped_temporal_public_pair_retains_original_dtype(self):
        from trajectory_agent import archive
        from trajectory_codec.native import shared_temporal

        field, _ = shared_temporal.encode_independent(
            self.positions, self.times, 0.01, method='greedy-mixed', group_size=2
        )
        for dtype in ('<i4', '>i4', '<u4'):
            with self.subTest(dtype=dtype):
                faces = self.faces.astype(dtype)
                blob = shared_temporal.pack_mesh(field, faces)
                for restored in (shared_temporal.decode_mesh(blob), archive.decode_archive(blob)):
                    mesh_identity.audit_record(self.positions, self.times, faces, 0.01, restored)

    def test_native_pack_preserves_preexisting_8193_vertex_scope_and_explicit_threads(self):
        from trajectory_codec import api
        from trajectory_codec.mesh import mesh_archive

        source = np.arange(8193 * 3, dtype=np.float32).reshape(8193, 1, 3)
        clock = np.array([-0.0], dtype='<f8')
        faces = np.array([[0, 1, 8192]], '<i4')
        packets = [
            api.encode(source[first : first + 4096], clock, epsilon=0.01, method='raw-zstd')
            for first in range(0, len(source), 4096)
        ]
        native = mesh_archive.native_archive(
            packets, source.shape, source.dtype.str, batch_tracks=4096
        )
        blob = mesh_archive.pack_mesh(native, faces)
        with mock.patch.object(api, 'decode', wraps=api.decode) as decoded:
            record = mesh_archive.unpack_mesh(blob, threads=2)
        self.assertEqual(decoded.call_count, 3)
        self.assertTrue(all(call.kwargs['threads'] == 2 for call in decoded.call_args_list))
        self.assertEqual(record.triangles.dtype.str, faces.dtype.str)
        self.assertEqual(record.triangles.tobytes(), faces.tobytes())
        np.testing.assert_array_equal(record.positions, source)
        mesh_identity.audit_record(source, clock, faces, 0.01, record)

    def test_graph_preserves_preexisting_16385_face_scope(self):
        from trajectory_codec.mesh import mesh_graph

        source = self.positions[:, :1].copy()
        clock = self.times[:1].copy()
        faces = np.tile(np.array([[0, 1, 2]], '<i4'), (16385, 1))
        blob = mesh_graph.encode(source, clock, faces, 0.01, temporal_orders=(1,))
        record = mesh_graph.decode(blob)
        self.assertEqual(record.triangles.dtype.str, faces.dtype.str)
        self.assertEqual(record.triangles.tobytes(), faces.tobytes())
        mesh_identity.audit_record(source, clock, faces, 0.01, record)
        # The graph engine continues to enforce its own narrower face scope.
        with self.assertRaises(ValueError):
            mesh_graph.encode(
                source, clock, np.tile(faces[:1], (mesh_graph.MAX_FACES + 1, 1)), 0.01
            )


if __name__ == '__main__':
    unittest.main()
