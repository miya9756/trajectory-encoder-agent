"""Lossless original topology dtype around an unchanged fixed MDZ packet."""

import copy
import hashlib
import math
import unittest
from unittest import mock

import numpy as np
from trajectory_codec import container
from trajectory_codec.mesh import mesh_dtype_envelope as codec
from trajectory_codec.mesh.mesh_archive import MeshRecord
from trajectory_common.archive_registry import decoder_route


def inner_packet(kind=codec.INNER_KINDS[0], vertices=4):
    return container.pack(
        dict(payload=np.arange(12, dtype=np.uint8)),
        dict(schema=1, kind=kind, shape=[vertices, 3, 3], dtype='<f4', full_coverage=True),
        compression='none',
    )


class MeshDtypeEnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        self.inner = inner_packet()
        self.positions = np.arange(36, dtype=np.float32).reshape(4, 3, 3)
        self.times = np.array([-0.0, 0.4, 2.0], np.float64)

    def record(self, faces=None):
        return MeshRecord(
            self.positions,
            self.times,
            self.faces.astype('<u4') if faces is None else faces,
            dict(kind=codec.INNER_KINDS[0]),
        )

    def decode(self, blob, record=None, **kwargs):
        with mock.patch(
            'trajectory_codec.author.reference_mdz_pipeline.decode_archive',
            return_value=record or self.record(),
        ) as decode:
            result = codec.decode_archive(blob, binary='/trusted/mdz', **kwargs)
        self.assertEqual(decode.call_args.kwargs['binary'], '/trusted/mdz')
        return result, decode

    def repack(self, blob, change):
        arrays, meta = container.unpack(blob)
        meta = copy.deepcopy(meta)
        arrays = dict(arrays)
        change(arrays, meta)
        return container.pack(arrays, meta, compression='none')

    def test_i4_i8_and_non_native_endian_restore_original_bytes_with_same_positions(self):
        for dtype in ('<i4', '<i8', '>i4', '|u1'):
            with self.subTest(dtype=dtype):
                faces = self.faces.astype(dtype)
                blob = codec.wrap(self.inner, faces)
                arrays, meta = container.unpack(blob)
                self.assertEqual(meta['kind'], codec.KIND)
                self.assertEqual(arrays['inner'].tobytes(), self.inner)
                self.assertGreater(len(blob), len(self.inner))
                self.assertEqual(
                    meta['topology_sha256'], hashlib.sha256(faces.tobytes()).hexdigest()
                )
                result, decode = self.decode(blob)
                self.assertEqual(decode.call_args.args[0], self.inner)
                self.assertIs(result.positions, self.positions)
                self.assertIs(result.times, self.times)
                self.assertEqual(result.triangles.dtype, faces.dtype)
                self.assertEqual(result.triangles.tobytes(), faces.tobytes())

    def test_canonical_u4_is_the_identical_inner_packet_without_overhead(self):
        self.assertIs(codec.wrap(self.inner, self.faces.astype('<u4')), self.inner)
        for kind in (
            'observed-mdz-spatial-reference',
            codec.KIND,
            'fixed-topology-mesh',
            'hevc-mesh-v1',
        ):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                codec.wrap(inner_packet(kind), self.faces.astype('<u4'))

    def test_only_four_fixed_mdz_mesh_kinds_can_wrap_and_dispatch(self):
        for kind in codec.INNER_KINDS:
            with self.subTest(kind=kind):
                inner = inner_packet(kind)
                wrapped = codec.wrap(inner, self.faces)
                _, meta = container.unpack(wrapped)
                self.assertEqual(meta['inner_kind'], kind)
                _, called = self.decode(wrapped)
                self.assertEqual(called.call_args.args[0], inner)
        route = decoder_route(dict(kind=codec.KIND, module='os.system', binary='/untrusted'))
        self.assertEqual(
            (route.module, route.family, route.record_scope),
            ('trajectory_codec.mesh.mesh_dtype_envelope', 'mdz', 'mesh'),
        )
        for scope in ('mdz-portfolio', 'mesh-sequence-block'):
            with self.subTest(scope=scope), self.assertRaises(ValueError):
                decoder_route(dict(kind=codec.KIND), scope=scope)

    def test_sourcefree_common_route_uses_only_trusted_caller_dependency(self):
        from trajectory_agent import archive

        blob = codec.wrap(self.inner, self.faces)
        with mock.patch(
            'trajectory_codec.author.reference_mdz_pipeline.decode_archive',
            return_value=self.record(),
        ) as decoded, mock.patch.object(
            codec, 'wrap', side_effect=AssertionError('source arrays unavailable')
        ):
            result = archive.decode_archive(blob, decoder_binaries={'mdz': '/trusted/mdz'})
        self.assertEqual(decoded.call_args.kwargs['binary'], '/trusted/mdz')
        self.assertEqual(result.triangles.tobytes(), self.faces.tobytes())
        with mock.patch.object(archive.importlib, 'import_module') as imported:
            with self.assertRaisesRegex(ValueError, 'mdz'):
                archive.decode_archive(blob)
            imported.assert_not_called()

    def test_invalid_source_faces_and_signed_overflow_never_wrap(self):
        for faces in (
            np.array([[-1, 1, 2]], np.int32),
            np.array([[0, 0, 1]], np.int64),
            np.array([[0, 1, 4]], np.uint64),
            np.ones((2, 3), bool),
            self.faces.astype(float),
        ):
            with self.subTest(faces=faces), self.assertRaises(ValueError):
                codec.wrap(self.inner, faces)
        inner = inner_packet(vertices=300)
        source = np.array([[0, 1, 2]], np.int8)
        blob = codec.wrap(inner, source)
        record = MeshRecord(
            np.zeros((300, 3, 3), np.float32),
            self.times,
            np.array([[200, 201, 202]], np.uint32),
            {},
        )
        with self.assertRaisesRegex(ValueError, 'cannot represent'):
            self.decode(blob, record)

    def test_nested_wrappers_unknown_routes_and_declared_identity_changes_reject(self):
        blob = codec.wrap(self.inner, self.faces)
        with self.assertRaises(ValueError):
            codec.wrap(blob, self.faces)
        for change in (
            lambda a, m: m.update(inner_kind='observed-native'),
            lambda a, m: m.update(shape=[5, 3, 3]),
            lambda a, m: m.update(inner_sha256='0' * 64),
            lambda a, m: m.update(topology_sha256='0' * 64),
            lambda a, m: m.update(original_topology_dtype='<f4'),
            lambda a, m: m.update(topology_shape=[16385, 3]),
            lambda a, m: m.update(module='os.system'),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.decode(self.repack(blob, change))

    def test_truncated_compressed_oversized_or_undescribed_payloads_reject_before_decode(self):
        blob = codec.wrap(self.inner, self.faces)
        arrays, meta = container.unpack(blob)
        bads = (blob[:-1], blob + b'x', container.pack(arrays, meta, compression='zstd'))
        with mock.patch(
            'trajectory_codec.author.reference_mdz_pipeline.decode_archive',
            side_effect=AssertionError('unexpected inner decode'),
        ):
            for bad in bads:
                with self.subTest(size=len(bad)), self.assertRaises(ValueError):
                    codec.decode_archive(bad, binary='/trusted/mdz')
        with self.assertRaises(MemoryError):
            codec.wrap(self.inner, self.faces, max_work_bytes=1 << 20)
        with self.assertRaises(MemoryError):
            self.decode(blob, max_work_bytes=1 << 20)

    def test_decoder_cannot_erase_mesh_shape_or_clock_and_audits_final_topology(self):
        blob = codec.wrap(self.inner, self.faces)
        for rec in (
            MeshRecord(self.positions.astype(np.float64), self.times, self.faces.astype('<u4'), {}),
            MeshRecord(self.positions, self.times[::-1], self.faces.astype('<u4'), {}),
            MeshRecord(self.positions, self.times, np.array([[0, 1, 2]], np.uint32), {}),
            MeshRecord(self.positions, self.times, np.array([[0, 1, 3], [0, 2, 3]], np.uint32), {}),
        ):
            with self.subTest(record=rec), self.assertRaises(ValueError):
                self.decode(blob, rec)
        for wall in (True, 0, math.inf, math.nan):
            with self.subTest(wall=wall), self.assertRaises(ValueError):
                self.decode(blob, wall_seconds=wall)
        with mock.patch(
            'trajectory_codec.mesh.mesh_dtype_envelope.time.monotonic', side_effect=[0.0, 0.0, 2.0]
        ):
            with self.assertRaises(TimeoutError):
                self.decode(blob, wall_seconds=1.0)


if __name__ == '__main__':
    unittest.main()
