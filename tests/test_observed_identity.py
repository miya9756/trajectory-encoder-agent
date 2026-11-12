"""Exact optional row/label identity without changing legacy native packets."""

import unittest
import numpy as np
from trajectory_agent.archive import decode_archive
from trajectory_codec import api, container, observed_archive
from trajectory_codec.mesh import mesh_archive


class ObservedIdentityContracts(unittest.TestCase):
    def setUp(self):
        self.clock = np.array([-0.0, 0.1, 0.4, 1.2, 2.0], np.float64)
        self.x = np.arange(6 * 5 * 3, dtype=np.float32).reshape(6, 5, 3) / 20
        self.mask = np.array(
            [
                [0, 0, 1, 1, 1],
                [1, 1, 1, 0, 0],
                [1, 0, 1, 0, 1],
                [0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [1, 1, 1, 1, 1],
            ],
            bool,
        )
        self.x[~self.mask] = np.nan
        self.ids = np.array([2**63 + 5, 2**63 + 1, 3, 9, 7, 1], np.uint64)
        self.labels = np.array([-1, 2, 2, 4, 5, 6], np.int16)

    def encode(self, ids=None, labels=None):
        return observed_archive.encode_candidate(
            self.x,
            self.clock,
            self.mask,
            0.01,
            method='raw',
            track_ids=self.ids if ids is None else ids,
            organ_labels=labels,
            batch_tracks=2,
        )[0]

    def test_unsigned_64_ids_signed_labels_and_clock_bits_preserved(self):
        blob = self.encode(labels=self.labels)
        r = decode_archive(blob)
        self.assertEqual(r.track_ids.dtype, self.ids.dtype)
        self.assertEqual(r.track_ids.tobytes(), self.ids.tobytes())
        self.assertEqual(r.organ_labels.dtype, self.labels.dtype)
        self.assertEqual(r.organ_labels.tobytes(), self.labels.tobytes())
        self.assertEqual(r.times.tobytes(), self.clock.tobytes())
        self.assertEqual(r.valid.tobytes(), self.mask.tobytes())
        self.assertTrue(np.isnan(r.positions[~self.mask]).all())
        np.testing.assert_array_equal(r.positions[self.mask], self.x[self.mask])

    def test_absent_labels_remain_absent_and_all_invisible_rows_retained(self):
        r = decode_archive(self.encode())
        self.assertIsNone(r.organ_labels)
        self.assertEqual(r.positions.shape, self.x.shape)
        self.assertFalse(r.valid[3].any())
        self.assertTrue(np.isnan(r.positions[3]).all())

    def test_non_native_endian_identity_rejected_before_serialization(self):
        with self.assertRaisesRegex(ValueError, 'native-endian'):
            self.encode(np.arange(6, dtype=np.dtype('i8').newbyteorder('S')))
        with self.assertRaisesRegex(ValueError, 'native-endian'):
            self.encode(labels=np.arange(6, dtype=np.dtype('u2').newbyteorder('S')))

    def test_legacy_u32_archive_matches_original_serialization(self):
        ids = np.arange(6, dtype=np.uint32)
        labels = np.arange(6, dtype=np.uint32)
        packets = [
            api.encode(
                self.x[first : first + 2],
                self.clock,
                self.mask[first : first + 2],
                0.01,
                method='raw',
            )
            for first in range(0, 6, 2)
        ]
        native = mesh_archive.native_archive(packets, self.x.shape, self.x.dtype, 2)
        identity = container.pack(
            dict(track_ids=ids, organ_labels=labels),
            dict(schema=1, kind='original-row-and-organ-identity'),
            compression='zstd',
        )
        legacy = container.pack(
            dict(
                trajectories=np.frombuffer(native, np.uint8),
                identity=np.frombuffer(identity, np.uint8),
            ),
            dict(
                schema=1,
                kind='observed-native',
                shape=list(self.x.shape),
                dtype=self.x.dtype.str,
                full_coverage=True,
            ),
            compression='none',
        )
        self.assertEqual(self.encode(ids, labels), legacy)

    def test_duplicate_float_and_boolean_ids_are_rejected(self):
        for ids in (np.zeros(6, np.int64), np.arange(6, dtype=np.float64), np.zeros(6, bool)):
            with self.subTest(dtype=ids.dtype), self.assertRaises(ValueError):
                self.encode(ids)
        with self.assertRaises(ValueError):
            self.encode(labels=np.zeros(6, np.float32))

    def test_declared_identity_schema_must_match_nested_packet(self):
        blob = self.encode()
        arrays, meta = container.unpack(blob, max_bytes=1 << 20)
        for bad in (1, True, 3):
            changed = dict(meta, identity_schema=bad)
            forged = container.pack(arrays, changed, compression='none')
            with self.subTest(schema=bad), self.assertRaises(ValueError):
                decode_archive(forged)

    def test_missing_label_descriptor_cannot_be_declared_present(self):
        arrays, meta = container.unpack(self.encode(), max_bytes=1 << 20)
        identity, _ = container.unpack(arrays['identity'].tobytes(), max_bytes=1 << 20)
        wrong = container.pack(
            identity,
            dict(schema=2, kind='original-observed-row-identity', organ_labels_present=True),
            compression='zstd',
        )
        arrays['identity'] = np.frombuffer(wrong, np.uint8)
        with self.assertRaises(ValueError):
            decode_archive(container.pack(arrays, meta, compression='none'))


if __name__ == '__main__':
    unittest.main()
