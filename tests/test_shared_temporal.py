"""Shared temporal partition, byte objective and source-free format contracts."""

from __future__ import annotations

import json
import hashlib
import unittest
from unittest import mock
import zlib

import numpy as np

from trajectory_codec import api, container
from trajectory_codec.native import shared_temporal as shared


def fixture(dtype=np.float32, tracks=5, frames=17):
    clock = np.cumsum(np.linspace(0.02, 0.06, frames)).astype(np.float64)
    u = (clock - clock[0]) / (clock[-1] - clock[0])
    source = np.empty((tracks, frames, 3), dtype)
    for track in range(tracks):
        source[track, :, 0] = track * 0.2 + u + 0.12 * np.maximum(0.0, u - 0.43)
        source[track, :, 1] = (track + 1) * 0.03 + 0.4 * u * u
        source[track, :, 2] = 0.1 * track + 0.02 * np.sin(u * 8)
    return source, clock


class SharedTemporalContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.times = fixture()
        cls.epsilon = 0.008
        cls.additive, cls.additive_stats = shared.encode(
            cls.X, cls.times, cls.epsilon, policy='additive', group_size=3
        )
        cls.entropy, cls.entropy_stats = shared.encode(
            cls.X, cls.times, cls.epsilon, policy='entropy', group_size=3
        )

    def test_all_original_positions_clock_dtype_and_partial_group(self):
        for packet in (self.additive, self.entropy):
            record = shared.decode(packet)
            self.assertEqual(record.positions.shape, self.X.shape)
            self.assertEqual(record.positions.dtype, self.X.dtype)
            np.testing.assert_array_equal(record.times, self.times)
            self.assertTrue(np.all(record.valid))
            self.assertTrue(
                api.audit(self.X, record.positions, record.valid, self.epsilon)['passed']
            )

    def test_complete_entropy_objective_retains_exact_additive_witness(self):
        stats = self.entropy_stats
        self.assertEqual(stats['additive_complete_bytes'], len(self.additive))
        self.assertEqual(stats['additive_field_sha256'], hashlib.sha256(self.additive).hexdigest())
        self.assertEqual(stats['field_sha256'], hashlib.sha256(self.entropy).hexdigest())
        self.assertLessEqual(len(self.entropy), len(self.additive))
        for row in stats['groups']:
            self.assertLessEqual(row['complete_bytes'], row['seed_complete_bytes'])
            self.assertEqual(
                row['complete_bytes'], min(c['complete_bytes'] for c in row['candidates'])
            )
            self.assertEqual(row['seed_packet_sha256'], row['candidates'][0]['archive_sha256'])
            self.assertEqual(
                row['selected_packet_sha256'],
                row['candidates'][row['selected_rank']]['archive_sha256'],
            )
        for entropy_group, additive_group in zip(stats['groups'], self.additive_stats['groups']):
            self.assertEqual(
                entropy_group['seed_packet_sha256'], additive_group['selected_packet_sha256']
            )
        self.assertFalse(stats['global_entropy_optimality'])
        a, am = container.unpack(self.additive)
        b, bm = container.unpack(self.entropy)
        self.assertEqual(am, bm)
        self.assertNotIn('policy', am)

    def test_native_control_uses_unchanged_fitting_and_neutral_allocator_header(self):
        for method in ('greedy-mixed', 'dp-mixed'):
            packet, _ = shared.encode_independent(
                self.X, self.times, self.epsilon, method=method, group_size=3
            )
            record = shared.decode(packet)
            self.assertTrue(
                api.audit(self.X, record.positions, record.valid, self.epsilon)['passed']
            )
            arrays, _ = container.unpack(packet)
            for index, start in enumerate(range(0, len(self.X), 3)):
                first, last = arrays['group_offsets'][index : index + 2]
                group = arrays['group_bytes'][int(first) : int(last)].tobytes()
                inner_meta = container.packet_info(group)['metadata']
                self.assertEqual(inner_meta['method'], 'dp-mixed')
                self.assertEqual(
                    set(inner_meta['details']), {'v', 'shape', 'format', 'q', 'origin'}
                )
                original = api.encode(
                    self.X[start : start + 3],
                    self.times,
                    epsilon=self.epsilon,
                    method=method,
                    max_span=16,
                    quantization_ratio=0.5,
                    storage_layout='absolute',
                    verify=False,
                )
                np.testing.assert_array_equal(
                    shared.decode_group(group).positions, api.decode(original).positions
                )

    def test_k_best_matches_exhaustive_additive_dag_costs(self):
        n = 6
        weights = np.full((n, n), shared._INF, np.int64)
        for a in range(n):
            for b in range(a + 1, n):
                weights[a, b] = 2 + (a * 7 + b * 3) % 11
        all_paths = []
        for mask in range(1 << (n - 2)):
            points = [0] + [i + 1 for i in range(n - 2) if mask & (1 << i)] + [n - 1]
            all_paths.append(sum(int(weights[a, b]) for a, b in zip(points[:-1], points[1:])))
        costs, previous, ranks = shared._k_best(weights, 8)
        self.assertEqual(costs[-1].tolist(), sorted(all_paths)[:8])
        paths = [shared._path(previous, ranks, rank) for rank in range(8)]
        self.assertEqual(len(set(paths)), 8)
        for rank, path in enumerate(paths):
            self.assertEqual(sum(int(weights[a, b]) for a, b in path), int(costs[-1, rank]))

    def test_single_sample_and_float64_are_preserved(self):
        X = np.array([[[1.5, -2.0, 8.0]]], np.float64)
        times = np.array([0.2], np.float64)
        packet, _ = shared.encode(X, times, 0.01, group_size=1)
        result = shared.decode(packet)
        np.testing.assert_array_equal(result.positions, X)
        self.assertEqual(result.positions.dtype, X.dtype)
        other, clock = fixture(np.float64, 2, 11)
        packet, _ = shared.encode(other, clock, 0.008, group_size=2)
        self.assertTrue(
            api.audit(
                other, shared.decode(packet).positions, np.ones(other.shape[:2], bool), 0.008
            )['passed']
        )

    def test_topology_wrapper_has_no_allocator_specific_metadata(self):
        faces = np.array([[0, 1, 2], [2, 3, 4]], np.uint32)
        mesh = shared.pack_mesh(self.entropy, faces)
        restored = shared.decode_mesh(mesh)
        np.testing.assert_array_equal(restored.triangles, faces)
        np.testing.assert_array_equal(restored.times, self.times)
        self.assertTrue(
            api.audit(self.X, restored.positions, np.ones(self.X.shape[:2], bool), self.epsilon)[
                'passed'
            ]
        )
        with self.assertRaises(ValueError):
            shared.pack_mesh(self.entropy, np.array([[0, 1, 5]], np.int32))

    def test_workspace_and_probe_caps_fail_before_fitting(self):
        with mock.patch.object(shared, '_arcs', side_effect=AssertionError('should not fit')):
            with self.assertRaises(MemoryError):
                shared.encode(self.X, self.times, self.epsilon, max_work_bytes=1 << 20)
        with self.assertRaisesRegex(ValueError, 'resource cap'):
            shared.encode_group(self.X[:2], self.times, self.epsilon, max_candidate_evaluations=1)
        with self.assertRaisesRegex(ValueError, 'resource cap'):
            shared.encode_group(self.X[:2], self.times, self.epsilon, max_sample_evaluations=1)
        for threads in (0, 2, True):
            with self.assertRaises(ValueError):
                shared.decode(self.entropy, threads=threads)

    def test_malformed_span_and_visibility_are_rejected(self):
        packet, _ = shared.encode_group(self.X[:2], self.times, self.epsilon)
        arrays, meta = container.unpack(packet)
        bad = dict(arrays, ends=np.array([len(self.times)], np.int32))
        with self.assertRaises(ValueError):
            shared.decode_group(container.pack(bad, meta))
        bad = dict(arrays, _valid=np.zeros_like(arrays['_valid']))
        with self.assertRaises(ValueError):
            shared.decode_group(container.pack(bad, meta))
        badmeta = dict(meta)
        badmeta.pop('dtype')
        with self.assertRaises(ValueError):
            shared.decode_group(container.pack(arrays, badmeta))
        seeds = arrays['seeds'].astype(np.int64)
        seeds[0, 0] = 2**62 + 1
        oversized = dict(arrays, seeds=seeds, controls=arrays['controls'].astype(np.int64))
        with self.assertRaisesRegex(ValueError, 'supported range'):
            shared.decode_group(container.pack(oversized, meta))

    def test_checksums_nested_clock_identity_and_codec_whitelist(self):
        packet = bytearray(self.entropy)
        packet[-1] ^= 1
        with self.assertRaises(ValueError):
            shared.decode(packet)
        first, _ = shared.encode_group(self.X[:3], self.times, self.epsilon, group_size=3)
        last, _ = shared.encode_group(self.X[3:], self.times + 0.001, self.epsilon, group_size=3)
        field = shared.pack_groups([first, last], self.X.shape, self.X.dtype, group_size=3)
        with self.assertRaisesRegex(ValueError, 'timestamps'):
            shared.decode(field)
        clock = self.times - self.times[0]
        other_clock = clock.copy()
        other_clock[0] = -0.0
        self.assertTrue(np.array_equal(clock, other_clock))
        self.assertNotEqual(clock.tobytes(), other_clock.tobytes())
        positive, _ = shared.encode_group(self.X[:3], clock, self.epsilon, group_size=3)
        negative, _ = shared.encode_group(self.X[3:], other_clock, self.epsilon, group_size=3)
        with self.assertRaisesRegex(ValueError, 'timestamps'):
            shared.decode(
                shared.pack_groups([positive, negative], self.X.shape, self.X.dtype, group_size=3)
            )
        arrays, meta = container.unpack(first)
        badmeta = dict(meta, kind='execute-unknown-code', method='untrusted-module')
        with self.assertRaises(ValueError):
            shared.decode_group(container.pack(arrays, badmeta))

    def test_untrusted_raw_extent_rejected_before_decompression(self):
        magic, size, _ = container.PREFIX.unpack_from(self.entropy)
        header = json.loads(self.entropy[container.PREFIX.size : container.PREFIX.size + size])
        header['raw_bytes'] = 'not-an-integer'
        raw = json.dumps(header, separators=(',', ':'), sort_keys=True).encode()
        payload = self.entropy[container.PREFIX.size + size :]
        crc = zlib.crc32(payload, zlib.crc32(raw))
        malformed = container.PREFIX.pack(magic, len(raw), crc) + raw + payload
        with self.assertRaises(ValueError):
            shared.decode(malformed)


if __name__ == '__main__':
    unittest.main()
