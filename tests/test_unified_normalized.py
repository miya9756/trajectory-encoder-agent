"""Exact-code contracts for bounded normalization-aware predictors."""

import copy
import json
import struct
import unittest
import zlib

import numpy as np

from trajectory_codec.video import unified_normalized as codec


def metadata(rows, frames, *, zeros=False):
    result = []
    for j in range(frames):
        low = [-0.3 + 0.001 * j, -0.5, 0.2 - 0.002 * j]
        high = [0.1 + 0.04 * j, -0.1 + 0.003 * j, 0.9 + 0.01 * j]
        if zeros:
            high[1] = low[1]
        result.append(dict(shape=[rows, 3], dtype='float32', mins=low, maxs=high))
    return result


def repack(packet, mutate):
    magic, size, _ = codec.PREFIX.unpack_from(packet)
    header = json.loads(packet[codec.PREFIX.size : codec.PREFIX.size + size])
    payload = packet[codec.PREFIX.size + size :]
    mutate(header)
    raw = json.dumps(header, sort_keys=True, separators=(',', ':')).encode()
    return codec.PREFIX.pack(magic, len(raw), zlib.crc32(payload, zlib.crc32(raw))) + raw + payload


class ExactNormalizedCodecs(unittest.TestCase):
    def test_all_methods_restore_arbitrary_codes_and_keep_readonly_input(self):
        rng = np.random.default_rng(9756)
        original = rng.integers(0, 256, size=(16, 13, 3), dtype=np.uint8)
        original[0, :, 0] = [0, 255, 0, 255, 1, 254, 127, 128, 10, 240, 0, 255, 3]
        source = original.copy()
        source.flags.writeable = False
        metas = metadata(16, 13)
        before = copy.deepcopy(metas)
        for method in codec.METHODS:
            with self.subTest(method=method):
                blob, metrics = codec.encode(source, metas, method=method)
                decoded = codec.decode(blob, metas)
                np.testing.assert_array_equal(decoded, original)
                self.assertEqual(decoded.dtype, np.uint8)
                self.assertEqual(metrics['additional_code_error'], 0)
                self.assertTrue(metrics['exact_rgb_bytes'])
                self.assertFalse(metrics['restored_code_clipping'])
                self.assertEqual(len(blob), metrics['complete_bytes'])
                self.assertEqual(
                    len(blob),
                    metrics['framing_bytes']
                    + metrics['model_compressed_bytes']
                    + metrics['residual_compressed_bytes'],
                )
                self.assertLessEqual(metrics['declared_workspace_bytes'], 256 << 20)
        self.assertEqual(metas, before)
        np.testing.assert_array_equal(source, original)

    def test_zero_range_axis_still_preserves_every_arbitrary_source_code(self):
        source = np.random.default_rng(33).integers(0, 256, size=(9, 10, 3), dtype=np.uint8)
        metas = metadata(9, 10, zeros=True)
        for method in codec.METHODS:
            blob, _ = codec.encode(source, metas, method=method)
            np.testing.assert_array_equal(codec.decode(blob, metas), source)

    def test_one_frame_and_short_tail_knots_have_canonical_model_indices(self):
        for frames in (1, 2, 4, 5, 8, 9):
            source = np.full((4, frames, 3), 192, dtype=np.uint8)
            for method in codec.METHODS:
                blob, metrics = codec.encode(source, metadata(4, frames), method=method)
                np.testing.assert_array_equal(codec.decode(blob, metadata(4, frames)), source)
                if 'knots' in method:
                    self.assertEqual(metrics['model_frames'][0], 0)
                    self.assertEqual(metrics['model_frames'][-1], frames - 1)
                    self.assertEqual(metrics['model_frames'], sorted(set(metrics['model_frames'])))
                else:
                    self.assertEqual(metrics['model_frames'], [])

    def test_exact_legacy_physical_stages_are_not_division_by255(self):
        source = np.array([[255, 127, 1]], dtype=np.uint8)
        low = np.array([-0.1, -0.2, 0.3], dtype=np.float32)
        span = np.array([0.2, 0.4, 0.6], dtype=np.float32)
        expected = ((source.astype(np.uint16) << 8) / 65535).astype(np.float32) * span + low
        np.testing.assert_array_equal(codec._physical(source, low, span), expected)
        self.assertFalse(np.array_equal(expected, source.astype(np.float32) / 255 * span + low))

    def test_serialized_model_is_reloaded_before_predictor_use(self):
        from unittest.mock import patch

        source = np.arange(4 * 7 * 3, dtype=np.uint8).reshape(4, 7, 3)
        original = codec._decompress
        calls = []

        def traced(blob, expected, work):
            calls.append(expected)
            return original(blob, expected, work)

        with patch.object(codec, '_decompress', side_effect=traced):
            blob, metrics = codec.encode(source, metadata(4, 7), method='normalized-knots4')
        self.assertEqual(calls[0], metrics['model_raw_bytes'])
        self.assertEqual(calls.count(metrics['model_raw_bytes']), 2)
        np.testing.assert_array_equal(codec.decode(blob, metadata(4, 7)), source)

    def test_metadata_fingerprint_rejects_a_changed_original_normalization(self):
        source = np.zeros((4, 6, 3), dtype=np.uint8)
        metas = metadata(4, 6)
        blob, _ = codec.encode(source, metas, method='normalized-linear')
        wrong = copy.deepcopy(metas)
        wrong[2]['maxs'][0] += 0.001
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            codec.decode(blob, wrong)

    def test_packet_checksums_lengths_policies_and_source_digest_are_enforced(self):
        source = np.random.default_rng(7).integers(0, 256, size=(4, 5, 3), dtype=np.uint8)
        metas = metadata(4, 5)
        packet, _ = codec.encode(source, metas, method='normalized-linear')
        damaged = packet[:-1] + bytes([packet[-1] ^ 1])
        with self.assertRaises(ValueError):
            codec.decode(damaged, metas)
        for mutate in (
            lambda h: h.update(shape=[3, 5, 3]),
            lambda h: h.update(shape=[4, 65, 3]),
            lambda h: h.update(dtype='<f4'),
            lambda h: h.update(method='caller.module'),
            lambda h: h.update(model_frames=[0]),
            lambda h: h.update(model_raw_bytes=100000000),
            lambda h: h.update(residual_compressed_bytes=1),
            lambda h: h.update(source_sha256='0' * 64),
            lambda h: h.update(extra='unrecognized'),
        ):
            with self.subTest(mutate=mutate):
                with self.assertRaises(ValueError):
                    codec.decode(repack(packet, mutate), metas)
        for shortened in (packet[:1], packet[: codec.PREFIX.size], packet[:-2]):
            with self.assertRaises(ValueError):
                codec.decode(shortened, metas)

    def test_bounds_reject_source_dtype_shape_workspace_and_nonfinite_metadata(self):
        source = np.zeros((4, 5, 3), dtype=np.uint8)
        metas = metadata(4, 5)
        for invalid in (
            source.astype(np.float32),
            np.zeros((3, 5, 3), np.uint8),
            np.zeros((4, 65, 3), np.uint8),
        ):
            with self.assertRaises(ValueError):
                codec.encode(invalid, metas, method='normalized-linear')
        with self.assertRaises(MemoryError):
            codec.encode(source, metas, method='normalized-linear', max_work_bytes=1 << 20)
        for change in (
            lambda m: m[0]['mins'].__setitem__(0, float('nan')),
            lambda m: m[0]['maxs'].__setitem__(0, 1e300),
            lambda m: m[0].update(shape=[5, 3]),
            lambda m: m[0]['mins'].__setitem__(0, 1.0),
        ):
            wrong = copy.deepcopy(metas)
            change(wrong)
            with self.assertRaises(ValueError):
                codec.encode(source, wrong, method='normalized-linear')
        for seconds in (0, -1, float('nan'), float('inf'), True):
            with self.assertRaises(ValueError):
                codec.encode(source, metas, method='normalized-linear', wall_seconds=seconds)


if __name__ == '__main__':
    unittest.main()
