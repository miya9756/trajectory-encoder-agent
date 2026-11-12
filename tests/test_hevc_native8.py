"""Whole-coordinate native8 video and backward-compatible native10/12 contracts."""

import copy
import hashlib
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from trajectory_codec import container
from trajectory_codec.video import reference_hevc_native as codec


def identity_grid(values, side, **kwargs):
    order = np.full(side * side, -1, np.int32)
    order[: len(values)] = np.arange(len(values), dtype=np.int32)
    return order, dict(algorithm='explicit-native8-test-grid')


class Native8Contracts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.binary = Path(temp.name) / 'ffmpeg'
        self.binary.write_bytes(b'native8 mock executable')
        self.binary.chmod(0o755)
        self.times = np.linspace(0, 1, 13, dtype=np.float64) ** 1.2
        self.times[0] = -0.0
        seed = np.arange(24, dtype=np.float64).reshape(8, 3) / 20
        self.X = (
            seed[:, None] + 0.2 * np.sin(self.times[None, :, None] * np.array([1.0, 2.0, 3.0]))
        ).astype(np.float32)
        self.valid = np.ones((8, 13), bool)
        self.valid[1, :3] = False
        self.valid[2, 5:9] = False
        self.valid[6] = False
        self.valid[7, 1:] = False
        self.X[~self.valid] = np.nan
        self.ids = np.arange(8, dtype=np.uint64) + (1 << 63)
        self.labels = np.arange(8, dtype=np.int16) - 3
        self.raws = []
        self.perturb = False
        for p in (
            mock.patch('trajectory_codec.video.plas_grid.grid_order', side_effect=identity_grid),
            mock.patch.object(codec, '_encode_plane', side_effect=self.encode_plane),
            mock.patch.object(codec, '_decode_plane', side_effect=self.decode_plane),
            mock.patch.object(codec, '_encode_rgb', side_effect=self.encode_rgb),
            mock.patch.object(codec, '_decode_rgb', side_effect=self.decode_rgb),
        ):
            p.start()
            self.addCleanup(p.stop)

    def encode_plane(self, raw, side, frames, bits, crf, binary, budget, folder):
        self.assertEqual(len(raw), side * side * frames * (1 if bits == 8 else 2))
        decoded = raw
        if self.perturb and crf is not None:
            dtype = np.uint8 if bits == 8 else '<u2'
            values = np.frombuffer(raw, dtype=dtype).copy()
            values[values < ((1 << bits) - 1)] += 1
            decoded = values.tobytes()
        self.raws.append(decoded)
        return b'native8-test-stream' + decoded, decoded

    def decode_plane(self, stream, raw, side, frames, bits, binary, budget):
        content = stream.read_bytes()
        self.assertTrue(content.startswith(b'native8-test-stream'))
        raw.write_bytes(content[len(b'native8-test-stream') :])

    def encode_rgb(self, raw, side, frames, crf, binary, budget, folder):
        self.assertEqual(len(raw), side * side * frames * 3)
        decoded = raw
        if self.perturb and crf is not None:
            values = np.frombuffer(raw, np.uint8).copy()
            values[values < 255] += 1
            decoded = values.tobytes()
        self.raws.append(decoded)
        return b'native8-test-stream' + decoded, decoded

    def decode_rgb(self, stream, raw, side, frames, binary, budget):
        return self.decode_plane(stream, raw, side, frames, 8, binary, budget)

    def encode(self, epsilon=0.01, **kwargs):
        return codec.encode(
            self.X,
            self.times,
            self.valid,
            epsilon,
            binary=self.binary,
            track_ids=self.ids,
            organ_labels=self.labels,
            ordering='plas-cpu',
            bit_depth=8,
            **kwargs,
        )

    def decode(self, blob):
        return codec.decode_archive(blob, binary=self.binary)

    def repack(self, blob, change):
        arrays, m = container.unpack(blob)
        arrays = dict(arrays)
        m = copy.deepcopy(m)
        change(arrays, m)
        return container.pack(arrays, m, compression='none')

    def test_one_byte_wire_preserves_observation_contract_and_complete_storage(self):
        original = self.X.tobytes()
        blob, metrics = self.encode()
        record = self.decode(blob)
        arrays, m = container.unpack(blob)
        self.assertEqual(m['bit_depth'], 8)
        self.assertEqual(m['video_profile'], codec.VIDEO_PROFILE_8)
        self.assertEqual(metrics['video_profile'], codec.VIDEO_PROFILE_8)
        self.assertEqual(metrics['complete_bytes'], len(blob))
        self.assertTrue(metrics['audit_passed'])
        self.assertEqual(self.X.tobytes(), original)
        self.assertEqual(record.positions.dtype, self.X.dtype)
        self.assertEqual(record.times.tobytes(), self.times.tobytes())
        self.assertEqual(record.valid.tobytes(), self.valid.tobytes())
        self.assertTrue(np.isnan(record.positions[~self.valid]).all())
        self.assertEqual(record.track_ids.dtype, self.ids.dtype)
        self.assertEqual(record.track_ids.tobytes(), self.ids.tobytes())
        self.assertEqual(record.organ_labels.dtype, self.labels.dtype)
        self.assertEqual(record.organ_labels.tobytes(), self.labels.tobytes())
        for row in range(len(self.X)):
            live = np.flatnonzero(self.valid[row])
            if len(live):
                self.assertEqual(
                    record.positions[row, live[0]].tobytes(), self.X[row, live[0]].tobytes()
                )
        for p in m['planes']:
            if p['stream'] is not None:
                self.assertEqual(
                    len(arrays[p['stream']]) - len(b'native8-test-stream'),
                    metrics['grid_side'] ** 2 * len(self.times),
                )

    def test_crf_zero_is_lossy_and_strict_failures_have_only_diagnostic_storage(self):
        self.perturb = True
        blob, metrics = self.encode(crf=0)
        self.assertFalse(metrics['lossless'])
        self.assertGreater(metrics['max_error'], 0)
        _, m = container.unpack(blob)
        self.assertEqual(
            [p['decoded_sha256'] for p in m['planes'] if p['stream'] is not None],
            [hashlib.sha256(raw).hexdigest() for raw in self.raws],
        )
        with self.assertRaises(codec.ToleranceExceeded) as caught:
            self.encode(epsilon=1e-12, crf=0)
        detail = caught.exception.details
        self.assertIsNone(detail['complete_bytes'])
        self.assertIsNone(detail['accepted_bytes'])
        self.assertGreater(detail['diagnostic_complete_bytes'], 0)
        self.assertFalse(detail['audit_passed'])
        self.assertTrue(math.isfinite(detail['rms_error']))
        self.assertGreater(detail['max_error'], 1e-12)

    def test_rgb_has_one_whitelisted_stream_and_identical_quantized_geometry(self):
        gray, _ = self.encode()
        rgb, metrics = self.encode(sample_layout='rgb')
        self.assertEqual(
            self.decode(gray).positions.tobytes(), self.decode(rgb).positions.tobytes()
        )
        arrays, m = container.unpack(rgb)
        self.assertEqual(m['video_profile'], codec.VIDEO_PROFILE_8_RGB)
        self.assertEqual(set(arrays), {'side', 'rgb'})
        self.assertEqual(len(m['planes']), 1)
        self.assertEqual(m['planes'][0]['axis'], 'rgb')
        self.assertEqual(m['planes'][0]['stream'], 'rgb')
        self.assertEqual(metrics['coded_planes'], 1)
        self.assertEqual(metrics['omitted_constant_planes'], 0)
        self.assertEqual(metrics['sample_layout'], 'rgb')
        self.assertEqual(
            len(arrays['rgb']) - len(b'native8-test-stream'),
            metrics['grid_side'] ** 2 * len(self.times) * 3,
        )
        self.perturb = True
        _, lossy = self.encode(sample_layout='rgb', crf=0)
        self.assertFalse(lossy['lossless'])
        self.assertGreater(lossy['max_error'], 0.0)
        with self.assertRaises(codec.ToleranceExceeded):
            self.encode(epsilon=1e-12, sample_layout='rgb', crf=0)

    def test_sourcefree_common_decoder_does_not_refit_sort_or_read_source(self):
        blob, _ = self.encode()
        from trajectory_agent.archive import decode_archive

        with mock.patch.object(
            codec, '_inputs', side_effect=AssertionError('source load')
        ), mock.patch.object(codec, '_quantize', side_effect=AssertionError('refit')), mock.patch(
            'trajectory_codec.video.plas_grid.grid_order', side_effect=AssertionError('sort')
        ):
            record = decode_archive(blob, decoder_binaries={'hevc': self.binary})
        self.assertEqual(record.track_ids.tobytes(), self.ids.tobytes())

    def test_profile_bit_depth_pair_and_one_byte_extent_are_strict(self):
        blob, _ = self.encode()
        for change in (
            lambda a, m: m.update(bit_depth=9),
            lambda a, m: m.update(video_profile=codec.VIDEO_PROFILE),
            lambda a, m: m.update(bit_depth=10),
            lambda a, m: m.update(bit_depth=True),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.decode(self.repack(blob, change))

        def extra_raw_byte(a, m):
            p = next(p for p in m['planes'] if p['stream'] is not None)
            data = a[p['stream']].tobytes() + b'\0'
            a[p['stream']] = np.frombuffer(data, np.uint8)
            p['decoded_sha256'] = hashlib.sha256(data[len(b'native8-test-stream') :]).hexdigest()

        with self.assertRaises(ValueError):
            self.decode(self.repack(blob, extra_raw_byte))
        for bits in (True, 0, 7, 9, 16):
            with self.subTest(bits=bits), self.assertRaises(ValueError):
                codec._sample(bits)
        for bits, layout in ((10, 'rgb'), (12, 'rgb'), (8, 'other')):
            with self.subTest(bits=bits, layout=layout), self.assertRaises(ValueError):
                codec.encode(
                    self.X,
                    self.times,
                    self.valid,
                    0.1,
                    binary=self.binary,
                    ordering='plas-cpu',
                    bit_depth=bits,
                    sample_layout=layout,
                )

    def test_float64_mesh_and_unchanged_native10_native12_profiles(self):
        X = np.nan_to_num(self.X).astype(np.float64)
        faces = np.array([[0, 1, 2], [3, 4, 5]], np.int64)
        for bits, layout in ((8, 'gray'), (8, 'rgb'), (10, 'gray'), (12, 'gray')):
            with self.subTest(bits=bits, layout=layout):
                blob, metrics = codec.encode(
                    X,
                    self.times,
                    None,
                    0.01,
                    binary=self.binary,
                    triangles=faces,
                    ordering='plas-cpu',
                    bit_depth=bits,
                    sample_layout=layout,
                )
                record = self.decode(blob)
                _, m = container.unpack(blob)
                expected = (
                    (codec.VIDEO_PROFILE_8_RGB if layout == 'rgb' else codec.VIDEO_PROFILE_8)
                    if bits == 8
                    else codec.VIDEO_PROFILE
                )
                self.assertEqual(m['video_profile'], expected)
                self.assertEqual(record.positions.dtype, np.float64)
                self.assertEqual(record.triangles.dtype, faces.dtype)
                self.assertEqual(record.triangles.tobytes(), faces.tobytes())
                self.assertEqual(metrics['bit_depth'], bits)

    def test_all_hidden_native8_omits_video_and_keeps_empty_observations(self):
        X = np.full_like(self.X, np.inf)
        mask = np.zeros_like(self.valid)
        for layout in ('gray', 'rgb'):
            blob, metrics = codec.encode(
                X,
                self.times,
                mask,
                0.001,
                binary=self.binary,
                ordering='plas-cpu',
                bit_depth=8,
                track_ids=self.ids,
                sample_layout=layout,
            )
            record = self.decode(blob)
            self.assertEqual(metrics['coded_planes'], 0)
            self.assertEqual(metrics['max_error'], 0.0)
            self.assertTrue(np.isnan(record.positions).all())
            self.assertFalse(record.valid.any())


@unittest.skipUnless(
    os.environ.get('TRAJECTORY_HEVC_NATIVE8_TEST_BINARY'),
    'explicit native8 FFmpeg smoke not requested',
)
class RealNative8Smoke(unittest.TestCase):
    def test_true_gray8_lossless_and_real_crf_source_audits(self):
        binary = Path(os.environ['TRAJECTORY_HEVC_NATIVE8_TEST_BINARY'])
        side, frames = 32, 9
        y, x = np.indices((side, side), dtype=np.uint16)
        video = np.stack([((x * 11 + y * 7 + j * 9) & 255).astype(np.uint8) for j in range(frames)])
        with tempfile.TemporaryDirectory() as temp:
            stream, rebuilt = codec._encode_plane(
                video.tobytes(),
                side,
                frames,
                8,
                None,
                binary,
                codec._runtime.budget(60.0),
                Path(temp),
            )
        self.assertGreater(len(stream), 0)
        self.assertEqual(rebuilt, video.tobytes())
        rgb = np.stack((video, video[::-1], video[:, :, ::-1]), axis=-1)
        with tempfile.TemporaryDirectory() as temp:
            stream, rebuilt = codec._encode_rgb(
                rgb.tobytes(), side, frames, None, binary, codec._runtime.budget(60.0), Path(temp)
            )
        self.assertGreater(len(stream), 0)
        self.assertEqual(rebuilt, rgb.tobytes())
        times = np.linspace(0, 1, 13, dtype=np.float64)
        times[0] = -0.0
        seed = np.arange(48, dtype=np.float64).reshape(16, 3) / 11
        X = (seed[:, None] + 0.1 * np.sin(times[None, :, None] * np.array([2.0, 3.0, 4.0]))).astype(
            np.float32
        )
        valid = np.ones(X.shape[:2], bool)
        valid[0, :3] = False
        valid[1, 5:8] = False
        valid[2] = False
        X[~valid] = np.nan
        ids = np.arange(16, dtype=np.uint64) + (1 << 63)
        labels = np.arange(16, dtype=np.int16) - 3
        with mock.patch('trajectory_codec.video.plas_grid.grid_order', side_effect=identity_grid):
            for layout, crf in ((layout, crf) for layout in ('gray', 'rgb') for crf in (None, 0)):
                with self.subTest(layout=layout, crf=crf):
                    blob, metrics = codec.encode(
                        X,
                        times,
                        valid,
                        0.1,
                        binary=binary,
                        ordering='plas-cpu',
                        bit_depth=8,
                        crf=crf,
                        sample_layout=layout,
                        track_ids=ids,
                        organ_labels=labels,
                    )
                    record = codec.decode_archive(blob, binary=binary)
                    self.assertTrue(metrics['audit_passed'])
                    self.assertEqual(record.track_ids.tobytes(), ids.tobytes())
                    self.assertEqual(record.organ_labels.tobytes(), labels.tobytes())
                    self.assertEqual(record.valid.tobytes(), valid.tobytes())
                    self.assertEqual(record.times.tobytes(), times.tobytes())
                    self.assertTrue(np.isnan(record.positions[~valid]).all())
            with self.assertRaises(codec.ToleranceExceeded) as caught:
                codec.encode(
                    X, times, valid, 1e-12, binary=binary, ordering='plas-cpu', bit_depth=8, crf=0
                )
            self.assertGreater(caught.exception.details['max_error'], 1e-12)
            self.assertIsNone(caught.exception.details['accepted_bytes'])


if __name__ == '__main__':
    unittest.main()
