"""Native-depth geometry-video contracts, with explicitly enabled real FFmpeg."""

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


def identity_grid(descriptors, side, **kwargs):
    grid = np.full(side * side, -1, np.int32)
    grid[: len(descriptors)] = np.arange(len(descriptors), dtype=np.int32)
    return grid, dict(algorithm='explicit-test-grid')


class NativeHevcContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.binary = Path(tmp.name) / 'ffmpeg'
        self.binary.write_bytes(b'fixed mock FFmpeg')
        self.binary.chmod(0o755)
        self.clock = np.linspace(0, 1, 17, dtype=np.float64) ** 1.3
        self.clock[0] = -0.0
        seed = np.arange(24, dtype=np.float64).reshape(8, 3) / 20
        self.X = (
            seed[:, None, :] + np.sin(self.clock[None, :, None] * np.array([1.0, 2.0, 3.0])) * 0.2
        ).astype(np.float32)
        self.mask = np.ones((8, 17), bool)
        self.mask[2, :4] = False
        self.mask[3, 6:11] = False
        self.mask[6] = False
        self.mask[7, 1:] = False
        self.X[~self.mask] = np.nan
        self.ids = np.arange(8, dtype=np.uint64) + (1 << 63)
        self.labels = np.arange(8, dtype=np.int16) - 4
        self.perturb = False
        self.decoded_planes = []
        for patch in (
            mock.patch('trajectory_codec.video.plas_grid.grid_order', side_effect=identity_grid),
            mock.patch.object(codec, '_encode_plane', side_effect=self.encode_plane),
            mock.patch.object(codec, '_decode_plane', side_effect=self.decode_plane),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def encode_plane(self, raw, side, frames, bits, crf, binary, budget, folder):
        decoded = raw
        if self.perturb and crf is not None:
            values = np.frombuffer(raw, dtype='<u2').copy()
            values[values < ((1 << bits) - 1)] += 1
            decoded = values.tobytes()
        self.decoded_planes.append(decoded)
        return b'native-test-stream' + decoded, decoded

    def decode_plane(self, stream, raw, side, frames, bits, binary, budget):
        value = stream.read_bytes()
        self.assertTrue(value.startswith(b'native-test-stream'))
        raw.write_bytes(value[len(b'native-test-stream') :])

    def encode(self, epsilon=0.001, **kwargs):
        return codec.encode(
            self.X,
            self.clock,
            self.mask,
            epsilon,
            binary=self.binary,
            track_ids=self.ids,
            organ_labels=self.labels,
            ordering='plas-cpu',
            **kwargs,
        )

    def decode(self, blob):
        return codec.decode_archive(blob, binary=self.binary)

    def repack(self, blob, change):
        arrays, meta = container.unpack(blob)
        arrays = dict(arrays)
        meta = copy.deepcopy(meta)
        change(arrays, meta)
        return container.pack(arrays, meta, compression='none')

    def side_change(self, arrays, meta, change):
        exact, sm = container.unpack(arrays['side'].tobytes())
        exact = {k: v.copy() for k, v in exact.items()}
        change(exact)
        raw = container.pack(exact, sm, compression='zstd')
        arrays['side'] = np.frombuffer(raw, np.uint8)
        meta['side_sha256'] = hashlib.sha256(raw).hexdigest()

    def test_lossless_native12_preserves_source_contract_and_counts_complete_packet(self):
        original = self.X.tobytes()
        blob, metrics = self.encode()
        record = self.decode(blob)
        self.assertTrue(metrics['audit_passed'])
        self.assertTrue(metrics['lossless'])
        self.assertEqual(metrics['bit_depth'], 12)
        self.assertEqual(metrics['complete_bytes'], len(blob))
        self.assertEqual(self.X.tobytes(), original)
        self.assertEqual(record.positions.dtype, self.X.dtype)
        self.assertEqual(record.times.tobytes(), self.clock.tobytes())
        self.assertEqual(record.track_ids.dtype, self.ids.dtype)
        self.assertEqual(record.track_ids.tobytes(), self.ids.tobytes())
        self.assertEqual(record.organ_labels.dtype, self.labels.dtype)
        self.assertEqual(record.organ_labels.tobytes(), self.labels.tobytes())
        self.assertEqual(record.valid.tobytes(), self.mask.tobytes())
        self.assertTrue(np.isnan(record.positions[~self.mask]).all())
        for row in range(len(self.X)):
            live = np.flatnonzero(self.mask[row])
            if len(live):
                self.assertEqual(
                    record.positions[row, live[0]].tobytes(), self.X[row, live[0]].tobytes()
                )
        self.assertLessEqual(metrics['max_error'], 0.001)

    def test_lossy_integrity_hash_is_of_actual_decoded_samples_and_hidden_codes_may_change(self):
        self.perturb = True
        blob, metrics = self.encode(epsilon=0.01, crf=24)
        record = self.decode(blob)
        _, meta = container.unpack(blob)
        nonconstant = [p for p in meta['planes'] if p['stream'] is not None]
        self.assertEqual(
            [p['decoded_sha256'] for p in nonconstant],
            [hashlib.sha256(p).hexdigest() for p in self.decoded_planes],
        )
        self.assertFalse(metrics['lossless'])
        self.assertTrue(metrics['audit_passed'])
        self.assertTrue(np.isnan(record.positions[~self.mask]).all())
        self.assertEqual(record.valid.tobytes(), self.mask.tobytes())

    def test_tolerance_failure_never_exposes_accepted_storage_and_has_finite_rd_diagnostics(self):
        with self.assertRaises(codec.ToleranceExceeded) as caught:
            self.encode(epsilon=1e-320)
        details = caught.exception.details
        self.assertIsNone(details['complete_bytes'])
        self.assertIsNone(details['accepted_bytes'])
        self.assertGreater(details['diagnostic_complete_bytes'], 0)
        self.assertFalse(details['audit_passed'])
        self.assertTrue(math.isfinite(details['rms_error']))
        self.assertGreater(details['max_error'], 0.0)

    def test_changed_binary_blocks_success_and_tolerance_diagnostic_publication(self):
        original = self.binary.read_bytes()
        decode = codec._decode

        def mutate(*args, **kwargs):
            record = decode(*args, **kwargs)
            self.binary.write_bytes(b'changed executable')
            return record

        for epsilon in (0.01, 1e-320):
            try:
                with mock.patch.object(codec, '_decode', side_effect=mutate):
                    with self.assertRaisesRegex(ValueError, 'binary identity changed') as caught:
                        self.encode(epsilon=epsilon)
                self.assertNotIsInstance(caught.exception, codec.ToleranceExceeded)
            finally:
                self.binary.write_bytes(original)

    def test_changed_binary_blocks_decode_result(self):
        blob, _ = self.encode()
        original = self.binary.read_bytes()
        decode = codec._decode

        def mutate(*args, **kwargs):
            record = decode(*args, **kwargs)
            self.binary.write_bytes(b'changed executable')
            return record

        try:
            with mock.patch.object(codec, '_decode', side_effect=mutate):
                with self.assertRaisesRegex(ValueError, 'binary identity changed'):
                    self.decode(blob)
        finally:
            self.binary.write_bytes(original)

    def test_float64_mesh_keeps_topology_and_native10_is_an_explicit_control(self):
        X = np.nan_to_num(self.X).astype(np.float64)
        faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
        blob, metrics = codec.encode(
            X,
            self.clock,
            None,
            0.01,
            binary=self.binary,
            triangles=faces,
            ordering='plas-cpu',
            bit_depth=10,
        )
        record = self.decode(blob)
        self.assertEqual(record.positions.dtype, np.float64)
        self.assertEqual(record.triangles.dtype, faces.dtype)
        self.assertEqual(record.triangles.tobytes(), faces.tobytes())
        self.assertFalse(hasattr(record, 'valid'))
        self.assertEqual(metrics['bit_depth'], 10)

    def test_all_hidden_omits_video_without_fabricating_labels(self):
        blob, metrics = codec.encode(
            np.full_like(self.X, np.inf),
            self.clock,
            np.zeros_like(self.mask),
            0.001,
            binary=self.binary,
            track_ids=self.ids,
            ordering='plas-cpu',
        )
        record = self.decode(blob)
        self.assertEqual(metrics['coded_planes'], 0)
        self.assertEqual(metrics['max_error'], 0.0)
        self.assertIsNone(record.organ_labels)
        self.assertTrue(np.isnan(record.positions).all())

    def test_source_free_decode_calls_neither_quantizer_sorter_nor_input_validation(self):
        blob, _ = self.encode()
        with mock.patch.object(
            codec, '_inputs', side_effect=AssertionError('source load')
        ), mock.patch.object(codec, '_quantize', side_effect=AssertionError('refit')), mock.patch(
            'trajectory_codec.video.plas_grid.grid_order', side_effect=AssertionError('sort')
        ):
            self.assertEqual(self.decode(blob).positions.shape, self.X.shape)

    def test_corrupted_stream_hash_models_permutation_and_truncation_reject(self):
        blob, _ = self.encode()
        with self.assertRaises(ValueError):
            self.decode(blob[:-1])
        with self.assertRaises(ValueError):
            self.decode(
                self.repack(blob, lambda a, m: m['planes'][0].update(decoded_sha256='0' * 64))
            )

        def duplicate(arrays, meta):
            self.side_change(arrays, meta, lambda a: a['grid_to_track'].__setitem__(1, 0))

        with self.assertRaises(ValueError):
            self.decode(self.repack(blob, duplicate))

        def bad_model(arrays, meta):
            self.side_change(arrays, meta, lambda a: a['axis_max'].__setitem__(0, -1.0))

        with self.assertRaises(ValueError):
            self.decode(self.repack(blob, bad_model))

        def bad_sample(arrays, meta):
            p = next(p for p in meta['planes'] if p['stream'] is not None)
            data = arrays[p['stream']].tobytes()
            prefix = b'native-test-stream'
            raw = bytearray(data[len(prefix) :])
            raw[:2] = b'\xff\xff'
            arrays[p['stream']] = np.frombuffer(prefix + raw, dtype=np.uint8)
            p['decoded_sha256'] = hashlib.sha256(raw).hexdigest()

        with self.assertRaisesRegex(ValueError, 'bit depth'):
            self.decode(self.repack(blob, bad_sample))

    def test_admission_fixed_crf_grid_and_workspace_fail_before_video(self):
        for options in (dict(crf=True), dict(crf=7), dict(bit_depth=9), dict(bit_depth=True)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.encode(**options)
        with self.assertRaises(MemoryError):
            self.encode(max_work_bytes=1 << 20)
        self.X[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            self.encode()


@unittest.skipUnless(
    os.environ.get('TRAJECTORY_HEVC_NATIVE_TEST_BINARY'),
    'explicit native-depth FFmpeg smoke not requested',
)
class RealNativeHevcSmoke(unittest.TestCase):
    def test_native12_lossless_smooth_and_wrapped_picture_edges(self):
        binary = Path(os.environ['TRAJECTORY_HEVC_NATIVE_TEST_BINARY'])
        side, frames = 64, 32
        y, x = np.indices((side, side), dtype=np.float64)
        t = np.arange(frames, dtype=np.float64)[:, None, None]
        for magnitude in (1500, 32000):
            values = np.rint(
                2048
                + magnitude * np.sin((x[None] + t * 0.7) / 11)
                + 300 * np.cos((y[None] - t * 0.2) / 9)
            )
            video = np.remainder(values, 4096).astype('<u2')
            video[0] = 2048
            video[:, -8:] = 0
            raw = video.tobytes()
            with self.subTest(magnitude=magnitude), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                budget = codec._runtime.budget(60.0)
                stream, decoded = codec._encode_plane(
                    raw, side, frames, 12, None, binary, budget, folder
                )
                self.assertGreater(len(stream), 0)
                self.assertEqual(decoded, raw)

    def test_all_fixed_native12_crfs_and_lossless_then_native10_and_float64_mesh(self):
        binary = Path(os.environ['TRAJECTORY_HEVC_NATIVE_TEST_BINARY'])
        clock = np.linspace(0, 1, 13, dtype=np.float64)
        clock[0] = -0.0
        seed = np.arange(48, dtype=float).reshape(16, 3) / 7
        X = (
            seed[:, None, :] + np.sin(clock[None, :, None] * np.array([2.0, 3.0, 4.0])) * 0.03
        ).astype(np.float32)
        mask = np.ones(X.shape[:2], bool)
        mask[0, :3] = False
        mask[1, 5:8] = False
        mask[2] = False
        X[~mask] = np.nan
        ids = np.arange(16, dtype=np.uint64) + (1 << 63)
        for crf in (None, *codec.CRFS):
            with self.subTest(bit_depth=12, crf=crf):
                blob, metrics = codec.encode(
                    X, clock, mask, 0.1, binary=binary, track_ids=ids, ordering='plas-cpu', crf=crf
                )
                record = codec.decode_archive(blob, binary=binary)
                self.assertTrue(metrics['audit_passed'])
                self.assertEqual(record.track_ids.tobytes(), ids.tobytes())
                self.assertEqual(record.times.tobytes(), clock.tobytes())
                self.assertTrue(np.isnan(record.positions[~mask]).all())
                self.assertLessEqual(metrics['max_error'], 0.1)
        Y = seed[:, None, :] + np.sin(clock[None, :, None] * np.array([2.0, 3.0, 4.0])) * 0.03
        faces = np.array([[0, 1, 2], [3, 4, 5]], np.int64)
        blob, metrics = codec.encode(
            Y,
            clock,
            None,
            0.1,
            binary=binary,
            triangles=faces,
            ordering='plas-cpu',
            bit_depth=10,
            crf=16,
        )
        record = codec.decode_archive(blob, binary=binary)
        self.assertEqual(record.triangles.dtype, faces.dtype)
        self.assertEqual(record.triangles.tobytes(), faces.tobytes())
        self.assertEqual(record.positions.dtype, np.float64)
        self.assertEqual(metrics['bit_depth'], 10)


if __name__ == '__main__':
    unittest.main()
