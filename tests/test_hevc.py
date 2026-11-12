"""HEVC framing/geometry contracts; real FFmpeg smoke is explicitly opt-in.

The mock transport isolates our quantizer, image routing and decoder validation.
Set TRAJECTORY_HEVC_TEST_BINARY to exercise real single-threaded libx265 too.
Set TRAJECTORY_HEVC_TEST_PLAS_PYTHON as well to exercise upstream CUDA PLAS
(a working GPU and an inherited hard address-space limit of 8 GiB are needed).
"""

from __future__ import annotations
import copy
import hashlib
import math
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest import mock

import numpy as np
from trajectory_codec import container
from trajectory_codec.video import reference_hevc as codec


def identity_grid(descriptors, side, **kwargs):
    grid = np.full(side * side, -1, dtype=np.int32)
    grid[: len(descriptors)] = np.arange(len(descriptors), dtype=np.int32)
    return grid, dict(algorithm='test-explicit-identity-grid')


class HevcContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.binary = Path(self.temp.name) / 'ffmpeg'
        self.binary.write_bytes(b'pinned mocked FFmpeg')
        self.binary.chmod(0o755)
        self.times = np.linspace(0, 1, 17, dtype=np.float64) ** 1.3
        self.times[0] = -0.0
        seed = np.arange(24, dtype=np.float64).reshape(8, 3) / 20
        self.X = (
            seed[:, None, :] + np.sin(self.times[None, :, None] * np.array([1.0, 2.0, 3.0])) * 0.2
        ).astype(np.float32)
        self.mask = np.ones((8, 17), bool)
        self.mask[2, :4] = False
        self.mask[3, 6:11] = False
        self.mask[6] = False
        self.mask[7, 1:] = False
        self.X[~self.mask] = np.nan
        self.ids = np.arange(8, dtype=np.uint64) + (1 << 63)
        self.labels = np.arange(8, dtype=np.int16) - 4
        self.encodes = 0
        self.patches = [
            mock.patch('trajectory_codec.video.plas_grid.grid_order', side_effect=identity_grid),
            mock.patch.object(codec, '_encode_plane', side_effect=self.encode_plane),
            mock.patch.object(codec, '_ffmpeg_decode', side_effect=self.decode_plane),
        ]
        for patch in self.patches:
            patch.start()
            self.addCleanup(patch.stop)

    def encode_plane(self, raw, side, frames, binary, budget, directory):
        self.encodes += 1
        self.assertEqual(len(raw), side * side * frames)
        return b'lossless-test-plane' + raw

    def decode_plane(self, stream_path, raw_path, side, frames, binary, budget):
        value = stream_path.read_bytes()
        self.assertTrue(value.startswith(b'lossless-test-plane'))
        raw_path.write_bytes(value[len(b'lossless-test-plane') :])

    def encode(self, **kwargs):
        return codec.encode(
            self.X,
            self.times,
            self.mask,
            0.001,
            binary=self.binary,
            track_ids=self.ids,
            organ_labels=self.labels,
            **kwargs,
        )

    def decode(self, blob, **kwargs):
        return codec.decode_archive(blob, binary=self.binary, **kwargs)

    def repack(self, blob, change):
        arrays, meta = container.unpack(blob)
        meta = copy.deepcopy(meta)
        arrays = dict(arrays)
        change(arrays, meta)
        return container.pack(arrays, meta, compression='none')

    def change_side(self, arrays, meta, change):
        side, sm = container.unpack(arrays['side'].tobytes())
        side = {k: v.copy() for k, v in side.items()}
        change(side)
        blob = container.pack(side, sm, compression='zstd')
        arrays['side'] = np.frombuffer(blob, np.uint8)
        meta['side_sha256'] = hashlib.sha256(blob).hexdigest()

    def test_observed_identity_clock_gaps_birth_retire_and_singletons_roundtrip(self):
        blob, metrics = self.encode()
        record = self.decode(blob)
        self.assertGreater(self.encodes, 0)
        self.assertTrue(metrics['audit_passed'])
        self.assertEqual(record.positions.dtype, self.X.dtype)
        self.assertEqual(record.times.tobytes(), self.times.tobytes())
        self.assertEqual(record.valid.tobytes(), self.mask.tobytes())
        self.assertEqual(record.track_ids.dtype, self.ids.dtype)
        self.assertEqual(record.track_ids.tobytes(), self.ids.tobytes())
        self.assertEqual(record.organ_labels.dtype, self.labels.dtype)
        self.assertEqual(record.organ_labels.tobytes(), self.labels.tobytes())
        self.assertTrue(np.isnan(record.positions[~self.mask]).all())
        error = np.hypot.reduce(
            self.X[self.mask].astype(float) - record.positions[self.mask].astype(float), axis=1
        )
        self.assertLessEqual(float(error.max()), 0.001)
        self.assertEqual(len(blob), metrics['complete_bytes'])
        self.assertGreater(metrics['quantization_step'], 0.001 / math.sqrt(3))

    def test_all_hidden_omits_video_and_missing_labels_remain_absent(self):
        self.mask[:] = False
        self.X[:] = np.inf
        blob, metrics = codec.encode(
            self.X, self.times, self.mask, 0.001, binary=self.binary, track_ids=self.ids
        )
        record = self.decode(blob)
        self.assertEqual(self.encodes, 0)
        self.assertEqual(metrics['coded_planes'], 0)
        self.assertEqual(metrics['max_error'], 0.0)
        self.assertTrue(np.isnan(record.positions).all())
        self.assertIsNone(record.organ_labels)
        self.assertFalse(record.valid.any())

    def test_legacy_profile_remains_decode_only_compatible(self):
        blob, metrics = self.encode()
        self.assertEqual(metrics['video_profile'], 'gray8-lossless-byteplanes-ctu16-v4')
        legacy = self.repack(blob, lambda a, m: m.update(video_profile=codec.LEGACY_VIDEO_PROFILE))
        self.assertEqual(
            self.decode(legacy).positions.tobytes(), self.decode(blob).positions.tobytes()
        )

    def test_changed_executable_cannot_publish_encode_or_decode_result(self):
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
            self.binary.write_bytes(original)
            with mock.patch.object(codec, '_decode', side_effect=mutate):
                with self.assertRaisesRegex(ValueError, 'binary identity changed'):
                    self.encode()
        finally:
            self.binary.write_bytes(original)

    def test_float64_mesh_preserves_exact_triangles_and_has_no_fabricated_observed_fields(self):
        X = np.nan_to_num(self.X).astype(np.float64)
        faces = np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int64)
        blob, metrics = codec.encode(
            X, self.times, np.ones(X.shape[:2], bool), 0.001, binary=self.binary, triangles=faces
        )
        record = self.decode(blob)
        self.assertEqual(record.positions.dtype, np.float64)
        self.assertEqual(record.triangles.dtype, faces.dtype)
        self.assertEqual(record.triangles.tobytes(), faces.tobytes())
        self.assertEqual(record.times.tobytes(), self.times.tobytes())
        self.assertFalse(hasattr(record, 'track_ids'))
        self.assertLessEqual(metrics['max_error'], 0.001)

    def test_decoder_never_calls_sorter_or_reads_source_arrays(self):
        blob, _ = self.encode()
        with mock.patch(
            'trajectory_codec.video.plas_grid.grid_order',
            side_effect=AssertionError('decoder invoked sort'),
        ), mock.patch.object(codec, '_inputs', side_effect=AssertionError('decoder read source')):
            self.assertEqual(self.decode(blob).positions.shape, self.X.shape)

    def test_wrong_binary_and_truncated_or_reordered_packet_reject(self):
        blob, _ = self.encode()
        other = Path(self.temp.name) / 'other'
        other.write_bytes(b'wrong FFmpeg')
        other.chmod(0o755)
        with self.assertRaisesRegex(ValueError, 'binary'):
            codec.decode_archive(blob, binary=other)
        for bad in (blob[:-1], blob[:10], blob + b'junk'):
            with self.subTest(size=len(bad)), self.assertRaises(ValueError):
                self.decode(bad)

        def reorder(arrays, meta):
            meta['planes'][0], meta['planes'][1] = meta['planes'][1], meta['planes'][0]

        with self.assertRaisesRegex(ValueError, 'routing/order'):
            self.decode(self.repack(blob, reorder))

    def test_duplicate_rows_or_ids_and_changed_plane_hash_reject(self):
        blob, _ = self.encode()

        def duplicate_grid(arrays, meta):
            self.change_side(
                arrays, meta, lambda s: s['grid_to_track'].__setitem__(1, s['grid_to_track'][0])
            )

        with self.assertRaisesRegex(ValueError, 'every original row'):
            self.decode(self.repack(blob, duplicate_grid))

        def duplicate_ids(arrays, meta):
            self.change_side(
                arrays, meta, lambda s: s['track_ids'].__setitem__(1, s['track_ids'][0])
            )

        with self.assertRaisesRegex(ValueError, 'unique'):
            self.decode(self.repack(blob, duplicate_ids))

        def bad_hash(arrays, meta):
            meta['planes'][0]['raw_sha256'] = '0' * 64

        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.decode(self.repack(blob, bad_hash))

    def test_visible_nonfinite_boolean_ids_and_unbounded_metadata_reject_before_video(self):
        self.X[0, 0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, 'finite'):
            self.encode()
        self.X[0, 0, 0] = 0.0
        with self.assertRaisesRegex(ValueError, 'integer'):
            codec.encode(
                self.X, self.times, self.mask, 0.001, binary=self.binary, track_ids=np.ones(8, bool)
            )
        blob, _ = self.encode()
        with self.assertRaises(ValueError):
            self.decode(self.repack(blob, lambda a, m: m.update(side=1 << 20)))
        with self.assertRaises(ValueError):
            self.decode(self.repack(blob, lambda a, m: m.update(shape=[8192, 4096, 3])))

    def test_oversized_side_header_rejects_before_json_or_array_parsing(self):
        blob, _ = self.encode()

        def enlarge_header(arrays, meta):
            side, header = container.unpack(arrays['side'].tobytes())
            header = dict(header, padding='x' * (codec.MAX_HEADER_BYTES + 1))
            value = container.pack(side, header, compression='zstd')
            arrays['side'] = np.frombuffer(value, dtype=np.uint8)
            meta['side_sha256'] = hashlib.sha256(value).hexdigest()

        malformed = self.repack(blob, enlarge_header)
        with mock.patch(
            'trajectory_codec.mesh.mesh_archive._layout',
            side_effect=AssertionError('parsed oversized side header'),
        ):
            with self.assertRaisesRegex(ValueError, 'exact-side header'):
                self.decode(malformed)

    def test_precision_and_quantizer_range_fail_without_clipping_or_quality_rescue(self):
        X = np.ones((2, 2, 3), np.float32)
        with self.assertRaisesRegex(ValueError, 'reserve exhausts'):
            codec.encode(X, np.arange(2, dtype=float), None, 1e-9, binary=self.binary)
        X = np.array([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]], dtype=np.float64)
        with self.assertRaisesRegex(ValueError, 'int32'):
            codec.encode(X, np.arange(2, dtype=float), None, 1e-9, binary=self.binary)
        with self.assertRaises(MemoryError):
            self.encode(max_work_bytes=1 << 20)

    def test_large_float64_coordinates_have_finite_rms_audit(self):
        X = np.ones((2, 3, 3), np.float64) * 1e200
        X[:, 1, :] += 3e199
        X[:, 2, :] -= 1e199
        blob, metrics = codec.encode(
            X, np.arange(3, dtype=np.float64), None, 1e198, binary=self.binary
        )
        self.assertTrue(math.isfinite(metrics['rms_error']))
        self.assertGreater(metrics['rms_error'], 0.0)
        self.assertLessEqual(metrics['max_error'], 1e198)
        self.assertTrue(np.isfinite(self.decode(blob).positions).all())

    def test_wrong_codecs_or_backend_options_do_not_silently_fallback(self):
        with self.assertRaisesRegex(ValueError, 'PLAS'):
            self.encode(ordering='identity')
        with self.assertRaisesRegex(ValueError, 'plas_python'):
            self.encode(plas_python='/not-used')

    def test_cuda_is_an_explicit_encoder_only_backend(self):
        backend = ModuleType('trajectory_codec.video.plas_cuda')
        sorter = mock.Mock(side_effect=identity_grid)
        backend.grid_order = sorter
        with mock.patch.dict(sys.modules, {'trajectory_codec.video.plas_cuda': backend}):
            blob, metrics = self.encode(
                ordering='plas-cuda', plas_python='/trusted/python', gpu_memory_bytes=512 << 20
            )
        self.assertEqual(metrics['ordering'], 'plas-cuda')
        self.assertEqual(sorter.call_args.kwargs['python_executable'], '/trusted/python')
        self.assertEqual(sorter.call_args.kwargs['gpu_memory_bytes'], 512 << 20)
        sorter.side_effect = AssertionError('decoder invoked CUDA')
        with mock.patch.dict(sys.modules, {'trajectory_codec.video.plas_cuda': backend}):
            self.assertEqual(self.decode(blob).track_ids.tobytes(), self.ids.tobytes())

    def test_constant_planes_include_declared_zero_ghost_padding(self):
        # Exercise multiple byte planes and the decoder's canonical padding
        # check, including a forged nonzero constant over all padded slots.
        X = np.zeros((2, 3, 3), dtype=np.float64)
        X[:, 1, 0] = -0.3
        X[:, 2, 0] = 0.1
        blob, _ = codec.encode(X, np.arange(3, dtype=np.float64), None, 1e-8, binary=self.binary)
        arrays, meta = container.unpack(blob)
        self.assertTrue(any(p['byte'] > 0 and p['stream'] is not None for p in meta['planes']))
        for entry in meta['planes']:
            if entry['constant'] is not None:
                self.assertEqual(entry['constant'], 0)
        self.assertTrue(np.all(np.isfinite(self.decode(blob).positions)))

        def changed_constant(arrays, meta):
            entry = next(p for p in meta['planes'] if p['constant'] is not None)
            entry['constant'] = 1
            entry['raw_sha256'] = hashlib.sha256(bytes([1]) * (3 * 16 * 16)).hexdigest()

        with self.assertRaisesRegex(ValueError, 'ghost padding'):
            self.decode(self.repack(blob, changed_constant))


@unittest.skipUnless(
    os.environ.get('TRAJECTORY_HEVC_TEST_BINARY'), 'explicit bounded FFmpeg smoke not requested'
)
class RealHevcSmoke(unittest.TestCase):
    def test_smooth_and_wrapped_gray_picture_edges_are_byte_exact(self):
        binary = Path(os.environ['TRAJECTORY_HEVC_TEST_BINARY'])
        side, frames = 64, 240
        y, x = np.indices((side, side), dtype=np.float64)
        t = np.arange(frames, dtype=np.float64)[:, None, None]
        cases = []
        for magnitude in (95, 2048):
            values = (
                128
                + magnitude * np.sin((x[None, :, :] + t * 0.7) / 11)
                + 20 * np.cos((y[None, :, :] - t * 0.2) / 9)
            )
            video = np.rint(values).astype(np.int64).astype(np.uint8)
            video[0] = 128
            video[:, -8:, :] = 0
            cases.append((str(magnitude), video.tobytes(), frames))
        retained = os.environ.get('TRAJECTORY_HEVC_TEST_RETAINED_PLANE')
        if retained:
            path = Path(retained)
            self.assertEqual(path.stat().st_size, 240 * 64 * 64)
            cases.append(('retained-failed-plane', path.read_bytes(), 240))
        self.assertEqual(codec.VIDEO_PROFILE, 'gray8-lossless-byteplanes-ctu16-v4')
        for name, raw, count in cases:
            with self.subTest(pattern=name), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                budget = codec._runtime.budget(60.0)
                stream = codec._encode_plane(raw, side, count, binary, budget, directory)
                self.assertGreater(len(stream), 0)
                self.assertEqual((directory / 'decoded.raw').read_bytes(), raw)
                command = budget.commands[0]
                self.assertIn(':ctu=16:', command[command.index('-x265-params') + 1])

    def test_real_gray_planes_observed_float32_and_mesh_float64(self):
        binary = Path(os.environ['TRAJECTORY_HEVC_TEST_BINARY'])
        plas_python = os.environ.get('TRAJECTORY_HEVC_TEST_PLAS_PYTHON')
        sort_options = (
            {} if not plas_python else dict(ordering='plas-cuda', plas_python=plas_python)
        )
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
        blob, metrics = codec.encode(
            X, clock, mask, 0.001, binary=binary, track_ids=ids, **sort_options
        )
        record = codec.decode_archive(blob, binary=binary)
        self.assertEqual(record.track_ids.tobytes(), ids.tobytes())
        self.assertEqual(record.valid.tobytes(), mask.tobytes())
        self.assertEqual(record.times.tobytes(), clock.tobytes())
        self.assertTrue(np.isnan(record.positions[~mask]).all())
        self.assertGreater(metrics['coded_planes'], 0)
        self.assertTrue(metrics['audit_passed'])
        if plas_python:
            self.assertEqual(metrics['ordering_stats']['algorithm'], 'plas-upstream-cuda-v1')
        arrays, meta = container.unpack(blob)
        arrays = dict(arrays)
        name = next(p['stream'] for p in meta['planes'] if p['stream'] is not None)
        arrays[name] = arrays[name][: len(arrays[name]) // 2]
        malformed = container.pack(arrays, meta, compression='none')
        with self.assertRaises((ValueError, RuntimeError)):
            codec.decode_archive(malformed, binary=binary)
        faces = np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int32)
        Y = np.nan_to_num(X).astype(np.float64) * 1000
        blob, metrics = codec.encode(
            Y, clock, None, 0.0001, binary=binary, triangles=faces, **sort_options
        )
        record = codec.decode_archive(blob, binary=binary)
        self.assertEqual(record.positions.dtype, np.float64)
        self.assertEqual(record.triangles.tobytes(), faces.tobytes())
        self.assertLessEqual(metrics['max_error'], 0.0001)


if __name__ == '__main__':
    unittest.main()
