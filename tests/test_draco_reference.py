"""Complete transport, source-free decode and original-ID fidelity checks."""

from __future__ import annotations
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np
from benchmarks import draco_reference as codec
from trajectory_codec import container


class ReferenceContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.binary = Path(self.temp.name) / 'mock-author'
        self.binary.write_bytes(b'author')
        self.binary.chmod(0o755)
        # Vertex4 is isolated and coincides with vertex0; neither may disappear.
        seed = np.array(
            [[0, 0, 0], [0.2, 0, 0], [0, 0.3, 0], [0.2, 0.3, 0.1], [0, 0, 0]], np.float32
        )
        self.X = (
            seed[:, None, :]
            + np.arange(7)[None, :, None] * np.array([0.02, 0.03, 0.04])[None, None, :]
        ).astype(np.float32)
        self.clock = np.array([0, 0.03, 0.12, 0.23, 0.5, 0.7, 1.0], np.float64)
        self.faces = np.array([[0, 1, 2], [1, 3, 2]], np.uint32)
        self.commands = []

    def fake_run(self, command, directory, budget, file_limit):
        self.commands.append(command)
        source, target = Path(command[2]), Path(command[3])
        raw = source.read_bytes()
        if command[1] == 'encode':
            magic, n, t, f, epsilon = struct.unpack_from('<8sIIId', raw)
            self.assertEqual(magic, b'DRAFIN01')
            self.assertGreater(epsilon, 0)
            faces = raw[28 : 28 + f * 12]
            offset = 28 + f * 12
            mode = codec._mode(np.frombuffer(faces, dtype='<u4').reshape(-1, 3), n)
            output = bytearray(struct.pack('<8sIII', b'DRAMSH02', n, t, f))
            for _ in range(t):
                fake = (
                    b'DRACO' + bytes([2, 2, 1, mode, 0, 0]) + faces + raw[offset : offset + n * 12]
                )
                output.extend(struct.pack('<BBBBI', 12, 12, 1, mode, len(fake)))
                output.extend(fake)
                offset += n * 12
            target.write_bytes(output)
        else:
            # This directory receives only the complete native stream, no source
            # XYZ, topology sidecar, ID sidecar, or nearest-neighbor reference.
            self.assertEqual([p.name for p in directory.iterdir()], ['stream.draco'])
            magic, n, t, f = struct.unpack_from('<8sIII', raw)
            self.assertEqual(magic, b'DRAMSH02')
            output = bytearray(struct.pack('<8sIII', b'DRAFOUT2', n, t, f))
            offset = 20
            for frame in range(t):
                _, _, _, _, length = struct.unpack_from('<BBBBI', raw, offset)
                offset += 8
                fake = raw[offset : offset + length]
                offset += length
                if frame == 0:
                    faces = np.frombuffer(fake[11 : 11 + f * 12], dtype='<u4').reshape(-1, 3)
                    output.extend(np.roll(faces, 1, axis=1)[::-1].tobytes())
                output.extend(fake[11 + f * 12 :])
            target.write_bytes(output)
        return 0.001

    def encoded(self):
        with mock.patch.object(codec, '_run', side_effect=self.fake_run):
            return codec.encode_candidate(self.X, self.clock, self.faces, 0.001, binary=self.binary)

    def test_complete_bytes_and_source_free_exact_geometry(self):
        blob, metrics = self.encoded()
        arrays, m = container.unpack(blob)
        self.assertEqual(metrics['complete_bytes'], len(blob))
        self.assertGreater(len(blob), metrics['author_stream_bytes'])
        self.assertTrue(metrics['audit_passed'])
        self.assertEqual(metrics['numerical_attempts'], 7)
        self.assertEqual(m['native_sha256'], hashlib.sha256(arrays['stream'].tobytes()).hexdigest())
        self.assertEqual(len(self.commands), 2)
        with mock.patch.object(codec, '_run', side_effect=self.fake_run):
            restored = codec.decode_archive(blob, binary=self.binary)
        np.testing.assert_array_equal(restored.positions, self.X)
        np.testing.assert_array_equal(restored.times, self.clock)
        np.testing.assert_array_equal(restored.triangles, self.faces)
        duplicate = np.concatenate([self.faces, self.faces[:1]])
        np.testing.assert_array_equal(
            codec._canonical_faces(duplicate),
            codec._canonical_faces(np.roll(duplicate[::-1], 1, axis=1)),
        )
        self.assertFalse(
            np.array_equal(
                codec._canonical_faces(self.faces), codec._canonical_faces(self.faces[:, [0, 2, 1]])
            )
        )
        self.assertNotEqual(
            len(codec._canonical_faces(duplicate)), len(codec._canonical_faces(self.faces))
        )

    def test_native_structure_and_corrupt_metadata_reject_before_author(self):
        blob, _ = self.encoded()
        arrays, m = container.unpack(blob)
        for key, value in [
            ('profile', 'bad'),
            ('author_commit', '0' * 40),
            ('speed_options', [0, 0]),
            ('quantization', 'bad'),
            ('original_ids', 'missing'),
            ('shape', [9000, 7, 3]),
            ('binary_sha256', 'x' * 64),
        ]:
            with self.subTest(key=key), mock.patch.object(codec, '_run') as run:
                with self.assertRaises((ValueError, MemoryError)):
                    codec.decode_archive(
                        container.pack(arrays, dict(m, **{key: value}), compression='none'),
                        binary=self.binary,
                    )
                run.assert_not_called()
        for index in (0, 20, 23, 24, 30):
            raw = bytearray(arrays['stream'].tobytes())
            raw[index] ^= 255
            changed = dict(arrays, stream=np.frombuffer(bytes(raw), np.uint8))
            meta = dict(m, native_sha256=hashlib.sha256(raw).hexdigest())
            with self.subTest(index=index), mock.patch.object(codec, '_run') as run:
                with self.assertRaises(ValueError):
                    codec.decode_archive(
                        container.pack(changed, meta, compression='none'), binary=self.binary
                    )
                run.assert_not_called()

    def test_fresh_source_distortion_and_decoded_identity_are_authoritative(self):
        def changed(command, directory, budget, file_limit):
            self.fake_run(command, directory, budget, file_limit)
            if command[1] == 'decode':
                path = Path(command[3])
                raw = path.read_bytes()
                offset = 20 + self.faces.nbytes
                wrong = np.frombuffer(raw[offset:], dtype='<f4').copy()
                wrong[0] += 0.1
                path.write_bytes(raw[:offset] + wrong.tobytes())
            return 0.001

        with mock.patch.object(codec, '_run', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'Euclidean error'):
                codec.encode_candidate(self.X, self.clock, self.faces, 0.001, binary=self.binary)
        blob, _ = self.encoded()

        def topology(command, directory, budget, file_limit):
            self.fake_run(command, directory, budget, file_limit)
            path = Path(command[3])
            raw = bytearray(path.read_bytes())
            raw[20] = 4
            path.write_bytes(raw)
            return 0.001

        with mock.patch.object(codec, '_run', side_effect=topology):
            with self.assertRaisesRegex(ValueError, 'topology multiset differs'):
                codec.decode_archive(blob, binary=self.binary)

    def test_budgets_changed_binary_and_author_failure_have_no_fallback(self):
        with mock.patch.object(codec, '_run') as run:
            with self.assertRaises(MemoryError):
                codec.encode_candidate(
                    self.X,
                    self.clock,
                    self.faces,
                    0.001,
                    binary=self.binary,
                    max_work_bytes=1 << 20,
                )
            with self.assertRaises(ValueError):
                codec.encode_candidate(
                    self.X,
                    self.clock,
                    self.faces,
                    0.001,
                    binary=self.binary,
                    max_work_bytes=257 << 20,
                )
            run.assert_not_called()
        blob, _ = self.encoded()
        self.binary.write_bytes(b'changed')
        with mock.patch.object(codec, '_run') as run:
            with self.assertRaisesRegex(ValueError, 'binary differs'):
                codec.decode_archive(blob, binary=self.binary)
            run.assert_not_called()
        with mock.patch.object(codec, '_run', side_effect=RuntimeError('author failed')):
            with self.assertRaisesRegex(RuntimeError, 'author failed'):
                codec.encode_candidate(self.X, self.clock, self.faces, 0.001, binary=self.binary)

    @unittest.skipUnless(
        os.environ.get('DRACO_REFERENCE_BINARY'), 'optional pinned native Draco build'
    )
    def test_actual_native_preserves_isolated_and_coincident_original_ids(self):
        binary = Path(os.environ['DRACO_REFERENCE_BINARY'])
        for source, expected_mode in ((self.X, 0), (self.X[:4], 1)):
            with self.subTest(mode=expected_mode):
                blob, metrics = codec.encode_candidate(
                    source, self.clock, self.faces, 0.001, binary=binary
                )
                restored = codec.decode_archive(blob, binary=binary)
                self.assertEqual(restored.positions.shape, source.shape)
                self.assertEqual(restored.positions.dtype, np.float32)
                np.testing.assert_array_equal(restored.times, self.clock)
                np.testing.assert_array_equal(restored.triangles, self.faces)
                self.assertLessEqual(
                    float(
                        np.linalg.norm(restored.positions.astype(np.float64) - source, axis=2).max()
                    ),
                    0.001,
                )
                self.assertTrue(metrics['audit_passed'])
                self.assertEqual(len(metrics['quantization_frames']), 7)
                for frame, measurement in enumerate(metrics['quantization_frames']):
                    extent = (
                        float(
                            (
                                source[:, frame, :].max(axis=0) - source[:, frame, :].min(axis=0)
                            ).max()
                        )
                        or 1.0
                    )
                    expected = max(
                        1, min(30, int(np.ceil(np.log2(1 + np.sqrt(3) * extent / (2 * 0.001)))))
                    )
                    self.assertEqual(measurement['initial_bits'], expected)
                    self.assertEqual(
                        measurement['selected_bits'], expected + measurement['attempts'] - 1
                    )
                    self.assertEqual(measurement['mode_byte'], expected_mode)
                    self.assertIn(measurement['attempts'], (1, 2, 3))


class StudyContracts(unittest.TestCase):
    def test_primary_report_uses_report_size_guard(self):
        from benchmarks import draco_study, dt4d_study

        self.assertIs(draco_study.check_primary, dt4d_study.check_primary)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'report.json'
            path.write_text('{"status":"complete"}' + (2 << 20) * ' ')
            self.assertEqual(draco_study.read_report(path), {'status': 'complete'})

    def test_metadata_imports_are_numerical_runtime_free(self):
        script = "import sys; import benchmarks.draco_reference, benchmarks.draco_study; assert not any(n in sys.modules for n in ('numpy','scipy','numba'))"
        subprocess.run(
            [sys.executable, '-c', script],
            check=True,
            cwd=Path(__file__).resolve().parents[1],
            timeout=10,
        )

    def test_worker_reuses_unified_timing_and_restores_local_overrides(self):
        from benchmarks import draco_study, unified, cloth_mesh, dt4d_data

        definitions = unified.definitions
        guard = cloth_mesh._prepared_record

        def worker(path):
            self.assertEqual(unified.definitions(), draco_study.definitions())
            self.assertIs(cloth_mesh._prepared_record, dt4d_data.validate_prepared_sample)
            return 0

        with mock.patch.object(unified, 'worker', side_effect=worker):
            self.assertEqual(draco_study.worker(Path('request.json')), 0)
        self.assertIs(unified.definitions, definitions)
        self.assertIs(cloth_mesh._prepared_record, guard)


if __name__ == '__main__':
    unittest.main()
