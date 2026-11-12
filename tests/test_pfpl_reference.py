"""Native-file framing and final-audit contracts; optional author binary mocked."""

from __future__ import annotations
import math, struct, tempfile, unittest
from pathlib import Path
from unittest import mock
import numpy as np
from trajectory_codec.author import reference_pfpl as codec
from trajectory_codec import container


class ReferenceContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.binary = Path(self.temp.name) / 'fake-author'
        self.binary.write_bytes(b'author')
        self.binary.chmod(0o755)
        self.clock = np.array([0.0, 0.03, 0.12, 0.23, 0.5, 0.7, 1.0], np.float64)
        seed = np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.3, 0], [0.2, 0.3, 0.1]], np.float32)
        self.X = (
            seed[:, None, :]
            + np.arange(7)[None, :, None] * np.array([0.02, 0.03, 0.04])[None, None, :]
        ).astype(np.float32)
        self.faces = np.array([[0, 1, 2], [1, 3, 2]], np.uint32)
        self.commands = []

    def fake_run(self, command, directory, budget, file_limit):
        self.commands.append(command)
        if command[1] == 'encode':
            raw = Path(command[2]).read_bytes()
            Path(command[3]).write_bytes(
                struct.pack('<qfIH', len(raw), float(command[4]), 0, len(raw)) + raw
            )
        else:
            self.assertEqual([p.name for p in directory.iterdir()], ['stream.pfpl'])
            Path(command[3]).write_bytes(Path(command[2]).read_bytes()[18:])
        return 0.001

    def encoded(self, profile=None):
        with mock.patch.object(codec, '_run', side_effect=self.fake_run):
            return codec.encode_candidate(
                self.X,
                self.clock,
                self.faces,
                0.001,
                binary=self.binary,
                profile=profile or codec.PROFILES[0],
            )

    def test_all_frozen_profiles_preserve_xyz_clock_faces_and_count_native_files(self):
        for profile in codec.PROFILES:
            self.commands = []
            with self.subTest(profile=profile):
                blob, metrics = self.encoded(profile)
                arrays, m = container.unpack(blob)
                self.assertEqual(len(self.commands), 6)
                self.assertEqual(m['scalar_tolerance'], math.nextafter(0.001 / math.sqrt(3), 0))
                self.assertEqual(metrics['complete_bytes'], len(blob))
                self.assertGreater(len(blob), metrics['author_stream_bytes'])
                self.assertTrue(metrics['audit_passed'])
                self.assertEqual(metrics['max_error'], 0.0)
                self.assertNotEqual(
                    Path(self.commands[0][2]).parent, Path(self.commands[3][2]).parent
                )
                with mock.patch.object(codec, '_run', side_effect=self.fake_run):
                    restored = codec.decode_archive(blob, binary=self.binary)
                np.testing.assert_array_equal(restored.positions, self.X)
                np.testing.assert_array_equal(restored.times, self.clock)
                np.testing.assert_array_equal(restored.triangles, self.faces)
                self.assertEqual(restored.positions.dtype, np.float32)

    def test_malformed_method_quality_shape_and_native_header_fail_before_author(self):
        blob, _ = self.encoded()
        arrays, m = container.unpack(blob)
        for key, value in [
            ('profile', 'bad'),
            ('shape', [999999, 7, 3]),
            ('scalar_tolerance', 0.01),
            ('binary_sha256', 'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx'),
            ('author_commit', 'zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz'),
            ('execution', 'parallel'),
            ('layout', 'planes-tn'),
            ('effective_scalar_tolerance_f32', 0.01),
        ]:
            with self.subTest(key=key), mock.patch.object(codec, '_run') as run:
                corrupt = container.pack(arrays, dict(m, **{key: value}), compression='none')
                with self.assertRaises((ValueError, MemoryError)):
                    codec.decode_archive(corrupt, binary=self.binary)
                run.assert_not_called()
        for offset in (0, 16):
            changed = dict(arrays)
            raw = bytearray(changed['stream0'].tobytes())
            raw[offset] ^= 1
            changed['stream0'] = np.frombuffer(bytes(raw), np.uint8)
            with mock.patch.object(codec, '_run') as run:
                with self.assertRaises(ValueError):
                    codec.decode_archive(
                        container.pack(changed, m, compression='none'), binary=self.binary
                    )
                run.assert_not_called()

    def test_actual_fresh_float32_euclidean_error_is_authoritative(self):
        def bad(command, directory, budget, file_limit):
            self.fake_run(command, directory, budget, file_limit)
            if command[1] == 'decode':
                path = Path(command[3])
                path.write_bytes((np.fromfile(path, dtype='<f4') + 0.1).astype('<f4').tobytes())
            return 0.001

        with mock.patch.object(codec, '_run', side_effect=bad):
            with self.assertRaisesRegex(ValueError, 'Euclidean error'):
                codec.encode_candidate(self.X, self.clock, self.faces, 0.001, binary=self.binary)

    def test_inputs_workspace_profile_and_changed_binary_reject(self):
        x = self.X.copy()
        x[0, 0, 0] = np.nan
        with mock.patch.object(codec, '_run') as run:
            with self.assertRaises(ValueError):
                codec.encode_candidate(x, self.clock, self.faces, 0.001, binary=self.binary)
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
                    self.X, self.clock, self.faces, 0.001, binary=self.binary, profile='bad'
                )
            run.assert_not_called()
        blob, _ = self.encoded()
        self.binary.write_bytes(b'changed')
        with mock.patch.object(codec, '_run') as run:
            with self.assertRaisesRegex(ValueError, 'binary differs'):
                codec.decode_archive(blob, binary=self.binary)
            run.assert_not_called()

    def test_truncated_output_and_author_failure_have_no_fallback(self):
        blob, _ = self.encoded()

        def truncate(command, directory, budget, file_limit):
            Path(command[3]).write_bytes(b'')
            return 0.001

        with mock.patch.object(codec, '_run', side_effect=truncate):
            with self.assertRaisesRegex(ValueError, 'output size'):
                codec.decode_archive(blob, binary=self.binary)
        with mock.patch.object(codec, '_run', side_effect=RuntimeError('author failed')):
            with self.assertRaisesRegex(RuntimeError, 'author failed'):
                codec.encode_candidate(self.X, self.clock, self.faces, 0.001, binary=self.binary)

    def test_effective_f32_bound_never_rounds_up(self):
        for epsilon in (0.001, 0.01, 0.1, 1.0, 12.345, 1e-20):
            target, effective = codec._tolerance(epsilon)
            self.assertLessEqual(effective, target)
            self.assertGreater(effective, 0.0)
            self.assertEqual(float(np.float32(effective)), effective)
        for epsilon in (1e-100, 1e300):
            with self.assertRaises(ValueError):
                codec._tolerance(epsilon)


if __name__ == '__main__':
    unittest.main()
