"""HRTC archive/transport contracts without requiring external author software."""

from __future__ import annotations
import math, tempfile, unittest
from pathlib import Path
from unittest import mock
import numpy as np
from trajectory_codec.author import reference_hrtc as hrtc
from trajectory_codec import container


def fixture():
    n, t = 4, 7
    clock = np.array([0.0, 0.03, 0.12, 0.23, 0.5, 0.7, 1.0], np.float64)
    seeds = np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.3, 0], [0.2, 0.3, 0.1]], np.float32)
    x = (
        seeds[:, None, :]
        + np.arange(t)[None, :, None] * np.array([0.02, 0.03, 0.04])[None, None, :]
    ).astype(np.float32)
    faces = np.array([[0, 1, 2], [1, 3, 2]], np.uint32)
    return x, clock, faces


class HrtcReferenceContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.binary = Path(self.temp.name) / 'fake-author-binary'
        self.binary.write_bytes(b'fake-author')
        self.binary.chmod(0o755)
        self.commands = []
        self.X, self.clock, self.faces = fixture()

    def fake_run(self, command, directory, budget, file_limit):
        self.commands.append(command)
        Path(command[-1]).write_bytes(Path(command[-2]).read_bytes())
        return 0.001

    def encoded(self, profile='qp10'):
        with mock.patch.object(hrtc, '_run', side_effect=self.fake_run):
            return hrtc.encode_candidate(
                self.X, self.clock, self.faces, 0.001, binary=self.binary, profile=profile
            )

    def test_frame_major_binary_double_transport_and_full_decoder_settings(self):
        blob, m = self.encoded('qp25')
        self.assertEqual(len(self.commands), 2)
        encode, decode = self.commands
        self.assertEqual(encode[1], 'compress')
        self.assertEqual(decode[1], 'decompress')
        self.assertEqual(encode[2:4], [7, 12])
        self.assertEqual(decode[2:9], encode[2:9])
        self.assertEqual(float(encode[5]), 0.25)
        self.assertEqual(encode[7:9], [1024, 14])
        self.assertNotEqual(Path(encode[-2]).parent, Path(decode[-2]).parent)
        arrays, metadata = container.unpack(blob)
        values = np.frombuffer(arrays['stream'], dtype='<f8').reshape(7, 4, 3)
        np.testing.assert_array_equal(values, self.X.transpose(1, 0, 2).astype(np.float64))
        self.assertEqual(metadata['numtraj'], 12)
        self.assertEqual(metadata['binary_transport'], 'little-endian-frame-major-f64')
        self.assertEqual(metadata['scalar_tolerance'], math.nextafter(0.001 / math.sqrt(3), 0))
        self.assertEqual(m['complete_bytes'], len(blob))
        self.assertGreater(len(blob), m['author_stream_bytes'])
        self.assertTrue(m['full_coverage'])
        self.assertTrue(m['audit_passed'])
        self.assertEqual(m['max_error'], 0.0)

    def test_each_frozen_profile_keeps_every_vertex_clock_and_face(self):
        for profile in hrtc.PROFILES:
            with self.subTest(profile=profile):
                blob, m = self.encoded(profile)
                with mock.patch.object(hrtc, '_run', side_effect=self.fake_run):
                    restored = hrtc.decode_archive(blob, binary=self.binary)
                np.testing.assert_array_equal(restored.positions, self.X)
                np.testing.assert_array_equal(restored.times, self.clock)
                np.testing.assert_array_equal(restored.triangles, self.faces)
                self.assertEqual(restored.positions.dtype, np.float32)
                self.assertEqual(m['profile'], profile)

    def test_nonfinite_or_hidden_source_is_rejected_before_author_execution(self):
        x = self.X.copy()
        x[2, 3, 1] = np.nan
        with mock.patch.object(hrtc, '_run') as run:
            with self.assertRaisesRegex(ValueError, 'every vertex'):
                hrtc.encode_candidate(x, self.clock, self.faces, 0.001, binary=self.binary)
            run.assert_not_called()

    def test_workspace_and_unknown_profile_reject_before_author_execution(self):
        with mock.patch.object(hrtc, '_run') as run:
            with self.assertRaises(MemoryError):
                hrtc.encode_candidate(
                    self.X,
                    self.clock,
                    self.faces,
                    0.001,
                    binary=self.binary,
                    max_work_bytes=1 << 20,
                )
            with self.assertRaisesRegex(ValueError, 'profile'):
                hrtc.encode_candidate(
                    self.X, self.clock, self.faces, 0.001, binary=self.binary, profile='qp99'
                )
            run.assert_not_called()

    def test_actual_fresh_decoded_float32_error_is_authoritative(self):
        def bad(command, directory, budget, file_limit):
            raw = Path(command[-2]).read_bytes()
            if command[1] == 'decompress':
                raw = (np.frombuffer(raw, dtype='<f8') + 0.1).tobytes()
            Path(command[-1]).write_bytes(raw)
            return 0.001

        with mock.patch.object(hrtc, '_run', side_effect=bad):
            with self.assertRaisesRegex(ValueError, 'Euclidean error'):
                hrtc.encode_candidate(self.X, self.clock, self.faces, 0.001, binary=self.binary)

    def test_decoder_requires_exact_full_output_size(self):
        blob, _ = self.encoded()

        def truncated(command, directory, budget, file_limit):
            Path(command[-1]).write_bytes(b'')
            return 0.001

        with mock.patch.object(hrtc, '_run', side_effect=truncated):
            with self.assertRaisesRegex(ValueError, 'frame count'):
                hrtc.decode_archive(blob, binary=self.binary)

    def test_changed_binary_is_rejected_without_decoder_execution(self):
        blob, _ = self.encoded()
        self.binary.write_bytes(b'changed-author')
        with mock.patch.object(hrtc, '_run') as run:
            with self.assertRaisesRegex(ValueError, 'binary differs'):
                hrtc.decode_archive(blob, binary=self.binary)
            run.assert_not_called()

    def test_malformed_archived_shape_and_settings_fail_before_decoder(self):
        blob, _ = self.encoded()
        arrays, metadata = container.unpack(blob)
        for field, value in [
            ('numtraj', 3),
            ('qp_ratio', 0.123),
            ('scalar_tolerance', 0.01),
            ('shape', [1000000, 7, 3]),
        ]:
            with self.subTest(field=field):
                corrupt = container.pack(
                    arrays, dict(metadata, **{field: value}), compression='none'
                )
                with mock.patch.object(hrtc, '_run') as run:
                    with self.assertRaises((ValueError, MemoryError)):
                        hrtc.decode_archive(corrupt, binary=self.binary)
                    run.assert_not_called()

    def test_author_failure_is_not_a_raw_or_zero_byte_fallback(self):
        with mock.patch.object(hrtc, '_run', side_effect=RuntimeError('author failed')):
            with self.assertRaisesRegex(RuntimeError, 'author failed'):
                hrtc.encode_candidate(self.X, self.clock, self.faces, 0.001, binary=self.binary)


if __name__ == '__main__':
    unittest.main()
