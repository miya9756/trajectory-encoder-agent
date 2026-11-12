"""Fixed pixel/profile policies independent of geometry quantization."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from trajectory_codec.video import hevc_pixels as pixels


class PixelContracts(unittest.TestCase):
    def test_versioned_profile_layout_bit_depth_and_ctu_pairs(self):
        for name, bits, layout, pixel, size, ctu in (
            (pixels.BYTEPLANES_V3, 8, 'gray', 'gray', 1, 32),
            (pixels.BYTEPLANES_V4, 8, 'gray', 'gray', 1, 16),
            (pixels.NATIVE_GRAY8, 8, 'gray', 'gray', 1, 16),
            (pixels.NATIVE_RGB8, 8, 'rgb', 'rgb24', 3, 16),
            (pixels.NATIVE_GRAY, 10, 'gray', 'gray10le', 2, 32),
            (pixels.NATIVE_GRAY, 12, 'gray', 'gray12le', 2, 32),
        ):
            with self.subTest(name=name, bits=bits):
                p = pixels.profile(name, bits)
                self.assertEqual(
                    (p.layout, p.raw_pixel_format, p.bytes_per_pixel, p.coding_tree_unit_size),
                    (layout, pixel, size, ctu),
                )
        for name, bits in (
            (pixels.NATIVE_RGB8, 12),
            (pixels.NATIVE_GRAY, 8),
            (pixels.NATIVE_GRAY8, True),
            ('arbitrary', 8),
        ):
            with self.assertRaises(ValueError):
                pixels.profile(name, bits)
        with self.assertRaises(ValueError):
            pixels.native_profile(10, 'rgb')

    def runtime(self, raw, *, changed=False, extra=0):
        calls = []

        def run(command, folder, budget, limit):
            calls.append((command, limit))
            path = Path(command[-1])
            if '-c:v' in command:
                path.write_bytes(b'coded')
            else:
                path.write_bytes((bytes([raw[0] ^ 1]) + raw[1:] if changed else raw) + b'x' * extra)

        return SimpleNamespace(run=run, policy=SimpleNamespace(max_stream_bytes=32 << 20)), calls

    def test_shared_command_policy_lossless_and_all_crfs(self):
        profiles = [
            pixels.native_profile(8),
            pixels.native_profile(8, 'rgb'),
            pixels.native_profile(10),
            pixels.native_profile(12),
        ]
        for spec in profiles:
            for crf in (None, 0, 8, 16, 24, 32):
                with self.subTest(
                    profile=spec.name, bits=spec.bit_depth, crf=crf
                ), tempfile.TemporaryDirectory() as tmp:
                    raw = bytes(32 * 32 * 2 * spec.bytes_per_pixel)
                    runtime, calls = self.runtime(raw)
                    stream, decoded = pixels.encode(
                        runtime, raw, 32, 2, spec, crf, 'ffmpeg', None, Path(tmp)
                    )
                    self.assertEqual(decoded, raw)
                    self.assertEqual(stream, b'coded')
                    command = calls[0][0]
                    params = command[command.index('-x265-params') + 1]
                    self.assertIn('lossless=' + str(int(crf is None)), params)
                    self.assertIn(':ctu=' + str(spec.coding_tree_unit_size) + ':', params)
                    self.assertEqual('-crf' in command, crf is not None)
                    self.assertEqual(command[command.index('-pix_fmt') + 1], spec.raw_pixel_format)
                    self.assertEqual(
                        command[command.index('-x265-params') - 1], spec.coded_pixel_format
                    )
                    self.assertEqual(calls[1][1], spec.bytes_per_pixel * 32 * 32 * 3)

    def test_lossless_mismatch_extent_and_invalid_quality_fail_closed(self):
        spec = pixels.native_profile(8)
        raw = bytes(256)
        with tempfile.TemporaryDirectory() as tmp:
            runtime, _ = self.runtime(raw, changed=True)
            with self.assertRaisesRegex(ValueError, 'lossless mode changed'):
                pixels.encode(runtime, raw, 16, 1, spec, None, 'ffmpeg', None, tmp)
        for crf in (True, 1, -1, 33):
            with self.assertRaises(ValueError):
                pixels.encode(None, raw, 16, 1, spec, crf, 'f', None, '.')
        with self.assertRaises(ValueError):
            pixels.encode(None, raw[:-1], 16, 1, spec, None, 'f', None, '.')
        with self.assertRaises(ValueError):
            pixels.encode(
                None, raw, 16, 1, pixels.profile(pixels.BYTEPLANES_V4, 8), 0, 'f', None, '.'
            )
        with tempfile.TemporaryDirectory() as tmp:
            runtime, _ = self.runtime(raw, extra=1)
            with self.assertRaisesRegex(ValueError, 'frame/sample extent'):
                pixels.decode(runtime, Path(tmp) / 's', Path(tmp) / 'r', 16, 1, spec, 'f', None)

    def test_high_bit_depth_sample_overflow_rejects_before_external_call(self):
        with self.assertRaisesRegex(ValueError, 'sample exceeds declared bit depth'):
            pixels.encode(
                None, b'\xff\xff' * 256, 16, 1, pixels.native_profile(10), None, 'f', None, '.'
            )


if __name__ == '__main__':
    unittest.main()
