"""Portable exact-grid roundtrips and malformed-packet/resource contracts."""

import hashlib
import json
import os
from pathlib import Path
import struct
import unittest

import numpy as np

from trajectory_codec.video import unified_grid as grid


class ExactGridContracts(unittest.TestCase):
    def source(self, side=9, frames=7):
        rng = np.random.default_rng(123)
        x = rng.integers(0, 256, (side * side, frames, 3), dtype=np.uint8)
        x[0, 0] = (0, 255, 127)
        return x

    def rewrite_header(self, blob, change):
        size = struct.unpack_from('<I', blob, len(grid.MAGIC))[0]
        start = len(grid.MAGIC) + 4
        header = json.loads(blob[start : start + size])
        change(header)
        raw = json.dumps(header, sort_keys=True, separators=(',', ':')).encode()
        return grid.MAGIC + struct.pack('<I', len(raw)) + raw + blob[start + size :]

    def test_all_integer_methods_restore_random_codes(self):
        x = self.source()
        original = x.tobytes()
        for method in grid.AXES:
            with self.subTest(method=method):
                blob, metrics = grid.encode(x, method=method)
                restored = grid.decode(blob)
                self.assertEqual(restored.dtype, np.uint8)
                self.assertEqual(restored.shape, x.shape)
                self.assertEqual(restored.tobytes(), original)
                self.assertEqual(x.tobytes(), original)
                self.assertTrue(metrics['exact_rgb_bytes'])
                self.assertEqual(metrics['additional_code_error'], 0)
                self.assertEqual(metrics['complete_bytes'], len(blob))

    def test_edge_shapes_and_reversible_modulo_wrap(self):
        for side, frames in [(1, 1), (1, 64), (16, 2), (17, 3)]:
            x = self.source(side, frames)
            for method in grid.AXES:
                blob, _ = grid.encode(x, method=method)
                self.assertEqual(grid.decode(blob).tobytes(), x.tobytes())

    def test_analytic_grid_differences(self):
        planes = np.arange(4 * 3 * 5 * 5, dtype=np.uint16).astype(np.uint8).reshape(4, 3, 5, 5)
        for method, axes in grid.AXES.items():
            transformed = grid._transform(planes, axes)
            self.assertEqual(grid._inverse(transformed, axes).tobytes(), planes.tobytes())
        spatial = grid._transform(planes, grid.AXES['space-delta'])
        self.assertTrue(np.all(spatial[:, :, 1:, 1:] == 0))

    def test_input_contracts_and_work_cap(self):
        x = self.source()
        invalid = [x.astype(np.float32), x[:80], x[:, :, 0], np.zeros((4, 65, 3), np.uint8)]
        for value in invalid:
            with self.subTest(shape=value.shape, dtype=value.dtype):
                with self.assertRaises(ValueError):
                    grid.encode(value, method='raw')
        with self.assertRaises(ValueError):
            grid.encode(x, method='unknown')
        with self.assertRaises(MemoryError):
            grid.encode(x, method='raw', max_work_bytes=1 << 20)
        for wall in [0, True, float('inf'), 121]:
            with self.assertRaises(ValueError):
                grid.encode(x, method='raw', wall_seconds=wall)

    def test_malformed_and_corrupt_packets(self):
        blob, _ = grid.encode(self.source(), method='space-time')
        bad = [b'', blob[:-1], blob + b'x', b'BADMAGIC' + blob[8:], blob[:12] + b'!' + blob[13:]]
        bad.append(blob[:-1] + bytes([blob[-1] ^ 1]))
        for value in bad:
            with self.subTest(size=len(value)):
                with self.assertRaises((ValueError, UnicodeDecodeError, json.JSONDecodeError)):
                    grid.decode(value)
        for change in [
            lambda h: h.update(shape=[80, 7, 3]),
            lambda h: h.update(schema=True),
            lambda h: h.update(ffmpeg_sha256='0' * 64),
            lambda h: h.update(unexpected=1),
            lambda h: h['streams'][0].update(raw_bytes=1),
            lambda h: h['streams'].append(h['streams'][0]),
        ]:
            with self.assertRaises(ValueError):
                grid.decode(self.rewrite_header(blob, change))

    def test_workspace_rejected_before_decompression(self):
        blob, _ = grid.encode(self.source(), method='raw')
        with self.assertRaises(MemoryError):
            grid.decode(blob, max_work_bytes=1 << 20)

    def test_hevc_requires_explicit_binary(self):
        for method in ('hevc-lossless', 'hevc-rgb-lossless'):
            with self.assertRaises(ValueError):
                grid.encode(self.source(), method=method)

    @unittest.skipUnless(os.environ.get('UNIFIED_TEST_FFMPEG'), 'Explicit FFmpeg smoke test only')
    def test_real_lossless_hevc_non_aligned_grid(self):
        ffmpeg = Path(os.environ['UNIFIED_TEST_FFMPEG'])
        x = self.source(17, 4)
        blob, metrics = grid.encode(x, method='hevc-lossless', ffmpeg=ffmpeg)
        self.assertEqual(grid.decode(blob, ffmpeg=ffmpeg).tobytes(), x.tobytes())
        self.assertEqual(len(metrics['commands']), 6)
        self.assertTrue(all(r['known'] for r in metrics['child_limits']))
        self.assertTrue(
            all(
                r['actual']['limits']['address_space_bytes'] == [768 << 20] * 2
                for r in metrics['child_limits']
            )
        )
        with self.assertRaises(ValueError):
            grid.decode(blob)
        altered = self.rewrite_header(blob, lambda h: h.update(ffmpeg_sha256='0' * 64))
        with self.assertRaises(ValueError):
            grid.decode(altered, ffmpeg=ffmpeg)

    @unittest.skipUnless(os.environ.get('UNIFIED_TEST_FFMPEG'), 'Explicit FFmpeg smoke test only')
    def test_real_lossless_rgb_hevc_non_aligned_grid(self):
        ffmpeg = Path(os.environ['UNIFIED_TEST_FFMPEG'])
        x = self.source(17, 4)
        blob, metrics = grid.encode(x, method='hevc-rgb-lossless', ffmpeg=ffmpeg)
        self.assertEqual(grid.decode(blob, ffmpeg=ffmpeg).tobytes(), x.tobytes())
        self.assertEqual(len(metrics['commands']), 2)
        self.assertTrue(all(r['known'] for r in metrics['child_limits']))
        self.assertTrue(
            all(
                r['actual']['limits']['address_space_bytes'] == [768 << 20] * 2
                for r in metrics['child_limits']
            )
        )
        size = struct.unpack_from('<I', blob, len(grid.MAGIC))[0]
        header = json.loads(blob[12 : 12 + size])
        self.assertEqual(len(header['streams']), 1)
        self.assertEqual(header['streams'][0]['raw_bytes'], 4 * 32 * 32 * 3)


if __name__ == '__main__':
    unittest.main()
