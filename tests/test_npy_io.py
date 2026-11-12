"""Exact row-window I/O, including files larger than process address space."""

import hashlib
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from trajectory_common.npy_io import NpyPositionSource, NpyReader


class NpyInputContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'positions.npy'

    def test_temporal_windows_preserve_axis_identity_dtype_and_sequential_cursor(self):
        for dtype in (np.float32, np.float64):
            x = (
                np.arange(7)[:, None, None] * 1000
                + np.arange(11)[None, :, None] * 10
                + np.arange(3)
            ).astype(dtype)
            np.save(self.path, x)
            with NpyPositionSource(self.path) as source:
                for start, stop in ((0, 1), (3, 8), (10, 11), (0, 11)):
                    window = source.read_frames(start, stop, max_work_bytes=2 << 20)
                    self.assertTrue(window.flags.c_contiguous)
                    self.assertEqual(window.dtype, x.dtype)
                    np.testing.assert_array_equal(window, x[:, start:stop])
                np.testing.assert_array_equal(source.read(6), x.ravel()[:6])
                before = source.handle.tell()
                source.read_frames(1, 4, max_work_bytes=2 << 20)
                self.assertEqual(source.handle.tell(), before)
                np.testing.assert_array_equal(source.read(6), x.ravel()[6:12])

    def test_sparse_source_larger_than_address_space_is_never_mapped(self):
        shape = (200, 1_000_000, 3)
        with self.path.open('wb') as handle:
            np.lib.format.write_array_header_2_0(
                handle, dict(descr='<f4', fortran_order=False, shape=shape)
            )
            handle.truncate(handle.tell() + int(np.prod(shape)) * 4)
        self.assertGreater(self.path.stat().st_size, 2 << 30)
        with patch.object(
            np, 'memmap', side_effect=AssertionError('No whole-file map')
        ), patch.object(np, 'load', side_effect=AssertionError('No whole-array load')):
            with NpyPositionSource(self.path) as source:
                out = source.read_frames(999_999, 1_000_000, max_work_bytes=2 << 20)
                self.assertEqual(out.shape, (200, 1, 3))
                self.assertFalse(out.any())

    def test_invalid_windows_and_work_are_rejected_before_output_allocation(self):
        np.save(self.path, np.zeros((3, 5, 3), np.float32))
        with NpyPositionSource(self.path) as source, patch.object(
            np, 'empty', side_effect=AssertionError('Rejected before allocation')
        ):
            for start, stop in ((-1, 2), (0, 0), (2, 1), (0, 6), (True, 2), (0.0, 2)):
                with self.subTest(window=(start, stop)), self.assertRaises(ValueError):
                    source.read_frames(start, stop, max_work_bytes=2 << 20)
            with self.assertRaises(MemoryError):
                source.read_frames(0, 5, max_work_bytes=1 << 20)

    def test_mutation_and_path_replacement_are_detected(self):
        x = np.zeros((3, 5, 3), np.float32)
        np.save(self.path, x)
        with NpyPositionSource(self.path) as source:
            alternate = self.path.with_name('alternate.npy')
            np.save(alternate, x + 1)
            alternate.replace(self.path)
            with self.assertRaisesRegex(ValueError, 'changed'):
                source.read_frames(0, 1, max_work_bytes=2 << 20)
        with NpyPositionSource(self.path) as source:
            with self.path.open('r+b') as handle:
                handle.seek(source.data_offset)
                handle.write(np.array([4.0], np.float32).tobytes())
            # Filesystems may coalesce timestamps of writes in the same tick.
            # This check tests stat identity; final pipeline hashes are separate.
            os.utime(
                self.path, ns=(source._stat[3] + 1_000_000_000, source._stat[3] + 1_000_000_000)
            )
            with self.assertRaisesRegex(ValueError, 'changed'):
                source.unchanged()

    def test_complete_hash_has_no_effect_on_cursor_and_obeys_deadline(self):
        x = np.arange(45, dtype=np.float32).reshape(3, 5, 3)
        np.save(self.path, x)
        with NpyPositionSource(self.path) as source:
            source.read(3)
            before = source.handle.tell()
            info = source.fingerprint()
            self.assertEqual(info['sha256'], hashlib.sha256(self.path.read_bytes()).hexdigest())
            self.assertEqual(info['shape'], list(x.shape))
            self.assertEqual(source.handle.tell(), before)
            with self.assertRaises(TimeoutError):
                source.fingerprint(deadline=time.monotonic() - 1)
            with self.assertRaises(TimeoutError):
                source.read_frames(0, 1, max_work_bytes=2 << 20, deadline=time.monotonic() - 1)

    def test_legacy_alias_and_count_validation(self):
        from trajectory_codec.cli import NpyReader as original

        self.assertIs(original, NpyReader)
        np.save(self.path, np.arange(12))
        with NpyReader(self.path) as source:
            for bad in (-1, True, np.bool_(True), 0.5):
                with self.subTest(count=bad), self.assertRaises(ValueError):
                    source.read(bad)
            with self.assertRaises(ValueError):
                source.read(13)
            np.testing.assert_array_equal(source.read(np.int64(4)), np.arange(4))

    def test_header_payload_and_layout_validation(self):
        np.save(self.path, np.zeros((3, 4, 3), np.float32))
        with self.path.open('ab') as handle:
            handle.write(b'padding')
        with self.assertRaisesRegex(ValueError, 'payload size'):
            NpyPositionSource(self.path)
        np.save(self.path, np.asfortranarray(np.zeros((3, 4, 3), np.float32)))
        with self.assertRaisesRegex(ValueError, 'C-order'):
            NpyPositionSource(self.path)
        for x in (np.zeros((3, 3), np.float32), np.zeros((3, 4, 3), np.int32)):
            np.save(self.path, x)
            with self.assertRaises(ValueError):
                NpyPositionSource(self.path)

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'POSIX regular-file preflight')
    def test_fifo_is_rejected_without_waiting_for_a_writer(self):
        os.mkfifo(self.path)
        with self.assertRaisesRegex(ValueError, 'regular file'):
            NpyReader(self.path)


if __name__ == '__main__':
    unittest.main()
