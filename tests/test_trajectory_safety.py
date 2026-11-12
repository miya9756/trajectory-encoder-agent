"""Independent corruption/resource/streaming regressions for trajectory packets."""

import json
import hashlib
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zlib

import numpy as np

from trajectory_codec import api, container
from trajectory_codec.native import baselines
from trajectory_codec.cli import ARCHIVE_MAGIC, NpyReader, U64, _npy_header

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = {}


def _digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            value.update(block)
    return value.digest()


def _child(arguments, timeout=60):
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS='1',
        OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',
        NUMBA_NUM_THREADS='1',
    )
    command = [sys.executable] + list(arguments)
    # Use a core outside the benchmark's first-eight-core allocation when available.
    if hasattr(os, 'sched_getaffinity') and shutil.which('taskset'):
        command = ['taskset', '-c', str(max(os.sched_getaffinity(0)))] + command
    return subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )


class TrajectorySafety(unittest.TestCase):
    def test_checksum_includes_metadata(self):
        packet = api.encode(np.zeros((2, 3, 2), dtype=np.float32), epsilon=0.1)
        magic, size, checksum = container.PREFIX.unpack_from(packet)
        header = packet[container.PREFIX.size : container.PREFIX.size + size]
        altered = header.replace(b'"epsilon":0.1', b'"epsilon":0.2')
        self.assertNotEqual(header, altered)
        corrupted = (
            container.PREFIX.pack(magic, len(altered), checksum)
            + altered
            + packet[container.PREFIX.size + size :]
        )
        with self.assertRaisesRegex(ValueError, 'checksum'):
            api.decode(corrupted)

    def test_known_size_zstd_bomb_checked_before_decompression(self):
        import zstandard

        payload = zstandard.ZstdCompressor(level=3).compress(b'0' * (2 << 20))
        header = json.dumps(
            dict(
                version=1,
                compression='zstd',
                raw_bytes=1,
                arrays=[dict(name='x', dtype='|u1', shape=[1], offset=0, bytes=1)],
                metadata={},
            )
        ).encode()
        checksum = zlib.crc32(payload, zlib.crc32(header))
        packet = container.PREFIX.pack(container.MAGIC, len(header), checksum) + header + payload
        with mock.patch.object(
            zstandard, 'ZstdDecompressor', side_effect=AssertionError('must not allocate')
        ) as decoder:
            with self.assertRaisesRegex(ValueError, 'content size'):
                container.unpack(packet, max_bytes=1 << 20)
            decoder.assert_not_called()

    def test_spatial_predictor_permutation_validated(self):
        X = np.arange(8 * 4 * 2, dtype=np.float64).reshape(8, 4, 2)
        valid = np.ones((8, 4), bool)
        arrays, details = baselines.encode(X, np.arange(4.0), valid, 0.1, method='field-predict')
        arrays['order'] = np.zeros(8, dtype=np.int32)
        with self.assertRaisesRegex(ValueError, 'spatial predictor'):
            baselines.decode(arrays, details, np.arange(4.0), valid)

    def test_float32_rounding_and_large_integer_fallback(self):
        rng = np.random.default_rng(842)
        X = (1e6 + rng.uniform(-10, 10, size=(500, 24, 3))).astype(np.float32)
        valid = np.ones(X.shape[:2], bool)
        for method in (
            'quantized',
            'delta',
            'delta2',
            'field-predict',
            'delta2-shuffle',
            'adaptive-delta',
        ):
            with self.subTest(method=method):
                restored = api.decode(api.encode(X, valid=valid, epsilon=0.1, method=method))
                self.assertTrue(api.audit(X, restored.positions, valid, 0.1)['passed'])
        X = np.zeros((2, 4, 3), dtype=np.float64)
        X[:, ::2] = 1e17
        X[:, 1::2] = -1e17
        for method in ('quantized', 'delta', 'delta2', 'field-predict'):
            with self.subTest(method=method):
                restored = api.decode(api.encode(X, epsilon=1.0, method=method))
                np.testing.assert_array_equal(restored.positions, X)

    def test_audit_large_finite_errors_avoids_squared_overflow(self):
        X = np.zeros((2, 3, 2), dtype=np.float64)
        Y = np.full_like(X, 1e200)
        measured = api.audit(X, Y, np.ones((2, 3), bool), 2e200)
        self.assertTrue(measured['passed'])
        self.assertTrue(np.isfinite(measured['rms_error']))
        self.assertAlmostEqual(measured['max_error'] / 1e200, np.sqrt(2))

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux process limits')
    def test_os_address_space_limit_rejects_oversized_allocation(self):
        code = "from trajectory_codec.cli import set_limits\nset_limits(1,1024,10)\ntry:\n bytearray(2<<30)\nexcept MemoryError:\n print('address-space-limit-enforced')\nelse:\n raise SystemExit('limit failed')\n"
        child = _child(['-c', code])
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertIn('address-space-limit-enforced', child.stdout)
        EVIDENCE['os_address_space_limit_mib'] = 1024

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux process limits')
    def test_os_cpu_limit_stops_runaway_child(self):
        code = "from trajectory_codec.cli import set_limits\nset_limits(1,1024,1)\nwhile True:\n pass\n"
        child = _child(['-c', code], timeout=10)
        self.assertEqual(child.returncode, -signal.SIGKILL, child.stderr)
        EVIDENCE['cpu_limit_seconds'] = 1

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux process limits')
    def test_three_gib_sparse_input_and_declared_output_do_not_map_whole_file(self):
        with tempfile.TemporaryDirectory(prefix='trajectory-sparse-review-') as directory:
            directory = Path(directory)
            source = directory / 'huge.npy'
            shape = (17_000_000, 24, 2)
            with source.open('wb') as handle:
                _npy_header(handle, shape, np.float32)
                handle.truncate(handle.tell() + int(np.prod(shape)) * 4)
            code = f"from trajectory_codec.cli import set_limits,NpyReader\nset_limits(1,1024,10)\nr=NpyReader({str(source)!r})\na=r.read(64*24*2)\nassert a.size==64*24*2\nassert not a.any()\nprint('large-input-read-without-full-map')\n"
            child = _child(['-c', code])
            self.assertEqual(child.returncode, 0, child.stderr)
            self.assertGreater(source.stat().st_size, 3 << 30)
            # An archive declaring a huge output but truncated after one packet
            # must reach the stream truncation check, not attempt a huge memmap.
            archive = directory / 'huge.trc'
            identity = json.dumps(
                dict(version=1, shape=list(shape), dtype='<f4', batch_tracks=64)
            ).encode()
            packet = api.encode(np.zeros((64, 24, 2), dtype=np.float32), epsilon=0.1)
            archive.write_bytes(
                ARCHIVE_MAGIC + U64.pack(len(identity)) + identity + U64.pack(len(packet)) + packet
            )
            output = directory / 'decoded.npy'
            output.write_bytes(b'previous-result')
            child = _child(
                [
                    'fit_trajectories.py',
                    'decode',
                    str(archive),
                    '-o',
                    str(output),
                    '--memory-mib',
                    '1024',
                    '--work-mib',
                    '64',
                    '--cpu-seconds',
                    '10',
                ]
            )
            self.assertNotEqual(child.returncode, 0)
            self.assertIn('Truncated trajectory archive', child.stderr)
            self.assertEqual(output.read_bytes(), b'previous-result')
            self.assertFalse(list(directory.glob('decoded.npy.*.partial')))
            EVIDENCE['sparse_file_bytes'] = source.stat().st_size
            EVIDENCE['large_file_process_memory_limit_mib'] = 1024

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux process limits')
    def test_100k_tracks_streamed_in_small_and_large_batches(self):
        with tempfile.TemporaryDirectory(prefix='trajectory-stream-review-') as directory:
            directory = Path(directory)
            # File ends in .partial to exercise the former input/temp alias.
            source = directory / 'source.npy.partial'
            times_path = directory / 'times.npy'
            mask_path = directory / 'mask.npy'
            M, T, D = 100_000, 24, 2
            times = np.cumsum(0.01 + np.arange(T) % 7 * 0.001)
            np.save(times_path, times)
            with source.open('wb') as positions, mask_path.open('wb') as masks:
                _npy_header(positions, (M, T, D), np.float32)
                _npy_header(masks, (M, T), np.bool_)
                for first in range(0, M, 4096):
                    track = np.arange(first, min(M, first + 4096))[:, None]
                    frame = np.arange(T)[None]
                    valid = (track + frame) % 11 != 0
                    X = np.empty((len(track), T, D), dtype=np.float32)
                    X[..., 0] = track * 0.001 + np.sin(frame * 0.1)
                    X[..., 1] = (track % 97) * 0.01 + frame * 0.02
                    X[~valid] = np.nan
                    positions.write(X.tobytes())
                    masks.write(valid.tobytes())
            evidence = []
            for batch in (64, 4096):
                # For batch64 the old deterministic .partial name would have
                # been exactly the input path; it must not be overwritten.
                archive = (
                    directory / 'source.npy' if batch == 64 else directory / f'batch-{batch}.trc'
                )
                old_partial = archive.with_name(archive.name + '.partial')
                if old_partial != source:
                    old_partial.write_bytes(b'unrelated-preexisting-partial')
                old_digest = _digest(old_partial)
                common = [
                    '--memory-mib',
                    '1024',
                    '--work-mib',
                    '64',
                    '--cpu-seconds',
                    '40',
                    '--wall-seconds',
                    '50',
                ]
                child = _child(
                    [
                        'fit_trajectories.py',
                        'encode',
                        str(source),
                        '-o',
                        str(archive),
                        '--times',
                        str(times_path),
                        '--valid',
                        str(mask_path),
                        '--epsilon',
                        '.02',
                        '--method',
                        'delta2',
                        '--batch-tracks',
                        str(batch),
                    ]
                    + common
                )
                self.assertEqual(child.returncode, 0, child.stderr)
                encode_metrics = json.loads(child.stdout.splitlines()[-1])
                output = directory / f'output-{batch}.npy'
                child = _child(
                    ['fit_trajectories.py', 'decode', str(archive), '-o', str(output)] + common
                )
                self.assertEqual(child.returncode, 0, child.stderr)
                decode_metrics = json.loads(child.stdout.splitlines()[-1])
                self.assertEqual(_digest(old_partial), old_digest)
                self.assertEqual(encode_metrics['tracks'], M)
                self.assertLess(encode_metrics['peak_rss_mib'], 1024)
                self.assertLess(decode_metrics['peak_rss_mib'], 1024)
                reference, restored, masks, restored_masks = [
                    NpyReader(p)
                    for p in (
                        source,
                        output,
                        mask_path,
                        output.with_name(output.stem + '.valid.npy'),
                    )
                ]
                maximum = 0.0
                try:
                    for first in range(0, M, 4096):
                        count = min(4096, M - first)
                        X = reference.read(count * T * D).reshape(count, T, D)
                        Y = restored.read(count * T * D).reshape(count, T, D)
                        v = masks.read(count * T).reshape(count, T)
                        recovered_v = restored_masks.read(count * T).reshape(count, T)
                        np.testing.assert_array_equal(v, recovered_v)
                        self.assertTrue(np.isnan(Y[~v]).all())
                        measured = api.audit(X, Y, v, 0.02)
                        self.assertTrue(measured['passed'])
                        maximum = max(maximum, measured['max_error'])
                finally:
                    for reader in (reference, restored, masks, restored_masks):
                        reader.close()
                np.testing.assert_array_equal(
                    np.load(output.with_name(output.stem + '.times.npy')), times
                )
                evidence.append(
                    dict(
                        batch_tracks=batch,
                        tracks=M,
                        source_bytes=source.stat().st_size,
                        archive_bytes=archive.stat().st_size,
                        max_error=maximum,
                        encode=encode_metrics,
                        decode=decode_metrics,
                    )
                )
            EVIDENCE['streaming'] = evidence


if __name__ == '__main__':
    unittest.main()
