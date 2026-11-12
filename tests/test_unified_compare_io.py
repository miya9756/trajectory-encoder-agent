"""Small fixtures only; real source movie decoding is a separately frozen run."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location(
    'unified_io', ROOT / 'scripts/unified_compare/unified_io.py'
)
IO = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(IO)


def fixture(root, frames=4):
    source = Path(root) / 'source'
    source.mkdir()
    positions = np.arange(19 * 3, dtype=np.float16).reshape(19, 3) / np.float16(8)
    np.savez_compressed(
        source / IO.NPZ_NAME, gop_0_position=positions, gop_0_static_idx=np.array(3, dtype=np.int64)
    )
    movie = source / 'gop_0_xyz_offsets_u.mkv'
    movie.write_bytes(b'fixture-video')
    folder = source / 'gop_0_motion_vectors_meta/xyz_offsets'
    folder.mkdir(parents=True)
    for j in range(1, frames + 1):
        metadata = dict(
            shape=[16, 3], dtype='float32', mins=[-0.1 * j, 0.2, -1.3], maxs=[0.3, 0.9 * j, 0.2]
        )
        (folder / f'{j:03d}.json').write_text(json.dumps(metadata))
    return source, positions


class UnifiedIOTests(unittest.TestCase):
    def test_inventory_original_scope_counts_and_no_source_change(self):
        with tempfile.TemporaryDirectory() as temp:
            source, _ = fixture(temp)
            result = IO.inspect_source(source, step_size=5, overlap_frames=1)
            self.assertEqual(len(result['gops']), 1)
            spec = result['gops'][0]
            self.assertEqual(spec['codes_shape'], [16, 4, 3])
            self.assertEqual(spec['frame_indices'], [1, 2, 3, 4])
            self.assertEqual(
                result['unchanged_bytes'], result['total_bytes'] - result['means_mkv_bytes']
            )
            self.assertEqual(
                result['xyz_meta_bytes'], sum(p.stat().st_size for p in source.rglob('*.json'))
            )
            self.assertIn('Caller-declared', result['clock']['basis'])
            self.assertTrue(IO.verify_source(result))

    def test_source_metadata_order_1000_and_no_missing_frames(self):
        with tempfile.TemporaryDirectory() as temp:
            source, _ = fixture(temp, frames=1001)
            result = IO.inspect_source(source, step_size=1002, overlap_frames=1)
            self.assertEqual(result['gops'][0]['local_frame_indices'], list(range(1, 1002)))
            self.assertTrue(result['gops'][0]['meta_files'][999].endswith('/1000.json'))
            (source / 'gop_0_motion_vectors_meta/xyz_offsets/010.json').unlink()
            with self.assertRaisesRegex(ValueError, 'contiguous'):
                IO.inspect_source(source, step_size=1002, overlap_frames=1)

    def test_upper_byte_rounding_and_rgb_channels_are_exact_legacy(self):
        codes = np.array([[[0, 255, 1], [255, 0, 128]], [[127, 64, 32], [1, 2, 3]]], dtype=np.uint8)
        metas = [
            dict(shape=[2, 3], dtype='float32', mins=[-0.01, -1.0, 0.5], maxs=[0.04, 2.0, 0.8]),
            dict(shape=[2, 3], dtype='float32', mins=[0.0, 0.7, -0.5], maxs=[0.8, 0.7, 0.3]),
        ]
        expected = np.empty(codes.shape, np.float32)
        for j, meta in enumerate(metas):
            upper = np.left_shift(codes[:, j].astype(np.uint16), 8)
            normalized = np.asarray(upper / (2**16 - 1), dtype=np.float32)
            lo = np.array(meta['mins'], np.float32)
            hi = np.array(meta['maxs'], np.float32)
            expected[:, j] = normalized * (hi - lo) + lo
        restored = IO.dequantize_rgb(codes, metas)
        self.assertEqual(restored.dtype, np.float32)
        self.assertEqual(restored.tobytes(), expected.tobytes())
        self.assertLess(restored[0, 0, 1], np.float32(metas[0]['maxs'][1]))
        self.assertEqual(
            IO.dequantize_rgb(codes[:, 0], metas[0]).tobytes(), expected[:, 0].tobytes()
        )

    def test_canonical_position_load_keeps_last_dynamic_original_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            source, positions = fixture(temp)
            got = IO.load_canonical_xyz(source / IO.NPZ_NAME, 0, 16)
            self.assertEqual(got.dtype, np.float32)
            self.assertEqual(got.tobytes(), positions[-16:].astype(np.float32).tobytes())

    def test_code_npy_preflight_rejects_object_and_wrong_extent_before_load(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'code.npy'
            codes = np.arange(16 * 4 * 3, dtype=np.uint8).reshape(16, 4, 3)
            np.save(path, codes, allow_pickle=False)
            self.assertEqual(IO.read_code_array(path).tobytes(), codes.tobytes())
            with path.open('ab') as stream:
                stream.write(b'extra')
            with patch.object(np, 'load') as loader, self.assertRaises(MemoryError):
                IO.read_code_array(path)
            loader.assert_not_called()
            np.save(
                path, np.array([[[object(), object(), object()]]], dtype=object), allow_pickle=True
            )
            with patch.object(np, 'load') as loader, self.assertRaises(ValueError):
                IO.read_code_array(path)
            loader.assert_not_called()

    def test_output_collision_and_traversal_fail_before_writing(self):
        with tempfile.TemporaryDirectory() as temp:
            source, _ = fixture(temp)
            for output in (source, source / 'new', source.parent):
                with self.assertRaises(ValueError):
                    IO.fresh_output(source, output)
            existing = Path(temp) / 'existing'
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                IO.fresh_output(source, existing)
            with self.assertRaises(ValueError):
                IO.safe_relative(source, '../outside')
            (source / 'link').symlink_to(existing)
            with self.assertRaises(ValueError):
                IO.safe_relative(source, 'link/file')

    def test_changed_source_and_inconsistent_split_reject(self):
        with tempfile.TemporaryDirectory() as temp:
            source, _ = fixture(temp)
            result = IO.inspect_source(source, step_size=5, overlap_frames=1)
            (source / 'gop_0_xyz_offsets_u.mkv').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'changed'):
                IO.verify_source(result)
            np.savez_compressed(
                source / IO.NPZ_NAME,
                gop_0_position=np.zeros((19, 3), np.float16),
                gop_0_static_idx=np.array(2, np.int64),
            )
            with self.assertRaisesRegex(ValueError, 'dynamic split'):
                IO.inspect_source(source, step_size=5, overlap_frames=1)

    def test_mocked_decoder_checks_frame_count_and_c_order_layout(self):
        from trajectory_common.reference_runtime import ReferenceRuntime

        with tempfile.TemporaryDirectory() as temp:
            source, _ = fixture(temp)
            inventory = IO.inspect_source(source, step_size=5, overlap_frames=1)
            spec = inventory['gops'][0]
            frame_major = np.arange(4 * 16 * 3, dtype=np.uint8).reshape(4, 16, 3)
            mode = {'extra': 0, 'wrong_grid': False}

            def fake_run(runtime, command, directory, budget, file_limit):
                if '-show_entries' in command:
                    probe = Path(command[4])
                    probe.write_text(
                        json.dumps(
                            dict(
                                streams=[
                                    dict(
                                        width=5 if mode['wrong_grid'] else 4,
                                        height=4,
                                        pix_fmt='gbrp',
                                        bits_per_raw_sample='8',
                                        codec_name='hevc',
                                    )
                                ]
                            )
                        )
                    )
                else:
                    raw = frame_major.tobytes()
                    if mode['extra'] == 1:
                        raw += bytes(16 * 3)
                    if mode['extra'] == -1:
                        raw = raw[: -16 * 3]
                    Path(command[-1]).write_bytes(raw)
                return 0.001

            with patch.object(ReferenceRuntime, 'run', fake_run):
                out = Path(temp) / 'decoded'
                IO.decode_gop(spec, source, out, ffmpeg=sys.executable, ffprobe=sys.executable)
                got = IO.read_code_array(out / 'code.npy')
                expected = frame_major.transpose(1, 0, 2).copy()
                self.assertTrue(got.flags.c_contiguous)
                self.assertEqual(got.tobytes(), expected.tobytes())
                self.assertEqual(np.load(out / 'times.npy').tolist(), [1.0, 2.0, 3.0, 4.0])
                for extra in (-1, 1):
                    mode['extra'] = extra
                    with self.assertRaisesRegex(ValueError, 'frame count'):
                        IO.decode_gop(
                            spec,
                            source,
                            Path(temp) / f'bad-{extra}',
                            ffmpeg=sys.executable,
                            ffprobe=sys.executable,
                        )
                mode.update(extra=0, wrong_grid=True)
                with self.assertRaisesRegex(ValueError, 'grid/sample depth'):
                    IO.decode_gop(
                        spec,
                        source,
                        Path(temp) / 'bad-grid',
                        ffmpeg=sys.executable,
                        ffprobe=sys.executable,
                    )
            self.assertTrue(IO.verify_source(inventory))

    @unittest.skipUnless(
        os.environ.get('UNIFIED_TEST_FFMPEG'), 'explicit real FFmpeg synthetic opt-in'
    )
    def test_real_ffv1_rgb_fixture_decodes_identically(self):
        from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime

        requested = Path(os.environ['UNIFIED_TEST_FFMPEG']).expanduser()
        ffprobe = os.environ.get('UNIFIED_TEST_FFPROBE') or shutil.which('ffprobe')
        if (
            not requested.is_file()
            or not os.access(requested, os.X_OK)
            or not ffprobe
            or not Path(ffprobe).is_file()
            or not os.access(ffprobe, os.X_OK)
        ):
            self.skipTest('Optional real FFmpeg/FFprobe binaries are unavailable')
        with tempfile.TemporaryDirectory() as temp:
            source, _ = fixture(temp)
            raw = Path(temp) / 'rgb.raw'
            rgb = (
                ((np.arange(4 * 16 * 3, dtype=np.uint16) * 37 + 19) % 256)
                .astype(np.uint8)
                .reshape(4, 16, 3)
            )
            raw.write_bytes(rgb.tobytes())
            runtime = ReferenceRuntime(
                ReferencePolicy(
                    'Synthetic RGB fixture',
                    cpu_seconds=30,
                    child_address_space_bytes=768 << 20,
                    max_binary_bytes=128 << 20,
                    max_work_bytes=256 << 20,
                    max_stream_bytes=8 << 20,
                    max_transient_bytes=16 << 20,
                )
            )
            binary, _ = runtime.binary(requested)
            budget = runtime.budget(30)
            runtime.run(
                [
                    binary,
                    '-nostdin',
                    '-v',
                    'error',
                    '-threads',
                    '1',
                    '-filter_threads',
                    '1',
                    '-f',
                    'rawvideo',
                    '-pix_fmt',
                    'rgb24',
                    '-s',
                    '4x4',
                    '-framerate',
                    '30',
                    '-i',
                    raw,
                    '-c:v',
                    'ffv1',
                    '-level',
                    '3',
                    '-pix_fmt',
                    'bgr0',
                    '-y',
                    source / 'gop_0_xyz_offsets_u.mkv',
                ],
                Path(temp),
                budget,
                8 << 20,
            )
            inventory = IO.inspect_source(source, step_size=5, overlap_frames=1)
            out = Path(temp) / 'decoded'
            IO.decode_gop(inventory['gops'][0], source, out, ffmpeg=binary, ffprobe=ffprobe)
            self.assertEqual(
                IO.read_code_array(out / 'code.npy').tobytes(),
                rgb.transpose(1, 0, 2).copy().tobytes(),
            )
            self.assertTrue(IO.verify_source(inventory))


if __name__ == '__main__':
    unittest.main()
