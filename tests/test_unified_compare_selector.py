"""Small synthetic contracts for exact decoded-code recompression wrappers."""

import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts/unified_compare'
sys.path.insert(0, str(SCRIPTS))

import numpy as np
import decode_selector as D
import compare_selector as C


def record(codes, first=7):
    return SimpleNamespace(
        positions=codes.astype(np.float32),
        times=np.arange(1, codes.shape[1] + 1, dtype=np.float64),
        valid=np.ones(codes.shape[:2], dtype=bool),
        track_ids=np.arange(first, first + len(codes), dtype='<u4'),
        organ_labels=None,
    )


def manifest():
    return dict(
        schema=1,
        kind=D.KIND,
        engine='selector',
        rounding='nearest-integer-no-clipping',
        code_dtype='|u1',
        float_epsilon=0.49,
        decoder_binaries={},
        canonical_npz_sha256='0' * 64,
        gops=[
            dict(
                gop_id=0,
                rows=3,
                frames=2,
                frame_indices=[1, 2],
                meta_files=['metadata/001.json', 'metadata/002.json'],
                metadata_sha256='0' * 64,
                canonical_npz='canonical.npz',
                code_payload_sha256='0' * 64,
                shards=[
                    dict(first=0, count=2, file='gop_000/000.trc', bytes=1, sha256='0' * 64),
                    dict(first=2, count=1, file='gop_000/001.trc', bytes=1, sha256='0' * 64),
                ],
            )
        ],
    )


class IntegerRestoration(unittest.TestCase):
    def test_joint_vector_bound_restores_all_original_bytes(self):
        source = np.array(
            [[[0, 255, 3], [10, 20, 30], [255, 0, 128]], [[5, 90, 1], [255, 240, 0], [99, 3, 252]]],
            dtype=np.uint8,
        )
        before = source.copy()
        item = record(source)
        item.positions += np.array([0.1, -0.2, 0.3], dtype=np.float32)
        restored, audit = D.restore_codes(item, 7, len(source), item.times.copy())
        self.assertEqual(restored.dtype, np.uint8)
        np.testing.assert_array_equal(restored, source)
        np.testing.assert_array_equal(source, before)
        self.assertLessEqual(audit['max_float_code_error'], 0.49)
        self.assertFalse(audit['clipping'])

    def test_boundary_floats_are_rounded_before_uint8_range_validation(self):
        source = np.array([[[0, 255, 128]]], dtype=np.uint8)
        item = record(source)
        item.positions[:] = [-0.1, 255.1, 128.1]
        rebuilt, _ = D.restore_codes(item, 7, 1, item.times)
        np.testing.assert_array_equal(rebuilt, source)

    def test_clipping_ties_and_only_coordinatewise_bounds_cannot_pass(self):
        source = np.zeros((1, 1, 3), dtype=np.uint8)
        for value in (
            [256.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.4, 0.4, 0.0],
            [float('nan'), 0.0, 0.0],
        ):
            with self.subTest(value=value):
                item = record(source)
                item.positions[:] = value
                with self.assertRaises(ValueError):
                    D.restore_codes(item, 7, 1, item.times)

    def test_clock_row_identity_visibility_and_dtype_are_not_inferred(self):
        source = np.zeros((2, 3, 3), dtype=np.uint8)
        mutations = (
            lambda r: setattr(r, 'positions', r.positions.astype(np.float64)),
            lambda r: setattr(r, 'times', r.times + 1),
            lambda r: setattr(r, 'times', r.times.astype(np.float32)),
            lambda r: r.valid.__setitem__((0, 0), False),
            lambda r: setattr(r, 'track_ids', r.track_ids[::-1].copy()),
            lambda r: setattr(r, 'track_ids', r.track_ids.astype(np.int32)),
            lambda r: setattr(r, 'organ_labels', np.zeros(2, dtype=np.uint8)),
            lambda r: setattr(r, 'triangles', np.array([[0, 1, 0]], dtype=np.int32)),
        )
        for mutation in mutations:
            item = record(source)
            clock = item.times.copy()
            mutation(item)
            with self.assertRaises(ValueError):
                D.restore_codes(item, 7, 2, clock)

    def test_real_native_selection_and_common_decode_restore_every_code(self):
        from trajectory_agent.observed import select_field_encoder
        from trajectory_agent.archive import decode_archive

        times = np.arange(1, 7, dtype=np.float64)
        seed = np.array(
            [[20, 30, 40], [60, 70, 80], [95, 105, 115], [150, 170, 190]], dtype=np.int16
        )
        source = (
            seed[:, None, :]
            + np.arange(6, dtype=np.int16)[None, :, None] * np.array([1, 2, -1], dtype=np.int16)
        ).astype(np.uint8)
        before = source.copy()
        positions = source.astype(np.float32)
        ids = np.arange(7, 11, dtype='<u4')
        valid = np.ones(source.shape[:2], bool)
        blob, plan = select_field_encoder(
            positions,
            times,
            valid,
            0.49,
            track_ids=ids,
            organ_labels=None,
            profile='quick',
            objective='compact',
            decoder_binaries={},
            batch_tracks=4,
            max_work_bytes=64 << 20,
            wall_seconds=60,
        )
        self.assertTrue(plan['selected']['independent_audit']['audit_passed'])
        restored = decode_archive(blob, max_work_bytes=64 << 20, wall_seconds=60)
        exact, _ = D.restore_codes(restored, 7, 4, times)
        np.testing.assert_array_equal(exact, source)
        np.testing.assert_array_equal(source, before)


class LosslessControls(unittest.TestCase):
    def test_raw_and_modulo_delta_controls_restore_wraps_and_keep_input(self):
        values = np.array(
            [[[0, 255, 7], [255, 0, 8], [0, 255, 9]], [[255, 0, 254], [0, 255, 0], [255, 0, 255]]],
            dtype=np.uint8,
        )
        for mode in ('raw-zstd', 'delta-zstd'):
            for source in (values, values[:, ::-1]):
                before = source.copy()
                source.flags.writeable = False
                packet = D.encode_control(source, mode)
                rebuilt = D.decode_control(packet, source.shape, mode)
                np.testing.assert_array_equal(source, before)
                np.testing.assert_array_equal(rebuilt, source)

    def test_corrupt_mode_shape_truncation_and_resource_extent_reject(self):
        source = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        blob = D.encode_control(source, 'raw-zstd')
        for packet, shape, mode in (
            (blob, source.shape, 'delta-zstd'),
            (blob, (4, 3, 3), 'raw-zstd'),
            (blob[:-1], source.shape, 'raw-zstd'),
        ):
            with self.subTest(mode=mode, shape=shape, length=len(packet)):
                with self.assertRaises(Exception):
                    D.decode_control(packet, shape, mode)
        with self.assertRaises(MemoryError):
            D.decode_control(blob, source.shape, 'raw-zstd', max_work_bytes=1 << 20)

    def test_appended_data_and_concatenated_zstd_frames_are_not_ignored(self):
        import zstandard as zstd

        source = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        blob = D.encode_control(source, 'raw-zstd')
        for tail in (b'ignored junk', zstd.ZstdCompressor().compress(b'other frame')):
            with self.assertRaises(Exception):
                D.decode_control(blob + tail, source.shape, 'raw-zstd')

    def test_empty_arrays_are_not_serialized(self):
        for shape in ((0, 3, 3), (2, 0, 3)):
            with self.assertRaises(ValueError):
                D.encode_control(np.zeros(shape, dtype=np.uint8), 'raw-zstd')


class BundleIndices(unittest.TestCase):
    def test_shard_gaps_duplicates_and_incomplete_rows_reject(self):
        self.assertIs(D.validate_manifest(manifest())['gops'][0]['gop_id'], 0)
        for mutate in (
            lambda m: m['gops'][0]['shards'][0].update(first=1),
            lambda m: m['gops'][0]['shards'][1].update(file='gop_000/000.trc'),
            lambda m: m['gops'][0].update(rows=4),
            lambda m: m['gops'][0].update(gop_id=-1),
        ):
            item = copy.deepcopy(manifest())
            mutate(item)
            with self.assertRaises(ValueError):
                D.validate_manifest(item)

    def test_paths_cannot_escape_or_follow_a_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'bundle'
            root.mkdir()
            external = Path(directory) / 'external'
            external.mkdir()
            (root / 'link').symlink_to(external, target_is_directory=True)
            for name in (
                '../external/file',
                'nested/../../file',
                '/tmp/file',
                'link/file',
                'a\\b',
                '.',
            ):
                with self.subTest(name=name):
                    with self.assertRaises(ValueError):
                        D.relative_path(root, name)
            self.assertEqual(D.relative_path(root, 'nested/file'), root / 'nested/file')

    def test_fresh_output_rejects_overlap_without_changing_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'bundle'
            root.mkdir()
            marker = root / 'untouched'
            marker.write_bytes(b'original')
            for output in (root, root / 'child', Path(directory)):
                with self.assertRaises(ValueError):
                    D.fresh_output(output, root)
            self.assertEqual(marker.read_bytes(), b'original')
            self.assertFalse((root / 'child').exists())

    def test_source_free_bundle_restores_codes_offsets_and_canonical_positions(self):
        import hashlib
        import json
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / 'bundle'
            bundle.mkdir()
            (bundle / 'meta').mkdir()
            (bundle / 'payload').mkdir()
            source = np.array(
                [
                    [[0, 255, 7], [255, 0, 9]],
                    [[10, 11, 12], [13, 14, 15]],
                    [[99, 127, 128], [0, 250, 255]],
                    [[200, 201, 202], [3, 2, 1]],
                ],
                dtype=np.uint8,
            )
            packet = D.encode_control(source, 'delta-zstd')
            payload = bundle / 'payload/000.rgbz'
            payload.write_bytes(packet)
            names = []
            metas = []
            for index in range(2):
                name = f'meta/{index+1:03d}.json'
                names.append(name)
                meta = dict(
                    shape=[4, 3],
                    dtype='float32',
                    mins=[-1.0 - index, -2.0, -3.0],
                    maxs=[1.0 + index, 2.0, 3.0],
                )
                metas.append(meta)
                (bundle / name).write_text(json.dumps(meta))
            canonical = np.arange(12, dtype=np.float16).reshape(4, 3) / 8
            np.savez(bundle / 'canonical.npz', gop_0_position=canonical)
            m = manifest()
            m['engine'] = 'delta-zstd'
            m['canonical_npz_sha256'] = D.sha(bundle / 'canonical.npz')
            m['gops'] = [
                dict(
                    gop_id=0,
                    rows=4,
                    frames=2,
                    frame_indices=[1, 2],
                    meta_files=names,
                    metadata_sha256=D.metadata_hash(bundle, names),
                    canonical_npz='canonical.npz',
                    code_payload_sha256=hashlib.sha256(source.tobytes()).hexdigest(),
                    shards=[
                        dict(
                            first=0,
                            count=4,
                            file='payload/000.rgbz',
                            bytes=len(packet),
                            sha256=D.sha(payload),
                        )
                    ],
                )
            ]
            (bundle / D.MANIFEST).write_bytes(D.json_bytes(m))
            original = {
                p.relative_to(bundle).as_posix(): D.sha(p) for p in bundle.rglob('*') if p.is_file()
            }
            output = Path(directory) / 'restored'
            with patch(
                'unified_io.inspect_source',
                side_effect=AssertionError('Original source cannot be read'),
            ):
                result = D.decode_bundle(
                    bundle, output, dynamic_positions=True, wall_seconds=30, max_work_bytes=64 << 20
                )
            self.assertTrue(result['source_free'])
            exact = np.load(output / 'gop_000/code.npy', allow_pickle=False)
            offsets = np.load(output / 'gop_000/physicaloffset.npy', allow_pickle=False)
            world = np.load(output / 'gop_000/dynamicpositions.npy', allow_pickle=False)
            expected = np.empty(source.shape, np.float32)
            for j, meta in enumerate(metas):
                normalized = (
                    (source[:, j].astype(np.uint16) << 8).astype(np.float64) / 65535.0
                ).astype(np.float32)
                low = np.asarray(meta['mins'], np.float32)
                high = np.asarray(meta['maxs'], np.float32)
                expected[:, j] = normalized * (high - low) + low
            np.testing.assert_array_equal(exact, source)
            np.testing.assert_array_equal(offsets, expected)
            np.testing.assert_array_equal(
                world, canonical.astype(np.float32)[:, None, :] + expected
            )
            self.assertLess(offsets[0, 0, 1], np.float32(metas[0]['maxs'][1]))
            self.assertEqual(
                original,
                {
                    p.relative_to(bundle).as_posix(): D.sha(p)
                    for p in bundle.rglob('*')
                    if p.is_file()
                },
            )


class ConservativeByteDominance(unittest.TestCase):
    def test_bound_uses_fixed_common_assets_and_equality_cannot_be_smaller(self):
        common = 14_438_726
        original = 18_200_207
        below = C.source_byte_bound(common, 3_761_480, original, 13, 80)
        equal = C.source_byte_bound(common, 3_761_481, original, 14, 80)
        above = C.source_byte_bound(common, 3_761_482, original, 14, 80)
        self.assertFalse(below['dominated'])
        self.assertEqual(below['lower_bound_bytes'], original - 1)
        self.assertTrue(equal['dominated'])
        self.assertEqual(equal['lower_bound_bytes'], original)
        self.assertEqual(equal['remaining_shards'], 66)
        self.assertFalse(equal['certified_full_selector_archive'])
        self.assertTrue(above['dominated'])
        self.assertIn('no global outer compression', equal['objective'])
        self.assertNotIn('complete_bytes', equal)

    def test_malformed_byte_and_shard_counts_reject(self):
        valid = [90, 10, 100, 1, 2]
        for index, value in ((0, -1), (1, True), (2, 0), (3, 1.0), (3, 3), (4, 0)):
            args = valid.copy()
            args[index] = value
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    C.source_byte_bound(*args)

    def test_a_proven_exclusion_resolves_comparison_without_completing_codec(self):
        proof = C.source_byte_bound(90, 11, 100, 1, 2)
        rows = [
            dict(engine='raw-zstd', status='complete', complete_bytes=80),
            dict(engine='delta-zstd', status='complete', complete_bytes=75),
            dict(
                engine='selector',
                status='dominated-by-source-byte-bound',
                dominance_proof=proof,
                complete_bytes=None,
                package_ratio=None,
                package_saving_fraction=None,
                position_payload_bytes=None,
                position_package_bytes=None,
                position_saving_fraction=None,
            ),
        ]
        self.assertEqual(
            C.resolution_flags(rows, 3),
            dict(all_engines_complete=False, all_comparisons_resolved=True),
        )
        self.assertFalse(C.resolution_flags(rows[:2], 3)['all_comparisons_resolved'])
        failed = copy.deepcopy(rows)
        failed[0]['status'] = 'incomplete'
        self.assertFalse(C.resolution_flags(failed, 3)['all_comparisons_resolved'])
        completed = copy.deepcopy(rows)
        completed[-1] = dict(engine='selector', status='complete', complete_bytes=101)
        self.assertEqual(
            C.resolution_flags(completed, 3),
            dict(all_engines_complete=True, all_comparisons_resolved=True),
        )

    def test_pruned_rows_cannot_claim_completed_sizes_or_replace_full_controls(self):
        proof = C.source_byte_bound(90, 11, 100, 1, 2)
        record = dict(
            engine='selector', status='dominated-by-source-byte-bound', dominance_proof=proof
        )
        for key, value in (
            ('complete_bytes', 101),
            ('package_ratio', 0.9),
            ('package_saved_bytes', -1),
            ('position_payload_bytes', 11),
            ('position_package_bytes', 11),
        ):
            item = copy.deepcopy(record)
            item[key] = value
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    C.resolution_flags([item], 1)
        bad = copy.deepcopy(record)
        bad['dominance_proof']['lower_bound_bytes'] = 99
        with self.assertRaises(ValueError):
            C.resolution_flags([bad], 1)
        control = copy.deepcopy(record)
        control['engine'] = 'raw-zstd'
        with self.assertRaises(ValueError):
            C.resolution_flags([control], 1)


if __name__ == '__main__':
    unittest.main()
