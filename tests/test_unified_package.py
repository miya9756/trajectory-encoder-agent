"""Portable publication, incumbent and source-free exact-package contracts."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts' / 'unified_compare'))

import package_io as package
import select_package as selector
from select_package import choose_winner


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_inventory(root):
    return [
        dict(relative_path=p.relative_to(root).as_posix(), bytes=p.stat().st_size, sha256=digest(p))
        for p in sorted(root.rglob('*'))
        if p.is_file()
    ]


class UnifiedPackageContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='unified-package-test-')
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)

    def fixture(self, movie_bytes=16384, *, numerical=False):
        source = self.base / 'source'
        source.mkdir()
        movie = 'gop_0_xyz_offsets_u.mkv'
        (source / movie).write_bytes(b'original-movie-' + b'x' * (movie_bytes - 15))
        (source / 'gop_0_quat_w.mkv').write_bytes(b'untouched-quaternion-video')
        n, t = (4, 2) if numerical else (1, 1)
        meta_names, metas = [], []
        for j in range(t):
            name = f'gop_0_motion_vectors_meta/xyz/{j+1:03d}.json'
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            meta = dict(
                shape=[n, 3],
                dtype='float32',
                mins=[-0.1 + j * 0.02, -0.2, 0.3],
                maxs=[0.2 + j * 0.03, 0.4, 0.7],
            )
            path.write_text(json.dumps(meta))
            meta_names.append(name)
            metas.append(meta)
        npz = 'quantized_gaussian_pruned.npz'
        if numerical:
            import numpy as np

            canonical = np.arange(n * 3, dtype=np.float16).reshape(n, 3) / np.float16(8)
            np.savez(source / npz, gop_0_position=canonical)
        else:
            (source / npz).write_bytes(b'retained-canonical-and-other-gaussian-attributes')
        spec = dict(
            gop_id=0,
            rows=n,
            frames=t,
            codes_shape=[n, t, 3],
            video_shape=[int(n**0.5), int(n**0.5), 3],
            frame_indices=list(range(1, t + 1)),
            local_frame_indices=list(range(1, t + 1)),
            keyframe_index=0,
            meta_files=meta_names,
            metas=metas,
            means_mkv=movie,
            canonical_npz=npz,
            source_mkv_sha256=digest(source / movie),
        )
        files = file_inventory(source)
        total = sum(row['bytes'] for row in files)
        inventory = dict(
            schema=1,
            source_root=str(source),
            files=files,
            gops=[spec],
            total_bytes=total,
            means_mkv_bytes=(source / movie).stat().st_size,
            unchanged_bytes=total - (source / movie).stat().st_size,
            xyz_meta_bytes=sum((source / name).stat().st_size for name in meta_names),
            clock=dict(
                basis='Caller-declared exporter GOP convention; physical sampling clock not recorded',
                step_size=30,
                overlap_frames=5,
            ),
        )
        cache = dict(gops=[dict(spec, code_payload_sha256='a' * 64)])
        return source, inventory, cache

    def winner(self, source, inventory, *, method='grid:raw', size=7, blob=None):
        if method == 'keep-original':
            path = source / inventory['gops'][0]['means_mkv']
        else:
            path = self.base / 'candidate.bin'
            path.write_bytes(blob if blob is not None else b'c' * size)
        return dict(
            gop_id=0,
            method=method,
            status='pass',
            complete_bytes=path.stat().st_size,
            payload_path=str(path),
            payload_sha256=digest(path),
        )

    def test_incumbent_is_required_and_failed_candidates_cannot_win(self):
        rows = [
            dict(gop_id=0, method='keep-original', status='pass', complete_bytes=10),
            dict(gop_id=0, method='grid:raw', status='failed', complete_bytes=1),
            dict(gop_id=0, method='grid:space-time', status='pass', complete_bytes=9),
        ]
        self.assertEqual(choose_winner(rows, 0)['method'], 'grid:space-time')
        with self.assertRaises(ValueError):
            choose_winner(rows[1:], 0)
        with self.assertRaises(ValueError):
            choose_winner([dict(rows[0], status='failed')], 0)
        with self.assertRaises(ValueError):
            choose_winner([rows[0], rows[0]], 0)

    def test_exact_ties_keep_original_independently_of_result_order(self):
        original = dict(gop_id=0, method='keep-original', status='pass', complete_bytes=10)
        other = dict(gop_id=0, method='grid:raw', status='pass', complete_bytes=10)
        for rows in ([original, other], [other, original]):
            self.assertIs(choose_winner(rows, 0), original)

    def test_null_boolean_and_nonpositive_accepted_sizes_are_rejected(self):
        original = dict(gop_id=0, method='keep-original', status='pass', complete_bytes=10)
        for value in (None, True, 0, -1, 1.5):
            with self.subTest(size=value), self.assertRaises(ValueError):
                choose_winner(
                    [
                        original,
                        dict(gop_id=0, method='grid:raw', status='pass', complete_bytes=value),
                    ],
                    0,
                )

    def test_manifest_overhead_can_force_exact_original_copy(self):
        source, inv, cache = self.fixture(movie_bytes=1024)
        before = file_inventory(source)
        winner = self.winner(source, inv, size=1023)
        out = self.base / 'selected'
        result = package.publish(source, out, inv, cache, [winner], 'b' * 64)
        self.assertTrue(result['keep_original'])
        self.assertEqual(result['format'], 'legacy-original-copy')
        self.assertEqual(result['complete_bytes'], inv['total_bytes'])
        self.assertGreaterEqual(result['proposed_mixed_complete_bytes'], inv['total_bytes'])
        self.assertEqual(result['saved_bytes'], 0)
        self.assertEqual(file_inventory(out), before)
        self.assertEqual(file_inventory(source), before)
        self.assertFalse((out / package.MANIFEST).exists())

    def test_mixed_package_counts_common_once_plus_payload_and_manifest(self):
        source, inv, cache = self.fixture()
        before = file_inventory(source)
        winner = self.winner(source, inv)
        out = self.base / 'selected'
        result = package.publish(source, out, inv, cache, [winner], 'b' * 64)
        self.assertFalse(result['keep_original'])
        self.assertEqual(result['format'], package.KIND)
        manifest = json.loads((out / package.MANIFEST).read_text())
        self.assertEqual(package.validate_manifest(manifest), manifest)
        actual = sum(row['bytes'] for row in file_inventory(out))
        self.assertEqual(
            actual,
            inv['unchanged_bytes']
            + winner['complete_bytes']
            + (out / package.MANIFEST).stat().st_size,
        )
        self.assertEqual(result['complete_bytes'], actual)
        self.assertLess(actual, inv['total_bytes'])
        self.assertFalse((out / inv['gops'][0]['means_mkv']).exists())
        self.assertEqual((out / 'code_packets/gop_000.bin').read_bytes(), b'c' * 7)
        self.assertEqual(
            digest(out / 'quantized_gaussian_pruned.npz'),
            digest(source / 'quantized_gaussian_pruned.npz'),
        )
        self.assertEqual(file_inventory(source), before)
        self.assertNotIn(str(source), (out / package.MANIFEST).read_text())

    def test_source_change_in_unselected_xyz_movie_aborts_before_publication(self):
        source, inv, cache = self.fixture()
        winner = self.winner(source, inv)
        (source / inv['gops'][0]['means_mkv']).write_bytes(b'changed-unselected-original')
        out = self.base / 'selected'
        with self.assertRaises(ValueError):
            package.publish(source, out, inv, cache, [winner], 'b' * 64)
        self.assertFalse(out.exists())

    def test_source_reserved_namespace_collisions_are_rejected_before_writes(self):
        for reserved in (package.MANIFEST, 'code_packets/gop_000.bin'):
            with self.subTest(reserved=reserved):
                local = self.base / reserved.replace('/', '-')
                local.mkdir()
                old_base = self.base
                self.base = local
                try:
                    source, inv, cache = self.fixture()
                    p = source / reserved
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b'existing-original-asset')
                    inv['files'] = file_inventory(source)
                    inv['total_bytes'] = sum(row['bytes'] for row in inv['files'])
                    inv['unchanged_bytes'] = inv['total_bytes'] - inv['means_mkv_bytes']
                    winner = self.winner(source, inv)
                    out = self.base / 'selected'
                    with self.assertRaises((ValueError, FileExistsError)):
                        package.publish(source, out, inv, cache, [winner], 'b' * 64)
                    self.assertFalse(out.exists())
                finally:
                    self.base = old_base

    def test_existing_and_overlapping_publication_paths_are_rejected(self):
        source, inv, cache = self.fixture()
        winner = self.winner(source, inv)
        existing = self.base / 'exists'
        existing.mkdir()
        for out in (source, source / 'new', self.base, existing):
            with self.subTest(out=out), self.assertRaises((ValueError, FileExistsError)):
                package.publish(source, out, inv, cache, [winner], 'b' * 64)
        self.assertFalse((source / 'new').exists())

    def test_manifest_rejects_unsafe_routes_paths_shapes_and_hashes(self):
        source, inv, cache = self.fixture()
        good = package.make_manifest(inv, cache, [self.winner(source, inv)], 'b' * 64)
        self.assertEqual(package.validate_manifest(good), good)
        changes = (
            lambda m: m['gops'][0].update(route='caller.module'),
            lambda m: m['gops'][0].update(method='grid:unknown'),
            lambda m: m['gops'][0].update(file='../escape.bin'),
            lambda m: m['gops'][0].update(meta_files=['/absolute.json']),
            lambda m: m['gops'][0].update(canonical_npz='../outside.npz'),
            lambda m: m['gops'][0].update(rows=True),
            lambda m: m['gops'][0].update(codes_shape=[1, 2, 3]),
            lambda m: m['gops'][0].update(sha256='not-a-sha256'),
            lambda m: m['gops'][0].update(code_payload_sha256='g' * 64),
            lambda m: m['gops'][0].update(metadata_sha256='0'),
            lambda m: m.update(canonical_npz_sha256='invalid'),
        )
        for change in changes:
            bad = copy.deepcopy(good)
            change(bad)
            with self.subTest(manifest=bad), self.assertRaises((ValueError, TypeError)):
                package.validate_manifest(bad)

    def test_published_grid_package_decodes_without_original_source(self):
        import numpy as np
        from trajectory_codec.video import unified_grid

        source, inv, cache = self.fixture(numerical=True)
        codes = np.array(
            [
                [[0, 255, 127], [255, 0, 128]],
                [[3, 8, 17], [19, 201, 249]],
                [[255, 255, 255], [0, 0, 0]],
                [[15, 52, 131], [254, 1, 65]],
            ],
            dtype=np.uint8,
        )
        cache['gops'][0]['code_payload_sha256'] = hashlib.sha256(codes.tobytes()).hexdigest()
        blob, _ = unified_grid.encode(codes, method='space-time')
        winner = self.winner(source, inv, method='grid:space-time', blob=blob)
        out = self.base / 'selected'
        result = package.publish(source, out, inv, cache, [winner], 'b' * 64)
        self.assertFalse(result['keep_original'])
        before = file_inventory(out)
        # The decoder has only the copied bundle: original path is unavailable.
        hidden = self.base / 'original-not-at-recorded-path'
        source.rename(hidden)
        restored = self.base / 'restored'
        report = package.decode_package(out, restored, dynamic_positions=True)
        self.assertEqual(report['status'], 'complete')
        self.assertTrue(report['source_free'])
        np.testing.assert_array_equal(np.load(restored / 'gop_000/code.npy'), codes)
        np.testing.assert_array_equal(np.load(restored / 'gop_000/times.npy'), [1.0, 2.0])
        expected = np.empty(codes.shape, np.float32)
        for j, meta in enumerate(inv['gops'][0]['metas']):
            normalized = ((codes[:, j].astype(np.uint16) << 8).astype(np.float64) / 65535.0).astype(
                np.float32
            )
            low = np.asarray(meta['mins'], np.float32)
            high = np.asarray(meta['maxs'], np.float32)
            expected[:, j] = normalized * (high - low) + low
        np.testing.assert_array_equal(np.load(restored / 'gop_000/physicaloffset.npy'), expected)
        canonical = np.arange(12, dtype=np.float16).reshape(4, 3) / np.float16(8)
        np.testing.assert_array_equal(
            np.load(restored / 'gop_000/dynamicpositions.npy'),
            canonical.astype(np.float32)[:, None, :] + expected,
        )
        self.assertEqual(file_inventory(out), before)

    def test_real_supervised_worker_entrypoints_use_the_standalone_script_cwd(self):
        """Exercise the real -m launch that a conflicting ``scripts`` package broke."""
        import numpy as np

        source, inv, cache = self.fixture(numerical=True)
        codes = np.arange(4 * 2 * 3, dtype=np.uint8).reshape(4, 2, 3)
        decoded = self.base / 'decoded-reference'
        decoded.mkdir()
        np.save(decoded / 'code.npy', codes, allow_pickle=False)
        np.save(decoded / 'times.npy', np.array([1.0, 2.0], np.float64), allow_pickle=False)
        spec = dict(
            cache['gops'][0],
            code_path='code.npy',
            times_path='times.npy',
            code_file_sha256=digest(decoded / 'code.npy'),
            times_file_sha256=digest(decoded / 'times.npy'),
            code_payload_sha256=hashlib.sha256(codes.tobytes()).hexdigest(),
        )
        cache['gops'] = [spec]
        # Neither route invokes video. Explicit pinned executable placeholders
        # still exercise both workers' dependency-identity guards.
        binary = dict(path=sys.executable, sha256=digest(sys.executable))
        binaries = dict(ffmpeg=binary, ffprobe=binary)
        limits = dict(selector.LIMITS, trial_cpu_upper_bound_seconds=30, trial_wall_seconds=30)
        run = self.base / 'cohort'
        run.mkdir()
        request = dict(
            method='grid:space-time',
            spec=spec,
            source=str(source),
            decoded=str(decoded),
            software_sources={},
            binaries=binaries,
            limits=limits,
        )
        row = selector.execute_trial(run, request, 0, time.monotonic() + 30)
        self.assertEqual(row['status'], 'pass', row)
        self.assertTrue(row['exact_rgb_bytes'])
        selected = run / 'selected'
        publication = package.publish(source, selected, inv, cache, [row], binary['sha256'])
        self.assertFalse(publication['keep_original'])
        final = run / 'final-audit'
        final.mkdir()
        final_request = dict(
            source=str(source),
            decoded=str(decoded),
            bundle=str(selected),
            output=str(run / 'restored'),
            cache=cache,
            binaries=binaries,
            limits=limits,
            software_sources={},
            trial_dir=str(final),
        )
        (final / 'request.json').write_text(json.dumps(final_request))
        outcome = selector.execute_final_audit(final, time.monotonic() + 30)
        self.assertEqual(outcome['returncode'], 0, (final / 'process.log').read_text())
        self.assertFalse(outcome['timed_out'])
        audit = json.loads((final / 'result.json').read_text())
        self.assertEqual(audit['status'], 'pass', audit)
        self.assertTrue(audit['source_free_reconstruction'])
        self.assertTrue(audit['exact_original_codes'])
        self.assertTrue(audit['exact_original_clock'])
        np.testing.assert_array_equal(np.load(run / 'restored/gop_000/code.npy'), codes)


if __name__ == '__main__':
    unittest.main()
