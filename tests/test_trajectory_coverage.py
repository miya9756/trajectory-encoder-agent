"""Coverage loss is opt-in, counted and distinct from retained-position error."""

import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from trajectory_codec import api, container, coverage


def rigid_source(tracks=31, dtype=np.float32, invisible=False, gaps=False):
    times = np.array([0.0, 0.01, 0.03, 0.06, 0.1, 0.2, 0.5, 1.0, 2.0])
    seed = np.column_stack((np.arange(tracks) * 0.2, np.arange(tracks) * 0.03))
    X = (seed[:, None] + times[None, :, None] * np.array([1.0, 0.3])).astype(dtype)
    valid = np.ones(X.shape[:2], bool)
    if gaps:
        valid[0, 3:5] = False
        valid[1] = False
        valid[1, 4] = True
    if invisible:
        X = np.concatenate((X, np.full((1, len(times), 2), np.nan, dtype)), axis=0)
        valid = np.concatenate((valid, np.zeros((1, len(times)), bool)), axis=0)
    X[~valid] = np.nan
    return X, times, valid


def entropy_source(dtype=np.float32, invisible=False, gaps=False):
    """Long independent motions make a real dropped packet beat wrapper bytes."""
    rng = np.random.default_rng(20261106)
    times = np.linspace(0.0, 1.0, 256)
    X = (100 * rng.normal(size=(31, len(times), 2)).cumsum(axis=1)).astype(dtype)
    valid = np.ones(X.shape[:2], bool)
    if gaps:
        valid[0, 3:5] = False
        valid[1] = False
        valid[1, 4] = True
    if invisible:
        X = np.concatenate((X, np.full((1, len(times), 2), np.nan, dtype)), axis=0)
        valid = np.concatenate((valid, np.zeros((1, len(times)), bool)), axis=0)
    X[~valid] = np.nan
    return X, times, valid


def unpack_outer(blob):
    arrays, meta = container.unpack(blob)
    times = arrays.pop('_times')
    valid = (
        np.unpackbits(arrays.pop('_valid'), bitorder='little', count=math.prod(meta['shape'][:2]))
        .reshape(meta['shape'][:2])
        .astype(bool)
    )
    return arrays, meta, times, valid


class CoverageContracts(unittest.TestCase):
    options = dict(ordering_mode='plas', plas_passes=1, storage_layout='auto')

    def encode(self, X, times, valid, fraction=0.25):
        return coverage.encode_subset(
            X,
            times,
            valid,
            0.04,
            'grouped-sparse',
            drop_fraction=fraction,
            threads=1,
            encode_options=self.options,
        )

    def test_real_plas_subset_packet_and_retained_error_scope(self):
        X, times, valid = entropy_source(invisible=True)
        blob = self.encode(X, times, valid)
        full = api.encode(X, times, valid, 0.04, method='grouped-sparse', threads=1, **self.options)
        self.assertLess(len(blob), len(full))
        arrays, meta, tt, vv = unpack_outer(blob)
        self.assertEqual(meta['method'], 'coverage-subset')
        retained = np.unpackbits(arrays['retained'], bitorder='little', count=len(X)).astype(bool)
        original = (
            np.unpackbits(arrays['source_valid'], bitorder='little', count=valid.size)
            .reshape(valid.shape)
            .astype(bool)
        )
        np.testing.assert_array_equal(original, valid)
        self.assertTrue(retained[-1], 'preexisting invisible identity must remain')
        c = meta['coverage']
        self.assertEqual(c['source_nonempty_tracks'], 31)
        self.assertEqual(c['dropped_tracks'], 6)
        self.assertEqual(c['retained_tracks'], 25)
        self.assertEqual(c['stored_tracks'], 26)
        self.assertLessEqual(c['dropped_tracks'], math.floor(0.25 * 31))
        self.assertEqual(c, meta['details']['coverage'])
        np.testing.assert_array_equal(vv, valid & retained[:, None])
        decoded = coverage.decode(arrays, meta['details'], tt, vv, threads=1)
        self.assertTrue(np.all(np.isnan(decoded[~retained])))
        self.assertTrue(api.audit(X, decoded, vv, 0.04)['passed'])
        self.assertFalse(api.audit(X, decoded, valid, 0.04)['passed'])
        inner = api.decode(arrays['inner_packet'].tobytes(), threads=1)
        self.assertEqual(inner.metadata['method'], 'grouped-sparse')
        self.assertEqual(inner.metadata['details']['grouping']['ordering']['mode'], 'plas')
        np.testing.assert_array_equal(inner.positions, decoded[retained].astype(X.dtype))

    def test_both_source_dtypes_visibility_gaps_and_source_identity(self):
        for dtype in (np.float32, np.float64):
            X, times, valid = entropy_source(dtype=dtype, invisible=True, gaps=True)
            blob = self.encode(X, times, valid)
            a, m, t, v = unpack_outer(blob)
            self.assertEqual(m['method'], 'coverage-subset')
            output = coverage.decode(a, m['details'], t, v, threads=1)
            self.assertTrue(api.audit(X, output.astype(dtype), v, 0.04)['passed'])
            self.assertTrue(np.all(np.isnan(output[~v])))
            self.assertEqual(m['coverage']['source_visible_samples'], int(valid.sum()))
            self.assertEqual(m['coverage']['retained_visible_samples'], int(v.sum()))

    def test_no_square_action_returns_original_packet_unchanged(self):
        for tracks in (3, 16, 256):
            X, times, valid = rigid_source(tracks)
            ordinary = api.encode(
                X, times, valid, 0.04, method='grouped-sparse', threads=1, **self.options
            )
            subset = self.encode(X, times, valid)
            self.assertEqual(ordinary, subset)
            self.assertEqual(api.decode(subset, threads=1).valid.sum(), valid.sum())

    def test_complete_packet_witness_prevents_losing_coverage_for_more_bytes(self):
        for source in (rigid_source, entropy_source):
            X, times, valid = source()
            full = api.encode(
                X, times, valid, 0.04, method='grouped-sparse', threads=1, **self.options
            )
            for fraction in (0.05, 0.25):
                proposed = self.encode(X, times, valid, fraction)
                self.assertLessEqual(len(proposed), len(full))
                decoded = api.decode(proposed, threads=1)
                if decoded.metadata['method'] == 'coverage-subset':
                    self.assertLess(len(proposed), len(full))
                    self.assertLessEqual(
                        decoded.metadata['coverage']['actual_drop_fraction'], fraction
                    )
                else:
                    self.assertEqual(proposed, full)
                    np.testing.assert_array_equal(decoded.valid, valid)
                    self.assertTrue(api.audit(X, decoded.positions, valid, 0.04)['passed'])
            if source is rigid_source:
                # A valid square-tail action exists, but its complete packet
                # costs more. The exact full-coverage witness must win.
                retained, _ = coverage._select(X, times, valid, 0.04, 0.25, 1, 256 << 20)
                self.assertGreater(int(np.count_nonzero(~retained)), 0)
                self.assertEqual(self.encode(X, times, valid), full)

    def test_high_complexity_priority_and_complete_tiles_preserved(self):
        def selection(counts, fraction):
            X, t, v = rigid_source(len(counts))
            with mock.patch.object(
                coverage.temporal, 'encode', return_value=({}, {})
            ), mock.patch.object(
                coverage.grouped_sparse, 'complexity', return_value=np.asarray(counts)
            ), mock.patch.object(
                coverage.ordering, 'order', return_value=(np.arange(len(X), dtype=np.int32), {})
            ):
                return coverage._select(X, t, v, 0.04, fraction, 1, 256 << 20)

        retained, stats = selection([2] * 31 + [4] * 14, 0.2)
        self.assertEqual(np.flatnonzero(~retained).tolist(), [32, 35, 38, 40, 43])
        self.assertTrue(np.all(retained[:31]))
        self.assertEqual(stats['global_drop_budget'], 9)
        self.assertEqual(stats['trimmed_tail_buckets'], 1)
        retained, _ = selection([2] * 287, 0.1)
        self.assertTrue(np.all(retained[:256]))
        self.assertEqual(int(np.count_nonzero(~retained)), 6)

    def test_fraction_inputs_and_all_invalid_source_rejected(self):
        X, t, v = rigid_source(8)
        for fraction in (0, -0.1, 0.250001, np.inf, np.nan, True, '.1'):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                self.encode(X, t, v, fraction)
        with self.assertRaises(ValueError):
            self.encode(np.full_like(X, np.nan), t, np.zeros_like(v))
        for options in ({'drop_fraction': 0.1}, {'verify': False}, {'threads': 8}):
            with self.assertRaises(ValueError):
                coverage.encode_subset(
                    X, t, v, 0.04, 'grouped-sparse', drop_fraction=0.1, encode_options=options
                )
        with self.assertRaises(ValueError):
            coverage.encode_subset(X, t, v, 0.04, 'coverage-subset', drop_fraction=0.1)
        with self.assertRaises(ValueError):
            coverage.encode_subset(
                np.zeros((2, 4097, 2), np.float32),
                np.arange(4097.0),
                np.ones((2, 4097), bool),
                0.04,
                'delta',
                drop_fraction=0.1,
            )

    def test_mask_id_padding_and_summary_corruption_rejected(self):
        X, t, v = entropy_source(invisible=True)
        a, m, t, v = unpack_outer(self.encode(X, t, v))
        d = m['details']
        for key in (
            'source_visible_samples',
            'retained_visible_samples',
            'source_nonempty_tracks',
            'retained_tracks',
            'stored_tracks',
            'dropped_tracks',
            'global_drop_budget',
        ):
            bad = copy.deepcopy(d)
            bad['coverage'][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                coverage.decode(a, bad, t, v)
        for key, value in (
            ('requested_max_drop_fraction', 0.01),
            ('error_scope', 'all-samples'),
            ('actual_drop_fraction', 0.0),
            ('policy', 'silent-drop'),
            ('trimmed_tail_buckets', 0),
        ):
            bad = copy.deepcopy(d)
            bad['coverage'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                coverage.decode(a, bad, t, v)
        bad = copy.deepcopy(a)
        bad['retained'][-1] &= 127  # Remove an all-invalid original ID.
        with self.assertRaises(ValueError):
            coverage.decode(bad, d, t, v)
        for key in ('retained', 'source_valid'):
            bad = copy.deepcopy(a)
            bad[key] = bad[key][:-1]
            with self.assertRaises(ValueError):
                coverage.decode(bad, d, t, v)
        wrong = v.copy()
        wrong[0, 0] = ~wrong[0, 0]
        with self.assertRaises(ValueError):
            coverage.decode(a, d, t, wrong)
        # 31 tracks leave one unused bit in retained; it must not claim ID 31.
        X, t, v = entropy_source()
        a, m, t, v = unpack_outer(self.encode(X, t, v))
        a['retained'] = a['retained'].copy()
        a['retained'][-1] |= 128
        with self.assertRaises(ValueError):
            coverage.decode(a, m['details'], t, v)

    def test_inner_packet_time_mask_dtype_budget_and_nesting_checked(self):
        X, t, v = entropy_source()
        a, m, t, v = unpack_outer(self.encode(X, t, v))
        d = m['details']
        inner_arrays, inner_meta = container.unpack(a['inner_packet'].tobytes())
        corruptions = []
        b = copy.deepcopy(inner_arrays)
        b['_times'][0] = -0.01
        corruptions.append((b, inner_meta))
        b = copy.deepcopy(inner_arrays)
        b['_valid'][0] ^= 1
        corruptions.append((b, inner_meta))
        mm = copy.deepcopy(inner_meta)
        mm['dtype'] = '<f8'
        corruptions.append((inner_arrays, mm))
        mm = copy.deepcopy(inner_meta)
        mm['epsilon'] *= 2
        corruptions.append((inner_arrays, mm))
        mm = copy.deepcopy(inner_meta)
        mm['shape'][0] -= 1
        corruptions.append((inner_arrays, mm))
        mm = copy.deepcopy(inner_meta)
        mm['method'] = 'coverage-subset'
        corruptions.append((inner_arrays, mm))
        for aa, mm in corruptions:
            b = dict(a, inner_packet=np.frombuffer(container.pack(aa, mm), np.uint8))
            with self.assertRaises(ValueError):
                coverage.decode(b, d, t, v)
        with self.assertRaises(ValueError):
            coverage.decode(dict(a, inner_packet=a['inner_packet'].astype(np.int32)), d, t, v)
        with self.assertRaises((ValueError, MemoryError)):
            coverage.decode(a, d, t, v, max_work_bytes=1 << 20)
        with self.assertRaises((ValueError, MemoryError)):
            coverage.encode_subset(
                X, t, v, 0.04, 'delta', drop_fraction=0.25, max_work_bytes=1 << 20
            )

    def test_public_api_encode_decode_preserves_covered_mask(self):
        X, times, valid = entropy_source()
        blob = self.encode(X, times, valid)
        self.assertIs(api._backend('coverage-subset'), coverage)
        self.assertEqual(
            blob,
            api.encode(
                X,
                times,
                valid,
                0.04,
                method='grouped-sparse',
                drop_fraction=0.25,
                threads=1,
                **self.options,
            ),
        )
        result = api.decode(blob, threads=1)
        self.assertEqual(result.positions.shape, X.shape)
        self.assertEqual(result.positions.dtype, X.dtype)
        np.testing.assert_array_equal(result.times, times)
        self.assertTrue(api.audit(X, result.positions, result.valid, 0.04)['passed'])
        self.assertFalse(api.audit(X, result.positions, valid, 0.04)['passed'])
        self.assertEqual(int(np.count_nonzero(~result.retained_tracks)), 6)
        np.testing.assert_array_equal(result.source_valid, valid)
        arrays, meta = container.unpack(blob)
        for field in ('epsilon', 'dtype', 'coverage'):
            bad = copy.deepcopy(meta)
            bad[field] = bad[field] * 2 if field == 'epsilon' else '<f8' if field == 'dtype' else {}
            with self.subTest(field=field), self.assertRaises(ValueError):
                api.decode(container.pack(arrays, bad), threads=1)

    def test_streaming_cli_retains_original_rows_and_exports_covered_mask(self):
        root = Path(__file__).resolve().parents[1]
        env = dict(
            os.environ,
            OPENBLAS_NUM_THREADS='1',
            OMP_NUM_THREADS='1',
            MKL_NUM_THREADS='1',
            NUMBA_NUM_THREADS='1',
            PYTHONPATH=str(root),
        )

        def run(*args):
            completed = subprocess.run(
                [sys.executable, str(root / 'fit_trajectories.py'), *map(str, args)],
                env=env,
                cwd=root,
                text=True,
                capture_output=True,
                timeout=90,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr + completed.stdout)
            return [json.loads(line) for line in completed.stdout.splitlines()]

        X, times, valid = entropy_source(invisible=True, gaps=True)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            np.save(p / 'x.npy', X)
            np.save(p / 't.npy', times)
            np.save(p / 'v.npy', valid)
            encoded = run(
                'encode',
                p / 'x.npy',
                '-o',
                p / 'a.trc',
                '--times',
                p / 't.npy',
                '--valid',
                p / 'v.npy',
                '--epsilon',
                '.04',
                '--method',
                'grouped-sparse',
                '--ordering',
                'plas',
                '--storage-layout',
                'auto',
                '--drop-fraction',
                '.25',
                '--batch-tracks',
                len(X),
                '--threads',
                '1',
                '--memory-mib',
                '2048',
                '--work-mib',
                '64',
                '--cpu-seconds',
                '60',
                '--wall-seconds',
                '60',
            )
            self.assertEqual(encoded[0]['coverage']['error_scope'], 'retained-original-samples')
            self.assertGreater(encoded[0]['coverage']['dropped_tracks'], 0)
            decoded = run(
                'decode',
                p / 'a.trc',
                '-o',
                p / 'y.npy',
                '--threads',
                '1',
                '--memory-mib',
                '2048',
                '--work-mib',
                '64',
                '--cpu-seconds',
                '60',
            )
            self.assertEqual(decoded[-1]['tracks'], len(X))
            y, covered = np.load(p / 'y.npy'), np.load(p / 'y.valid.npy')
            retained = np.load(p / 'y.retained.npy')
            source_valid = np.load(p / 'y.source-valid.npy')
            self.assertEqual(y.shape, X.shape)
            self.assertEqual(y.dtype, X.dtype)
            np.testing.assert_array_equal(np.load(p / 'y.times.npy'), times)
            self.assertEqual(retained.dtype, np.dtype(bool))
            self.assertEqual(retained.shape, (len(X),))
            self.assertTrue(retained[-1], 'preexisting invisible source ID stays retained')
            self.assertFalse(np.any(valid[-1]), 'last source ID is already invisible')
            self.assertGreater(int(np.count_nonzero(~retained)), 0)
            self.assertTrue(
                np.all(np.any(valid[~retained], axis=1)),
                'every dropped ID was visible in the source',
            )
            np.testing.assert_array_equal(source_valid, valid)
            np.testing.assert_array_equal(covered, source_valid & retained[:, None])
            self.assertTrue(np.all(~covered | valid))
            self.assertTrue(np.all(np.isnan(y[~covered])))
            self.assertTrue(api.audit(X, y, covered, 0.04)['passed'])
            self.assertFalse(api.audit(X, y, valid, 0.04)['passed'])
            # Reusing this output prefix for a strict archive must not leave
            # stale coverage identities from the earlier lossy decode.
            run(
                'encode',
                p / 'x.npy',
                '-o',
                p / 'strict.trc',
                '--times',
                p / 't.npy',
                '--valid',
                p / 'v.npy',
                '--epsilon',
                '.04',
                '--method',
                'delta',
                '--batch-tracks',
                len(X),
                '--threads',
                '1',
                '--memory-mib',
                '2048',
                '--work-mib',
                '64',
                '--cpu-seconds',
                '60',
            )
            run(
                'decode',
                p / 'strict.trc',
                '-o',
                p / 'y.npy',
                '--threads',
                '1',
                '--memory-mib',
                '2048',
                '--work-mib',
                '64',
                '--cpu-seconds',
                '60',
            )
            self.assertFalse((p / 'y.retained.npy').exists())
            self.assertFalse((p / 'y.source-valid.npy').exists())
            np.testing.assert_array_equal(np.load(p / 'y.valid.npy'), valid)
            self.assertTrue(api.audit(X, np.load(p / 'y.npy'), valid, 0.04)['passed'])


if __name__ == '__main__':
    unittest.main()
