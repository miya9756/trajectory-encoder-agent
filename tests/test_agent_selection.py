"""Measured pilot choice, complete quality contracts and explicit resource caps."""

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from trajectory_agent import selection
from trajectory_codec import api


def source(tracks=48, frames=18, dtype=np.float32):
    rng = np.random.default_rng(20261107)
    times = np.cumsum(rng.uniform(0.02, 0.1, frames))
    u = times / times[-1]
    seeds = rng.normal(size=(tracks, 3))
    x = (seeds[:, None] + np.column_stack((u, u * u, np.sin(u)))[None]).astype(dtype)
    valid = np.ones(x.shape[:2], bool)
    valid[::7, 3:5] = False
    valid[0] = False
    x[~valid] = np.nan
    return x, times, valid


class AgentSelectionContracts(unittest.TestCase):
    def test_deterministic_local_tiles_spread_without_time_subsampling(self):
        tiles = selection.track_tiles(
            (1000, 100, 3), pilot_tracks=128, tile_tracks=32, max_pilot_samples=12800
        )
        self.assertEqual(tiles, [(0, 32), (322, 354), (645, 677), (968, 1000)])
        self.assertEqual(sum(b - a for a, b in tiles), 128)
        self.assertTrue(all(a < b <= c for (a, b), (c, _) in zip(tiles, tiles[1:])))
        reduced = selection.track_tiles(
            (1000000, 4096, 3), pilot_tracks=128, tile_tracks=32, max_pilot_samples=65536
        )
        self.assertEqual(reduced, [(499992, 500008)])
        with self.assertRaises(ValueError):
            selection.track_tiles((100, 4096, 3), max_pilot_samples=4095)

    def test_profile_is_sampled_json_and_preserves_gaps_and_identity(self):
        x, t, v = source()
        p = selection.profile_field(x, t, v, pilot_tracks=16, tile_tracks=4)
        self.assertEqual(p['shape'], list(x.shape))
        self.assertEqual(p['sampled_tracks'], 16)
        self.assertEqual(len(p['sampled_track_ids']), 16)
        expected = v[p['sampled_track_ids']]
        self.assertEqual(p['visible_samples'], int(expected.sum()))
        self.assertGreaterEqual(p['valid_runs'], p['nonempty_tracks'])
        self.assertTrue(0 <= p['net_displacement_coherence'] <= 1)
        self.assertIn('sampled', p['validation_scope'])
        json.dumps(p, allow_nan=False)
        again = selection.profile_field(x, t, v, pilot_tracks=16, tile_tracks=4)
        self.assertEqual(p, again)

    def test_smallest_complete_passing_packets_win_and_original_error_passes(self):
        x, t, v = source()
        before = x.copy()
        candidates = [
            'raw-zstd',
            {'label': 'linear', 'method': 'greedy-linear', 'options': {'storage_layout': 'auto'}},
        ]
        plan = selection.select_encoder(
            x,
            t,
            v,
            0.02,
            candidates=candidates,
            pilot_tracks=16,
            tile_tracks=8,
            data_id={'filename': 'explicit-test.npy'},
        )
        self.assertEqual(len(plan['candidates']), 3)
        self.assertEqual(plan['candidates'][0]['method'], 'delta')
        eligible = [row for row in plan['candidates'] if row['passed']]
        self.assertEqual(
            plan['selected']['complete_packet_bytes'],
            min(row['complete_packet_bytes'] for row in eligible),
        )
        for row in eligible:
            total = 0
            for tile in plan['summary']['tiles']:
                a, b = tile['start'], tile['stop']
                blob = api.encode(
                    x[a:b],
                    t,
                    v[a:b],
                    0.02,
                    method=row['method'],
                    max_work_bytes=plan['limits']['codec_max_work_bytes'],
                    threads=1,
                    verify=False,
                    **row['options'],
                )
                total += len(blob)
                d = api.decode(blob, max_work_bytes=plan['limits']['codec_max_work_bytes'])
                self.assertTrue(api.audit(x[a:b], d.positions, v[a:b], 0.02)['passed'])
            self.assertEqual(total, row['complete_packet_bytes'])
            self.assertTrue(row['full_coverage'])
            self.assertEqual(row['track_coverage'], 1.0)
            self.assertEqual(row['sample_coverage'], 1.0)
            self.assertGreaterEqual(row['encode_seconds'], 0.0)
            self.assertGreaterEqual(row['decode_seconds'], 0.0)
            self.assertGreaterEqual(row['audit_seconds'], 0.0)
        self.assertTrue(plan['requires_full_field_audit'])
        self.assertFalse(plan['data_identity']['full_field_content_hash_computed'])
        self.assertEqual(plan['data_identity']['provided'], {'filename': 'explicit-test.npy'})
        self.assertTrue(plan['source_code_unchanged'])
        self.assertEqual(plan['source_code_sha256'], plan['source_code_end_sha256'])
        self.assertIn('trajectory_agent/selection.py', plan['source_code_sha256'])
        self.assertIn('trajectory_codec/api.py', plan['source_code_sha256'])
        np.testing.assert_array_equal(x, before)
        json.dumps(plan, allow_nan=False)

    def test_quick_and_balanced_families_are_bounded_and_measured(self):
        x, t, v = source(8, 9)
        quick = selection.select_encoder(x, t, v, 0.03, profile='quick', pilot_tracks=8)
        self.assertEqual(len(quick['candidates']), 3)
        self.assertTrue(all(r['passed'] for r in quick['candidates']))
        balanced = selection.recommend_candidates(quick['summary'], 'balanced')
        self.assertEqual(len(balanced), 5)
        self.assertEqual(
            {r['method'] for r in balanced},
            {'delta', 'greedy-mixed', 'grouped-sparse', 'affine-field', 'rigid-groups'},
        )
        thorough = selection.recommend_candidates(quick['summary'], 'thorough')
        self.assertEqual(len(thorough), 9)
        self.assertNotIn('auto-grouped', {r['method'] for r in balanced})
        self.assertIn('auto-grouped', {r['method'] for r in thorough})

    def test_fresh_original_audit_excludes_bad_decoders(self):
        x, t, v = source(8, 9)
        original = api.decode

        def corrupt(blob, **kwargs):
            record = original(blob, **kwargs)
            if record.metadata['method'] == 'raw-zstd':
                point = np.argwhere(record.valid)[0]
                record.positions[tuple(point)] += 2.0
            return record

        with mock.patch.object(api, 'decode', side_effect=corrupt):
            plan = selection.select_encoder(x, t, v, 0.03, candidates=['raw-zstd'], pilot_tracks=8)
        failed = [r for r in plan['candidates'] if r['method'] == 'raw-zstd'][0]
        self.assertFalse(failed['passed'])
        self.assertIsNone(failed['complete_packet_bytes'])
        self.assertIn('error', failed['failure']['message'])
        self.assertGreater(failed['audit_seconds'], 0.0)
        self.assertEqual(plan['selected']['method'], 'delta')

    def test_invalid_candidate_options_fail_as_evidence_without_winning(self):
        x, t, v = source(8, 9)
        candidates = [{'method': 'greedy-mixed', 'options': {'unknown_encoder_option': True}}]
        plan = selection.select_encoder(x, t, v, 0.03, candidates=candidates, pilot_tracks=8)
        failed = plan['candidates'][1]
        self.assertFalse(failed['passed'])
        self.assertIsNone(failed['complete_packet_bytes'])
        self.assertGreater(failed['encode_seconds'], 0.0)
        self.assertEqual(plan['selected']['method'], 'delta')

    def test_explicit_optional_drop_reports_conditional_quality_and_coverage(self):
        rng = np.random.default_rng(20261106)
        x = (100 * rng.normal(size=(31, 256, 2)).cumsum(axis=1)).astype(np.float32)
        t = np.linspace(0.0, 1.0, 256)
        v = np.ones(x.shape[:2], bool)
        plan = selection.select_encoder(
            x, t, v, 0.04, candidates=['delta'], drop_fraction=0.25, pilot_tracks=31, tile_tracks=31
        )
        row = plan['candidates'][0]
        self.assertTrue(row['passed'])
        self.assertFalse(row['full_coverage'])
        self.assertLess(row['track_coverage'], 1.0)
        self.assertGreaterEqual(row['track_coverage'], 0.75)
        self.assertEqual(row['error_scope'], 'retained-original-samples')
        self.assertEqual(plan['selected']['options']['drop_fraction'], 0.25)
        self.assertIn('retained', plan['coverage_contract'])

    def test_all_invalid_source_is_not_silently_pruned(self):
        x = np.full((4, 9, 2), np.nan, np.float32)
        v = np.zeros(x.shape[:2], bool)
        p = selection.select_encoder(
            x,
            valid=v,
            epsilon=0.1,
            candidates=['delta'],
            drop_fraction=0.25,
            pilot_tracks=4,
            tile_tracks=4,
        )
        row = p['candidates'][0]
        self.assertTrue(row['passed'])
        self.assertTrue(row['full_coverage'])
        self.assertEqual(row['source_nonempty_tracks'], 0)
        self.assertEqual(row['track_coverage'], 1.0)

    def test_mmap_inputs_are_only_sampled_and_do_not_mutate(self):
        x, t, v = source(200, 12)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'x.npy'
            np.save(path, x)
            mapped = np.load(path, mmap_mode='r')
            plan = selection.select_encoder(
                mapped, t, v, 0.03, candidates=['delta'], pilot_tracks=12, tile_tracks=4
            )
            self.assertEqual(plan['summary']['sampled_tracks'], 12)
            self.assertEqual(plan['summary']['sampled_track_ids'][:4], [0, 1, 2, 3])
            self.assertEqual(plan['summary']['sampled_track_ids'][-4:], [196, 197, 198, 199])
            np.testing.assert_array_equal(mapped, x)

    def test_invalid_inputs_parameters_and_override_attempts_rejected(self):
        x, t, v = source(8, 9)
        cases = [
            dict(epsilon=0),
            dict(epsilon=np.inf),
            dict(drop_fraction=-0.1),
            dict(drop_fraction=np.nan),
            dict(drop_fraction=0.3),
            dict(drop_fraction=True),
            dict(threads=True),
            dict(threads=9),
            dict(profile='unknown'),
            dict(pilot_tracks=513),
            dict(tile_tracks=257),
            dict(max_pilot_samples=262145),
            dict(max_work_bytes=1000),
            dict(candidates=['unknown']),
            dict(candidates=[]),
            dict(candidates=[{'method': 'delta', 'options': {'epsilon': 3}}]),
            dict(candidates=[{'method': 'delta', 'options': {'verify': False}}]),
            dict(candidates=[{'method': 'delta', 'options': {'drop_fraction': 0.2}}]),
            dict(candidates=[{'method': 'delta', 'options': {'x': np.nan}}]),
            dict(candidates=['delta', 'delta']),
        ]
        for options in cases:
            with self.subTest(options=options), self.assertRaises((ValueError, MemoryError)):
                selection.select_encoder(x, t, v, **dict(dict(epsilon=0.03), **options))
        with self.assertRaises(MemoryError):
            selection.profile_field(x, t, v, max_work_bytes=1 << 20)
        for bad_times in (t[:-1], t[::-1], np.full(9, np.inf)):
            with self.assertRaises(ValueError):
                selection.profile_field(x, bad_times, v)
        with self.assertRaises(ValueError):
            selection.profile_field(x, np.arange(9, dtype=np.int64) + (1 << 60), v)
        if np.finfo(np.longdouble).max > np.finfo(float).max:
            bad_times = np.arange(9, dtype=np.longdouble)
            bad_times[-1] = np.longdouble('1e400')
            with self.assertRaises(ValueError):
                selection.profile_field(x, bad_times, v)
        with self.assertRaises(ValueError):
            selection.profile_field(x, t, v.astype(np.uint8))
        with self.assertRaises(ValueError):
            selection.profile_field(np.zeros_like(x, dtype=np.int32), t, v)
        xx = x.copy()
        xx[1, 1] = np.inf
        with self.assertRaises(ValueError):
            selection.profile_field(xx, t, v)

    def test_wall_deadline_timeout_is_never_swallowed_as_candidate_failure(self):
        x, t, v = source(8, 9)
        error = TimeoutError('process wall deadline')
        with mock.patch.object(api, 'encode', side_effect=error):
            with self.assertRaisesRegex(TimeoutError, 'wall deadline') as caught:
                selection.select_encoder(x, t, v, 0.03, candidates=['delta'])
        self.assertIs(caught.exception, error)
        plan = caught.exception.plan
        self.assertEqual(plan['status'], 'timed-out')
        self.assertIsNone(plan['selected'])
        self.assertIsNone(plan['source_code_unchanged'])
        self.assertIsNone(plan['source_code_end_sha256'])
        self.assertEqual(plan['candidates'][0]['failure']['stage'], 'encode')
        self.assertGreater(plan['candidates'][0]['encode_seconds'], 0.0)
        self.assertFalse(plan['candidates'][0]['passed'])
        self.assertIsNone(plan['candidates'][0]['complete_packet_bytes'])
        self.assertIn('trajectory_codec/api.py', plan['source_code_sha256'])
        json.dumps(plan, allow_nan=False)

    def test_timeout_preserves_completed_candidate_measurements(self):
        x, t, v = source(8, 9)
        original = api.encode
        error = TimeoutError('process wall deadline after baseline')

        def interrupt(*args, **kwargs):
            if kwargs['method'] == 'raw-zstd':
                raise error
            return original(*args, **kwargs)

        with mock.patch.object(api, 'encode', side_effect=interrupt):
            with self.assertRaises(TimeoutError) as caught:
                selection.select_encoder(x, t, v, 0.03, candidates=['delta', 'raw-zstd'])
        plan = caught.exception.plan
        self.assertEqual(len(plan['proposed_candidates']), 2)
        self.assertEqual(len(plan['candidates']), 2)
        self.assertTrue(plan['candidates'][0]['passed'])
        self.assertGreater(plan['candidates'][0]['complete_packet_bytes'], 0)
        self.assertFalse(plan['candidates'][1]['passed'])
        self.assertEqual(plan['candidates'][1]['method'], 'raw-zstd')
        self.assertIsNone(plan['selected'])

    def test_all_failed_search_preserves_json_evidence(self):
        x, t, v = source(8, 9)
        with mock.patch.object(api, 'encode', side_effect=MemoryError('bounded test allocation')):
            with self.assertRaises(selection.SelectionFailure) as caught:
                selection.select_encoder(x, t, v, 0.03, candidates=['delta'])
        plan = caught.exception.plan
        self.assertIs(caught.exception.evidence, plan)
        self.assertEqual(plan['status'], 'failed')
        self.assertIsNone(plan['selected'])
        self.assertEqual(len(plan['candidates']), 1)
        self.assertFalse(plan['candidates'][0]['passed'])
        self.assertEqual(plan['candidates'][0]['failure']['type'], 'MemoryError')
        self.assertIn('trajectory_codec/api.py', plan['source_code_sha256'])
        json.dumps(plan, allow_nan=False)

    def test_source_change_invalidates_otherwise_passing_evidence(self):
        x, t, v = source(8, 9)
        with mock.patch.object(
            selection,
            '_source_fingerprints',
            side_effect=[{'selection.py': 'before'}, {'selection.py': 'after'}],
        ):
            with self.assertRaisesRegex(
                selection.SelectionFailure, 'source code changed'
            ) as caught:
                selection.select_encoder(x, t, v, 0.03, candidates=['delta'])
        self.assertFalse(caught.exception.plan['source_code_unchanged'])
        self.assertIsNone(caught.exception.plan['selected'])
        self.assertTrue(caught.exception.plan['candidates'][0]['passed'])


if __name__ == '__main__':
    unittest.main()
