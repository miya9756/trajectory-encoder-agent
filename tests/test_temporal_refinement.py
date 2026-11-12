"""Public refinement packet contracts, independent of the study transport."""

import unittest
from unittest import mock

import numpy as np

from trajectory_codec import api, container
from trajectory_codec.native import temporal, temporal_lp, temporal_refinement as recipe
from trajectory_agent.archive import decode_archive


class RefinementPacketContracts(unittest.TestCase):
    def source(self, dtype=np.float32):
        times = np.array([0.1, 0.3, 0.7, 0.9, 1.4], np.float64)
        x = np.zeros((2, 5, 3), dtype)
        x[0, :, 0] = [0, 0, 1, 0, 0]
        x[1, :, 1] = np.arange(5) * 0.05
        valid = np.ones((2, 5), bool)
        valid[1, 2] = False
        x[~valid] = np.nan
        return x, times, valid

    def test_standard_decoder_replays_float32_float64_gaps_and_clock(self):
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype):
                x, t, v = self.source(dtype)
                blob, e = recipe.encode(x, t, v, 0.2, lp_candidate_budget=0)
                with mock.patch.object(
                    temporal_lp,
                    'encode_with_baseline',
                    side_effect=AssertionError('decoder refitted'),
                ):
                    r = decode_archive(blob, max_work_bytes=32 << 20)
                self.assertEqual(r.positions.dtype, x.dtype)
                self.assertEqual(r.times.tobytes(), t.tobytes())
                np.testing.assert_array_equal(r.valid, v)
                self.assertTrue(np.all(np.isnan(r.positions[~v])))
                self.assertTrue(api.audit(x, r.positions, v, 0.2)['passed'])
                self.assertEqual(e['complete_bytes'], len(blob))
                self.assertEqual(e['selected'], 'ls-baseline')
                self.assertEqual(e['baseline_complete_bytes'], e['proposed_complete_bytes'])
                self.assertEqual(e['baseline_sha256'], e['selected_sha256'])
                arrays, m = container.unpack(blob)
                self.assertEqual(m['method'], 'dp-mixed')
                self.assertNotIn('lp', m['details'])
                self.assertNotIn('strategy', m['details'])

    def test_actual_guided_lp_is_audited_and_complete_bytes_cannot_regress(self):
        t = np.linspace(0, 1, 5)
        x = np.zeros((1, 5, 3), np.float32)
        x[0, 2, 2] = 1
        blob, e = recipe.encode(
            x,
            t,
            epsilon=0.47,
            lp_strategy='incumbent',
            lp_candidate_budget=4,
            lp_solver_call_budget=12,
        )
        r = api.decode(blob)
        self.assertTrue(api.audit(x, r.positions, r.valid, 0.47)['passed'])
        self.assertLessEqual(len(blob), e['baseline_complete_bytes'])
        self.assertEqual(len(blob), min(e['baseline_complete_bytes'], e['proposed_complete_bytes']))
        self.assertLessEqual(e['lp']['trials'], 4)
        self.assertLessEqual(e['lp']['calls'], 12)
        self.assertEqual(e['lp_strategy'], 'incumbent')

    def test_bad_proposal_cannot_replace_accepted_baseline(self):
        x = np.zeros((1, 5, 3), np.float32)
        t = np.arange(5, dtype=np.float64)
        v = np.ones((1, 5), bool)
        baseline, details = temporal.encode(x, t, v, 0.1)
        bad = {k: a.copy() for k, a in baseline.items()}
        bad['degrees'][:] = 4  # Invalid model, despite identical framing.
        with mock.patch.object(
            temporal_lp, 'encode_with_baseline', return_value=(bad, details, baseline)
        ):
            blob, e = recipe.encode(x, t, v, 0.1)
        np.testing.assert_array_equal(api.decode(blob).positions, x)
        self.assertEqual(e['proposal_status'], 'rejected')
        self.assertIsNone(e['proposed_complete_bytes'])
        self.assertEqual(e['selected_sha256'], e['baseline_sha256'])

    def test_source_shape_and_resource_guards_precede_fitting(self):
        x, t, v = self.source()
        cases = [
            (np.zeros((9, 5, 3), np.float32), None, None, {}),
            (np.zeros((1, 65, 3), np.float32), None, None, {}),
            (x.astype(np.float16), t, v, {}),
            (x, t, v, {'epsilon': True}),
            (x, t, v, {'wall_seconds': float('nan')}),
            (x, t, v, {'wall_seconds': 91}),
            (x, t, v, {'lp_wall_time': 31}),
            (x, t, v, {'lp_wall_time': True}),
            (x, t, v, {'max_work_bytes': 1 << 20}),
            (x, t, v, {'max_work_bytes': 65 << 20}),
        ]
        for positions, clock, visible, options in cases:
            with self.subTest(options=options, shape=positions.shape), mock.patch.object(
                temporal_lp,
                'encode_with_baseline',
                side_effect=AssertionError('fitted invalid input'),
            ):
                with self.assertRaises((ValueError, MemoryError)):
                    recipe.encode(positions, clock, visible, **options)

    def test_two_dimensions_extreme_fallback_empty_visibility_and_singleton(self):
        huge = np.array([[[1e308, -1e308], [-1e308, 1e308], [1e308, 1e308]]], np.float64)
        cases = [
            (huge, np.ones((1, 3), bool), 1e-12),
            (np.full((1, 3, 2), np.nan), np.zeros((1, 3), bool), 0.1),
            (np.array([[[2.0, 3.0]]], np.float32), np.ones((1, 1), bool), 0.1),
        ]
        for x, v, epsilon in cases:
            with self.subTest(shape=x.shape, visible=int(v.sum())), np.errstate(all='ignore'):
                t = np.arange(x.shape[1], dtype=np.float64)
                packet, e = recipe.encode(x, t, v, epsilon, lp_candidate_budget=0)
                r = decode_archive(packet, max_work_bytes=32 << 20)
                self.assertTrue(api.audit(x, r.positions, v, epsilon)['passed'])
                np.testing.assert_array_equal(r.valid, v)
                self.assertEqual(r.positions.dtype, x.dtype)
                self.assertTrue(np.all(np.isnan(r.positions[~v])))
                self.assertEqual(e['complete_bytes'], len(packet))


if __name__ == '__main__':
    unittest.main()
