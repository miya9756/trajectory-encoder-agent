import unittest
import os
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from unittest import mock
from trajectory_codec.native import temporal, temporal_lp


class TemporalLPPilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import scipy.optimize  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("LP pilot requires SciPy")

    def test_minimax_proposal_can_recover_a_cheaper_quadratic(self):
        t = np.linspace(0, 1, 5)
        x = np.stack((t * t + np.array([0, 0, 0.15, 0, 0]), np.zeros(5)), axis=-1)[None]
        v = np.ones((1, 5), bool)
        base, _ = temporal.encode(x, t, v, 0.07)
        a, d = temporal_lp.encode(x, t, v, 0.07)
        y = temporal_lp.decode(a, d, t, v)
        self.assertLessEqual(np.linalg.norm(y - x, axis=-1).max(), 0.07)
        self.assertEqual(a["degrees"].tolist(), [2])
        self.assertLess(sum(z.nbytes for z in a.values()), sum(z.nbytes for z in base.values()))
        self.assertGreater(d["lp"]["accepted"], 0)

    def test_zero_lp_budget_preserves_base_array_bytes(self):
        rng = np.random.default_rng(82)
        x = rng.normal(size=(3, 12, 3)).cumsum(axis=1).astype(np.float32)
        t = np.cumsum(rng.uniform(0.1, 1, 12))
        v = rng.random((3, 12)) > 0.15
        x[~v] = np.nan
        base, _ = temporal.encode(x, t, v, 0.2)
        a, d = temporal_lp.encode(x, t, v, 0.2, lp_candidate_budget=0)
        for key in base:
            self.assertEqual(a[key].tobytes(), base[key].tobytes())
        self.assertEqual(d["lp"]["calls"], 0)

    def test_candidate_call_and_size_caps(self):
        rng = np.random.default_rng(83)
        x = rng.normal(size=(2, 16, 2)).astype(np.float32)
        t = np.arange(16, dtype=np.float64)
        v = np.ones((2, 16), bool)
        a, d = temporal_lp.encode(x, t, v, 0.1, lp_candidate_budget=3, lp_solver_call_budget=4)
        self.assertLessEqual(d["lp"]["trials"], 3)
        self.assertLessEqual(d["lp"]["calls"], 4)
        y = temporal_lp.decode(a, d, t, v).astype(x.dtype)
        self.assertLessEqual(np.linalg.norm(y.astype(float) - x, axis=-1).max(), 0.1)
        for shape in ((9, 3, 2), (1, 65, 2), (1, 3, 4)):
            source = np.zeros(shape, np.float32)
            with self.assertRaises(ValueError):
                temporal_lp.encode(source, np.arange(shape[1]), np.ones(shape[:2], bool), 0.1)
        for options in (
            {"threads": 2},
            {"lp_candidate_budget": 2001},
            {"lp_solver_call_budget": 6001},
            {"lp_time_limit": 2},
            {"lp_wall_time": 31},
        ):
            with self.assertRaises(ValueError):
                temporal_lp.encode(x, t, v, 0.1, **options)

    def test_invalids_stationary_singletons_and_union(self):
        x = np.full((3, 8, 3), 10.0, np.float64)
        v = np.ones((3, 8), bool)
        v[0] = False
        v[1, 1:7] = False
        x[~v] = np.nan
        base, _ = temporal.encode(x, np.arange(8), v, 0.1)
        a, d = temporal_lp.encode(x, np.arange(8), v, 0.1)
        self.assertEqual(sum(z.nbytes for z in a.values()), sum(z.nbytes for z in base.values()))
        y = temporal_lp.decode(a, d, np.arange(8), v)
        np.testing.assert_array_equal(y[v], x[v])
        self.assertTrue(np.all(np.isnan(y[~v])))

    def test_milp_scheduler_initialization_does_not_disable_lp_proposals(self):
        # A fresh subprocess fixes the initialization order independently of
        # unittest's discovery order or a scheduler created by an earlier LP.
        # Actual native MILP -> LP calls reproduce SciPy 1.17's former failure.
        code = """
import numpy as np
from scipy.optimize import milp, Bounds
from trajectory_codec.native import temporal, temporal_lp
result = milp(np.ones(2), integrality=np.ones(2), bounds=Bounds([0,0], [1,1]))
assert result.success, result.message
t = np.linspace(0,1,5)
x = np.stack((t*t + np.array([0,0,.15,0,0]), np.zeros(5)), axis=-1)[None]
v = np.ones((1,5), bool)
base, _ = temporal.encode(x,t,v,.07)
a,d = temporal_lp.encode(x,t,v,.07)
y = temporal_lp.decode(a,d,t,v)
assert d['lp']['accepted'] > 0, d['lp']
assert sum(z.nbytes for z in a.values()) < sum(z.nbytes for z in base.values())
assert np.linalg.norm(y-x, axis=-1).max() <= .07
print('native-milp-then-serial-lp-pass')
"""
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
        child = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
        self.assertIn("native-milp-then-serial-lp-pass", child.stdout)

    def test_guided_search_recovers_quadratic_and_reuses_exact_baseline_once(self):
        t = np.linspace(0, 1, 5)
        x = np.stack((t * t + np.array([0, 0, 0.15, 0, 0]), np.zeros(5)), axis=-1)[None].astype(
            np.float32
        )
        v = np.ones((1, 5), bool)
        ordinary, _ = temporal.encode(x, t, v, 0.07)
        with mock.patch.object(temporal, "encode", wraps=temporal.encode) as baseline:
            proposed, details, retained = temporal_lp.encode_with_baseline(
                x, t, v, 0.07, lp_strategy="incumbent"
            )
        self.assertEqual(baseline.call_count, 1)
        for name in ordinary:
            np.testing.assert_array_equal(retained[name], ordinary[name])
        self.assertEqual(proposed["degrees"].tolist(), [2])
        self.assertLess(
            sum(a.nbytes for a in proposed.values()), sum(a.nbytes for a in retained.values())
        )
        restored = temporal_lp.decode(proposed, details, t, v).astype(np.float32)
        self.assertLessEqual(np.linalg.norm(restored.astype(np.float64) - x, axis=-1).max(), 0.07)
        self.assertEqual(details["lp"]["strategy"], "incumbent")
        self.assertGreater(
            details["lp"]["priority_recomputations"], details["lp"]["runs_considered"]
        )
        self.assertTrue(details["lp"]["eligible_queue_exhausted"])
        self.assertFalse(details["lp"]["truncated"])
        json.dumps(details, allow_nan=False)

    def test_disabled_budgets_retain_exact_baseline_without_solver_or_catalogue(self):
        rng = np.random.default_rng(83)
        x = rng.normal(size=(2, 12, 3)).astype(np.float32)
        t = np.arange(12, dtype=np.float64)
        v = np.ones(x.shape[:2], bool)
        v[0, 3:6] = False
        x[~v] = np.nan
        ordinary, _ = temporal.encode(x, t, v, 0.1)
        for strategy in ("scan", "incumbent"):
            for budget in ({"lp_candidate_budget": 0}, {"lp_solver_call_budget": 0}):
                with self.subTest(strategy=strategy, budget=budget), mock.patch.object(
                    temporal_lp, "_minimax_proposal", side_effect=AssertionError("must not solve")
                ):
                    arrays, details, retained = temporal_lp.encode_with_baseline(
                        x, t, v, 0.1, lp_strategy=strategy, **budget
                    )
                for name in ordinary:
                    self.assertEqual(arrays[name].tobytes(), ordinary[name].tobytes())
                    self.assertEqual(retained[name].tobytes(), ordinary[name].tobytes())
                self.assertEqual(details["lp"]["workspace_estimate_bytes"], 0)
                self.assertEqual(details["lp"]["ls_arc_evaluations"], 0)

    def test_guided_priority_compares_opportunities_across_all_runs(self):
        # Three XYZ int32 vectors per nonconstant degree: line=17, quad=29,
        # cubic=41 bytes. Run 0 can improve 41->29; run 1 can improve 68->29.
        controls = np.zeros((4, 3), np.int64)
        runs = []
        for index in range(2):
            arcs = {(a, a + 1): (1, controls[:2]) for a in range(4)}
            if index == 0:
                arcs[0, 4] = 3, controls
            runs.append(
                dict(
                    track=index,
                    start=0,
                    stop=5,
                    candidates=arcs,
                    distances=temporal_lp._distances(arcs, 5, 3, 4),
                )
            )
        state = dict(priority_opportunities_scanned=0, priority_scans=0)
        choice = temporal_lp._guided_opportunity(runs, set(), 3, 4, state)
        self.assertEqual(choice[1:], (1, 0, 4, 2))
        self.assertEqual(-choice[0][0], 39)
        self.assertEqual(state["priority_scans"], 1)

    def test_guided_caps_and_declared_cache_guard(self):
        rng = np.random.default_rng(84)
        x = rng.normal(size=(3, 10, 3)).astype(np.float32)
        t = np.arange(10, dtype=np.float64)
        v = np.ones(x.shape[:2], bool)
        a, d = temporal_lp.encode(
            x, t, v, 0.1, lp_strategy="incumbent", lp_candidate_budget=2, lp_solver_call_budget=4
        )
        self.assertLessEqual(d["lp"]["trials"], 2)
        self.assertLessEqual(d["lp"]["calls"], 4)
        self.assertTrue(d["lp"]["truncated"])
        self.assertIn(d["lp"]["stop_reason"], ("candidate-budget", "solver-call-budget"))
        y = temporal_lp.decode(a, d, t, v).astype(np.float32)
        self.assertLessEqual(np.linalg.norm(y.astype(np.float64) - x, axis=-1).max(), 0.1)
        for options in (
            {"max_work_bytes": 1 << 20},
            {"lp_candidate_budget": True},
            {"lp_solver_call_budget": False},
            {"lp_time_limit": True},
            {"lp_wall_time": False},
            {"lp_strategy": "unknown"},
        ):
            with self.subTest(options=options), mock.patch.object(
                temporal, "encode", side_effect=AssertionError("must reject first")
            ):
                with self.assertRaises((ValueError, MemoryError)):
                    temporal_lp.encode(x, t, v, 0.1, **options)

    def test_guided_empty_queue_uses_no_lp_and_failure_retains_work_receipt(self):
        x = np.zeros((2, 8, 3), np.float32)
        t = np.arange(8, dtype=np.float64)
        v = np.ones(x.shape[:2], bool)
        with mock.patch.object(
            temporal_lp,
            "_minimax_proposal",
            side_effect=AssertionError("no beneficial opportunity"),
        ):
            _, d = temporal_lp.encode(x, t, v, 0.1, lp_strategy="incumbent")
        self.assertEqual(d["lp"]["trials"], 0)
        self.assertEqual(d["lp"]["stop_reason"], "eligible-queue-exhausted")
        self.assertFalse(d["lp"]["truncated"])
        x[0, 4, 0] = 1
        with mock.patch.object(
            temporal_lp, "_minimax_proposal", side_effect=RuntimeError("test solver failure")
        ):
            with self.assertRaisesRegex(RuntimeError, "test solver failure") as caught:
                temporal_lp.encode(x, t, v, 0.1, lp_strategy="incumbent")
        self.assertEqual(caught.exception.lp_state["trials"], 1)
        self.assertIsNotNone(caught.exception.lp_state["last_proposal"])
        json.dumps(caught.exception.lp_state, allow_nan=False)

    def test_implicit_and_explicit_lp_defaults_have_same_search_identity(self):
        from trajectory_codec import api

        defaults = dict(
            lp_candidate_budget=256,
            lp_solver_call_budget=768,
            lp_time_limit=0.1,
            lp_wall_time=10.0,
            lp_strategy="scan",
        )
        implicit, _ = api._effective_search_options("dp-mixed-lp", {})
        explicit, _ = api._effective_search_options("dp-mixed-lp", defaults)
        self.assertEqual(implicit, explicit)
        guided, _ = api._effective_search_options("dp-mixed-lp", dict(lp_strategy="incumbent"))
        self.assertNotEqual(implicit, guided)

    def test_guided_low_cost_witness_skips_catalogue_before_proposals(self):
        t = np.linspace(0, 1, 9)
        x = np.zeros((3, 9, 3), np.float32)
        x[1, :, 0] = t
        v = np.ones(x.shape[:2], bool)
        v[2] = False
        v[2, 4] = True
        x[~v] = np.nan
        baseline, _ = temporal.encode(x, t, v, 0.001)
        with mock.patch.object(
            temporal_lp.kernels, "_best_candidate", wraps=temporal_lp.kernels._best_candidate
        ) as fit, mock.patch.object(
            temporal_lp, "_minimax_proposal", side_effect=AssertionError("no possible byte gain")
        ):
            a, d, retained = temporal_lp.encode_with_baseline(
                x, t, v, 0.001, lp_strategy="incumbent"
            )
        # The compiled baseline has its own checked path; no Python catalogue
        # or LP fit is needed to rule out a strict additive-byte improvement.
        self.assertEqual(fit.call_count, 0)
        self.assertEqual(d["lp"]["ls_arc_evaluations"], 0)
        self.assertEqual(d["lp"]["trials"], 0)
        self.assertEqual(d["lp"]["skipped_low_cost_runs"], 3)
        self.assertEqual(d["lp"]["skipped_low_cost_tracks"], [0, 1, 2])
        for name in baseline:
            self.assertEqual(a[name].tobytes(), baseline[name].tobytes())
            self.assertEqual(retained[name].tobytes(), baseline[name].tobytes())
        y = temporal_lp.decode(a, d, t, v).astype(np.float32)
        self.assertLessEqual(np.linalg.norm(y[v].astype(np.float64) - x[v], axis=-1).max(), 0.001)


if __name__ == "__main__":
    unittest.main()
