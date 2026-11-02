import unittest
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from trajectory_codec import temporal, temporal_lp


class TemporalLPPilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import scipy.optimize  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("LP pilot requires SciPy")

    def test_minimax_proposal_can_recover_a_cheaper_quadratic(self):
        t = np.linspace(0, 1, 5)
        x = np.stack((t*t + np.array([0, 0, .15, 0, 0]), np.zeros(5)), axis=-1)[None]
        v = np.ones((1, 5), bool)
        base, _ = temporal.encode(x, t, v, .07)
        a, d = temporal_lp.encode(x, t, v, .07)
        y = temporal_lp.decode(a, d, t, v)
        self.assertLessEqual(np.linalg.norm(y - x, axis=-1).max(), .07)
        self.assertEqual(a["degrees"].tolist(), [2])
        self.assertLess(sum(z.nbytes for z in a.values()), sum(z.nbytes for z in base.values()))
        self.assertGreater(d["lp"]["accepted"], 0)

    def test_zero_lp_budget_preserves_base_array_bytes(self):
        rng = np.random.default_rng(82)
        x = rng.normal(size=(3, 12, 3)).cumsum(axis=1).astype(np.float32)
        t = np.cumsum(rng.uniform(.1, 1, 12))
        v = rng.random((3, 12)) > .15
        x[~v] = np.nan
        base, _ = temporal.encode(x, t, v, .2)
        a, d = temporal_lp.encode(x, t, v, .2, lp_candidate_budget=0)
        for key in base:
            self.assertEqual(a[key].tobytes(), base[key].tobytes())
        self.assertEqual(d["lp"]["calls"], 0)

    def test_candidate_call_and_size_caps(self):
        rng = np.random.default_rng(83)
        x = rng.normal(size=(2, 16, 2)).astype(np.float32)
        t = np.arange(16, dtype=np.float64)
        v = np.ones((2, 16), bool)
        a, d = temporal_lp.encode(x, t, v, .1, lp_candidate_budget=3, lp_solver_call_budget=4)
        self.assertLessEqual(d["lp"]["trials"], 3)
        self.assertLessEqual(d["lp"]["calls"], 4)
        y = temporal_lp.decode(a, d, t, v).astype(x.dtype)
        self.assertLessEqual(np.linalg.norm(y.astype(float) - x, axis=-1).max(), .1)
        for shape in ((9, 3, 2), (1, 65, 2), (1, 3, 4)):
            source = np.zeros(shape, np.float32)
            with self.assertRaises(ValueError):
                temporal_lp.encode(source, np.arange(shape[1]), np.ones(shape[:2], bool), .1)
        for options in ({"threads": 2}, {"lp_candidate_budget": 2001},
                        {"lp_solver_call_budget": 6001}, {"lp_time_limit": 2}, {"lp_wall_time": 31}):
            with self.assertRaises(ValueError):
                temporal_lp.encode(x, t, v, .1, **options)

    def test_invalids_stationary_singletons_and_union(self):
        x = np.full((3, 8, 3), 10., np.float64)
        v = np.ones((3, 8), bool)
        v[0] = False
        v[1, 1:7] = False
        x[~v] = np.nan
        base, _ = temporal.encode(x, np.arange(8), v, .1)
        a, d = temporal_lp.encode(x, np.arange(8), v, .1)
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
from trajectory_codec import temporal, temporal_lp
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
        child = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1],
                               env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
        self.assertIn("native-milp-then-serial-lp-pass", child.stdout)


if __name__ == "__main__":
    unittest.main()
