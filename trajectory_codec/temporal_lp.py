"""Bounded research pilot: coordinate-minimax proposals augment LS candidates.

This is deliberately separate from the high-throughput temporal backend.  LPs
minimize componentwise sample error for fixed quantized endpoints.  Their
controls are quantized and independently tested with the same sample-time
Euclidean error criterion as the compiled backend.  No LP solver status is
used as a geometric guarantee, and no continuous-control optimum is claimed.
"""
from __future__ import annotations

import math
import time
import warnings
import numpy as np

from . import temporal
from . import _temporal_kernels as kernels


def _minimax_proposal(x, times, endpoints, origin, q, qmax, cast32,
                       epsilon, start, end, degree, state, limits):
    from scipy.optimize import linprog, OptimizeWarning
    if end - start < degree:
        return None
    u = (times[start + 1:end] - times[start]) / (times[end] - times[start])
    v = 1.0 - u
    if degree == 2:
        weights = (2 * v * u)[:, None]
        fixed = v[:, None]**2 * (endpoints[start] * q) + u[:, None]**2 * (endpoints[end] * q)
    else:
        weights = np.column_stack((3 * v * v * u, 3 * v * u * u))
        fixed = v[:, None]**3 * (endpoints[start] * q) + u[:, None]**3 * (endpoints[end] * q)
    # Optimize corrections to the endpoint-interpolating line.  This keeps the
    # small LP well-scaled when positions are large relative to their motion.
    base_handles = np.stack([(1 - h / degree) * endpoints[start] * q +
                             (h / degree) * endpoints[end] * q
                             for h in range(1, degree)])
    residual = x[start + 1:end] - origin - fixed - weights @ base_handles
    handles = degree - 1
    objective = np.r_[np.zeros(handles), 1.0]
    constraints = np.column_stack((np.vstack((weights, -weights)),
                                   -np.ones(2 * len(u))))
    controls = np.empty((degree + 1, x.shape[1]), np.int64)
    controls[0], controls[degree] = endpoints[start], endpoints[end]
    for d in range(x.shape[1]):
        if state["calls"] >= limits["calls"] or time.monotonic() >= limits["deadline"]:
            state["truncated"] = True
            return None
        rhs = np.r_[residual[:, d], -residual[:, d]]
        state["calls"] += 1
        with warnings.catch_warnings():
            # Serial dual simplex with parallel=False uses one active solver
            # thread.  Do not set the process-global HiGHS ``threads`` option:
            # a previous scipy.optimize.milp call can already have initialized
            # its scheduler with another size, making an otherwise valid LP
            # return status 4 / "Not Set".  Reusing that scheduler requires no
            # private reset or interference with another solver invocation.
            warnings.filterwarnings("ignore", category=OptimizeWarning,
                                    message="Unrecognized options detected.*")
            result = linprog(objective, A_ub=constraints, b_ub=rhs,
                             bounds=[(None, None)] * handles + [(0, None)],
                             method="highs-ds", options={"time_limit": limits["solve_seconds"],
                                                         "parallel": False})
        if result.x is None or not np.all(np.isfinite(result.x)):
            return None
        if result.status == 0:
            state["optimal_calls"] += 1
        proposed = np.rint((base_handles[:, d] + result.x[:handles]) / q)
        if not np.all(np.isfinite(proposed)) or np.any(np.abs(proposed) > qmax):
            return None
        controls[1:degree, d] = proposed.astype(np.int64)
    error, _ = kernels._error(x, times, start, end, controls, degree, q, origin,
                               cast32, epsilon, False)
    if math.isfinite(error) and error <= epsilon * epsilon:
        state["accepted"] += 1
        return controls
    return None


def encode(X, times, valid, epsilon, method="dp-mixed-lp", *,
           lp_candidate_budget=256, lp_solver_call_budget=768,
           lp_time_limit=.1, lp_wall_time=10.0, **base_options):
    """Augment a small full-interval LS catalogue with audited LP proposals.

    Resource limits are hard: at most eight tracks, 64 frames, three dimensions,
    one active solver thread, 2000 proposed candidates/6000 LP calls, at most one
    second per HiGHS solve, and a 30-second proposal-dispatch wall budget.  The
    wall check cannot interrupt Python/SciPy itself; the active solver has its
    own time limit.  A stop only prevents more proposals: all LS arcs remain.
    """
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[0] > 8 or X.shape[1] > 64 or X.shape[2] > 3:
        raise ValueError("LP pilot is limited to 8 tracks, 64 frames, and 3 dimensions")
    if method != "dp-mixed-lp":
        raise ValueError("LP backend supports only dp-mixed-lp")
    if base_options.get("threads", 1) != 1:
        raise ValueError("LP pilot uses exactly one thread")
    for value, maximum, name in ((lp_candidate_budget, 2000, "lp_candidate_budget"),
                                  (lp_solver_call_budget, 6000, "lp_solver_call_budget")):
        if not isinstance(value, (int, np.integer)) or not 0 <= value <= maximum:
            raise ValueError(f"{name} must be an integer in [0, {maximum}]")
    if not 0 < lp_time_limit <= 1 or not 0 < lp_wall_time <= 30:
        raise ValueError("LP solve/wall dispatch time limits must be in (0, 1] and (0, 30]")
    # This also validates the input and common resource limits before any LP.
    baseline, details = temporal.encode(X, times, valid, epsilon,
                                         method="dp-mixed", **base_options)
    details = dict(details, method=method)
    state = {"trials": 0, "calls": 0, "optimal_calls": 0, "accepted": 0,
             "replaced_arcs": 0, "truncated": False}
    if details["format"] != "polynomial-runs":
        details["lp"] = state
        return baseline, details
    times = np.asarray(times, np.float64)
    valid = np.asarray(valid, bool)
    q = details["q"]
    origin = np.asarray(details["origin"], np.float64)
    qdtype = baseline["controls"].dtype
    qmax = np.iinfo(qdtype).max if qdtype.itemsize == 4 else 2**62
    cast32 = X.dtype == np.float32
    x = np.ascontiguousarray(X, np.float64)
    clean = np.where(valid[..., None], x, origin)
    endpoints = np.rint((clean - origin) / q).astype(np.int64)
    limits = {"calls": int(lp_solver_call_budget), "solve_seconds": float(lp_time_limit),
              "deadline": time.monotonic() + float(lp_wall_time)}
    out_ends, out_degrees, out_controls = [], [], []
    run_segments, run_controls = [0], [0]
    run_tracks, starts, stops = temporal._runs(valid)
    for track, start, stop in zip(run_tracks, starts, stops):
        start, stop, track = int(start), int(stop), int(track)
        n = stop - start
        candidates = {}
        scratch = np.zeros((4, X.shape[2]), np.int64)
        best = np.zeros_like(scratch)
        for end in range(start + 1, stop):
            for begin in range(start, end):
                degree = kernels._best_candidate(x[track], times, endpoints[track], origin,
                    q, qmax, cast32, float(epsilon), begin, end, True, scratch, best)
                controls = best[:degree + 1].copy() if degree >= 0 else None
                maximum_degree = degree - 1 if degree >= 0 else 3
                for trial_degree in range(2, maximum_degree + 1):
                    if end - begin < trial_degree:
                        continue
                    if (state["trials"] >= lp_candidate_budget or
                            state["calls"] >= lp_solver_call_budget or
                            time.monotonic() >= limits["deadline"]):
                        state["truncated"] = True
                        break
                    state["trials"] += 1
                    proposal = _minimax_proposal(x[track], times, endpoints[track], origin,
                        q, qmax, cast32, float(epsilon), begin, end, trial_degree, state, limits)
                    if proposal is not None:
                        degree, controls = trial_degree, proposal
                        state["replaced_arcs"] += 1
                        break
                if degree >= 0:
                    candidates[begin - start, end - start] = degree, controls
        # A second, independent small DP minimizes the same additive payload
        # cost over the union, including all original LS proposals.
        costs = [(math.inf, math.inf)] * n
        costs[0] = (0, 0)
        predecessor = [-1] * n
        chosen = [None] * n
        for end in range(1, n):
            for begin in range(end):
                candidate = candidates.get((begin, end))
                if candidate is None:
                    continue
                degree, controls = candidate
                score = (costs[begin][0] + 5 + degree * X.shape[2] * qdtype.itemsize,
                         costs[begin][1] + 1)
                if score < costs[end]:
                    costs[end] = score
                    predecessor[end] = begin
                    chosen[end] = (degree, controls)
        path = []
        end = n - 1
        while end > 0:
            if predecessor[end] < 0:
                raise RuntimeError("LP augmentation unexpectedly lost an LS witness")
            path.append((end, chosen[end]))
            end = predecessor[end]
        out_controls.append(endpoints[track, start].copy())
        for end, (degree, controls) in reversed(path):
            out_ends.append(start + end)
            out_degrees.append(degree)
            out_controls.extend(controls[1:degree + 1].copy())
        run_segments.append(len(out_ends))
        run_controls.append(len(out_controls))
    arrays = {"ends": np.asarray(out_ends, np.int32),
              "degrees": np.asarray(out_degrees, np.uint8),
              "controls": np.asarray(out_controls, dtype=qdtype).reshape(-1, X.shape[2]),
              "run_segments": np.asarray(run_segments, np.int64),
              "run_controls": np.asarray(run_controls, np.int64)}
    if sum(a.nbytes for a in arrays.values()) > sum(a.nbytes for a in baseline.values()):
        raise RuntimeError("LP candidate union increased pre-entropy array payload")
    details["lp"] = state
    return arrays, details


def decode(arrays, details, times, valid, **options):
    return temporal.decode(arrays, details, times, valid, **options)
