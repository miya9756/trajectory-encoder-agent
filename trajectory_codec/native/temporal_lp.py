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

from trajectory_codec.native import temporal
from trajectory_codec.native import _temporal_kernels as kernels


def _minimax_proposal(
    x, times, endpoints, origin, q, qmax, cast32, epsilon, start, end, degree, state, limits
):
    from scipy.optimize import linprog, OptimizeWarning

    if end - start < degree:
        return None
    u = (times[start + 1 : end] - times[start]) / (times[end] - times[start])
    v = 1.0 - u
    if degree == 2:
        weights = (2 * v * u)[:, None]
        fixed = v[:, None] ** 2 * (endpoints[start] * q) + u[:, None] ** 2 * (endpoints[end] * q)
    else:
        weights = np.column_stack((3 * v * v * u, 3 * v * u * u))
        fixed = v[:, None] ** 3 * (endpoints[start] * q) + u[:, None] ** 3 * (endpoints[end] * q)
    # Optimize corrections to the endpoint-interpolating line.  This keeps the
    # small LP well-scaled when positions are large relative to their motion.
    base_handles = np.stack(
        [
            (1 - h / degree) * endpoints[start] * q + (h / degree) * endpoints[end] * q
            for h in range(1, degree)
        ]
    )
    residual = x[start + 1 : end] - origin - fixed - weights @ base_handles
    handles = degree - 1
    objective = np.r_[np.zeros(handles), 1.0]
    constraints = np.column_stack((np.vstack((weights, -weights)), -np.ones(2 * len(u))))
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
            warnings.filterwarnings(
                "ignore", category=OptimizeWarning, message="Unrecognized options detected.*"
            )
            result = linprog(
                objective,
                A_ub=constraints,
                b_ub=rhs,
                bounds=[(None, None)] * handles + [(0, None)],
                method="highs-ds",
                options={"time_limit": limits["solve_seconds"], "parallel": False},
            )
        if result.x is None or not np.all(np.isfinite(result.x)):
            return None
        if result.status == 0:
            state["optimal_calls"] += 1
        proposed = np.rint((base_handles[:, d] + result.x[:handles]) / q)
        if not np.all(np.isfinite(proposed)) or np.any(np.abs(proposed) > qmax):
            return None
        controls[1:degree, d] = proposed.astype(np.int64)
    error, _ = kernels._error(
        x, times, start, end, controls, degree, q, origin, cast32, epsilon, False
    )
    if math.isfinite(error) and error <= epsilon * epsilon:
        state["accepted"] += 1
        return controls
    return None


def _recorded_proposal(
    x, times, endpoints, origin, q, qmax, cast32, epsilon, start, end, degree, state, limits
):
    try:
        return _minimax_proposal(
            x, times, endpoints, origin, q, qmax, cast32, epsilon, start, end, degree, state, limits
        )
    except Exception as error:
        # No arrays or fabricated successful bytes enter the failure receipt.
        error.lp_state = dict(state)
        raise


def _distances(candidates, n, dimensions, width):
    """Exact byte distances in the currently admitted (not all feasible) DAG."""
    prefix = [math.inf] * n
    suffix = [math.inf] * n
    prefix[0] = suffix[-1] = 0
    for end in range(1, n):
        for begin in range(end):
            arc = candidates.get((begin, end))
            if arc is not None:
                prefix[end] = min(prefix[end], prefix[begin] + 5 + arc[0] * dimensions * width)
    for begin in range(n - 2, -1, -1):
        for end in range(begin + 1, n):
            arc = candidates.get((begin, end))
            if arc is not None:
                suffix[begin] = min(suffix[begin], 5 + arc[0] * dimensions * width + suffix[end])
    return prefix, suffix


def _retained_run(baseline, run_index, start, dimensions, width):
    """Recover an exact retained baseline path and its additive arc cost."""
    candidates = {}
    control = int(baseline["run_controls"][run_index])
    begin = start
    cost = 0
    for segment in range(
        int(baseline["run_segments"][run_index]), int(baseline["run_segments"][run_index + 1])
    ):
        end = int(baseline["ends"][segment])
        degree = int(baseline["degrees"][segment])
        candidates[begin - start, end - start] = (
            degree,
            baseline["controls"][control : control + degree + 1].copy(),
        )
        control += degree
        cost += 5 + degree * dimensions * width
        begin = end
    return candidates, cost


def _guided_opportunity(runs, attempted, dimensions, width, state):
    """Choose a beneficial one-edge opportunity; this is a search heuristic.

    Prefix/suffix distances are costs of feasible paths in the admitted graph,
    hence upper bounds for a larger graph. Nonpositive one-edge savings do not
    rule out useful combinations of currently missing arcs.
    """
    selected = None
    for run_index, run in enumerate(runs):
        if run.get("skip_low_cost", False):
            continue
        n = run["stop"] - run["start"]
        prefix, suffix = run["distances"]
        for end in range(1, n):
            for begin in range(end):
                arc = run["candidates"].get((begin, end))
                maximum_degree = arc[0] - 1 if arc is not None else 3
                for degree in range(2, maximum_degree + 1):
                    if end - begin < degree or (run_index, begin, end, degree) in attempted:
                        continue
                    state["priority_opportunities_scanned"] += 1
                    saving = prefix[-1] - (
                        prefix[begin] + 5 + degree * dimensions * width + suffix[end]
                    )
                    if not math.isfinite(saving) or saving <= 0:
                        continue
                    key = (-saving, -(end - begin), run_index, end, begin, degree)
                    if selected is None or key < selected[0]:
                        selected = (key, run_index, begin, end, degree)
    state["priority_scans"] += 1
    return selected


def _guided_catalogue(
    x,
    times,
    endpoints,
    origin,
    q,
    qmax,
    cast32,
    epsilon,
    runs,
    width,
    state,
    limits,
    candidate_budget,
):
    dimensions = x.shape[2]
    # Build all original LS arcs before spending a global LP budget. No original
    # arc can disappear when a later track exhausts the proposal deadline.
    for run in runs:
        if run.get("skip_low_cost", False):
            continue
        track, start, stop = run["track"], run["start"], run["stop"]
        candidates = run["candidates"]
        scratch = np.zeros((4, dimensions), np.int64)
        best = np.zeros_like(scratch)
        for end in range(start + 1, stop):
            for begin in range(start, end):
                degree = kernels._best_candidate(
                    x[track],
                    times,
                    endpoints[track],
                    origin,
                    q,
                    qmax,
                    cast32,
                    epsilon,
                    begin,
                    end,
                    True,
                    scratch,
                    best,
                )
                state["ls_arc_evaluations"] += 1
                if degree >= 0:
                    candidates[begin - start, end - start] = degree, best[: degree + 1].copy()
                    state["ls_admitted_arcs"] += 1
        run["distances"] = _distances(candidates, stop - start, dimensions, width)
        state["priority_recomputations"] += 1
    attempted = set()
    tracks_attempted = set()
    while True:
        if state["trials"] >= candidate_budget:
            state.update(truncated=True, stop_reason="candidate-budget")
            break
        if state["calls"] >= limits["calls"]:
            state.update(truncated=True, stop_reason="solver-call-budget")
            break
        if time.monotonic() >= limits["deadline"]:
            state.update(truncated=True, stop_reason="dispatch-deadline")
            break
        opportunity = _guided_opportunity(runs, attempted, dimensions, width, state)
        if opportunity is None:
            state.update(eligible_queue_exhausted=True, stop_reason="eligible-queue-exhausted")
            break
        key, run_index, begin, end, degree = opportunity
        # Scanning has a bounded finite size, but may itself reach the deadline.
        if time.monotonic() >= limits["deadline"]:
            state.update(truncated=True, stop_reason="dispatch-deadline")
            break
        run = runs[run_index]
        track, start = run["track"], run["start"]
        attempted.add((run_index, begin, end, degree))
        tracks_attempted.add(track)
        state["tracks_attempted"] = sorted(tracks_attempted)
        state["last_proposal"] = dict(
            track=track, begin=start + begin, end=start + end, degree=degree
        )
        state["trials"] += 1
        proposal = _recorded_proposal(
            x[track],
            times,
            endpoints[track],
            origin,
            q,
            qmax,
            cast32,
            epsilon,
            start + begin,
            start + end,
            degree,
            state,
            limits,
        )
        if proposal is not None:
            run["candidates"][begin, end] = degree, proposal
            state["replaced_arcs"] += 1
            run["distances"] = _distances(run["candidates"], run["stop"] - start, dimensions, width)
            state["priority_recomputations"] += 1
    state["tracks_attempted"] = sorted(tracks_attempted)


def _encode(
    X,
    times,
    valid,
    epsilon,
    method="dp-mixed-lp",
    *,
    lp_candidate_budget=256,
    lp_solver_call_budget=768,
    lp_time_limit=0.1,
    lp_wall_time=10.0,
    lp_strategy="scan",
    **base_options,
):
    """Augment a small full-interval LS catalogue with audited LP proposals.

    Resource limits are hard: at most eight tracks, 64 frames, three dimensions,
    one active solver thread, 2000 proposed candidates/6000 LP calls, at most one
    second per HiGHS solve, and a 30-second proposal-dispatch wall budget.  The
    wall check cannot interrupt Python/SciPy itself; the active solver has its
    own time limit. A stop only prevents more proposals: every feasible LS
    interval remains available, possibly with a cheaper audited replacement.
    """
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[0] > 8 or X.shape[1] > 64 or X.shape[2] > 3:
        raise ValueError("LP pilot is limited to 8 tracks, 64 frames, and 3 dimensions")
    if method != "dp-mixed-lp":
        raise ValueError("LP backend supports only dp-mixed-lp")
    if lp_strategy not in ("scan", "incumbent"):
        raise ValueError("lp_strategy must be 'scan' or 'incumbent'")
    if base_options.get("threads", 1) != 1:
        raise ValueError("LP pilot uses exactly one thread")
    for value, maximum, name in (
        (lp_candidate_budget, 2000, "lp_candidate_budget"),
        (lp_solver_call_budget, 6000, "lp_solver_call_budget"),
    ):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or not 0 <= value <= maximum
        ):
            raise ValueError(f"{name} must be an integer in [0, {maximum}]")
    if (
        isinstance(lp_time_limit, (bool, np.bool_))
        or isinstance(lp_wall_time, (bool, np.bool_))
        or not 0 < lp_time_limit <= 1
        or not 0 < lp_wall_time <= 30
    ):
        raise ValueError("LP solve/wall dispatch time limits must be in (0, 1] and (0, 30]")
    # Reserve bounded Python catalogue objects and tiny solver arrays before
    # letting the compiled baseline consume its own declared array workspace.
    # The guided strategy retains all runs; scan retains only one run at once.
    active = lp_candidate_budget > 0 and lp_solver_call_budget > 0
    arcs = X.shape[1] * max(0, X.shape[1] - 1) // 2
    cached_arcs = arcs * (X.shape[0] if lp_strategy == "incumbent" else 1)
    workspace = ((2 << 20) + cached_arcs * (768 + 32 * X.shape[2])) if active else 0
    work = base_options.get("max_work_bytes", 256 << 20)
    if (
        not isinstance(work, (int, np.integer))
        or isinstance(work, (bool, np.bool_))
        or work <= workspace
    ):
        raise MemoryError("LP catalogue exceeds max_work_bytes before fitting")
    inner_options = dict(base_options, max_work_bytes=int(work) - workspace)
    # This also validates the input and common resource limits before any LP.
    baseline, details = temporal.encode(
        X, times, valid, epsilon, method="dp-mixed", **inner_options
    )
    details = dict(details, method=method)
    state = {
        "trials": 0,
        "calls": 0,
        "optimal_calls": 0,
        "accepted": 0,
        "replaced_arcs": 0,
        "truncated": False,
        "strategy": lp_strategy,
        "workspace_estimate_bytes": workspace,
        "baseline_work_bytes": int(work) - workspace,
        "ls_arc_evaluations": 0,
        "ls_admitted_arcs": 0,
        "priority_scans": 0,
        "priority_recomputations": 0,
        "priority_opportunities_scanned": 0,
        "eligible_queue_exhausted": False,
        "tracks_attempted": [],
        "last_proposal": None,
        "stop_reason": None,
        "runs_considered": 0,
        "tracks_considered": 0,
        "dispatch_seconds": 0.0,
        "skipped_low_cost_runs": 0,
        "skipped_low_cost_tracks": [],
    }
    if details["format"] != "polynomial-runs":
        state["stop_reason"] = "raw-baseline"
        details["lp"] = state
        return baseline, details, baseline
    if not active:
        state.update(
            truncated=True,
            stop_reason="candidate-budget" if lp_candidate_budget == 0 else "solver-call-budget",
        )
        details["lp"] = state
        return baseline, details, baseline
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
    limits = {
        "calls": int(lp_solver_call_budget),
        "solve_seconds": float(lp_time_limit),
        "deadline": time.monotonic() + float(lp_wall_time),
    }
    out_ends, out_degrees, out_controls = [], [], []
    run_segments, run_controls = [0], [0]
    run_tracks, starts, stops = temporal._runs(valid)
    state["runs_considered"] = len(run_tracks)
    state["tracks_considered"] = len(set(map(int, run_tracks)))
    dispatch_started = time.monotonic()
    runs = [
        dict(track=int(track), start=int(start), stop=int(stop), candidates={})
        for track, start, stop in zip(run_tracks, starts, stops)
    ]
    if lp_strategy == "incumbent":
        low_cost_tracks = set()
        minimum_lp_arc = 5 + 2 * X.shape[2] * qdtype.itemsize
        for run_index, run in enumerate(runs):
            retained, cost = _retained_run(
                baseline, run_index, run["start"], X.shape[2], qdtype.itemsize
            )
            # Every new LP arc is degree >=2 and all other arcs have positive
            # cost. Even cooperating LP arcs cannot strictly improve this run
            # when its entire retained path costs no more than one LP arc.
            if cost <= minimum_lp_arc:
                run.update(candidates=retained, skip_low_cost=True)
                state["skipped_low_cost_runs"] += 1
                low_cost_tracks.add(run["track"])
        state["skipped_low_cost_tracks"] = sorted(low_cost_tracks)
        _guided_catalogue(
            x,
            times,
            endpoints,
            origin,
            q,
            qmax,
            cast32,
            float(epsilon),
            runs,
            qdtype.itemsize,
            state,
            limits,
            lp_candidate_budget,
        )
    scan_tracks_attempted = set()
    for run in runs:
        start, stop, track = run["start"], run["stop"], run["track"]
        n = stop - start
        candidates = run["candidates"]
        scratch = np.zeros((4, X.shape[2]), np.int64)
        best = np.zeros_like(scratch)
        for end in range(start + 1, stop) if lp_strategy == "scan" else ():
            for begin in range(start, end):
                degree = kernels._best_candidate(
                    x[track],
                    times,
                    endpoints[track],
                    origin,
                    q,
                    qmax,
                    cast32,
                    float(epsilon),
                    begin,
                    end,
                    True,
                    scratch,
                    best,
                )
                state["ls_arc_evaluations"] += 1
                state["ls_admitted_arcs"] += degree >= 0
                controls = best[: degree + 1].copy() if degree >= 0 else None
                maximum_degree = degree - 1 if degree >= 0 else 3
                for trial_degree in range(2, maximum_degree + 1):
                    if end - begin < trial_degree:
                        continue
                    if (
                        state["trials"] >= lp_candidate_budget
                        or state["calls"] >= lp_solver_call_budget
                        or time.monotonic() >= limits["deadline"]
                    ):
                        state["truncated"] = True
                        break
                    state["trials"] += 1
                    scan_tracks_attempted.add(track)
                    state["tracks_attempted"] = sorted(scan_tracks_attempted)
                    state["last_proposal"] = dict(
                        track=track, begin=begin, end=end, degree=trial_degree
                    )
                    proposal = _recorded_proposal(
                        x[track],
                        times,
                        endpoints[track],
                        origin,
                        q,
                        qmax,
                        cast32,
                        float(epsilon),
                        begin,
                        end,
                        trial_degree,
                        state,
                        limits,
                    )
                    if proposal is not None:
                        degree, controls = trial_degree, proposal
                        state["replaced_arcs"] += 1
                        break
                if degree >= 0:
                    candidates[begin - start, end - start] = degree, controls
        # A second, independent small DP minimizes the same additive payload
        # cost. A cheaper same-endpoint proposal dominates its original LS arc;
        # every original feasible interval and additive path remains available.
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
                score = (
                    costs[begin][0] + 5 + degree * X.shape[2] * qdtype.itemsize,
                    costs[begin][1] + 1,
                )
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
            out_controls.extend(controls[1 : degree + 1].copy())
        run_segments.append(len(out_ends))
        run_controls.append(len(out_controls))
        if lp_strategy == "scan":
            # Only one run's Python cache is covered by the scan reservation.
            run["candidates"] = {}
    arrays = {
        "ends": np.asarray(out_ends, np.int32),
        "degrees": np.asarray(out_degrees, np.uint8),
        "controls": np.asarray(out_controls, dtype=qdtype).reshape(-1, X.shape[2]),
        "run_segments": np.asarray(run_segments, np.int64),
        "run_controls": np.asarray(run_controls, np.int64),
    }
    if sum(a.nbytes for a in arrays.values()) > sum(a.nbytes for a in baseline.values()):
        raise RuntimeError("LP candidate union increased pre-entropy array payload")
    if lp_strategy == "scan":
        state["tracks_attempted"] = sorted(scan_tracks_attempted)
        if state["truncated"]:
            state["stop_reason"] = (
                "candidate-budget"
                if state["trials"] >= lp_candidate_budget
                else "solver-call-budget"
                if state["calls"] >= lp_solver_call_budget
                else "dispatch-deadline"
            )
        else:
            state.update(eligible_queue_exhausted=True, stop_reason="eligible-queue-exhausted")
    state["dispatch_seconds"] = time.monotonic() - dispatch_started
    details["lp"] = state
    return arrays, details, baseline


def encode(
    X,
    times,
    valid,
    epsilon,
    method="dp-mixed-lp",
    *,
    lp_candidate_budget=256,
    lp_solver_call_budget=768,
    lp_time_limit=0.1,
    lp_wall_time=10.0,
    lp_strategy="scan",
    **base_options,
):
    """Fit bounded audited proposals; default scan strategy remains available.

    ``lp_strategy='incumbent'`` spends the same finite budgets on the largest
    current positive one-edge additive opportunity across all runs. Its search
    can miss cooperating arcs; it is not a complete coefficient-feasibility
    oracle. Refined intervals retain their LS cost witness or a lower-degree
    representative; certified low-cost runs retain their exact LS path. The
    decoder format and ordinary temporal defaults are unchanged.
    """
    arrays, details, _ = _encode(
        X,
        times,
        valid,
        epsilon,
        method,
        lp_candidate_budget=lp_candidate_budget,
        lp_solver_call_budget=lp_solver_call_budget,
        lp_time_limit=lp_time_limit,
        lp_wall_time=lp_wall_time,
        lp_strategy=lp_strategy,
        **base_options,
    )
    return arrays, details


def encode_with_baseline(
    X,
    times,
    valid,
    epsilon,
    method="dp-mixed-lp",
    *,
    lp_candidate_budget=256,
    lp_solver_call_budget=768,
    lp_time_limit=0.1,
    lp_wall_time=10.0,
    lp_strategy="scan",
    **base_options,
):
    """Return ``(proposed_arrays, details, baseline_arrays)`` from one search.

    The baseline witness permits a caller to compare complete serialized
    packets without repeating its fit. Arrays are not embedded in metadata.
    On a zero proposal budget the two array dictionaries may be identical.
    Serialization, fresh source audits and final packet selection remain the
    caller's responsibility.
    """
    return _encode(
        X,
        times,
        valid,
        epsilon,
        method,
        lp_candidate_budget=lp_candidate_budget,
        lp_solver_call_budget=lp_solver_call_budget,
        lp_time_limit=lp_time_limit,
        lp_wall_time=lp_wall_time,
        lp_strategy=lp_strategy,
        **base_options,
    )


def decode(arrays, details, times, valid, **options):
    return temporal.decode(arrays, details, times, valid, **options)
