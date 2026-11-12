"""Compiled, deterministic temporal fitting kernels.

All candidate admission uses decoded, quantized controls at the original sample
times.  The finite family is intervals of at most ``max_span`` sample steps,
doubled longer steps, and intervals ending at the end of the current valid run.
Runs containing at most 64 samples always use every interval.
"""

from __future__ import annotations

import math
import numpy as np

try:
    from numba import njit, prange

    NUMBA_AVAILABLE = True
except ImportError:  # The portable path is useful for inspecting a saved codec.
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        def wrap(function):
            return function

        return wrap

    prange = range


@njit(cache=True)
def _prediction(qc, degree, u, d, q, origin):
    if degree == 0:
        value = qc[0, d] * q
    elif degree == 1:
        value = ((1.0 - u) * qc[0, d] + u * qc[1, d]) * q
    elif degree == 2:
        v = 1.0 - u
        value = (v * v * qc[0, d] + 2.0 * v * u * qc[1, d] + u * u * qc[2, d]) * q
    else:
        v = 1.0 - u
        value = (
            v * v * v * qc[0, d]
            + 3.0 * v * v * u * qc[1, d]
            + 3.0 * v * u * u * qc[2, d]
            + u * u * u * qc[3, d]
        ) * q
    return value + origin[d]


@njit(cache=True)
def _error(x, times, a, b, qc, degree, q, origin, cast32, epsilon, early):
    """Return squared peak error and a deterministic worst interior sample."""
    peak = -1.0
    worst = a
    duration = times[b] - times[a] if b > a else 1.0
    for k in range(a, b + 1):
        u = (times[k] - times[a]) / duration if b > a else 0.0
        error = 0.0
        for d in range(x.shape[1]):
            value = _prediction(qc, degree, u, d, q, origin)
            if cast32:
                value = float(np.float32(value))
            diff = value - x[k, d]
            error += diff * diff
        if not math.isfinite(error):
            return math.inf, k
        if error > peak:
            peak = error
            worst = k
        if early and peak > epsilon * epsilon:
            return peak, worst
    return peak, worst


@njit(cache=True)
def _controls(x, times, endpoints, origin, q, qmax, a, b, degree, qc):
    """Endpoint-interpolating least squares, followed by control quantization."""
    dimensions = x.shape[1]
    for d in range(dimensions):
        qc[0, d] = endpoints[a, d]
        qc[degree, d] = endpoints[b, d]
    if degree == 0:
        for d in range(dimensions):
            if endpoints[a, d] != endpoints[b, d]:
                return False
        return True
    if degree == 1:
        return True
    if b - a < degree:
        return False
    duration = times[b] - times[a]
    aa = 0.0
    ab = 0.0
    bb = 0.0
    right_a = np.zeros(dimensions, np.float64)
    right_b = np.zeros(dimensions, np.float64)
    for k in range(a + 1, b):
        u = (times[k] - times[a]) / duration
        v = 1.0 - u
        if degree == 2:
            left = v * v
            ba = 2.0 * v * u
            right = u * u
            bc = 0.0
        else:
            left = v * v * v
            ba = 3.0 * v * v * u
            bc = 3.0 * v * u * u
            right = u * u * u
        aa += ba * ba
        ab += ba * bc
        bb += bc * bc
        for d in range(dimensions):
            residual = x[k, d] - origin[d] - q * (left * endpoints[a, d] + right * endpoints[b, d])
            right_a[d] += ba * residual
            right_b[d] += bc * residual
    if degree == 2:
        if aa <= 0.0:
            return False
        for d in range(dimensions):
            value = np.rint((right_a[d] / aa) / q)
            if not math.isfinite(value) or abs(value) > qmax:
                return False
            qc[1, d] = np.int64(value)
    else:
        determinant = aa * bb - ab * ab
        if determinant <= 1.0e-14 * aa * bb:
            return False
        for d in range(dimensions):
            first = np.rint(((right_a[d] * bb - right_b[d] * ab) / determinant) / q)
            second = np.rint(((right_b[d] * aa - right_a[d] * ab) / determinant) / q)
            if (
                not math.isfinite(first)
                or not math.isfinite(second)
                or abs(first) > qmax
                or abs(second) > qmax
            ):
                return False
            qc[1, d] = np.int64(first)
            qc[2, d] = np.int64(second)
    return True


@njit(cache=True)
def _best_candidate(x, times, endpoints, origin, q, qmax, cast32, epsilon, a, b, mixed, qc, best):
    """Lowest degree accepted candidate; -1 means none is admissible."""
    max_degree = 3 if mixed else 1
    for degree in range(max_degree + 1):
        if not _controls(x, times, endpoints, origin, q, qmax, a, b, degree, qc):
            continue
        error, _ = _error(x, times, a, b, qc, degree, q, origin, cast32, epsilon, True)
        if math.isfinite(error) and error <= epsilon * epsilon:
            for k in range(degree + 1):
                for d in range(x.shape[1]):
                    best[k, d] = qc[k, d]
            return degree
    return -1


@njit(cache=True)
def _in_family(length, run_length, remaining, max_span):
    if run_length <= 64 or length <= max_span or length == remaining:
        return True
    step = max_span * 2
    while step < length:
        step *= 2
    return step == length


@njit(cache=True)
def _candidate_starts(end, run_length, max_span):
    """Sorted predecessors without scanning all O(T²) pairs for long runs."""
    if run_length <= 64 or end == run_length - 1:
        return np.arange(end, dtype=np.int64)
    count = min(end, max_span)
    step = max_span * 2
    long_count = 0
    while step <= end:
        long_count += 1
        step *= 2
    starts = np.empty(count + long_count, np.int64)
    step //= 2
    for k in range(long_count):
        starts[k] = end - step
        step //= 2
    for k in range(count):
        starts[long_count + k] = end - count + k
    return starts


@njit(cache=True)
def _dp_run(
    x,
    times,
    endpoints,
    origin,
    q,
    qmax,
    cast32,
    epsilon,
    start,
    stop,
    method,
    max_span,
    qbytes,
    out_ends,
    out_degrees,
    out_controls,
    segment_at,
    control_at,
):
    n = stop - start
    dimensions = x.shape[1]
    cost = np.full(n, np.int64(2**60), np.int64)
    count = np.full(n, np.int64(2**60), np.int64)
    previous = np.full(n, -1, np.int64)
    chosen_degree = np.full(n, -1, np.int64)
    chosen_controls = np.zeros((n, 4, dimensions), np.int64)
    temporary = np.zeros((4, dimensions), np.int64)
    best_controls = np.zeros((4, dimensions), np.int64)
    cost[0] = 0
    count[0] = 0
    for local_b in range(1, n):
        b = start + local_b
        for local_a in _candidate_starts(local_b, n, max_span):
            a = start + local_a
            minimum_degree = 0
            for d in range(dimensions):
                if endpoints[a, d] != endpoints[b, d]:
                    minimum_degree = 1
            minimum_bytes = cost[local_a] + 5 + minimum_degree * dimensions * qbytes
            minimum_count = count[local_a] + 1
            if method == 2:
                if minimum_count > count[local_b] or (
                    minimum_count == count[local_b] and minimum_bytes >= cost[local_b]
                ):
                    continue
            elif minimum_bytes > cost[local_b] or (
                minimum_bytes == cost[local_b] and minimum_count >= count[local_b]
            ):
                continue
            degree = _best_candidate(
                x,
                times,
                endpoints,
                origin,
                q,
                qmax,
                cast32,
                epsilon,
                a,
                b,
                method != 0,
                temporary,
                best_controls,
            )
            if degree < 0:
                continue
            bytes_new = cost[local_a] + 5 + degree * dimensions * qbytes
            count_new = count[local_a] + 1
            if method == 2:  # First minimize span count, then bytes.
                improves = count_new < count[local_b] or (
                    count_new == count[local_b] and bytes_new < cost[local_b]
                )
            else:
                improves = bytes_new < cost[local_b] or (
                    bytes_new == cost[local_b] and count_new < count[local_b]
                )
            if improves:
                cost[local_b] = bytes_new
                count[local_b] = count_new
                previous[local_b] = local_a
                chosen_degree[local_b] = degree
                for k in range(degree + 1):
                    for d in range(dimensions):
                        chosen_controls[local_b, k, d] = best_controls[k, d]
    # Reverse backtracking into a temporary list, then write chronological order.
    path = np.empty(n, np.int64)
    path_n = 0
    end = n - 1
    while end > 0:
        if previous[end] < 0:
            return -1, -1
        path[path_n] = end
        path_n += 1
        end = previous[end]
    for k in range(path_n - 1, -1, -1):
        end = path[k]
        degree = chosen_degree[end]
        out_ends[segment_at] = start + end
        out_degrees[segment_at] = degree
        segment_at += 1
        for h in range(1, degree + 1):
            for d in range(dimensions):
                out_controls[control_at, d] = chosen_controls[end, h, d]
            control_at += 1
    return segment_at, control_at


@njit(cache=True)
def _greedy_run(
    x,
    times,
    endpoints,
    origin,
    q,
    qmax,
    cast32,
    epsilon,
    start,
    stop,
    mixed,
    max_span,
    out_ends,
    out_degrees,
    out_controls,
    segment_at,
    control_at,
):
    temporary = np.zeros((4, x.shape[1]), np.int64)
    controls = np.zeros((4, x.shape[1]), np.int64)
    saved = np.zeros((4, x.shape[1]), np.int64)
    a = start
    while a + 1 < stop:
        farthest = -1
        chosen = -1
        # The greedy policy chooses the farthest feasible endpoint.  Visiting
        # that same finite family backwards makes the first success final;
        # feasibility need not be monotone with interval length.
        for b in range(stop - 1, a, -1):
            if not _in_family(b - a, stop - start, stop - 1 - a, max_span):
                continue
            degree = _best_candidate(
                x,
                times,
                endpoints,
                origin,
                q,
                qmax,
                cast32,
                epsilon,
                a,
                b,
                mixed,
                temporary,
                controls,
            )
            if degree >= 0:
                farthest = b
                chosen = degree
                for h in range(degree + 1):
                    for d in range(x.shape[1]):
                        saved[h, d] = controls[h, d]
                break
        if farthest < 0:
            return -1, -1
        out_ends[segment_at] = farthest
        out_degrees[segment_at] = chosen
        segment_at += 1
        for h in range(1, chosen + 1):
            for d in range(x.shape[1]):
                out_controls[control_at, d] = saved[h, d]
            control_at += 1
        a = farthest
    return segment_at, control_at


@njit(cache=True)
def _split_run(
    x,
    times,
    endpoints,
    origin,
    q,
    qmax,
    cast32,
    epsilon,
    start,
    stop,
    mixed,
    out_ends,
    out_degrees,
    out_controls,
    segment_at,
    control_at,
):
    """Worst decoded-error splitting, with a balanced numerical fallback."""
    n = stop - start
    stack_a = np.empty(n, np.int64)
    stack_b = np.empty(n, np.int64)
    size = 1
    stack_a[0] = start
    stack_b[0] = stop - 1
    temporary = np.zeros((4, x.shape[1]), np.int64)
    controls = np.zeros((4, x.shape[1]), np.int64)
    while size:
        size -= 1
        a, b = stack_a[size], stack_b[size]
        degree = _best_candidate(
            x, times, endpoints, origin, q, qmax, cast32, epsilon, a, b, mixed, temporary, controls
        )
        if degree >= 0:
            out_ends[segment_at] = b
            out_degrees[segment_at] = degree
            segment_at += 1
            for h in range(1, degree + 1):
                for d in range(x.shape[1]):
                    out_controls[control_at, d] = controls[h, d]
                control_at += 1
            continue
        if b - a <= 1:
            return -1, -1
        # RDP tests the linear interpolant; cubic splitting tests its cubic LS fit.
        trial_degree = 3 if mixed and b - a >= 3 else 1
        okay = _controls(x, times, endpoints, origin, q, qmax, a, b, trial_degree, temporary)
        worst = (a + b) // 2
        if okay:
            _, proposed = _error(
                x, times, a, b, temporary, trial_degree, q, origin, cast32, epsilon, False
            )
            if a < proposed < b:
                worst = proposed
        # LIFO right before left emits spans in chronological order.
        stack_a[size], stack_b[size] = worst, b
        stack_a[size + 1], stack_b[size + 1] = a, worst
        size += 2
    return segment_at, control_at


@njit(cache=True, parallel=True)
def encode_chunk(
    x, times, valid, endpoints, origin, q, qmax, cast32, epsilon, method, max_span, qbytes
):
    tracks, frames, dimensions = x.shape
    ends = np.zeros((tracks, frames), np.int32)
    degrees = np.zeros((tracks, frames), np.uint8)
    controls = np.zeros((tracks, 3 * frames + 1, dimensions), np.int64)
    run_segment_starts = np.zeros((tracks, frames + 1), np.int64)
    run_control_starts = np.zeros((tracks, frames + 1), np.int64)
    run_counts = np.zeros(tracks, np.int64)
    segment_counts = np.zeros(tracks, np.int64)
    control_counts = np.zeros(tracks, np.int64)
    failures = np.zeros(tracks, np.uint8)
    for track in prange(tracks):
        segment_at = 0
        control_at = 0
        runs = 0
        start = 0
        while start < frames:
            if not valid[track, start]:
                start += 1
                continue
            stop = start + 1
            while stop < frames and valid[track, stop]:
                stop += 1
            run_segment_starts[track, runs] = segment_at
            run_control_starts[track, runs] = control_at
            for d in range(dimensions):
                controls[track, control_at, d] = endpoints[track, start, d]
            control_at += 1
            if stop - start > 1:
                if method <= 2:
                    segment_at, control_at = _dp_run(
                        x[track],
                        times,
                        endpoints[track],
                        origin,
                        q,
                        qmax,
                        cast32,
                        epsilon,
                        start,
                        stop,
                        method,
                        max_span,
                        qbytes,
                        ends[track],
                        degrees[track],
                        controls[track],
                        segment_at,
                        control_at,
                    )
                elif method <= 4:
                    segment_at, control_at = _greedy_run(
                        x[track],
                        times,
                        endpoints[track],
                        origin,
                        q,
                        qmax,
                        cast32,
                        epsilon,
                        start,
                        stop,
                        method == 4,
                        max_span,
                        ends[track],
                        degrees[track],
                        controls[track],
                        segment_at,
                        control_at,
                    )
                else:
                    segment_at, control_at = _split_run(
                        x[track],
                        times,
                        endpoints[track],
                        origin,
                        q,
                        qmax,
                        cast32,
                        epsilon,
                        start,
                        stop,
                        method == 6,
                        ends[track],
                        degrees[track],
                        controls[track],
                        segment_at,
                        control_at,
                    )
                if segment_at < 0:
                    failures[track] = 1
                    break
            runs += 1
            start = stop
        run_segment_starts[track, runs] = segment_at
        run_control_starts[track, runs] = control_at
        run_counts[track] = runs
        segment_counts[track] = segment_at
        control_counts[track] = control_at
    return (
        ends,
        degrees,
        controls,
        run_segment_starts,
        run_control_starts,
        run_counts,
        segment_counts,
        control_counts,
        failures,
    )


@njit(cache=True, parallel=True)
def decode_runs(
    ends,
    degrees,
    controls,
    run_segments,
    run_controls,
    run_tracks,
    run_starts,
    run_stops,
    times,
    origin,
    q,
    tracks,
    frames,
    dimensions,
):
    result = np.full((tracks, frames, dimensions), np.nan, np.float64)
    for run in prange(len(run_tracks)):
        track = run_tracks[run]
        a = run_starts[run]
        control_at = run_controls[run]
        qc = np.zeros((4, dimensions), np.int64)
        for d in range(dimensions):
            qc[0, d] = controls[control_at, d]
            result[track, a, d] = controls[control_at, d] * q + origin[d]
        control_at += 1
        for segment in range(run_segments[run], run_segments[run + 1]):
            b = ends[segment]
            degree = degrees[segment]
            for h in range(1, degree + 1):
                for d in range(dimensions):
                    qc[h, d] = controls[control_at, d]
                control_at += 1
            duration = times[b] - times[a]
            for k in range(a, b + 1):
                u = (times[k] - times[a]) / duration
                for d in range(dimensions):
                    result[track, k, d] = _prediction(qc, degree, u, d, q, origin)
            for d in range(dimensions):
                qc[0, d] = qc[degree, d]
            a = b
    return result


@njit(cache=True)
def pack_chunk(ends, degrees, controls, rs, rc, nr, ns, nc):
    """Remove padded work buffers without per-track Python objects."""
    total_s = int(np.sum(ns))
    total_c = int(np.sum(nc))
    total_r = int(np.sum(nr))
    packed_ends = np.empty(total_s, np.int32)
    packed_degrees = np.empty(total_s, np.uint8)
    packed_controls = np.empty((total_c, controls.shape[2]), np.int64)
    packed_rs = np.empty(total_r, np.int64)
    packed_rc = np.empty(total_r, np.int64)
    sa, ca, ra = 0, 0, 0
    for track in range(len(ns)):
        for run in range(nr[track]):
            packed_rs[ra] = sa + rs[track, run + 1]
            packed_rc[ra] = ca + rc[track, run + 1]
            ra += 1
        for k in range(ns[track]):
            packed_ends[sa + k] = ends[track, k]
            packed_degrees[sa + k] = degrees[track, k]
        for k in range(nc[track]):
            for d in range(controls.shape[2]):
                packed_controls[ca + k, d] = controls[track, k, d]
        sa += ns[track]
        ca += nc[track]
    return packed_ends, packed_degrees, packed_controls, packed_rs, packed_rc


@njit(cache=True, parallel=True)
def valid_run_arrays(ends, degrees, rs, rc, starts, stops):
    errors = np.zeros(len(starts), np.uint8)
    for run in prange(len(starts)):
        a, b = rs[run], rs[run + 1]
        if starts[run] + 1 == stops[run]:
            if a != b:
                errors[run] = 1
        else:
            if a == b or ends[a] <= starts[run] or ends[b - 1] != stops[run] - 1:
                errors[run] = 1
            else:
                previous = starts[run]
                for s in range(a, b):
                    if ends[s] <= previous:
                        errors[run] = 1
                    previous = ends[s]
        required_controls = 1
        for segment in range(a, b):
            required_controls += degrees[segment]
        if rc[run + 1] - rc[run] != required_controls:
            errors[run] = 1
    return errors
