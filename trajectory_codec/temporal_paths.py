"""Bounded K-best paths through the native quantized temporal interval grammar.

This is a candidate generator, not a compressed-byte optimizer. Each visible run
has at most64 samples. The lowest-degree admitted arc uses the existing native
least-squares/quantization/error kernels. K-best dynamic programming keeps a
bounded number of additive-byte paths per endpoint. A caller can assemble rank
choices, pack the *complete* packet (including metadata/layout), and freshly
audit its decoder before deciding whether it beats the ordinary DP witness.

No dense source, clock or visibility arrays are retained in the catalogue; only
ordinary encoded controls and the shared quantization origin remain.
Decoded samples, gaps and source dtype remain the caller's acceptance contract.
"""

from __future__ import annotations
from dataclasses import dataclass
import heapq
import math
import time
import numpy as np
from . import _temporal_kernels as kernels

MAX_RUN_SAMPLES = 64
MAX_TRACKS = 128
MAX_RUNS = 256
MAX_FRAMES = 4096
MAX_K = 16
MAX_WORK_BYTES = 256 << 20


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(name + ' must be an integer in [' + str(low) + ',' + str(high) + ']')
    return value


def _readonly(array):
    array.flags.writeable = False
    return array


@dataclass(frozen=True)
class TemporalPath:
    """One chronological native payload path, excluding the run's shared seed."""

    ends: object
    degrees: object
    controls: object
    additive_bytes: int

    @property
    def segment_count(self):
        return len(self.ends)


@dataclass(frozen=True)
class RunPaths:
    track: int
    start: int
    stop: int
    seed: object
    paths: tuple[TemporalPath, ...]


@dataclass(frozen=True)
class PathCatalogue:
    shape: tuple[int, int, int]
    q: float
    origin: object
    integer_dtype: object
    runs: tuple[RunPaths, ...]
    evidence: dict

    def payload(self, ranks=None):
        """Build ordinary temporal arrays/details from one rank for every run.

        Rank0 is the native additive-byte DP solution (same stable tie order).
        Alternative ranks have no compressed-byte optimality guarantee. Returned
        arrays are independent of catalogue storage and can undergo layouts.
        """
        if ranks is None:
            ranks = [0] * len(self.runs)
        if not isinstance(ranks, (tuple, list)) or len(ranks) != len(self.runs):
            raise ValueError('Need exactly one path rank per visible run')
        ends = []
        degrees = []
        controls = []
        rs = [0]
        rc = [0]
        for run, rank in zip(self.runs, ranks):
            _integer(rank, 'path rank', 0, len(run.paths) - 1)
            path = run.paths[rank]
            ends.append(path.ends)
            degrees.append(path.degrees)
            controls.extend((run.seed[None, :], path.controls))
            rs.append(rs[-1] + len(path.ends))
            rc.append(rc[-1] + 1 + len(path.controls))
        arrays = dict(
            ends=np.concatenate(ends) if ends else np.empty(0, np.int32),
            degrees=np.concatenate(degrees) if degrees else np.empty(0, np.uint8),
            controls=np.concatenate(controls).astype(self.integer_dtype, copy=False)
            if controls
            else np.empty((0, self.shape[2]), self.integer_dtype),
            run_segments=np.asarray(rs, np.int64),
            run_controls=np.asarray(rc, np.int64),
        )
        details = dict(
            v=1,
            shape=list(self.shape),
            q=self.q,
            origin=self.origin.tolist(),
            format='polynomial-runs',
            method='bounded-k-paths',
            max_span=64,
            objective='candidate-catalogue; external complete-packet reranking required',
        )
        return arrays, details


@kernels.njit(cache=True)
def _admitted_arcs(x, times, endpoints, origin, q, qmax, cast32, epsilon, mixed):
    n, dimensions = x.shape
    degrees = np.full((n, n), -1, np.int8)
    handles = np.zeros((n, n, 3, dimensions), np.int64)
    temporary = np.zeros((4, dimensions), np.int64)
    chosen = np.zeros((4, dimensions), np.int64)
    for b in range(1, n):
        for a in range(b):
            degree = kernels._best_candidate(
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
                chosen,
            )
            degrees[a, b] = degree
            if degree >= 0:
                for h in range(degree):
                    for d in range(dimensions):
                        handles[a, b, h, d] = chosen[h + 1, d]
    return degrees, handles


def _k_best(degrees, dimensions, qbytes, k, check):
    """Exact K-best additive paths on this bounded acyclic arc catalogue.

    Tuple order extends native DP ties: additive bytes, span count, predecessor,
    predecessor rank. An endpoint retains only its K cheapest prefixes because
    every suffix adds the same nonnegative cost independent of prefix history.
    """
    n = len(degrees)
    states = [[] for _ in range(n)]
    states[0] = [(0, 0, -1, -1)]
    for b in range(1, n):
        check()

        def proposals():
            for a in range(b):
                degree = int(degrees[a, b])
                if degree < 0:
                    continue
                weight = 5 + degree * dimensions * qbytes
                for rank, (cost, count, _, _) in enumerate(states[a]):
                    yield cost + weight, count + 1, a, rank

        states[b] = heapq.nsmallest(k, proposals())
        if not states[b]:
            raise ValueError('No admissible quantized path in visible run')
    return states


def _path_objects(states, degrees, handles, start, dtype):
    result = []
    for rank, state in enumerate(states[-1]):
        arcs = []
        b = len(states) - 1
        at = rank
        while b:
            _, _, a, previous_rank = states[b][at]
            arcs.append((a, b))
            b = a
            at = previous_rank
        arcs.reverse()
        ends = []
        chosen = []
        controls = []
        for a, b in arcs:
            degree = int(degrees[a, b])
            ends.append(start + b)
            chosen.append(degree)
            controls.append(handles[a, b, :degree])
        c = (
            np.concatenate(controls).astype(dtype)
            if controls
            else np.empty((0, handles.shape[-1]), dtype)
        )
        result.append(
            TemporalPath(
                _readonly(np.asarray(ends, np.int32)),
                _readonly(np.asarray(chosen, np.uint8)),
                _readonly(c),
                int(state[0]),
            )
        )
    return tuple(result)


def build_catalogue(
    X,
    times,
    valid,
    epsilon,
    *,
    k_paths=8,
    mixed=True,
    quantization_ratio=0.5,
    max_work_bytes=64 << 20,
    max_candidate_evaluations=1_000_000,
    max_sample_evaluations=100_000_000,
    wall_seconds=30.0,
):
    """Fit admitted arcs once and keep at mostK paths per original visible run.

    Workspace is preflighted before source-sized or arc buffers are allocated.
    Caps include retained alternate controls, output assembly headroom,
    one arc table, Python DP state and interval/sample evaluation upper bounds.
    External packet/layout trials must charge their own retained buffers.
    Interpreter/JIT state and caller input require external process limits.
    ``max_sample_evaluations`` charges eight fitting/error sample visits per interval,
    conservatively bounding mixed-degree candidate admission. Compilation time
    is charged to the wall budget, with checks before/after each bounded run.
    """
    began = time.monotonic()
    if (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not math.isfinite(wall_seconds)
        or not 0 < wall_seconds <= 90
    ):
        raise ValueError('wall_seconds must be finite in (0,90]')

    def check():
        if time.monotonic() - began >= wall_seconds:
            raise TimeoutError('Temporal path catalogue wall budget exhausted')

    _integer(k_paths, 'k_paths', 1, MAX_K)
    _integer(max_work_bytes, 'max_work_bytes', 1 << 20, MAX_WORK_BYTES)
    _integer(max_candidate_evaluations, 'max_candidate_evaluations', 1, 10_000_000)
    _integer(max_sample_evaluations, 'max_sample_evaluations', 1, 1_000_000_000)
    if type(mixed) is not bool:
        raise ValueError('mixed must be boolean')
    if (
        isinstance(quantization_ratio, (bool, np.bool_))
        or not isinstance(quantization_ratio, (int, float))
        or not math.isfinite(quantization_ratio)
        or not 0 < quantization_ratio <= 1
    ):
        raise ValueError('quantization_ratio must be finite in (0,1]')
    if (
        not isinstance(X, np.ndarray)
        or X.dtype not in (np.dtype('float32'), np.dtype('float64'))
        or X.ndim != 3
        or not 0 <= X.shape[0] <= MAX_TRACKS
        or not 0 <= X.shape[1] <= MAX_FRAMES
        or X.shape[2] not in (2, 3)
    ):
        raise ValueError('Expected bounded float32/float64 (<=128 tracks,<=4096frames,2or3)')
    if (
        not isinstance(times, np.ndarray)
        or times.dtype != np.float64
        or times.shape != (X.shape[1],)
        or not np.all(np.isfinite(times))
        or not np.all(times[1:] > times[:-1])
    ):
        raise ValueError('Expected exact finite strictly increasing float64 clock')
    if not isinstance(valid, np.ndarray) or valid.dtype != bool or valid.shape != X.shape[:2]:
        raise ValueError('Expected exact original boolean visibility mask')
    if (
        isinstance(epsilon, (bool, np.bool_))
        or not isinstance(epsilon, (int, float, np.integer, np.floating))
        or not math.isfinite(float(epsilon))
        or epsilon <= 0
    ):
        raise ValueError('epsilon must be finite and positive')
    epsilon = float(epsilon)
    n, frames, dimensions = X.shape
    # Python run tuples are capped before collecting more thanMAX_RUNS entries.
    identities = []
    visible = 0
    intervals = 0
    sample_work = 0
    largest = 1
    for track in range(n):
        row = valid[track]
        start = None
        for frame in range(frames + 1):
            observed = frame < frames and bool(row[frame])
            if observed and start is None:
                start = frame
            elif not observed and start is not None:
                length = frame - start
                if length > MAX_RUN_SAMPLES:
                    raise ValueError('Visible runs must have at most64 original samples')
                if len(identities) >= MAX_RUNS:
                    raise ValueError('Visible run count exceeds256')
                identities.append((track, start, frame))
                visible += length
                largest = max(largest, length)
                intervals += length * (length - 1) // 2
                sample_work += 8 * (
                    length * (length - 1) * (length + 1) // 6 + length * (length - 1) // 2
                )
                start = None
        check()
    if intervals > max_candidate_evaluations or sample_work > max_sample_evaluations:
        raise ValueError('Temporal path interval/sample work exceeds explicit cap')
    # Worst case uses64-bit controls,3 handles/span and allK retained paths.
    # Retained path/array objects: <=256*16 paths with conservative 2KiB overhead.
    retained = k_paths * (visible * dimensions * 3 * 8 + visible * 5 + len(identities) * 2048)
    assembled = visible * (dimensions * 3 * 8 + 32) + len(identities) * 256
    arc_table = largest * largest * (3 * dimensions * 8 + 1)
    dp_and_hash_headroom = largest * k_paths * 256 + (2 << 20)
    need = (
        retained
        + assembled * 4
        + arc_table * 2
        + dp_and_hash_headroom
        + frames * dimensions * 128
        + len(identities) * 256
    )
    if need > max_work_bytes:
        raise MemoryError('Temporal path catalogue/output workspace exceeds budget')
    q = epsilon * float(quantization_ratio) / math.sqrt(dimensions)
    if q == 0 or not math.isfinite(q):
        raise ValueError('Unrepresentable path quantization step; retain another baseline')
    origin = (
        X[identities[0][0], identities[0][1]].astype(np.float64)
        if identities
        else np.zeros(dimensions, np.float64)
    )
    maximum = 0.0
    for track, start, stop in identities:
        check()
        block = X[track, start:stop]
        if not np.all(np.isfinite(block)):
            raise ValueError('Observed source positions must be finite')
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            scaled = (block.astype(np.float64) - origin) / q
        if not np.all(np.isfinite(scaled)):
            raise ValueError('Unrepresentable quantized coordinates; retain another baseline')
        if scaled.size:
            maximum = max(maximum, float(np.max(np.abs(scaled))))
    if maximum > 2**62:
        raise ValueError('Quantized path coordinates exceed native int64 range')
    dtype = np.dtype('int32') if maximum < 2**28 else np.dtype('int64')
    qmax = int(np.iinfo(dtype).max) if dtype.itemsize == 4 else 2**62
    runs = []
    for track, start, stop in identities:
        check()
        block = np.ascontiguousarray(X[track, start:stop], np.float64)
        endpoints = np.rint((block - origin) / q).astype(np.int64)
        canonical = (endpoints.astype(np.float64) * q + origin).astype(X.dtype)
        errors = np.linalg.norm(canonical.astype(np.float64) - block, axis=1)
        if not np.all(np.isfinite(errors)) or np.any(errors > epsilon):
            raise ValueError('Canonical path endpoint rounding exceeds epsilon')
        if stop - start == 1:
            paths = (
                TemporalPath(
                    _readonly(np.empty(0, np.int32)),
                    _readonly(np.empty(0, np.uint8)),
                    _readonly(np.empty((0, dimensions), dtype)),
                    0,
                ),
            )
        else:
            degrees, handles = _admitted_arcs(
                block,
                np.ascontiguousarray(times[start:stop]),
                endpoints,
                origin,
                q,
                qmax,
                X.dtype == np.float32,
                epsilon,
                mixed,
            )
            states = _k_best(degrees, dimensions, dtype.itemsize, k_paths, check)
            paths = _path_objects(states, degrees, handles, start, dtype)
        runs.append(RunPaths(track, start, stop, _readonly(endpoints[0].astype(dtype)), paths))
        check()
    evidence = dict(
        schema=1,
        scope='bounded per-visible-run K-best additive paths; no entropy-global optimum',
        max_run_samples=MAX_RUN_SAMPLES,
        visible_runs=len(runs),
        visible_samples=visible,
        k_paths=k_paths,
        mixed=mixed,
        interval_evaluations=intervals,
        conservative_fit_error_sample_visits=sample_work,
        workspace_bound_bytes=need,
        max_work_bytes=max_work_bytes,
        wall_seconds=wall_seconds,
        elapsed_seconds=time.monotonic() - began,
        paths_per_run=[len(run.paths) for run in runs],
        additive_bytes_per_run=[[path.additive_bytes for path in run.paths] for run in runs],
    )
    return PathCatalogue(tuple(X.shape), q, _readonly(origin), dtype, tuple(runs), evidence)
