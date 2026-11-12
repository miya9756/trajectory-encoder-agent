"""Time-aware, error-bounded polynomial trajectory codecs.

``dp-mixed`` minimizes the actual additive, *pre-entropy* payload cost in a
finite candidate family.  A span stores an int32 end index, a uint8 degree,
and ``degree`` quantized D-vectors.  The initial point is stored once per valid
run.  Entropy coding is deliberately left to the common container.

The guarantee is Euclidean position error at original sample times, after
casting the decoder output to the source dtype.  No geometric reparameterizing
or bridging of visibility gaps is performed.
"""

from __future__ import annotations

import math
import numpy as np

from trajectory_codec.native import _temporal_kernels as kernels

METHODS = {
    "dp-linear": 0,
    "dp-mixed": 1,
    "dp-count": 2,
    "greedy-linear": 3,
    "greedy-mixed": 4,
    "rdp-linear": 5,
    "split-cubic": 6,
}


def _input(X, times, valid, epsilon):
    X = np.asarray(X)
    times = np.asarray(times, dtype=np.float64)
    valid = np.asarray(valid)
    if X.ndim != 3 or not 1 <= X.shape[2] <= 16:
        raise ValueError("positions must have shape (tracks, frames, dimensions), 1 <= D <= 16")
    if X.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("positions must have dtype float32 or float64")
    if times.shape != (X.shape[1],) or not np.all(np.isfinite(times)):
        raise ValueError("times must contain one finite timestamp per frame")
    if len(times) > 1 and not np.all(np.diff(times) > 0):
        raise ValueError("timestamps must be strictly increasing")
    if valid.shape != X.shape[:2] or valid.dtype != np.bool_:
        raise ValueError("valid must be a boolean (tracks, frames) mask")
    if not math.isfinite(float(epsilon)) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if X.shape[1] > np.iinfo(np.int32).max:
        raise ValueError("the temporal format uses int32 frame indices")
    return X, times, valid


def _validate_finite_tiles(X, valid):
    # Called after resource checks.  Never gather the entire source merely to
    # validate its finite-coordinate contract.
    for track in range(0, X.shape[0], 64):
        for frame in range(0, X.shape[1], 256):
            block = X[track : track + 64, frame : frame + 256]
            mask = valid[track : track + 64, frame : frame + 256]
            if not np.all(np.isfinite(block[mask])):
                raise ValueError("valid positions must be finite")


def _runs(valid):
    """Return valid run identities without one Python operation per sample."""
    pad = np.pad(valid, ((0, 0), (1, 1)), constant_values=False)
    track, start = np.nonzero(pad[:, 1:-1] & ~pad[:, :-2])
    stop_track, stop = np.nonzero(pad[:, 1:-1] & ~pad[:, 2:])
    if not np.array_equal(track, stop_track):
        raise ValueError("inconsistent valid runs")
    return track.astype(np.int64), start.astype(np.int64), (stop + 1).astype(np.int64)


def _threads(threads):
    if not isinstance(threads, (int, np.integer)) or not 1 <= threads <= 8:
        raise ValueError("threads must be an integer in [1, 8]")
    if kernels.NUMBA_AVAILABLE:
        import numba

        if threads > numba.config.NUMBA_NUM_THREADS:
            raise ValueError(
                f"threads exceeds Numba's configured maximum {numba.config.NUMBA_NUM_THREADS}"
            )
        numba.set_num_threads(int(threads))
    elif threads != 1:
        raise ValueError("multiple threads require Numba")


def _raw_fallback(X, valid, reason):
    return {"raw_coordinates": np.ascontiguousarray(X[valid])}, {
        "v": 1,
        "shape": list(X.shape),
        "format": "raw-fallback",
        "reason": reason,
    }


def encode(
    X,
    times,
    valid,
    epsilon,
    method="dp-mixed",
    *,
    max_span=64,
    threads=1,
    chunk_tracks=4096,
    quantization_ratio=0.5,
    max_work_bytes=256 * 1024**2,
    max_candidate_evaluations=20_000_000,
    max_sample_evaluations=1_000_000_000,
    max_run_samples=4096,
    **options,
):
    """Encode independent valid runs using quantized polynomial spans.

    The candidate family includes every interval up to ``max_span`` steps,
    geometrically doubled longer lengths, and every interval ending at a run's
    last sample.  All intervals are tested for runs of at most 64 samples.
    Greedy methods use exactly that family.  Recursive split methods have their
    own worst-error-splitting family and carry no DP optimality claim.

    Defaults cap threads at eight, chunks at 4096 tracks, run length at 4096
    samples, candidate work at 20 million and candidate/sample work at one
    billion.  ``max_work_bytes`` bounds conservative array workspace including
    two copies of the worst-case output, but excludes the caller-owned input,
    interpreter/JIT runtime, and compiled-code caches.  Oversize calls raise a
    resource error; use outer batches for an arbitrarily large collection.
    """
    if options:
        raise TypeError("unknown temporal options: " + ", ".join(sorted(options)))
    X, times, valid = _input(X, times, valid, epsilon)
    if method not in METHODS:
        raise ValueError(f"unknown temporal method {method!r}; choose {', '.join(METHODS)}")
    if not isinstance(max_span, (int, np.integer)) or max_span < 1:
        raise ValueError("max_span must be a positive integer")
    if not isinstance(chunk_tracks, (int, np.integer)) or not 1 <= chunk_tracks <= 4096:
        raise ValueError("chunk_tracks must be an integer in [1, 4096]")
    if not 0 < quantization_ratio <= 1:
        raise ValueError("quantization_ratio must be in (0, 1]")
    _threads(threads)
    tracks, frames, dimensions = X.shape
    limits = (max_work_bytes, max_candidate_evaluations, max_sample_evaluations, max_run_samples)
    if any(not isinstance(v, (int, np.integer)) or v <= 0 for v in limits):
        raise ValueError("resource limits must be positive integers")
    if frames > max_run_samples:
        raise ValueError(
            "frame count exceeds max_run_samples; use temporal blocks with an explicit boundary policy"
        )
    if frames <= 64:
        candidates = frames * max(0, frames - 1) // 2
        samples = frames * max(0, frames - 1) * (frames + 1) // 6 + candidates
    else:
        steps = min(frames, max_span)
        long_steps = max(0, int(math.ceil(math.log2(max(1, frames / max_span)))))
        candidates = frames * (steps + long_steps + 1)
        samples = frames * steps * (steps + 1) // 2 + 3 * frames * frames
    if tracks * candidates > max_candidate_evaluations or tracks * samples > max_sample_evaluations:
        raise ValueError(
            "candidate/sample work exceeds resource limits; use fewer tracks per outer batch"
        )
    # int64 temporary controls dominate output storage even when serialized as
    # int32.  The extra copy covers concatenation/casting and input-mask gathers.
    output_bound = tracks * (frames * (5 + 3 * dimensions * 8 + 16) + dimensions * 8) + 16
    per_track_bytes = max(1, frames * (96 * dimensions + 128))
    thread_workspace = threads * frames * (40 * dimensions + 64)
    remaining = int(max_work_bytes) - 2 * output_bound - thread_workspace - 1024**2
    if remaining < per_track_bytes and tracks:
        raise ValueError(
            "temporal array workspace exceeds max_work_bytes; use fewer tracks per outer batch"
        )
    chunk_tracks = min(int(chunk_tracks), max(1, remaining // per_track_bytes))
    _validate_finite_tiles(X, valid)
    q = float(epsilon) * float(quantization_ratio) / math.sqrt(dimensions)
    if q == 0 or not math.isfinite(q):
        return _raw_fallback(X, valid, "unrepresentable-quantization-step")
    if np.any(valid):
        first = int(np.argmax(valid))
        origin = X[first // frames, first % frames].astype(np.float64)
    else:
        origin = np.zeros(dimensions, np.float64)
    maximum = 0.0
    for start in range(0, tracks, chunk_tracks):
        block = X[start : start + chunk_tracks]
        mask = valid[start : start + chunk_tracks]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            scaled = (block[mask].astype(np.float64) - origin) / q
        if not np.all(np.isfinite(scaled)):
            return _raw_fallback(X, valid, "unrepresentable-quantized-coordinate")
        if scaled.size:
            maximum = max(maximum, float(np.max(np.abs(scaled))))
    if maximum > 2**62:
        return _raw_fallback(X, valid, "quantized-coordinate-exceeds-int64")
    # Headroom permits LS handles to extend beyond the source range.
    integer_dtype = np.dtype("int32") if maximum < 2**28 else np.dtype("int64")
    qmax = np.iinfo(integer_dtype).max if integer_dtype.itemsize == 4 else 2**62
    output_ends = []
    output_degrees = []
    output_controls = []
    run_segments = [np.zeros(1, np.int64)]
    run_controls = [np.zeros(1, np.int64)]
    total_segments = 0
    total_controls = 0
    for start in range(0, tracks, chunk_tracks):
        block = np.ascontiguousarray(X[start : start + chunk_tracks], dtype=np.float64)
        mask = np.ascontiguousarray(valid[start : start + chunk_tracks])
        clean = np.where(mask[..., None], block, origin)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            endpoints = np.rint((clean - origin) / q).astype(np.int64)
            canonical = (endpoints.astype(np.float64) * q + origin).astype(X.dtype)
            errors = np.linalg.norm(canonical.astype(np.float64) - block, axis=2)
        if np.any(errors[mask] > epsilon) or not np.all(np.isfinite(errors[mask])):
            return _raw_fallback(X, valid, "canonical-endpoint-rounding-exceeds-budget")
        result = kernels.encode_chunk(
            block,
            times,
            mask,
            endpoints,
            origin,
            q,
            qmax,
            X.dtype == np.float32,
            float(epsilon),
            METHODS[method],
            int(max_span),
            integer_dtype.itemsize,
        )
        (ends, degrees, controls, rs, rc, nr, ns, nc, failures) = result
        if np.any(failures):
            return _raw_fallback(X, valid, "no-admissible-quantized-partition")
        pe, pd, pc, prs, prc = kernels.pack_chunk(ends, degrees, controls, rs, rc, nr, ns, nc)
        output_ends.append(pe)
        output_degrees.append(pd)
        output_controls.append(pc)
        run_segments.append(prs + total_segments)
        run_controls.append(prc + total_controls)
        total_segments += len(pe)
        total_controls += len(pc)
    arrays = {
        "ends": np.concatenate(output_ends) if output_ends else np.empty(0, np.int32),
        "degrees": np.concatenate(output_degrees) if output_degrees else np.empty(0, np.uint8),
        "controls": (
            np.concatenate(output_controls).astype(integer_dtype)
            if output_controls
            else np.empty((0, dimensions), integer_dtype)
        ),
        "run_segments": np.concatenate(run_segments),
        "run_controls": np.concatenate(run_controls),
    }
    details = {
        "v": 1,
        "shape": [tracks, frames, dimensions],
        "q": q,
        "origin": origin.tolist(),
        "method": method,
        "max_span": int(max_span),
        "format": "polynomial-runs",
        "objective": "span-count"
        if method == "dp-count"
        else "pre-entropy-bytes"
        if method.startswith("dp-")
        else "greedy-or-split",
    }
    return arrays, details


def _decode_validate(arrays, details, times, valid):
    if details.get("v") != 1:
        raise ValueError("unsupported temporal format version")
    shape = details.get("shape")
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 3
        or any(not isinstance(v, (int, np.integer)) or v < 0 for v in shape)
        or not 1 <= shape[2] <= 16
    ):
        raise ValueError("invalid temporal dimensions")
    shape = tuple(shape)
    times = np.asarray(times, dtype=np.float64)
    valid = np.asarray(valid)
    if valid.dtype != np.bool_ or valid.shape != shape[:2]:
        raise ValueError("invalid temporal visibility mask")
    if times.shape != (shape[1],) or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("invalid temporal timestamps")
    return shape, times, valid


def decode(arrays, details, times, valid, *, max_work_bytes=256 * 1024**2, threads=1):
    """Decode from payload/time/mask with a conservative array-allocation cap.

    Existing payload/input arrays and interpreter/JIT caches are excluded.
    """
    if 'storage_layout' in details:
        from trajectory_codec.native import temporal_layout

        arrays, details = temporal_layout.restore(arrays, details, valid, max_work_bytes)
    shape, times, valid = _decode_validate(arrays, details, times, valid)
    _threads(threads)
    if not isinstance(max_work_bytes, (int, np.integer)) or max_work_bytes <= 0:
        raise ValueError("max_work_bytes must be a positive integer")
    result_bytes = math.prod(shape) * 8
    mask_workspace = math.prod(shape[:2]) * 80 + shape[0] * 16
    if 2 * result_bytes + mask_workspace + 1024**2 > max_work_bytes:
        raise ValueError(
            "temporal decode array workspace exceeds max_work_bytes; decode smaller outer batches"
        )
    if details.get("format") == "raw-fallback":
        coordinates = np.asarray(arrays.get("raw_coordinates"))
        if (
            coordinates.shape != (int(np.count_nonzero(valid)), shape[2])
            or coordinates.dtype.kind != "f"
        ):
            raise ValueError("invalid raw fallback payload")
        if not np.all(np.isfinite(coordinates)):
            raise ValueError("nonfinite raw fallback coordinates")
        result = np.full(shape, np.nan, np.float64)
        result[valid] = coordinates
        return result
    if details.get("format") != "polynomial-runs":
        raise ValueError("unknown temporal payload format")
    q = details.get("q")
    origin = np.asarray(details.get("origin"), dtype=np.float64)
    if not isinstance(q, (float, int)) or not math.isfinite(q) or q <= 0:
        raise ValueError("invalid temporal quantization step")
    if origin.shape != (shape[2],) or not np.all(np.isfinite(origin)):
        raise ValueError("invalid temporal coordinate origin")
    names = ("ends", "degrees", "controls", "run_segments", "run_controls")
    if any(name not in arrays for name in names):
        raise ValueError("missing temporal payload array")
    ends, degrees, controls, rs, rc = (np.asarray(arrays[name]) for name in names)
    if (
        ends.ndim != 1
        or ends.dtype != np.dtype("int32")
        or degrees.shape != ends.shape
        or degrees.dtype != np.dtype("uint8")
        or np.any(degrees > 3)
    ):
        raise ValueError("invalid temporal segment array")
    if (
        controls.ndim != 2
        or controls.shape[1] != shape[2]
        or controls.dtype not in (np.dtype("int32"), np.dtype("int64"))
    ):
        raise ValueError("invalid temporal controls")
    track, starts, stops = _runs(valid)
    runs = len(track)
    if (
        rs.shape != (runs + 1,)
        or rc.shape != (runs + 1,)
        or rs.dtype != np.dtype("int64")
        or rc.dtype != np.dtype("int64")
        or rs[0] != 0
        or rc[0] != 0
        or rs[-1] != len(ends)
        or rc[-1] != len(controls)
        or np.any(rs < 0)
        or np.any(rs > len(ends))
        or np.any(rc < 0)
        or np.any(rc > len(controls))
        or np.any(np.diff(rs) < 0)
        or np.any(np.diff(rc) < 1)
    ):
        raise ValueError("invalid temporal run offsets")
    if np.any(kernels.valid_run_arrays(ends, degrees, rs, rc, starts, stops)):
        raise ValueError("temporal segment/control records do not partition valid runs")
    result = kernels.decode_runs(
        ends,
        degrees,
        controls.astype(np.int64, copy=False),
        rs,
        rc,
        track,
        starts,
        stops,
        times,
        origin,
        float(q),
        *shape,
    )
    if not np.all(np.isfinite(result[valid])):
        raise ValueError("nonfinite reconstructed temporal coordinates")
    return result
