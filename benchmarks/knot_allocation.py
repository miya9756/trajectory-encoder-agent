"""Small same-grammar temporal knot-allocation diagnostic, not a full mesh codec.

All profiles use native temporal quantization, candidate fitting/admission and
source-free decoding. Uniform searches each integer grid width per track without
calling DP. Byte DP is optimal only for additive pre-entropy records in this
fixed quantized candidate grammar; Zstd size is reported separately.
"""

from __future__ import annotations
from dataclasses import dataclass
import json
import math
import time

PROFILES = (
    "uniform-linear",
    "greedy-linear",
    "dp-linear",
    "uniform-mixed",
    "greedy-mixed",
    "dp-mixed",
    "dp-count",
)
DEFAULT_WORK_BYTES = 64 << 20
MAX_PACKET_BYTES = 1 << 20
QUANTIZATION_RATIO = 0.5
PAYLOAD_NAMES = ("ends", "degrees", "controls", "run_segments", "run_controls")


@dataclass(frozen=True)
class PilotRecord:
    positions: object
    times: object
    track_ids: object
    metadata: dict

    @property
    def original_track_ids(self):
        return self.track_ids


class _Budget:
    def __init__(self, seconds):
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds)
            or not 0 < seconds <= 90
        ):
            raise ValueError("Pilot wall_seconds must be finite in (0,90]")
        self.started = time.monotonic()
        self.deadline = self.started + seconds
        self.start_cpu = time.process_time()

    def check(self):
        if time.monotonic() >= self.deadline or time.process_time() - self.start_cpu >= 90:
            raise TimeoutError("Knot-allocation pilot CPU/wall budget exhausted")


def _shape(shape):
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 3
        or any(type(v) is not int for v in shape)
        or not 1 <= shape[0] <= 8
        or not 1 <= shape[1] <= 64
        or shape[2] != 3
    ):
        raise ValueError("Pilot requires 1..8 tracks, 1..64 frames and three coordinates")
    return tuple(shape)


def _work(value, shape):
    if type(value) is not int or not 1 << 20 <= value <= DEFAULT_WORK_BYTES:
        raise ValueError("Pilot max_work_bytes must be an integer from 1 to 64 MiB")
    n, t, d = shape
    # Conservative array workspace, excluding interpreter/JIT caches and caller
    # input, which the outer worker's separate address-space limit bounds.
    estimate = (4 << 20) + n * t * d * 256 + t * t * 64
    if estimate > value:
        raise MemoryError("Knot-allocation pilot array workspace exceeds budget")
    return value


def _inputs(X, times, original_track_ids, epsilon, max_work_bytes):
    import numpy as np

    if not isinstance(X, np.ndarray) or X.dtype != np.float32 or X.ndim != 3:
        raise ValueError("Pilot source positions must be a float32 ndarray")
    shape = _shape(list(X.shape))
    _work(max_work_bytes, shape)
    if not np.all(np.isfinite(X)):
        raise ValueError("Every pilot source position must be finite")
    clock = np.asarray(times)
    if (
        clock.dtype != np.float64
        or clock.shape != (shape[1],)
        or not np.all(np.isfinite(clock))
        or not np.all(np.diff(clock) > 0)
    ):
        raise ValueError("Pilot needs exact finite, strictly increasing float64 timestamps")
    ids = np.asarray(original_track_ids)
    if (
        ids.shape != (shape[0],)
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids > 2**32 - 1)
        or len(np.unique(ids)) != shape[0]
    ):
        raise ValueError("Pilot needs distinct original track IDs in the uint32 domain")
    if (
        isinstance(epsilon, (bool, np.bool_))
        or not isinstance(epsilon, (int, float, np.number))
        or not math.isfinite(float(epsilon))
        or epsilon <= 0
    ):
        raise ValueError("Pilot epsilon must be finite and positive")
    return np.ascontiguousarray(clock, dtype="<f8"), np.ascontiguousarray(ids, dtype="<u4")


def _quantization(X, epsilon):
    """Native temporal.encode setup, shared by every allocation policy."""
    import numpy as np

    q = float(epsilon) * QUANTIZATION_RATIO / math.sqrt(X.shape[2])
    if q == 0 or not math.isfinite(q):
        raise ValueError("Pilot quantization step is unrepresentable; no raw fallback")
    origin = X[0, 0].astype(np.float64)
    x64 = np.ascontiguousarray(X, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scaled = (x64 - origin) / q
    if not np.all(np.isfinite(scaled)) or float(np.max(np.abs(scaled))) > 2**62:
        raise ValueError("Pilot quantized source exceeds native int64 range; no raw fallback")
    maximum = float(np.max(np.abs(scaled)))
    integer_dtype = np.dtype("int32") if maximum < 2**28 else np.dtype("int64")
    qmax = np.iinfo(integer_dtype).max if integer_dtype.itemsize == 4 else 2**62
    endpoints = np.rint(scaled).astype(np.int64)
    canonical = (endpoints.astype(np.float64) * q + origin).astype(np.float32)
    errors = np.linalg.norm(canonical.astype(np.float64) - x64, axis=2)
    if not np.all(np.isfinite(errors)) or np.any(errors > epsilon):
        raise ValueError("Pilot canonical endpoint rounding exceeds epsilon; no raw fallback")
    return x64, endpoints, origin, q, int(qmax), integer_dtype


def _uniform(X, times, epsilon, mixed, setup, budget):
    """Best feasible integer step per track; all arcs use native admission."""
    import numpy as np
    from trajectory_codec.native import temporal

    x64, endpoints, origin, q, qmax, dtype = setup
    n, frames, dimensions = X.shape
    ends = []
    degrees = []
    controls = []
    rs = [0]
    rc = [0]
    widths = []
    for track in range(n):
        best_key = None
        best_segments = None
        chosen_width = 0
        for step in range(1, max(2, frames)):
            budget.check()
            segments = []
            cost = 0
            feasible = True
            temporary = np.zeros((4, dimensions), np.int64)
            candidate = np.zeros((4, dimensions), np.int64)
            for a in range(0, frames - 1, step):
                b = min(a + step, frames - 1)
                degree = temporal.kernels._best_candidate(
                    x64[track],
                    times,
                    endpoints[track],
                    origin,
                    q,
                    qmax,
                    True,
                    epsilon,
                    a,
                    b,
                    mixed,
                    temporary,
                    candidate,
                )
                if degree < 0:
                    feasible = False
                    break
                cost += 5 + int(degree) * dimensions * dtype.itemsize
                segments.append((b, int(degree), candidate[1 : degree + 1].copy()))
            key = (cost, len(segments), step)
            if feasible and (best_key is None or key < best_key):
                best_key = key
                best_segments = segments
                chosen_width = step
        if best_segments is None:
            raise ValueError("No feasible uniform quantized partition")
        controls.append(endpoints[track, 0].copy())
        for end, degree, handles in best_segments:
            ends.append(end)
            degrees.append(degree)
            controls.extend(handles)
        rs.append(len(ends))
        rc.append(len(controls))
        widths.append(chosen_width)
    arrays = dict(
        ends=np.asarray(ends, np.int32),
        degrees=np.asarray(degrees, np.uint8),
        controls=np.asarray(controls, dtype=dtype).reshape(-1, dimensions),
        run_segments=np.asarray(rs, np.int64),
        run_controls=np.asarray(rc, np.int64),
    )
    return arrays, widths


def _metadata(shape, origin, q, profile):
    # Method names, chosen grid widths, fitting limits and objectives are encoder
    # provenance only. Explicit ends/controls make them unnecessary to decoding.
    return dict(
        v=1,
        shape=list(shape),
        origin=origin.tolist(),
        q=q,
        format="polynomial-runs",
        algorithm_id=PROFILES.index(profile) + 1,
    )


def _raw_limit(shape):
    n, t, d = shape
    return n * (t - 1) * 5 + n * (3 * (t - 1) + 1) * d * 8 + 2 * (n + 1) * 8 + t * 8 + n * 4


def _unpack(blob, max_work_bytes):
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.mesh import mesh_archive

    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_PACKET_BYTES:
        raise ValueError("Expected a bounded complete knot-allocation packet")
    info, descriptors = mesh_archive._layout(blob)
    _, header_size, _ = container.PREFIX.unpack_from(blob)
    header = json.loads(blob[container.PREFIX.size : container.PREFIX.size + header_size])
    m = info["metadata"]
    if (
        header.get("compression") != "zstd"
        or not isinstance(m, dict)
        or set(m) != {"v", "shape", "origin", "q", "format", "algorithm_id"}
        or type(m.get("v")) is not int
        or m["v"] != 1
        or m.get("format") != "polynomial-runs"
        or type(m.get("algorithm_id")) is not int
        or not 1 <= m["algorithm_id"] <= len(PROFILES)
    ):
        raise ValueError("Malformed same-grammar pilot decoder metadata")
    shape = _shape(m.get("shape"))
    _work(max_work_bytes, shape)
    n, t, d = shape
    if (
        isinstance(m["q"], bool)
        or not isinstance(m["q"], (int, float))
        or not math.isfinite(m["q"])
        or m["q"] <= 0
        or not isinstance(m["origin"], list)
        or len(m["origin"]) != d
        or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in m["origin"]
        )
    ):
        raise ValueError("Malformed pilot quantization metadata")
    if set(descriptors) != {*PAYLOAD_NAMES, "times", "track_ids"}:
        raise ValueError("Pilot array names changed source/decoder identity")
    for name, wanted in (
        ("times", ((t,), np.dtype("<f8"), t * 8)),
        ("track_ids", ((n,), np.dtype("<u4"), n * 4)),
        ("run_segments", ((n + 1,), np.dtype("<i8"), (n + 1) * 8)),
        ("run_controls", ((n + 1,), np.dtype("<i8"), (n + 1) * 8)),
    ):
        if descriptors[name] != wanted:
            raise ValueError("Malformed pilot exact identities/run-offset descriptors")
    es, ed, eb = descriptors["ends"]
    ds, dd, db = descriptors["degrees"]
    cs, cd, cb = descriptors["controls"]
    if (
        len(es) != 1
        or not 0 <= es[0] <= n * (t - 1)
        or ed != np.dtype("<i4")
        or ds != es
        or dd != np.dtype("u1")
        or len(cs) != 2
        or cs[1] != d
        or not n <= cs[0] <= n * (3 * (t - 1) + 1)
        or cd not in (np.dtype("<i4"), np.dtype("<i8"))
    ):
        raise ValueError("Malformed pilot segment/control descriptors")
    if info["uncompressed_payload_bytes"] > _raw_limit(shape):
        raise MemoryError("Pilot pre-entropy payload exceeds grammar bound")
    arrays, m = container.unpack(blob, max_bytes=_raw_limit(shape))
    clock, ids = arrays["times"], arrays["track_ids"]
    if not np.all(np.isfinite(clock)) or not np.all(np.diff(clock) > 0) or len(np.unique(ids)) != n:
        raise ValueError("Malformed exact pilot timestamps/track IDs")
    if m["algorithm_id"] <= 3 and np.any(arrays["degrees"] > 1):
        raise ValueError("Linear pilot profile contains nonlinear controls")
    return arrays, m


def decode_archive(blob, *, max_work_bytes=DEFAULT_WORK_BYTES):
    """Decode complete packet only, preserving original window times/track IDs."""
    import numpy as np
    from trajectory_codec.native import temporal

    arrays, metadata = _unpack(blob, max_work_bytes)
    valid = np.ones(tuple(metadata["shape"][:2]), bool)
    payload = {name: arrays[name] for name in PAYLOAD_NAMES}
    positions = temporal.decode(
        payload, metadata, arrays["times"], valid, threads=1, max_work_bytes=max_work_bytes
    ).astype(np.float32)
    if not np.all(np.isfinite(positions)):
        raise ValueError("Pilot decoded nonfinite float32 positions")
    return PilotRecord(positions, arrays["times"].copy(), arrays["track_ids"].copy(), metadata)


def encode_candidate(
    X,
    times,
    original_track_ids,
    epsilon,
    *,
    profile,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
):
    """Fit, frame once with common Zstd3, freshly decode, and audit every sample."""
    import numpy as np
    from trajectory_codec import api, container
    from trajectory_codec.native import temporal

    budget = _Budget(wall_seconds)
    clock, ids = _inputs(X, times, original_track_ids, epsilon, max_work_bytes)
    if not isinstance(profile, str) or profile not in PROFILES:
        raise ValueError("Unknown frozen knot-allocation profile")
    epsilon = float(epsilon)
    setup = _quantization(X, epsilon)
    temporal._threads(1)
    if profile.startswith("uniform-"):
        arrays, widths = _uniform(X, clock, epsilon, profile == "uniform-mixed", setup, budget)
    else:
        widths = None
        arrays, details = temporal.encode(
            X,
            clock,
            np.ones(X.shape[:2], bool),
            epsilon,
            method=profile,
            max_span=64,
            max_run_samples=64,
            threads=1,
            chunk_tracks=8,
            quantization_ratio=QUANTIZATION_RATIO,
            max_work_bytes=max_work_bytes,
            max_candidate_evaluations=16128,
            max_sample_evaluations=365568,
        )
        if (
            details.get("format") != "polynomial-runs"
            or details.get("q") != setup[3]
            or details.get("origin") != setup[2].tolist()
            or arrays["controls"].dtype != setup[5]
        ):
            raise ValueError("Native temporal profile left the shared quantized pilot grammar")
    budget.check()
    metadata = _metadata(X.shape, setup[2], setup[3], profile)
    payload_bytes = sum(a.nbytes for a in arrays.values())
    arrays.update(times=clock, track_ids=ids)
    preentropy_bytes = sum(a.nbytes for a in arrays.values())
    blob = container.pack(arrays, metadata, compression="zstd", level=3)
    if len(blob) > MAX_PACKET_BYTES:
        raise MemoryError("Knot-allocation packet exceeds byte cap")
    encode_seconds = time.monotonic() - budget.started
    started = time.monotonic()
    restored = decode_archive(blob, max_work_bytes=max_work_bytes)
    decode_seconds = time.monotonic() - started
    started = time.monotonic()
    if (
        not np.array_equal(restored.times, clock)
        or not np.array_equal(restored.track_ids, ids)
        or restored.positions.shape != X.shape
        or restored.positions.dtype != np.float32
    ):
        raise ValueError("Knot-allocation packet changed original source identities")
    quality = api.audit(X, restored.positions, np.ones(X.shape[:2], bool), epsilon)
    if not quality["passed"]:
        raise ValueError(
            f"Knot-allocation fresh Euclidean error {quality['max_error']} exceeds epsilon {epsilon}"
        )
    budget.check()
    audit_seconds = time.monotonic() - started
    segments = len(arrays["ends"])
    controls = len(arrays["controls"])
    arc_bytes = 5 * segments + (controls - len(X)) * 3 * arrays["controls"].dtype.itemsize
    info = container.packet_info(blob)
    metrics = dict(
        method="native same-grammar temporal allocation pilot",
        profile=profile,
        algorithm_id=metadata["algorithm_id"],
        complete_bytes=len(blob),
        preentropy_bytes=int(preentropy_bytes),
        temporal_payload_bytes=int(payload_bytes),
        additive_arc_bytes=int(arc_bytes),
        segment_payload_bytes=int(5 * segments + arrays["controls"].nbytes),
        segments=int(segments),
        stored_control_vectors=int(controls),
        dense_position_vectors=int(X.shape[0] * X.shape[1]),
        degree_histogram={str(i): int(np.count_nonzero(arrays["degrees"] == i)) for i in range(4)},
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        visible_samples=int(X.shape[0] * X.shape[1]),
        raw_coordinate_bytes=int(X.nbytes),
        exact_identity_bytes=int(clock.nbytes + ids.nbytes),
        full_coverage=True,
        audit_passed=True,
        epsilon=epsilon,
        max_error=quality["max_error"],
        rms_error=quality["rms_error"],
        encode_seconds=encode_seconds,
        decode_seconds=decode_seconds,
        audit_seconds=audit_seconds,
        elapsed_seconds=time.monotonic() - budget.started,
        cpu_seconds=time.process_time() - budget.start_cpu,
        header_bytes=info["header_bytes"],
        compressed_payload_bytes=info["payload_bytes"],
        options=dict(
            quantization_ratio=QUANTIZATION_RATIO,
            storage_layout="absolute",
            compression="zstd",
            level=3,
            threads=1,
        ),
        chosen_uniform_steps=widths,
        raw_fallback=False,
        error_scope="all selected original float32 tracks at every original timestamp in the window",
        count_scope="polynomial control vectors including shared initial endpoints and interior handles; not original position knots",
        objective="span-count-then-preentropy-bytes"
        if profile == "dp-count"
        else "preentropy-bytes"
        if profile.startswith(("dp-", "uniform-"))
        else "farthest-feasible-greedy",
        optimality_scope="all intervals in the shared fixed quantized candidate grammar; no post-Zstd optimality claim"
        if profile.startswith("dp-")
        else None,
    )
    return blob, metrics
