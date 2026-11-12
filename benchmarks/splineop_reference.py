"""Bounded SplineOP author-code knot pilot and source-free C1 transport.

This is a finite catalogue of genuine penalized-SSE author fits, subsequently
filtered by our all-sample Euclidean bound. It is neither a hard-error SPOP
solver nor an exact functional-state implementation. Author routines are kept
outside this project and pinned in the study manifest. The decoder needs only
knot heights, sample indices and one initial velocity, never the observations.
"""

from __future__ import annotations
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import time

from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime, sha

AUTHOR_COMMIT = "45f91dec5b2b98e16b2c2974a45fac7365d7a0e6"
PROFILES = ("observed", "jitter5")
BETA_MULTIPLIERS = (0.0, 0.01, 0.1, 1.0, 10.0, 100.0)
SPEED_WINDOWS = (3, 8, 16, 32, 64)
DEFAULT_WORK_BYTES = 64 << 20
MAX_PACKET_BYTES = 1 << 20
MAX_OUTPUT_BYTES = 64 << 10
PAYLOAD_NAMES = ("ends", "values", "initial_velocity", "track_segments")
RUNTIME = ReferenceRuntime(
    ReferencePolicy(
        label="SplineOP knot pilot",
        child_address_space_bytes=768 << 20,
        max_stream_bytes=1 << 20,
        max_transient_bytes=8 << 20,
        max_work_bytes=DEFAULT_WORK_BYTES,
        little_endian=True,
    )
)


@dataclass(frozen=True)
class PilotRecord:
    positions: object
    times: object
    track_ids: object
    metadata: dict

    @property
    def original_track_ids(self):
        return self.track_ids


class SelectionFailure(ValueError):
    def __init__(self, message, metrics):
        super().__init__(message)
        self.metrics = metrics
        self.catalogue = metrics.get("catalogue", [])


def validate_author(manifest):
    """Validate the external build receipt; no fetching or implicit rebuilding."""
    if isinstance(manifest, (str, Path)):
        path = Path(manifest)
        if not 0 < path.stat().st_size <= 1 << 20:
            raise ValueError("Author manifest exceeds bounded JSON size")
        manifest = _json_load(path.read_bytes())
    if (
        not isinstance(manifest, dict)
        or manifest.get("status") != "complete"
        or manifest.get("author_commit") != AUTHOR_COMMIT
        or not isinstance(manifest.get("files_sha256"), dict)
        or not manifest["files_sha256"]
    ):
        raise ValueError("Expected complete pinned SplineOP build manifest")
    binary, digest = RUNTIME.binary(manifest.get("binary"))
    if digest != manifest.get("binary_sha256"):
        raise ValueError("SplineOP binary differs from build manifest")
    for name, expected in manifest["files_sha256"].items():
        if not isinstance(name, str) or sha(name) != expected:
            raise ValueError("SplineOP author or transport source changed after build")
    return dict(manifest, binary=str(binary))


def _shape(shape):
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 3
        or any(type(v) is not int for v in shape)
        or not 1 <= shape[0] <= 8
        or not 3 <= shape[1] <= 64
        or shape[2] != 3
    ):
        raise ValueError("SplineOP pilot requires 1..8 tracks and 3..64 XYZ frames")
    return tuple(shape)


def _work(value, shape):
    RUNTIME.work(value)
    n, t, d = shape
    if (4 << 20) + n * t * d * 1024 + t * t * 256 > value:
        raise MemoryError("SplineOP pilot array workspace exceeds budget")
    return value


def _clock(clock, t):
    import numpy as np

    if (
        clock.dtype != np.dtype("<f8")
        or clock.shape != (t,)
        or not np.all(np.isfinite(clock))
        or not np.all(np.diff(clock) > 0)
    ):
        raise ValueError("SplineOP pilot needs exact increasing float64 timestamps")
    expected = clock[0] + np.arange(t, dtype=np.float64) * ((clock[-1] - clock[0]) / (t - 1))
    tolerance = 32 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(clock))))
    if not np.all(np.abs(clock - expected) <= tolerance):
        raise ValueError("Pinned SplineOP pilot requires a uniformly sampled clock")


def _inputs(X, times, ids, epsilon, max_work_bytes):
    import numpy as np

    if sys.byteorder != "little":
        raise ValueError("Pinned author transport requires a little-endian host")
    if not isinstance(X, np.ndarray) or X.dtype != np.float32 or X.ndim != 3:
        raise ValueError("SplineOP pilot source must be a float32 XYZ ndarray")
    shape = _shape(list(X.shape))
    _work(max_work_bytes, shape)
    if not np.all(np.isfinite(X)):
        raise ValueError("SplineOP pilot requires all samples visible and finite")
    clock = np.asarray(times)
    _clock(clock, shape[1])
    ids = np.asarray(ids)
    if (
        ids.shape != (shape[0],)
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids > 2**32 - 1)
        or len(np.unique(ids)) != shape[0]
    ):
        raise ValueError("SplineOP pilot needs distinct uint32 original track IDs")
    if (
        isinstance(epsilon, (bool, np.bool_))
        or not isinstance(epsilon, (int, float, np.number))
        or not math.isfinite(float(epsilon))
        or epsilon <= 0
    ):
        raise ValueError("SplineOP pilot epsilon must be finite and positive")
    if not math.isfinite(float(epsilon) ** 2) or float(epsilon) ** 2 == 0:
        raise ValueError("SplineOP epsilon squared must be representable")
    return np.ascontiguousarray(clock, dtype="<f8"), np.ascontiguousarray(ids, dtype="<u4")


def _json_load(raw):
    def reject(value):
        raise ValueError("Nonfinite author JSON constant: " + value)

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate author JSON key")
            result[key] = value
        return result

    return json.loads(raw, parse_constant=reject, object_pairs_hook=pairs)


def _run(command, directory, budget):
    return RUNTIME.run(command, directory, budget, MAX_OUTPUT_BYTES)


def _reconstruct(ends, values, velocity, frames):
    """C1 quadratic recurrence; intervals [a,b), followed by final knot."""
    import numpy as np

    positions = np.empty((frames, 3), dtype=np.float64)
    a = 0
    v = velocity.copy()
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for k, end in enumerate(ends):
            b = int(end)
            length = b - a
            alpha = (values[k + 1] - values[k] - v * length) / (length * length)
            u = np.arange(length, dtype=np.float64)[:, None]
            positions[a:b] = values[k] + u * v + u * u * alpha
            v = 2 * (values[k + 1] - values[k]) / length - v
            a = b
        positions[-1] = values[-1]
        positions = positions.astype(np.float32)
    if not np.all(np.isfinite(positions)):
        raise ValueError("SplineOP packet reconstructed nonfinite float32 positions")
    return positions


def _path(root, frames, origin):
    """Validate bounded author output and its independent objective certificate."""
    import numpy as np

    if (
        not isinstance(root, dict)
        or root.get("version") != 1
        or root.get("frames") != frames
        or root.get("dimensions") != 3
        or root.get("objective_certificate_passed") is not True
    ):
        raise ValueError("SplineOP author output failed objective/velocity certificate")
    knots = root.get("knots")
    if (
        not isinstance(knots, list)
        or not 2 <= len(knots) <= frames
        or any(type(v) is not int for v in knots)
        or knots[0] != 0
        or knots[-1] != frames - 1
        or any(a >= b for a, b in zip(knots, knots[1:]))
        or root.get("segments") != len(knots) - 1
    ):
        raise ValueError("SplineOP author returned invalid retained knot indices")
    values = np.asarray(root.get("values"), dtype=np.float64)
    velocity = np.asarray(root.get("initial_velocity"), dtype=np.float64)
    if (
        values.shape != (len(knots), 3)
        or velocity.shape != (3,)
        or not np.all(np.isfinite(values))
        or not np.all(np.isfinite(velocity))
    ):
        raise ValueError("SplineOP author returned invalid finite path parameters")
    fields = (
        "author_objective",
        "direct_half_open_sse",
        "terminal_sse",
        "all_sample_sse",
        "objective_certificate_error",
        "objective_certificate_tolerance",
        "propagated_velocity_error",
        "initial_velocity_distance",
        "solve_seconds",
    )
    for name in fields:
        v = root.get(name)
        if (
            type(v) not in (int, float)
            or not math.isfinite(v)
            or name != "author_objective"
            and v < 0
        ):
            raise ValueError("SplineOP output has invalid certificate numbers")
    if root["objective_certificate_error"] > root["objective_certificate_tolerance"]:
        raise ValueError("SplineOP author objective certificate is inconsistent")
    # Centering changes neither SSE nor velocities. Restore absolute f64 heights
    # before serialization; no separate origin state or hidden decoder input.
    values = values + origin
    if not np.all(np.isfinite(values)):
        raise ValueError("SplineOP absolute knot heights overflowed")
    return dict(
        ends=np.asarray(knots[1:], dtype="<i4"),
        values=values,
        initial_velocity=velocity,
        certificate={name: root[name] for name in fields},
    )


def _packet(paths, clock, ids, shape):
    import numpy as np
    from trajectory_codec import container

    counts = np.asarray([0] + [len(p["ends"]) for p in paths], dtype=np.int64).cumsum()
    arrays = dict(
        ends=np.concatenate([p["ends"] for p in paths]).astype("<i4"),
        values=np.concatenate([p["values"] for p in paths]).astype("<f8"),
        initial_velocity=np.asarray([p["initial_velocity"] for p in paths], dtype="<f8"),
        track_segments=counts.astype("<i8"),
        times=clock,
        track_ids=ids,
    )
    metadata = dict(v=1, shape=list(shape), format="c1-quadratic-index")
    blob = container.pack(arrays, metadata, compression="zstd", level=3)
    if len(blob) > MAX_PACKET_BYTES:
        raise MemoryError("SplineOP pilot packet exceeds cap")
    return blob, arrays


def _raw_limit(shape):
    n, t, _ = shape
    return n * (t - 1) * 4 + (n * t + n) * 3 * 8 + (n + 1) * 8 + t * 8 + n * 4


def _unpack(blob, max_work_bytes):
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.mesh import mesh_archive

    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_PACKET_BYTES:
        raise ValueError("Expected bounded complete SplineOP pilot packet")
    info, desc = mesh_archive._layout(blob)
    m = info["metadata"]
    if (
        not isinstance(m, dict)
        or set(m) != {"v", "shape", "format"}
        or type(m.get("v")) is not int
        or m["v"] != 1
        or m.get("format") != "c1-quadratic-index"
    ):
        raise ValueError("Malformed C1 quadratic decoder metadata")
    shape = _shape(m.get("shape"))
    _work(max_work_bytes, shape)
    n, t, d = shape
    _, size, _ = container.PREFIX.unpack_from(blob)
    h = json.loads(blob[container.PREFIX.size : container.PREFIX.size + size])
    if h.get("compression") != "zstd" or set(desc) != {*PAYLOAD_NAMES, "times", "track_ids"}:
        raise ValueError("Malformed SplineOP packet array/compression identity")
    for name, expected in (
        ("times", ((t,), np.dtype("<f8"), t * 8)),
        ("track_ids", ((n,), np.dtype("<u4"), n * 4)),
        ("track_segments", ((n + 1,), np.dtype("<i8"), (n + 1) * 8)),
        ("initial_velocity", ((n, 3), np.dtype("<f8"), n * 3 * 8)),
    ):
        if desc[name] != expected:
            raise ValueError("Malformed SplineOP exact identity or offset descriptor")
    es, ed, _ = desc["ends"]
    vs, vd, _ = desc["values"]
    if (
        len(es) != 1
        or not n <= es[0] <= n * (t - 1)
        or ed != np.dtype("<i4")
        or vs != (es[0] + n, 3)
        or vd != np.dtype("<f8")
    ):
        raise ValueError("Malformed SplineOP knot/value descriptor")
    if info["uncompressed_payload_bytes"] > _raw_limit(shape):
        raise MemoryError("SplineOP packet pre-entropy bytes exceed grammar bound")
    arrays, m = container.unpack(blob, max_bytes=_raw_limit(shape))
    _clock(arrays["times"], t)
    if len(np.unique(arrays["track_ids"])) != n:
        raise ValueError("SplineOP packet repeats original track IDs")
    offsets = arrays["track_segments"]
    if offsets[0] != 0 or offsets[-1] != es[0] or np.any(np.diff(offsets) < 1):
        raise ValueError("SplineOP packet has invalid track segment offsets")
    if not np.all(np.isfinite(arrays["values"])) or not np.all(
        np.isfinite(arrays["initial_velocity"])
    ):
        raise ValueError("SplineOP packet contains nonfinite parameters")
    for track in range(n):
        ends = arrays["ends"][offsets[track] : offsets[track + 1]]
        if ends[0] <= 0 or ends[-1] != t - 1 or np.any(np.diff(ends) <= 0):
            raise ValueError("SplineOP packet has invalid knot order or endpoint coverage")
    return arrays, m


def decode_archive(blob, *, max_work_bytes=DEFAULT_WORK_BYTES):
    """Replay only stored parameters. No author executable or observations."""
    import numpy as np

    arrays, m = _unpack(blob, max_work_bytes)
    n, t, _ = m["shape"]
    positions = np.empty((n, t, 3), np.float32)
    offsets = arrays["track_segments"]
    for track in range(n):
        a, b = int(offsets[track]), int(offsets[track + 1])
        positions[track] = _reconstruct(
            arrays["ends"][a:b],
            arrays["values"][a + track : b + track + 1],
            arrays["initial_velocity"][track],
            t,
        )
    return PilotRecord(positions, arrays["times"].copy(), arrays["track_ids"].copy(), m)


def _audit(X, positions, epsilon):
    import numpy as np
    from trajectory_codec.api import audit

    quality = audit(X, positions, np.ones(X.shape[:2], bool), epsilon)
    difference = X.astype(np.float64) - positions.astype(np.float64)
    return dict(quality, sse=float(np.sum(difference * difference)))


def encode_candidate(
    X,
    times,
    original_track_ids,
    epsilon,
    *,
    binary,
    profile,
    author_commit=AUTHOR_COMMIT,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=86,
):
    """Search frozen SSE fits, accept only complete fresh-decoded hard-bound fits.

    Per-track selection minimizes additive f64 parameter record bytes over the
    six fits. We also retain every fixed-global-beta packet in the catalogue.
    The final candidate is the smallest accepted whole-field packet among the
    additive mixture and those six packets, not an entropy-global optimum.
    """
    import numpy as np
    from trajectory_codec import container

    if (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not math.isfinite(wall_seconds)
        or not 0 < wall_seconds <= 86
    ):
        raise ValueError("SplineOP pilot wall_seconds must be in (0,86]")
    started = time.monotonic()
    budget = RUNTIME.budget(wall_seconds)
    clock, ids = _inputs(X, times, original_track_ids, epsilon, max_work_bytes)
    if profile not in PROFILES or author_commit != AUTHOR_COMMIT:
        raise ValueError("Unknown pinned SplineOP profile or author revision")
    executable, digest = RUNTIME.binary(binary)
    epsilon = float(epsilon)
    beta_values = [factor * epsilon * epsilon for factor in BETA_MULTIPLIERS]
    if not all(math.isfinite(v) for v in beta_values):
        raise ValueError("SplineOP beta catalogue overflows")
    states = 1 if profile == "observed" else 5
    variance = 0.0 if states == 1 else (epsilon / (4 * math.sqrt(3))) ** 2
    windows = [w for w in SPEED_WINDOWS if w <= X.shape[1]]
    catalogue = []
    operating = []
    selected = []
    per_beta = [[] for _ in beta_values]
    child_seconds = 0.0
    author_solve_seconds = 0.0
    metrics = dict(
        method="SplineOP unchanged author penalized-SSE finite catalogue",
        profile=profile,
        author_commit=author_commit,
        binary_sha256=digest,
        complete_bytes=None,
        audit_passed=False,
        full_coverage=True,
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        raw_coordinate_bytes=int(X.nbytes),
        exact_identity_bytes=int(clock.nbytes + ids.nbytes),
        visible_samples=int(X.shape[0] * X.shape[1]),
        epsilon=epsilon,
        catalogue=catalogue,
        operating_points=operating,
        raw_fallback=False,
        expected_fit_count=len(X) * len(beta_values),
        completed_fit_count=0,
        catalogue_complete=False,
        failure_context=None,
        objective="author half-open SSE + beta*(segments-1); finite-catalogue hard-error filter",
        optimality_scope="approximate propagated-velocity state; neither functional DP nor global hard-error optimum",
        continuity_scope="analytic C1 in sample-index parameter before float32 sampling",
        error_scope="all original float32 XYZ samples including final timestamp",
        options=dict(
            nstates=states,
            state_variance=variance,
            state_noise_sd=math.sqrt(variance),
            seed=1,
            speed_windows=windows,
            beta_multipliers=list(BETA_MULTIPLIERS),
            beta_values=beta_values,
            per_track_centering="first sample, restored in serialized f64 heights",
            coefficient_dtype="<f8",
            compression="zstd",
            level=3,
            threads=1,
        ),
        count_scope="quadratic pieces; 3*(pieces+2) f64 scalars per track, plus integer knot indices",
    )
    context = dict(phase="catalogue-setup", track=None, beta_index=None)
    try:
        with tempfile.TemporaryDirectory(prefix="splineop-pilot-") as root_dir:
            root_dir = Path(root_dir)
            for track, row in enumerate(X):
                eligible = []
                origin = row[0].astype(np.float64)
                centered = row.astype(np.float64) - origin
                for index, beta in enumerate(beta_values):
                    context = dict(
                        phase="fit-budget-check",
                        track=int(track),
                        original_track_id=int(ids[track]),
                        beta_index=index,
                        beta_multiplier=BETA_MULTIPLIERS[index],
                        beta=beta,
                    )
                    budget.remaining()
                    directory = root_dir / f"track-{track}-beta-{index}"
                    directory.mkdir()
                    source = directory / "input.bin"
                    output = directory / "fit.json"
                    source.write_bytes(
                        b"SPOPIN01"
                        + struct.pack("<II", len(row), 3)
                        + centered.astype("<f8").tobytes()
                    )
                    context["phase"] = "author-fit"
                    elapsed = _run(
                        [
                            executable,
                            "fit",
                            source,
                            output,
                            str(states),
                            repr(variance),
                            "1",
                            repr(beta),
                            *map(str, windows),
                        ],
                        directory,
                        budget,
                    )
                    child_seconds += elapsed
                    context["phase"] = "author-output-validation"
                    if not output.is_file() or not 0 < output.stat().st_size <= MAX_OUTPUT_BYTES:
                        raise ValueError("SplineOP fit JSON exceeds bounded transport size")
                    path = _path(_json_load(output.read_bytes()), X.shape[1], origin)
                    context["phase"] = "track-reconstruction-audit"
                    positions = _reconstruct(
                        path["ends"], path["values"], path["initial_velocity"], X.shape[1]
                    )
                    quality = _audit(row[None], positions[None], epsilon)
                    segments = len(path["ends"])
                    record_bytes = segments * 4 + (segments + 2) * 3 * 8
                    entry = dict(
                        track=int(track),
                        original_track_id=int(ids[track]),
                        beta_index=index,
                        beta_multiplier=BETA_MULTIPLIERS[index],
                        beta=beta,
                        segments=segments,
                        parameter_scalars=3 * (segments + 2),
                        additive_record_bytes=record_bytes,
                        max_error=quality["max_error"],
                        rms_error=quality["rms_error"],
                        sse=quality["sse"],
                        hard_error_passed=quality["passed"],
                        **path["certificate"],
                    )
                    catalogue.append(entry)
                    per_beta[index].append(path)
                    metrics["completed_fit_count"] = len(catalogue)
                    author_solve_seconds += path["certificate"]["solve_seconds"]
                    if quality["passed"]:
                        eligible.append(((record_bytes, quality["sse"], index), path, index))
                selected.append(min(eligible, key=lambda x: x[0])[1:] if eligible else None)
                # Files are not decoder state, and bounding one track's transient
                # files prevents larger catalogues from growing disk use.
                for child in root_dir.iterdir():
                    for file in child.iterdir():
                        file.unlink()
                    child.rmdir()
        metrics["catalogue_complete"] = (
            metrics["completed_fit_count"] == metrics["expected_fit_count"]
        )
        accepted = []
        for index, paths in enumerate(per_beta):
            context = dict(
                phase="global-beta-packet-audit",
                track=None,
                beta_index=index,
                beta_multiplier=BETA_MULTIPLIERS[index],
                beta=beta_values[index],
            )
            budget.remaining()
            blob, arrays = _packet(paths, clock, ids, X.shape)
            restored = decode_archive(blob, max_work_bytes=max_work_bytes)
            quality = _audit(X, restored.positions, epsilon)
            point = dict(
                beta_index=index,
                beta_multiplier=BETA_MULTIPLIERS[index],
                beta=beta_values[index],
                segments=int(len(arrays["ends"])),
                parameter_scalars=int(arrays["values"].size + arrays["initial_velocity"].size),
                preentropy_bytes=int(sum(a.nbytes for a in arrays.values())),
                max_error=quality["max_error"],
                rms_error=quality["rms_error"],
                sse=quality["sse"],
                hard_error_passed=quality["passed"],
                complete_bytes=len(blob) if quality["passed"] else None,
                diagnostic_packet_bytes=len(blob),
            )
            operating.append(point)
            if quality["passed"]:
                accepted.append((len(blob), index, blob, arrays, "global-beta", [index] * len(X)))
        context = dict(phase="additive-mixture-packet", track=None, beta_index=None)
        if all(item is not None for item in selected):
            paths = [item[0] for item in selected]
            indices = [item[1] for item in selected]
            blob, arrays = _packet(paths, clock, ids, X.shape)
            accepted.append(
                (len(blob), len(beta_values), blob, arrays, "additive-track-mixture", indices)
            )
        context = dict(phase="hard-bound-selection", track=None, beta_index=None)
        if not accepted:
            raise SelectionFailure(
                "No SplineOP catalogue fit satisfies the full Euclidean bound", metrics
            )
        _, _, blob, arrays, choice, indices = min(accepted, key=lambda v: v[:2])
        encode_seconds = time.monotonic() - started
        context = dict(phase="fresh-packet-decode", track=None, beta_index=None)
        before = time.monotonic()
        restored = decode_archive(blob, max_work_bytes=max_work_bytes)
        decode_seconds = time.monotonic() - before
        before = time.monotonic()
        if (
            restored.positions.dtype != np.float32
            or restored.positions.shape != X.shape
            or not np.array_equal(restored.times, clock)
            or not np.array_equal(restored.track_ids, ids)
        ):
            raise ValueError("SplineOP decoder changed source identity or coverage")
        context["phase"] = "fresh-source-audit"
        quality = _audit(X, restored.positions, epsilon)
        if not quality["passed"]:
            raise SelectionFailure("SplineOP serialized Euclidean audit exceeds epsilon", metrics)
        audit_seconds = time.monotonic() - before
        budget.remaining()
        info = container.packet_info(blob)
        total_segments = len(arrays["ends"])
        metrics.update(
            complete_bytes=len(blob),
            preentropy_bytes=int(sum(a.nbytes for a in arrays.values())),
            temporal_payload_bytes=int(sum(arrays[name].nbytes for name in PAYLOAD_NAMES)),
            additive_arc_bytes=int(total_segments * 28),
            additive_record_bytes=int(
                arrays["ends"].nbytes + arrays["values"].nbytes + arrays["initial_velocity"].nbytes
            ),
            segment_payload_bytes=int(
                arrays["ends"].nbytes + arrays["values"].nbytes + arrays["initial_velocity"].nbytes
            ),
            segments=int(total_segments),
            stored_control_vectors=int(len(arrays["values"]) + len(X)),
            parameter_scalars=int(arrays["values"].size + arrays["initial_velocity"].size),
            dense_position_vectors=int(X.shape[0] * X.shape[1]),
            audit_passed=True,
            selected_catalogue_policy=choice,
            selected_beta_indices=indices,
            max_error=quality["max_error"],
            rms_error=quality["rms_error"],
            sse=quality["sse"],
            header_bytes=info["header_bytes"],
            compressed_payload_bytes=info["payload_bytes"],
            encode_seconds=encode_seconds,
            decode_seconds=decode_seconds,
            audit_seconds=audit_seconds,
        )
        return blob, metrics
    except Exception as error:
        metrics["failure"] = type(error).__name__ + ": " + str(error)
        metrics["failure_context"] = dict(context)
        if not isinstance(error, SelectionFailure):
            error.metrics = metrics
            error.catalogue = catalogue
        raise
    finally:
        metrics.update(
            elapsed_seconds=time.monotonic() - started,
            cpu_seconds=budget.cpu() - budget.start_cpu,
            child_process_seconds=child_seconds,
            author_solve_seconds=author_solve_seconds,
            commands=budget.commands,
            child_limits=budget.child_limits,
        )
