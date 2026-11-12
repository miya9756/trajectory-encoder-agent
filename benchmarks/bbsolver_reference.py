"""Bounded bbsolver key-allocation pilot, not a whole-mesh compression codec.

The unmodified author CLI fits keys. Our replay executable only calls the
author's strict KeyBundle parser and EvalKeysAt. Complete packets retain every
returned JSON field, exact original timestamps and original track IDs, with
the same level-3 Zstd array container used by our pilot. Caller must install
whole-process limits and hold the shared benchmark/build lock.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import ctypes
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import tempfile
import time

AUTHOR_COMMIT = "0a3478593cf16f08a3078c65281afa4acd0780dc"
PROFILE = "dp-hold-linear-bezier"
PROFILES = (PROFILE,)
KIND = "bbsolver-author-key-pilot"
MAX_KEYS_JSON = 1 << 20
MAX_ARCHIVE_BYTES = 2 << 20
DEFAULT_WORK_BYTES = 64 << 20


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _binary(path):
    path = Path(path).resolve(strict=True)
    if (
        not path.is_file()
        or not os.access(path, os.X_OK)
        or not 0 < path.stat().st_size <= 64 << 20
    ):
        raise ValueError("Expected a bounded executable bbsolver binary")
    return path, _sha(path)


def _work(value):
    if type(value) is not int or not 1 << 20 <= value <= DEFAULT_WORK_BYTES:
        raise ValueError("Pilot max_work_bytes must be an integer from 1 to 64 MiB")
    return value


def _shape(shape):
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 3
        or any(type(v) is not int for v in shape)
        or not 1 <= shape[0] <= 8
        or not 2 <= shape[1] <= 64
        or shape[2] != 3
    ):
        raise ValueError("bbsolver pilot requires at most 8 tracks and 2..64 XYZ frames")
    return tuple(shape)


class _Budget:
    def __init__(self, wall_seconds):
        if (
            isinstance(wall_seconds, bool)
            or not isinstance(wall_seconds, (int, float))
            or not math.isfinite(wall_seconds)
            or not 0 < wall_seconds <= 90
        ):
            raise ValueError("Pilot wall deadline must be positive and at most 90 seconds")
        self.deadline = time.monotonic() + wall_seconds
        self.started_cpu = self.cpu()
        self.commands = []

    @staticmethod
    def cpu():
        a, b = (
            resource.getrusage(resource.RUSAGE_SELF),
            resource.getrusage(resource.RUSAGE_CHILDREN),
        )
        return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime

    def remaining(self):
        wall, cpu = self.deadline - time.monotonic(), 90 - (self.cpu() - self.started_cpu)
        if wall <= 0 or cpu < 1:
            raise TimeoutError("bbsolver whole-pilot CPU/wall deadline exhausted")
        return wall, max(1, math.floor(cpu))


def _run(command, directory, budget):
    wall, cpu = budget.remaining()
    parent_pid = os.getpid()

    def limits():
        # The outer study may kill the worker at its hard wall deadline.
        # Keep this separately grouped author's child from surviving it.
        if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL) != 0:
            raise OSError(ctypes.get_errno(), "Cannot set author parent-death signal")
        if os.getppid() != parent_pid:
            os._exit(127)
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        for what, requested in (
            (resource.RLIMIT_AS, 512 << 20),
            (resource.RLIMIT_CPU, cpu),
            (resource.RLIMIT_FSIZE, 2 << 20),
        ):
            _, hard = resource.getrlimit(what)
            bound = requested if hard == resource.RLIM_INFINITY else min(requested, hard)
            resource.setrlimit(what, (bound, bound))

    env = {k: v for k, v in os.environ.items() if not k.startswith("BBSOLVER_")}
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "OMP_THREAD_LIMIT",
        "BLIS_NUM_THREADS",
    ):
        env[name] = "1"
    env["TMPDIR"] = str(directory)
    budget.commands.append([str(v) for v in command])
    started = time.monotonic()
    process = None
    log = directory / "command.log"
    try:
        with log.open("xb") as handle:
            process = subprocess.Popen(
                [str(v) for v in command],
                cwd=directory,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                preexec_fn=limits,
                start_new_session=True,
            )
            try:
                code = process.wait(timeout=wall)
            except subprocess.TimeoutExpired as error:
                raise TimeoutError(
                    "bbsolver author process exceeded pilot wall deadline"
                ) from error
        if code:
            with log.open("rb") as handle:
                handle.seek(max(0, log.stat().st_size - 2048))
                reason = handle.read(2048).decode(errors="replace")
            raise RuntimeError(f"bbsolver author process exited {code}: {reason}")
        if sum(p.stat().st_size for p in directory.iterdir() if p.is_file()) > 8 << 20:
            raise MemoryError("bbsolver temporary files exceed 8 MiB")
        budget.remaining()
        return time.monotonic() - started
    finally:
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        log.unlink(missing_ok=True)


def _json_load(raw):
    def reject(value):
        raise ValueError("Nonfinite JSON constant: " + value)

    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON object key")
            result[key] = value
        return result

    return json.loads(raw, parse_constant=reject, object_pairs_hook=object_pairs)


def _keys(raw, ids, times):
    """Validate identity, shape and primitive key values before native replay."""
    import numpy as np

    if not 0 < len(raw) <= MAX_KEYS_JSON:
        raise ValueError("Author key JSON exceeds pilot cap")
    root = _json_load(raw)
    if (
        not isinstance(root, dict)
        or root.get("_schema") != "keys"
        or type(root.get("schema_version")) is not int
        or root["schema_version"] != 1
    ):
        raise ValueError("Invalid author KeyBundle schema")
    properties = root.get("property_results")
    if not isinstance(properties, list) or len(properties) != len(ids):
        raise ValueError("Author property coverage differs from pilot")
    total, segments, modes, ease_scalars, tangent_scalars = 0, 0, {}, 0, 0

    def finite_number(v):
        return type(v) in (int, float) and math.isfinite(v)

    for item, track_id in zip(properties, ids):
        if (
            not isinstance(item, dict)
            or item.get("property_id") != f"track-{int(track_id)}"
            or type(item.get("dimensions")) is not int
            or item["dimensions"] != 3
            or item.get("converged") is not True
        ):
            raise ValueError("Author key identity, dimension or convergence mismatch")
        keys = item.get("keys")
        if not isinstance(keys, list) or not 1 <= len(keys) <= len(times):
            raise ValueError("Author returned invalid key count")
        last = -math.inf
        for key in keys:
            if not isinstance(key, dict) or not finite_number(key.get("t_sec")):
                raise ValueError("Invalid key time")
            t = key["t_sec"]
            if t <= last or t < times[0] or t > times[-1] or not np.any(times == t):
                raise ValueError("Keys must retain increasing original sample times")
            last = t
            value = key.get("v")
            if not isinstance(value, list) or len(value) != 3 or not all(map(finite_number, value)):
                raise ValueError("Invalid key vector")
            for field in ("interp_in", "interp_out"):
                mode = key.get(field, "Bezier")
                if mode not in ("Hold", "Linear", "Bezier"):
                    raise ValueError("Unknown interpolation mode")
                modes[mode] = modes.get(mode, 0) + 1
            for field in ("temporal_ease_in", "temporal_ease_out"):
                ease = key.get(field, [])
                if (
                    not isinstance(ease, list)
                    or len(ease) not in (0, 1, 3)
                    or any(
                        not isinstance(e, dict)
                        or not finite_number(e.get("speed"))
                        or not finite_number(e.get("influence"))
                        for e in ease
                    )
                ):
                    raise ValueError("Invalid temporal ease")
                ease_scalars += 2 * len(ease)
            for field in ("spatial_in", "spatial_out"):
                tangent = key.get(field, [])
                if (
                    not isinstance(tangent, list)
                    or len(tangent) not in (0, 3)
                    or not all(map(finite_number, tangent))
                ):
                    raise ValueError("Invalid spatial tangent")
                tangent_scalars += len(tangent)
        total += len(keys)
        segments += max(0, len(keys) - 1)
    return dict(
        key_count=total,
        segment_count=segments,
        interpolation_endpoint_counts=modes,
        key_value_scalars=3 * total,
        key_time_scalars=total,
        temporal_ease_scalars=ease_scalars,
        spatial_tangent_scalars=tangent_scalars,
    )


def _sample_bundle(X, times, ids, scalar_epsilon):
    import numpy as np

    fps = float(1.0 / np.median(np.diff(times)))
    if not math.isfinite(fps) or fps < (len(times) - 1) / 2:
        raise ValueError("Clock rate would restrict the author's full 63-gap pilot catalog")
    config = dict(
        tolerance=scalar_epsilon,
        tolerance_screen_px=0.0,
        allow_hold=True,
        allow_linear=True,
        allow_bezier=True,
        allow_path_spatial_fit=False,
        allow_path_replacement_fit=False,
        solve_optimization_mode="full",
        placement_strategy="dp",
        parallel_jobs=1,
        max_iters_per_segment=100,
        min_segment_frames=2,
        weight_pos=1.0,
        weight_vel=0.1,
        weight_acc=0.01,
        weight_curv=0.0,
        weight_screen=0.0,
    )
    properties = []
    for row, track_id in zip(X, ids):
        properties.append(
            dict(
                property=dict(
                    id=f"track-{int(track_id)}",
                    match_name="ADBE Point3D Control",
                    display_name="Trajectory",
                    layer_path="TrajectoryPilot",
                    kind="ThreeD",
                    dimensions=3,
                    is_spatial=False,
                    is_separated=False,
                    units_label="source units",
                ),
                t_start_sec=float(times[0]),
                t_end_sec=float(times[-1]),
                samples_per_frame=1,
                samples=[dict(t_sec=float(t), v=value.tolist()) for t, value in zip(times, row)],
            )
        )
    return dict(
        _schema="samples",
        schema_version=1,
        request_id="trajectory-bbsolver-pilot-v1",
        comp=dict(
            fps=fps,
            duration_sec=float(times[-1] - times[0]),
            width=1,
            height=1,
            pixel_aspect=1.0,
            work_area_start_sec=float(times[0]),
            work_area_end_sec=float(times[-1]),
        ),
        properties=properties,
        config=config,
    )


@dataclass(frozen=True)
class PilotRecord:
    positions: object
    times: object
    track_ids: object


def _decode(blob, replay, digest, budget, max_work_bytes):
    import numpy as np
    from trajectory_codec import container

    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_ARCHIVE_BYTES:
        raise ValueError("Invalid complete bbsolver pilot archive size")
    if (32 << 20) + len(blob) * 12 > max_work_bytes:
        raise MemoryError("bbsolver packet/JSON replay workspace exceeds budget")
    arrays, meta = container.unpack(blob, max_bytes=MAX_KEYS_JSON + 4096)
    if (
        not isinstance(meta, dict)
        or meta.get("kind") != KIND
        or type(meta.get("schema")) is not int
        or meta["schema"] != 1
    ):
        raise ValueError("Invalid bbsolver pilot metadata")
    shape = _shape(meta.get("shape"))
    if (
        meta.get("author_commit") != AUTHOR_COMMIT
        or meta.get("profile") != PROFILE
        or meta.get("source_dtype") != "<f4"
        or meta.get("replay_binary_sha256") != digest
        or set(arrays) != {"keys_json", "times", "track_ids"}
    ):
        raise ValueError("bbsolver pilot provenance or array schema mismatch")
    n, t, _ = shape
    clock, ids, keys = arrays["times"], arrays["track_ids"], arrays["keys_json"]
    if (
        clock.dtype != np.dtype("<f8")
        or clock.shape != (t,)
        or not np.all(np.isfinite(clock))
        or not np.all(np.diff(clock) > 0)
        or ids.dtype != np.dtype("<u4")
        or ids.shape != (n,)
        or len(np.unique(ids)) != n
        or keys.dtype != np.dtype("u1")
        or keys.ndim != 1
    ):
        raise ValueError("Invalid exact clock, track identities or author stream")
    epsilon = meta.get("epsilon")
    if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Invalid archived Euclidean epsilon")
    _keys(keys.tobytes(), ids, clock)
    with tempfile.TemporaryDirectory(prefix="bbsolver-fresh-decode-") as name:
        directory = Path(name)
        key_path, clock_path, output = (
            directory / "keys.json",
            directory / "times.f64",
            directory / "decoded.f64",
        )
        key_path.write_bytes(keys.tobytes())
        clock_path.write_bytes(clock.tobytes())
        _run([replay, key_path, clock_path, output, n, t], directory, budget)
        if not output.is_file() or output.stat().st_size != n * t * 3 * 8:
            raise ValueError("bbsolver replay length differs from pilot")
        result = np.fromfile(output, dtype="<f8").reshape(shape).astype("<f4")
    if not np.all(np.isfinite(result)):
        raise ValueError("bbsolver source-dtype replay contains nonfinite coordinates")
    if _sha(replay) != digest:
        raise ValueError("bbsolver replay binary changed during decoding")
    budget.remaining()
    return PilotRecord(result, clock.copy(), ids.copy())


def decode_archive(blob, *, replay_binary, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=88):
    """Replay only the complete packet, with no original sample values/path."""
    budget = _Budget(wall_seconds)
    replay, digest = _binary(replay_binary)
    return _decode(blob, replay, digest, budget, _work(max_work_bytes))


def encode_candidate(
    X,
    times,
    track_ids,
    epsilon,
    *,
    binary,
    replay_binary,
    profile=PROFILE,
    author_commit=AUTHOR_COMMIT,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
):
    import numpy as np
    from trajectory_codec import container

    started = time.monotonic()
    budget, work = _Budget(wall_seconds), _work(max_work_bytes)
    if profile != PROFILE or author_commit != AUTHOR_COMMIT:
        raise ValueError("Unknown or unpinned bbsolver pilot profile")
    if not isinstance(X, np.ndarray) or X.dtype != np.float32 or X.ndim != 3:
        raise ValueError("bbsolver pilot requires original float32 XYZ")
    shape = _shape(list(X.shape))
    n, t, _ = shape
    if (32 << 20) + X.nbytes * 32 > work:
        raise MemoryError("bbsolver source/JSON/audit workspace exceeds budget")
    clock, ids = np.asarray(times), np.asarray(track_ids)
    if (
        clock.dtype != np.float64
        or clock.shape != (t,)
        or not np.all(np.isfinite(clock))
        or not np.all(np.diff(clock) > 0)
        or ids.dtype != np.uint32
        or ids.shape != (n,)
        or len(np.unique(ids)) != n
        or not np.all(np.isfinite(X))
    ):
        raise ValueError("Invalid exact float64 clock, uint32 track IDs or visibility")
    if (
        isinstance(epsilon, (bool, np.bool_))
        or not isinstance(epsilon, (int, float, np.number))
        or not math.isfinite(float(epsilon))
        or epsilon <= 0
    ):
        raise ValueError("epsilon must be finite and positive")
    scalar = math.nextafter(float(epsilon) / math.sqrt(3), 0)
    if scalar <= 0:
        raise ValueError("Euclidean epsilon underflows the conservative scalar bound")
    encoder, encoder_sha = _binary(binary)
    replay, replay_sha = _binary(replay_binary)
    bundle = _sample_bundle(X, clock, ids, scalar)
    with tempfile.TemporaryDirectory(prefix="bbsolver-fit-") as name:
        directory = Path(name)
        source, keys = directory / "samples.json", directory / "keys.json"
        source.write_text(json.dumps(bundle, separators=(",", ":"), allow_nan=False))
        encode_wall = _run(
            [
                encoder,
                "solve",
                source,
                keys,
                "--tolerance",
                repr(scalar),
                "--screen-px",
                "0",
                "--jobs",
                "1",
                "--solve-mode",
                "full",
            ],
            directory,
            budget,
        )
        if not keys.is_file() or not 0 < keys.stat().st_size <= MAX_KEYS_JSON:
            raise ValueError("Author did not return a bounded complete KeyBundle")
        raw = keys.read_bytes()
    counts = _keys(raw, ids, clock)
    meta = dict(
        schema=1,
        kind=KIND,
        shape=list(shape),
        source_dtype="<f4",
        profile=PROFILE,
        author_commit=AUTHOR_COMMIT,
        binary_sha256=encoder_sha,
        replay_binary_sha256=replay_sha,
        epsilon=float(epsilon),
        scalar_epsilon=scalar,
        entropy="zstd-level-3",
        scope="selected-track/window pilot only",
        author_objective="minimum keys conditional on candidate fits",
        key_semantics="complete unchanged author KeyBundle JSON",
    )
    blob = container.pack(
        dict(
            keys_json=np.frombuffer(raw, dtype=np.uint8),
            times=np.ascontiguousarray(clock, dtype="<f8"),
            track_ids=np.ascontiguousarray(ids, dtype="<u4"),
        ),
        meta,
        compression="zstd",
        level=3,
    )
    if len(blob) > MAX_ARCHIVE_BYTES:
        raise MemoryError("Complete bbsolver pilot packet exceeds 2 MiB")
    decoded_started = time.monotonic()
    decoded = _decode(blob, replay, replay_sha, budget, work)
    error = np.linalg.norm(X.astype(np.float64) - decoded.positions.astype(np.float64), axis=2)
    if not np.array_equal(clock, decoded.times) or not np.array_equal(ids, decoded.track_ids):
        raise ValueError("Fresh bbsolver decoder changed clock or track identities")
    maximum = float(error.max())
    if not np.isfinite(maximum) or maximum > float(epsilon):
        raise ValueError("bbsolver final original-float32 Euclidean audit failed")
    if _sha(encoder) != encoder_sha or _sha(replay) != replay_sha:
        raise ValueError("bbsolver author/replay binary changed during pilot")
    budget.remaining()
    info = container.packet_info(blob)
    row = dict(
        method="bbsolver",
        profile=PROFILE,
        complete_bytes=len(blob),
        raw_bytes=X.nbytes + clock.nbytes + ids.nbytes,
        key_json_bytes=len(raw),
        header_bytes=info["header_bytes"],
        payload_bytes=info["payload_bytes"],
        uncompressed_payload_bytes=info["uncompressed_payload_bytes"],
        source_shape=list(shape),
        source_dtype="float32",
        tracks=n,
        frames=t,
        visible_samples=n * t,
        full_coverage=True,
        audit_passed=True,
        max_error=maximum,
        rms_error=float(np.sqrt(np.mean(error * error))),
        epsilon=float(epsilon),
        scalar_epsilon=scalar,
        encode_wall_seconds=encode_wall,
        decode_wall_seconds=time.monotonic() - decoded_started,
        wall_seconds=time.monotonic() - started,
        cpu_seconds=budget.cpu() - budget.started_cpu,
        archive_sha256=hashlib.sha256(blob).hexdigest(),
        binary_sha256=encoder_sha,
        replay_binary_sha256=replay_sha,
        author_commit=AUTHOR_COMMIT,
        counts=counts,
        commands=budget.commands,
        scope="pilot only; no topology, normals or complete-field byte claim",
    )
    return blob, row
