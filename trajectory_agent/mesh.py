"""Bounded full-field codec selection for a small fixed-topology mesh cache.

This convenience selector measures each policy on the same complete small mesh;
it is not the generic trajectory agent's pilot workflow. Every result includes
lossless topology and is freshly decoded and source-sample audited. The library
caller supplies hard process limits; the CLI installs them before NumPy imports.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import tempfile
import time

DEFAULT_WORK_BYTES = 256 << 20
MAX_VERTICES = 8192
MAX_FRAMES = 4096
MAX_SAMPLES = 1_048_576
MAX_FACES = 16384
from trajectory_common.mesh_policies import PROFILES, candidate_descriptions

# Public rows stay detached JSON-compatible dictionaries for custom callers.
CANDIDATES = candidate_descriptions()
PROTECTED_OPTIONS = {
    "X",
    "method",
    "triangles",
    "epsilon",
    "times",
    "valid",
    "threads",
    "max_work_bytes",
    "verify",
    "drop_fraction",
}


class MeshSelectionFailure(ValueError):
    def __init__(self, message, plan):
        super().__init__(message)
        self.plan = plan


class MeshSelectionTimeout(TimeoutError):
    def __init__(self, message, plan):
        super().__init__(message)
        self.plan = plan


def _integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label} must be an integer in [{low},{high}]")
    return value


def _inputs(X, times, triangles, epsilon, batch_tracks, max_work_bytes):
    import numpy as np

    if (
        not isinstance(X, np.ndarray)
        or X.ndim != 3
        or X.shape[2] != 3
        or X.dtype not in (np.dtype("float32"), np.dtype("float64"))
    ):
        raise ValueError("Mesh positions must be a float32/64 (vertices,frames,3) ndarray")
    n, t, _ = X.shape
    if not 1 <= n <= MAX_VERTICES or not 1 <= t <= MAX_FRAMES or n * t > MAX_SAMPLES:
        raise ValueError("Mesh field exceeds bounded vertex/frame/sample limits")
    if (
        not isinstance(triangles, np.ndarray)
        or triangles.ndim != 2
        or triangles.shape[1] != 3
        or triangles.dtype.kind not in "iu"
        or not 1 <= len(triangles) <= MAX_FACES
    ):
        raise ValueError("Mesh triangles must be a bounded nonempty integer (faces,3) ndarray")
    _integer(batch_tracks, 1, 256, "batch_tracks")
    _integer(max_work_bytes, 1 << 20, 8 << 30, "max_work_bytes")
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float, np.number))
        or not math.isfinite(float(epsilon))
        or epsilon <= 0
    ):
        raise ValueError("epsilon must be finite and positive in source coordinate units")
    # Dense output, source audit copies, topology, and the normal percentile
    # buffer are preflighted before finite masks or dtype-conversion allocations.
    own = X.size * 48 + n * t * 16 + len(triangles) * t * 16 + triangles.size * 32 + (16 << 20)
    if own > max_work_bytes:
        raise MemoryError("Full-mesh selection/audit workspace exceeds budget; use a smaller clip")
    if (
        int(triangles.min()) < 0
        or int(triangles.max()) >= n
        or np.any(triangles[:, 0] == triangles[:, 1])
        or np.any(triangles[:, 1] == triangles[:, 2])
        or np.any(triangles[:, 0] == triangles[:, 2])
    ):
        raise ValueError("Triangles must index three distinct original vertices")
    if times is None:
        clock = np.arange(t, dtype=np.float64)
    else:
        clock = np.asarray(times)
        if clock.shape != (t,) or clock.dtype.kind not in "iuf":
            raise ValueError("Mesh times must be a numerical vector matching frames")
        clock = np.ascontiguousarray(clock, dtype=np.float64)
    if not np.all(np.isfinite(clock)) or not np.all(clock[1:] > clock[:-1]):
        raise ValueError("Mesh times must be finite and strictly increasing")
    for first in range(0, n, batch_tracks):
        if not np.all(np.isfinite(X[first : first + batch_tracks])):
            raise ValueError(
                "Fixed-topology mesh requires full visibility and finite vertex positions"
            )
    return X, clock, np.ascontiguousarray(triangles), float(epsilon)


def _options(value):
    if value is None:
        return {}
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise ValueError("Codec options must be a dictionary")
    if PROTECTED_OPTIONS.intersection(value):
        raise ValueError("Codec options cannot override quality, coverage or resource arguments")
    try:
        json.dumps(value, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Codec options must be finite JSON-compatible settings") from error
    return copy.deepcopy(value)


def encode_candidate(
    X,
    times,
    triangles,
    epsilon,
    method,
    options=None,
    *,
    batch_tracks=128,
    max_work_bytes=DEFAULT_WORK_BYTES,
):
    """Encode/decode/audit one complete bounded mesh, keeping every vertex.

    Returns ``(complete_mesh_bytes, metrics)``. Encoders are compared using this
    complete wrapper including faces, timestamps and model/packet metadata.
    ``mesh-graph`` is already self-contained; other codecs use bounded native
    trajectory packets and the same lossless topology wrapper.
    """
    import numpy as np
    from trajectory_codec import api, container, mesh_archive, mesh_metrics

    X, clock, faces, epsilon = _inputs(X, times, triangles, epsilon, batch_tracks, max_work_bytes)
    from trajectory_codec.mesh_identity import capture_faces, audit_faces

    faces = capture_faces(faces, len(X), max_work_bytes=max_work_bytes)
    opts = _options(options)
    aliases = {row["label"]: row["method"] for row in candidate_descriptions()}
    method = aliases.get(method, method)
    if method not in api.METHODS and method != "mesh-graph":
        raise ValueError("Unknown mesh codec policy: " + str(method))
    started = time.monotonic()
    hist = {}
    packet_count = 0
    if method == "mesh-graph":
        from trajectory_codec import mesh_graph

        blob = mesh_graph.encode(X, clock, faces, epsilon, max_work_bytes=max_work_bytes, **opts)
        packet_count = 1
        hist = {"mesh-graph": 1}
    else:
        packets = []
        for first in range(0, len(X), batch_tracks):
            chunk = X[first : first + batch_tracks]
            valid = np.ones(chunk.shape[:2], dtype=bool)
            packet = api.encode(
                chunk,
                clock,
                valid,
                epsilon,
                method,
                threads=1,
                max_work_bytes=max_work_bytes,
                verify=False,
                **opts,
            )
            packets.append(packet)
            packet_count += 1
            actual = container.packet_info(packet)["metadata"]["method"]
            hist[actual] = hist.get(actual, 0) + 1
        native = mesh_archive.native_archive(
            packets, X.shape, X.dtype.str, batch_tracks=batch_tracks, max_work_bytes=max_work_bytes
        )
        blob = mesh_archive.pack_mesh(native, faces, max_work_bytes=max_work_bytes)
    encode_seconds = time.monotonic() - started
    started = time.monotonic()
    restored = mesh_archive.unpack_mesh(blob, max_work_bytes=max_work_bytes, threads=1)
    decode_seconds = time.monotonic() - started
    started = time.monotonic()
    if (
        restored.positions.shape != X.shape
        or restored.positions.dtype != X.dtype
        or restored.times.dtype.str != clock.dtype.str
        or restored.times.tobytes() != clock.tobytes()
        or not np.all(np.isfinite(restored.positions))
    ):
        raise ValueError(
            "Decoded mesh changed shape, dtype, timestamps, original faces or full coverage"
        )
    audit_faces(restored.triangles, faces, vertices=len(X), max_work_bytes=max_work_bytes)
    valid = np.ones(X.shape[:2], dtype=bool)
    quality = api.audit(X, restored.positions, valid, epsilon)
    if not quality["passed"]:
        raise ValueError(f"Decoded mesh error {quality['max_error']} exceeds epsilon {epsilon}")
    normals = mesh_metrics.compare_mesh(
        X, restored.positions, faces, times=clock, max_work_bytes=max_work_bytes
    )
    if normals["max_error"] > epsilon:
        raise ValueError("Independent full-mesh position audit exceeded epsilon")
    audit_seconds = time.monotonic() - started
    metrics = dict(
        method=method,
        options=opts,
        encode_seconds=encode_seconds,
        decode_seconds=decode_seconds,
        audit_seconds=audit_seconds,
        complete_bytes=len(blob),
        native_bytes=len(blob),
        raw_coordinate_bytes=int(X.nbytes),
        raw_geometry_bytes=int(X.nbytes + clock.nbytes + faces.nbytes),
        raw_topology_bytes=int(faces.nbytes),
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        source_topology_dtype=faces.dtype.str,
        source_topology_shape=list(faces.shape),
        packet_count=packet_count,
        packet_codecs=hist,
        epsilon=epsilon,
        max_error=quality["max_error"],
        rms_error=quality["rms_error"],
        visible_samples=int(len(X) * X.shape[1]),
        full_coverage=True,
        audit_passed=True,
        normal_metrics=normals,
        error_scope="all original vertex samples at original times",
        byte_scope="complete geometry archive: XYZ, times, fixed triangle connectivity and metadata; textures and other attributes excluded",
    )
    metrics.update(
        {
            k: v
            for k, v in normals.items()
            if k.startswith("normal_")
            or k
            in (
                "source_degenerate_faces",
                "decoded_degenerate_faces",
                "source_degenerate_face_samples",
                "decoded_degenerate_face_samples",
                "triangle_barycenter_max_error",
                "corresponding_surface_position_upper_bound",
                "self_intersections_certified",
            )
        }
    )
    return blob, metrics


def _source_fingerprints():
    from trajectory_common.source_inventory import source_fingerprints

    return source_fingerprints(Path(__file__).resolve().parents[1])


def _identity(X, times, triangles):
    from trajectory_codec.mesh_identity import source_identity

    return source_identity(X, times, triangles)


def select_mesh_encoder(
    X,
    times,
    triangles,
    epsilon,
    *,
    profile="balanced",
    candidates=None,
    batch_tracks=128,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=None,
):
    """Measure a finite policy list on this same complete small mesh.

    Exact byte ties keep the earlier recorded candidate. A wall timeout leaves
    the comparison incomplete with no winner, even if earlier policies passed.
    Only the current best byte string is retained between trials.
    """
    import numpy as np

    source, clock, faces, epsilon = _inputs(
        X, times, triangles, epsilon, batch_tracks, max_work_bytes
    )
    if profile not in PROFILES:
        raise ValueError("Unknown mesh profile")
    if wall_seconds is not None and (
        isinstance(wall_seconds, bool)
        or not math.isfinite(float(wall_seconds))
        or wall_seconds <= 0
    ):
        raise ValueError("wall_seconds must be finite and positive")
    selected_rows = (
        [
            row
            for label in PROFILES[profile]
            for row in candidate_descriptions()
            if row["label"] == label
        ]
        if candidates is None
        else candidates
    )
    if not isinstance(selected_rows, (list, tuple)) or not 1 <= len(selected_rows) <= 12:
        raise ValueError("Mesh candidate list must contain1–12 policies")
    policies = []
    seen = set()
    for row in selected_rows:
        if not isinstance(row, dict) or not isinstance(row.get("method"), str):
            raise ValueError("Malformed mesh candidate")
        opts = _options(row.get("options", {}))
        label = row.get("label", row["method"])
        if not isinstance(label, str) or not 1 <= len(label) <= 80:
            raise ValueError("Invalid mesh candidate label")
        key = json.dumps([row["method"], opts], sort_keys=True, allow_nan=False)
        if key in seen:
            raise ValueError("Duplicate mesh candidate configuration")
        seen.add(key)
        policies.append(dict(label=label, method=row["method"], options=opts))
    # A bounded frozen source snapshot ensures every trial receives identical
    # vertices, clocks and connectivity even when the caller supplied a mmap.
    x = np.array(source, copy=True, order="C")
    clock = clock.copy()
    faces = faces.copy()
    fingerprints = _source_fingerprints()
    started = time.monotonic()
    plan = dict(
        schema=1,
        status="running",
        profile=profile,
        epsilon=epsilon,
        comparison_scope="same complete bounded mesh; no pilot extrapolation",
        objective="smallest passing complete geometry archive bytes",
        source_shape=list(x.shape),
        source_dtype=x.dtype.str,
        full_coverage=True,
        source_topology_dtype=faces.dtype.str,
        source_topology_shape=list(faces.shape),
        source_sha256=_identity(x, clock, faces),
        source_code_sha256=fingerprints,
        limits=dict(
            batch_tracks=batch_tracks,
            max_work_bytes=max_work_bytes,
            wall_seconds=wall_seconds,
            max_vertices=MAX_VERTICES,
            max_frames=MAX_FRAMES,
            max_samples=MAX_SAMPLES,
            max_faces=MAX_FACES,
        ),
        candidates=[],
        selected=None,
    )
    best = None
    best_metrics = None
    try:
        for policy in policies:
            if wall_seconds is not None and time.monotonic() - started > wall_seconds:
                raise TimeoutError("Whole mesh comparison wall deadline exhausted")
            row = dict(policy)
            try:
                blob, metrics = encode_candidate(
                    x,
                    clock,
                    faces,
                    epsilon,
                    policy["method"],
                    policy["options"],
                    batch_tracks=batch_tracks,
                    max_work_bytes=max_work_bytes,
                )
                if wall_seconds is not None and time.monotonic() - started > wall_seconds:
                    raise TimeoutError("Whole mesh comparison wall deadline exhausted")
                row.update(metrics)
                row.update(label=policy["label"], passed=True, complete_packet_bytes=len(blob))
                if best is None or len(blob) < len(best):
                    best = blob
                    best_metrics = dict(row)
                del blob
            except TimeoutError as error:
                blob = None
                row.update(
                    passed=False,
                    complete_bytes=None,
                    complete_packet_bytes=None,
                    error_type=type(error).__name__,
                    error=str(error)[:2048],
                )
                plan["candidates"].append(row)
                raise
            except (
                ValueError,
                TypeError,
                MemoryError,
                FloatingPointError,
                OverflowError,
                ImportError,
                NotImplementedError,
            ) as error:
                row.update(
                    passed=False,
                    complete_bytes=None,
                    complete_packet_bytes=None,
                    error_type=type(error).__name__,
                    error=str(error)[:2048],
                )
            plan["candidates"].append(row)
    except TimeoutError as error:
        best = None
        plan.update(status="incomplete", selected=None, elapsed_seconds=time.monotonic() - started)
        raise MeshSelectionTimeout(str(error), plan) from error
    end = _source_fingerprints()
    plan.update(
        source_code_end_sha256=end,
        source_code_unchanged=end == fingerprints,
        elapsed_seconds=time.monotonic() - started,
    )
    if end != fingerprints:
        plan["status"] = "failed"
        raise MeshSelectionFailure("Codec source changed during the full-mesh comparison", plan)
    if best is None:
        plan["status"] = "failed"
        raise MeshSelectionFailure(
            "No mesh candidate passed the complete source-sample audit", plan
        )
    plan.update(status="complete", selected=best_metrics)
    return best, plan


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _file_identity(path):
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for data in iter(lambda: handle.read(1 << 20), b""):
            digest.update(data)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError("Input changed while hashing: " + str(path))
    return dict(
        path=str(path),
        bytes=before.st_size,
        sha256=digest.hexdigest(),
        inode=before.st_ino,
        mtime_ns=before.st_mtime_ns,
    )


def _unchanged(files):
    for row in files.values():
        stat = Path(row["path"]).stat()
        if (stat.st_ino, stat.st_size, stat.st_mtime_ns) != (
            row["inode"],
            row["bytes"],
            row["mtime_ns"],
        ):
            raise ValueError("Input changed during mesh selection: " + row["path"])


def _load_inputs(paths, budget):
    import numpy as np
    from trajectory_codec.cli import NpyReader

    readers = {}
    try:
        for name, path in paths.items():
            readers[name] = NpyReader(path)
        source = readers["positions"]
        faces = readers["triangles"]
        if (
            len(source.shape) != 3
            or source.shape[2] != 3
            or source.dtype not in (np.dtype("float32"), np.dtype("float64"))
            or not 1 <= source.shape[0] <= MAX_VERTICES
            or not 1 <= source.shape[1] <= MAX_FRAMES
            or source.shape[0] * source.shape[1] > MAX_SAMPLES
        ):
            raise ValueError("Positions NPY exceeds fixed-topology mesh shape/dtype limits")
        if (
            len(faces.shape) != 2
            or faces.shape[1] != 3
            or not 1 <= faces.shape[0] <= MAX_FACES
            or faces.dtype.kind not in "iu"
        ):
            raise ValueError("Triangles NPY must be bounded integer(faces,3)")
        n, t, d = source.shape
        f = faces.shape[0]
        own = n * t * d * 48 + n * t * 16 + f * t * 16 + f * 3 * 32 + (16 << 20)
        if own > budget:
            raise MemoryError("Source NPY headers exceed full-mesh workspace before loading")
        if "times" in readers and (
            readers["times"].shape != (t,) or readers["times"].dtype != np.dtype("float64")
        ):
            raise ValueError("Times NPY must be float64 with one entry per frame")
        x = source.read(source.remaining).reshape(source.shape)
        topology = faces.read(faces.remaining).reshape(faces.shape)
        clock = readers["times"].read(t) if "times" in readers else np.arange(t, dtype=np.float64)
        return x, clock, topology
    finally:
        for reader in readers.values():
            reader.close()


def _publish(blob, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=output.name + ".", suffix=".partial", dir=output.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(blob)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser(
        "compress",
        help="Compare finite codecs on one complete bounded mesh, then publish the audited winner",
    )
    s.add_argument("input", type=Path)
    s.add_argument("--triangles", type=Path, required=True)
    s.add_argument("--times", type=Path)
    s.add_argument("--epsilon", type=float, required=True)
    s.add_argument("-o", "--output", type=Path, required=True)
    s.add_argument("--profile", choices=tuple(PROFILES), default="balanced")
    s.add_argument("--output-dir", type=Path)
    s.add_argument("--batch-tracks", type=int, default=128)
    s.add_argument("--memory-mib", type=int, default=2048)
    s.add_argument("--work-mib", type=int, default=256)
    s.add_argument("--cpu-seconds", type=int, default=600)
    s.add_argument("--wall-seconds", type=float, default=600.0)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    run = None
    run_owned = False
    alarm_installed = False
    try:
        if (
            not math.isfinite(args.epsilon)
            or args.epsilon <= 0
            or not 1 <= args.batch_tracks <= 256
            or not 1 <= args.work_mib <= args.memory_mib
            or not math.isfinite(args.wall_seconds)
            or args.wall_seconds <= 0
        ):
            raise ValueError("Invalid epsilon, batch, workspace or wall-time limit")
        # trajectory_codec.cli imports standard-library modules only until this
        # call sets affinity, BLAS environment, address space and CPU deadlines.
        from trajectory_codec.cli import set_limits

        set_limits(1, args.memory_mib, args.cpu_seconds)
        started = time.monotonic()

        def timeout(_signum, _frame):
            raise TimeoutError("Whole mesh action wall deadline exhausted")

        signal.signal(signal.SIGALRM, timeout)
        signal.setitimer(signal.ITIMER_REAL, args.wall_seconds)
        alarm_installed = True
        inputs = {
            "positions": args.input.resolve(strict=True),
            "triangles": args.triangles.resolve(strict=True),
        }
        if args.times:
            inputs["times"] = args.times.resolve(strict=True)
        output = args.output.absolute()
        run = (args.output_dir or output.with_suffix(".run")).absolute()
        reserved = {"decision.json", "evidence.json", "summary.json", "failure.json"}
        if output.exists() or output.is_symlink() or output.resolve() in inputs.values():
            raise ValueError("Mesh archive output must be new and differ from source inputs")
        if (
            run.is_symlink()
            or run.exists()
            and (not run.is_dir() or any(run.iterdir()))
            or any(
                run.resolve() == path or run.resolve() in path.parents for path in inputs.values()
            )
            or output.resolve() == run.resolve()
            or output.resolve().parent == run.resolve()
            and output.name in reserved
        ):
            raise ValueError(
                "Run directory must be fresh and not overlap inputs or reserved archive artifacts"
            )
        run.mkdir(parents=True, exist_ok=True)
        run_owned = True
        identities = {key: _file_identity(path) for key, path in inputs.items()}
        x, clock, faces = _load_inputs(inputs, args.work_mib << 20)
        remaining = args.wall_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("Wall deadline exhausted while reading mesh inputs")
        blob, plan = select_mesh_encoder(
            x,
            clock,
            faces,
            args.epsilon,
            profile=args.profile,
            batch_tracks=args.batch_tracks,
            max_work_bytes=args.work_mib << 20,
            wall_seconds=remaining,
        )
        _unchanged(identities)
        if _source_fingerprints() != plan["source_code_end_sha256"]:
            raise ValueError("Source code changed before mesh archive publication")
        import resource

        resources = dict(
            threads=1,
            affinity=sorted(os.sched_getaffinity(0)),
            hard_address_space_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
            hard_cpu_seconds=resource.getrlimit(resource.RLIMIT_CPU)[0],
            whole_action_wall_seconds=args.wall_seconds,
            packet_work_bytes=args.work_mib << 20,
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        )
        plan.update(source_files=identities, resources=resources)
        _json(run / "decision.json", plan)
        _json(run / "evidence.json", plan["candidates"])
        summary = dict(
            plan["selected"],
            status="complete",
            output=str(output),
            source_files=identities,
            comparison_scope=plan["comparison_scope"],
            source_sha256=plan["source_sha256"],
            source_code_sha256=plan["source_code_sha256"],
            resources=resources,
            seconds_including_selection=time.monotonic() - started,
            archive_sha256=hashlib.sha256(blob).hexdigest(),
        )
        _unchanged(identities)
        from trajectory_codec.mesh_archive import _publish_arrays

        encoded_summary = (
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode()
        # Stage both files before publication, then roll back our own links if
        # a disk error or wall alarm interrupts either final publication.
        _publish_arrays(
            [
                (run / "summary.json", lambda handle: handle.write(encoded_summary)),
                (output, lambda handle: handle.write(blob)),
            ]
        )
        print(
            json.dumps(
                dict(
                    status="complete",
                    output=str(output),
                    bytes=len(blob),
                    method=summary["method"],
                    run=str(run),
                )
            )
        )
        return 0
    except (ValueError, TypeError, OSError, MemoryError, TimeoutError, ImportError) as error:
        if alarm_installed:
            signal.setitimer(signal.ITIMER_REAL, 0)
        if run_owned and run is not None and run.is_dir():
            try:
                failure = dict(status="failed", error_type=type(error).__name__, error=str(error))
                if hasattr(error, "plan"):
                    failure["plan"] = error.plan
                    _json(run / "evidence.json", error.plan.get("candidates", []))
                _json(run / "failure.json", failure)
            except OSError:
                pass
        print("trajectory-mesh: " + str(error), file=sys.stderr)
        return 2
    finally:
        if alarm_installed:
            signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    raise SystemExit(main())
