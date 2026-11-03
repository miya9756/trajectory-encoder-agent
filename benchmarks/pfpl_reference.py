"""Bounded optional PFPL author-core reference, with complete geometry archives.

The external binary includes the unchanged upstream f32 ABS numerical cores.
Its safety/I/O driver executes each core once, validates native chunk lengths,
uses correctly sized buffers, and initializes unused native-header padding.
This is an author-core transport adaptation, not the stock nine-run CLI.
"""
from __future__ import annotations
import json, math, struct, tempfile, time
from pathlib import Path
from benchmarks.hpez_reference import _Budget, _binary, _inputs, _run, _shape, _work

AUTHOR_COMMIT = "36f5aaef42744ed78b4d1525b03a7fb2168b363c"
PROFILES = ("abs-serial",)
DEFAULT_WORK_BYTES = 256 << 20
MAX_STREAM_BYTES = 32 << 20
METHOD = "PFPL authored f32 ABS serial core with safe native-file transport"


def _hex(value, length):
    return isinstance(value, str) and len(value) == length and all(c in "0123456789abcdef" for c in value)


def _tolerance(epsilon):
    import numpy as np
    scalar = math.nextafter(float(epsilon) / math.sqrt(3), 0.)
    if scalar <= 0 or scalar > float(np.finfo(np.float32).max):
        raise ValueError("PFPL scalar tolerance is outside finite positive float32 range")
    effective = np.float32(scalar)
    if float(effective) > scalar:
        effective = np.nextafter(effective, np.float32(0))
    if float(effective) < float(np.finfo(np.float32).tiny):
        raise ValueError("PFPL requires a normal positive float32 scalar tolerance")
    return scalar, float(effective)


def _unpack_common(blob, max_work_bytes, *, kind, method, profiles, validate):
    """Shared non-numerical geometry framing for PFPL and SPERR references."""
    import numpy as np
    from trajectory_codec import container, mesh_archive
    if not isinstance(blob, bytes) or len(blob) > MAX_STREAM_BYTES + (2 << 20):
        raise ValueError("Expected a bounded complete reference geometry archive")
    info, descriptors = mesh_archive._layout(blob)
    _, header_size, _ = container.PREFIX.unpack_from(blob)
    header = json.loads(blob[container.PREFIX.size:container.PREFIX.size + header_size])
    m = info["metadata"]
    if (header.get("compression") != "none" or not isinstance(m, dict)
            or type(m.get("schema")) is not int or m.get("schema") != 1 or m.get("kind") != kind or m.get("method") != method
            or m.get("dtype") != "<f4" or m.get("full_coverage") is not True
            or not isinstance(m.get("profile"), str) or m["profile"] not in profiles
            or m.get("external_decoder_required") is not True
            or m.get("topology") != "lossless-original-vertex-indices"):
        raise ValueError("Unsupported reference method/profile archive")
    n, t, _ = _shape(m.get("shape"))
    if (not _hex(m.get("binary_sha256"), 64) or not _hex(m.get("author_commit"), 40)
            or isinstance(m.get("epsilon"), bool) or not isinstance(m.get("epsilon"), (int, float))
            or not math.isfinite(m["epsilon"]) or m["epsilon"] <= 0
            or m.get("scalar_tolerance") != math.nextafter(m["epsilon"] / math.sqrt(3), 0.)):
        raise ValueError("Malformed reference method/quality identity")
    validate(m)
    expected = {"topology", "times", "stream0", "stream1", "stream2"}
    if set(descriptors) != expected or descriptors["times"] != ((t,), np.dtype("<f8"), t * 8):
        raise ValueError("Reference archive descriptors changed source identity")
    for name in expected - {"times"}:
        shape, dtype, length = descriptors[name]
        if len(shape) != 1 or dtype != np.uint8 or not 0 < length <= MAX_STREAM_BYTES:
            raise ValueError("Reference native streams must be bounded byte vectors")
    raw = info["uncompressed_payload_bytes"]
    if (raw != info["payload_bytes"] or raw > MAX_STREAM_BYTES + (1 << 20)
            or n * t * 3 * 4 * 4 + raw * 4 + (16 << 20) > max_work_bytes):
        raise MemoryError("Reference archive/output workspace exceeds budget")
    arrays, metadata = container.unpack(blob, max_bytes=raw)
    topology = arrays["topology"].tobytes()
    ti, td = mesh_archive._layout(topology)
    tm = ti["metadata"]
    if not isinstance(tm, dict) or tm.get("schema") != 1 or tm.get("vertices") != n or set(td) != {"triangles"}:
        raise ValueError("Malformed exact reference mesh topology")
    shape, dtype, length = td["triangles"]
    if len(shape) != 2 or shape[1] != 3 or not 1 <= shape[0] <= 16384 or dtype != np.dtype("<u4"):
        raise ValueError("Malformed exact triangle identity")
    faces, _ = container.unpack(topology, max_bytes=length)
    faces = faces["triangles"]
    if (faces.max() >= n or np.any(faces[:, 0] == faces[:, 1])
            or np.any(faces[:, 1] == faces[:, 2]) or np.any(faces[:, 0] == faces[:, 2])):
        raise ValueError("Reference archive changed original triangle index domain")
    clock = arrays["times"]
    if not np.all(np.isfinite(clock)) or not np.all(clock[1:] > clock[:-1]):
        raise ValueError("Malformed exact reference timestamps")
    return arrays, metadata, faces


def _validate(m):
    if (m.get("layout") != "planes-nt" or m.get("execution") != "serial-one-invocation"
            or m.get("native_format") != "PFPL-f32-ABS-chunk16384"
            or isinstance(m.get("effective_scalar_tolerance_f32"), bool)
            or not isinstance(m.get("effective_scalar_tolerance_f32"), (int, float))
            or m.get("effective_scalar_tolerance_f32") != _tolerance(m["epsilon"])[1]):
        raise ValueError("Malformed PFPL frozen method settings")


def _native(payload, expected, tolerance):
    if len(payload) < 18:
        raise ValueError("Truncated PFPL native stream")
    size, eb = struct.unpack_from("<qf", payload)
    if size != expected or eb != tolerance:
        raise ValueError("PFPL native shape/tolerance differs from archive")
    chunks = (size + 16383) // 16384
    head = 16 + 2 * chunks
    if len(payload) < head:
        raise ValueError("Truncated PFPL chunk table")
    lengths = struct.unpack_from(f"<{chunks}H", payload, 16)
    if (any(v == 0 or v > min(16384, size - i * 16384) for i, v in enumerate(lengths))
            or head + sum(lengths) != len(payload)):
        raise ValueError("PFPL native chunk lengths/trailing bytes differ")


def _decode(blob, binary, digest, max_work_bytes, budget):
    import numpy as np
    from trajectory_codec.mesh_archive import MeshRecord
    arrays, m, faces = _unpack_common(blob, max_work_bytes, kind="pfpl-mesh-reference", method=METHOD, profiles=PROFILES, validate=_validate)
    if m["binary_sha256"] != digest:
        raise ValueError("PFPL decoder binary differs from archived identity")
    n, t, _ = m["shape"]
    result = np.empty((n, t, 3), np.float32)
    with tempfile.TemporaryDirectory(prefix="pfpl-decode-") as temp:
        directory = Path(temp)
        for axis in range(3):
            payload = arrays[f"stream{axis}"].tobytes()
            _native(payload, n*t*4, m["effective_scalar_tolerance_f32"])
            source, target = directory/"stream.pfpl", directory/"restored.f32"
            source.write_bytes(payload)
            _run([binary, "decode", source, target], directory, budget, n*t*4)
            if not target.is_file() or target.stat().st_size != n*t*4:
                raise ValueError("PFPL decoder output size differs")
            a = np.fromfile(target, dtype="<f4").reshape(n, t)
            if not np.all(np.isfinite(a)):
                raise ValueError("PFPL decoded nonfinite XYZ")
            result[:, :, axis] = a
            source.unlink(); target.unlink()
    if _binary(binary)[1] != digest:
        raise ValueError("PFPL binary changed during decoding")
    return MeshRecord(result, arrays["times"].copy(), faces.copy(), m)


def decode_archive(blob, *, binary, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=88):
    budget = _Budget(wall_seconds); binary, digest = _binary(binary)
    return _decode(blob, binary, digest, _work(max_work_bytes), budget)


def _finish(X, clock, faces, arrays, metadata, total, own, started, binary, digest, max_work_bytes, budget, decode):
    import numpy as np
    from trajectory_codec import api, container, mesh_metrics
    topology = container.pack({"triangles": faces}, dict(schema=1, vertices=len(X)), compression="zstd")
    if own + (total + len(topology) + clock.nbytes) * 4 > max_work_bytes:
        raise MemoryError("Complete reference archive serialization exceeds workspace")
    arrays.update(times=clock, topology=np.frombuffer(topology, np.uint8))
    blob = container.pack(arrays, metadata, compression="none")
    if len(blob) > MAX_STREAM_BYTES + (2 << 20):
        raise MemoryError("Complete reference archive exceeds byte cap")
    encode_seconds = time.monotonic()-started
    started = time.monotonic(); restored = decode(blob, binary, digest, max_work_bytes, budget)
    decode_seconds = time.monotonic()-started; started = time.monotonic()
    if (restored.positions.dtype != X.dtype or restored.positions.shape != X.shape
            or not np.array_equal(restored.times, clock) or not np.array_equal(restored.triangles, faces)):
        raise ValueError("Reference archive changed mesh/source identities")
    epsilon = metadata["epsilon"]
    quality = api.audit(X, restored.positions, np.ones(X.shape[:2], bool), epsilon)
    if not quality["passed"]:
        raise ValueError(f"Fresh Euclidean error {quality['max_error']} exceeds epsilon {epsilon}")
    normals = mesh_metrics.compare_mesh(X, restored.positions, faces, times=clock, max_work_bytes=max_work_bytes)
    if normals["max_error"] > epsilon:
        raise ValueError("Independent reference mesh audit failed")
    audit_seconds = time.monotonic()-started; budget.remaining()
    metrics = dict(method=metadata["method"], profile=metadata["profile"], layout=metadata["layout"],
        author_commit=metadata["author_commit"], binary_sha256=digest, complete_bytes=len(blob), author_stream_bytes=total,
        raw_coordinate_bytes=int(X.nbytes), raw_geometry_bytes=int(X.nbytes+clock.nbytes+faces.nbytes),
        source_shape=list(X.shape), source_dtype=X.dtype.str, visible_samples=int(X.shape[0]*X.shape[1]),
        full_coverage=True, audit_passed=True, epsilon=epsilon, max_error=quality["max_error"], rms_error=quality["rms_error"],
        encode_seconds=encode_seconds, decode_seconds=decode_seconds, audit_seconds=audit_seconds, normal_metrics=normals,
        scalar_error_scope="per-coordinate epsilon/sqrt(3) rounded down, plus mandatory fresh float32 Euclidean audit",
        error_scope="all original float32 vertex samples at original times",
        byte_scope="complete native author streams, exact float64 times, original static faces and all method metadata",
        prediction_context="whole scalar planes; original vertex order; layout/profile frozen on calibration",
        total_including_author_child_cpu_seconds=budget.cpu()-budget.start_cpu)
    metrics.update({k:v for k,v in normals.items() if k.startswith("normal_")})
    return blob, metrics


def encode_candidate(X, times, triangles, epsilon, *, binary, profile="abs-serial", author_commit=AUTHOR_COMMIT,
                     max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=88):
    import numpy as np
    budget = _Budget(wall_seconds); max_work_bytes = _work(max_work_bytes)
    clock, faces, own = _inputs(X, times, triangles, epsilon, max_work_bytes)
    if profile not in PROFILES:
        raise ValueError("Unknown frozen PFPL profile")
    if not _hex(author_commit, 40):
        raise ValueError("Expected pinned PFPL author commit")
    binary, digest = _binary(binary); epsilon = float(epsilon); scalar, effective = _tolerance(epsilon)
    started = time.monotonic(); arrays = {}; total = 0
    with tempfile.TemporaryDirectory(prefix="pfpl-encode-") as temp:
        directory = Path(temp)
        for axis in range(3):
            source, target = directory/"input.f32", directory/"stream.pfpl"
            np.ascontiguousarray(X[:, :, axis], dtype="<f4").tofile(source)
            _run([binary, "encode", source, target, format(effective, ".17g")], directory, budget, MAX_STREAM_BYTES-total)
            if not target.is_file() or not 0 < target.stat().st_size <= MAX_STREAM_BYTES-total:
                raise ValueError("PFPL encoder produced no bounded native stream")
            payload = target.read_bytes(); _native(payload, X.shape[0]*X.shape[1]*4, effective)
            total += len(payload); arrays[f"stream{axis}"] = np.frombuffer(payload, np.uint8)
            source.unlink(); target.unlink()
    if _binary(binary)[1] != digest:
        raise ValueError("PFPL binary changed during encoding")
    metadata = dict(schema=1, kind="pfpl-mesh-reference", method=METHOD, shape=list(X.shape), dtype="<f4",
        full_coverage=True, profile=profile, layout="planes-nt", execution="serial-one-invocation",
        native_format="PFPL-f32-ABS-chunk16384", author_commit=author_commit, binary_sha256=digest,
        epsilon=epsilon, scalar_tolerance=scalar, effective_scalar_tolerance_f32=effective,
        topology="lossless-original-vertex-indices", external_decoder_required=True)
    blob, metrics = _finish(X, clock, faces, arrays, metadata, total, own, started, binary, digest, max_work_bytes, budget, _decode)
    metrics["options"] = dict(scalar_tolerance=scalar, effective_scalar_tolerance_f32=effective, chunk_bytes=16384, invocations=1, threads=1)
    return blob, metrics
