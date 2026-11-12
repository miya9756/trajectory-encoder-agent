"""Pinned author Mix-Piece with bounded Java I/O, full geometry and fresh audits.

The author's PLA/grouping/quantization/native byte encoding are unchanged.
Our driver supplies binary I/O and replaces the decoder's guessed Zstd output
capacity with its bounded exact frame size, reusing the author segment parsers
and reconstruction. Flat layouts use integer sample indices, not physical time.
"""

from __future__ import annotations
import hashlib, json, math, struct, tempfile, time
from pathlib import Path
from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime, sha as _sha
from trajectory_common.reference_transport import mesh_identity

_runtime = ReferenceRuntime(ReferencePolicy('Mix-Piece'))
_Budget = _runtime.budget
_binary = _runtime.binary
_work = _runtime.work
_shape = _runtime.shape
_inputs = _runtime.inputs
_run = _runtime.run

AUTHOR_COMMIT = "f4e875c346d5986660a05d54a9d167a1cdfe023e"
PROFILES = ("flat-nt", "per-track")
DEFAULT_WORK_BYTES = 256 << 20
MAX_STREAM_BYTES = 32 << 20
NATIVE_HEADER = struct.Struct(">8siidBi")


def _budget(value):
    value = _work(value)
    if value > DEFAULT_WORK_BYTES:
        raise ValueError("Mix-Piece workspace is capped at 256 MiB")
    return value


def _scalar(epsilon):
    import numpy as np

    target = math.nextafter(float(epsilon) / math.sqrt(3), 0.0)
    with np.errstate(over="ignore", under="ignore"):
        scalar = np.float32(target)
        if float(scalar) > target:
            scalar = np.nextafter(scalar, np.float32(0))
    if not np.isfinite(scalar) or scalar <= 0:
        raise ValueError("Mix-Piece tolerance is not representable")
    return float(scalar)


def _dependencies(binary):
    path = Path(str(binary) + ".deps.json")
    if not path.is_file() or not 0 < path.stat().st_size <= 65536:
        raise ValueError("Missing bounded Mix-Piece decoder dependency manifest")
    m = json.loads(path.read_bytes())
    files = m.get("files")
    if m.get("schema") != 1 or not isinstance(files, dict) or not 1 <= len(files) <= 8:
        raise ValueError("Malformed Mix-Piece decoder dependencies")
    total = 0
    parent = binary.parent.resolve()
    for name, digest in files.items():
        if (
            not isinstance(name, str)
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("Malformed Mix-Piece decoder artifact identity")
        artifact = (parent / name).resolve(strict=True)
        if not artifact.is_relative_to(parent) or not artifact.is_file():
            raise ValueError("Decoder artifact must remain beside launcher")
        total += artifact.stat().st_size
        if total > 64 << 20:
            raise MemoryError("Mix-Piece decoder artifacts exceed 64 MiB")
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != digest:
            raise ValueError("Mix-Piece decoder dependency changed")
    return files


def _native(data, n, t, scalar, profile):
    if len(data) < NATIVE_HEADER.size:
        raise ValueError("Truncated Mix-Piece transport")
    magic, nn, tt, q, layout, count = NATIVE_HEADER.unpack_from(data)
    expected = 0 if profile == "flat-nt" else 1
    if magic != b"MIXP0001" or (nn, tt, q, layout, count) != (
        n,
        t,
        scalar,
        expected,
        1 if expected == 0 else n,
    ):
        raise ValueError("Mix-Piece native dimensions/settings differ from wrapper")
    at = NATIVE_HEADER.size
    for _ in range(count):
        if at + 4 > len(data):
            raise ValueError("Truncated Mix-Piece native stream lengths")
        size = struct.unpack_from(">i", data, at)[0]
        at += 4
        if size <= 0 or at + size > len(data):
            raise ValueError("Malformed Mix-Piece native stream partition")
        at += size
    if at != len(data):
        raise ValueError("Trailing Mix-Piece native stream bytes")


def _metadata(shape, profile, epsilon, digest, dependencies):
    return dict(
        schema=1,
        kind="mixpiece-mesh-reference",
        shape=list(shape),
        dtype="<f4",
        profile=profile,
        full_coverage=True,
        author_commit=AUTHOR_COMMIT,
        binary_sha256=digest,
        decoder_files_sha256=dependencies,
        epsilon=epsilon,
        scalar_tolerance=_scalar(epsilon),
        time_parameterization="integer sample index; exact physical timestamps stored separately",
        scalar_order="track-major/time-fast scalar planes",
        native_format="MIXP0001",
        external_decoder_required=True,
    )


def _unpack(blob, max_work_bytes):
    import numpy as np
    from trajectory_codec import container, mesh_archive

    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_STREAM_BYTES + (2 << 20):
        raise ValueError("Expected bounded complete Mix-Piece geometry archive")
    info, d = mesh_archive._layout(blob)
    _, size, _ = container.PREFIX.unpack_from(blob)
    header = json.loads(blob[container.PREFIX.size : container.PREFIX.size + size])
    m = info["metadata"]
    if (
        not isinstance(m, dict)
        or type(m.get("schema")) is not int
        or m.get("profile") not in PROFILES
    ):
        raise ValueError("Unsupported Mix-Piece method")
    n, t, _ = _shape(m.get("shape"))
    eps = m.get("epsilon")
    digest = m.get("binary_sha256")
    deps = m.get("decoder_files_sha256")
    if (
        header.get("compression") != "none"
        or isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or eps <= 0
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
        or not isinstance(deps, dict)
        or m != _metadata([n, t, 3], m["profile"], eps, digest, deps)
    ):
        raise ValueError("Malformed Mix-Piece method/quality identity")
    names = {"times", "topology", "stream0", "stream1", "stream2"}
    if set(d) != names or d["times"] != ((t,), np.dtype("<f8"), t * 8):
        raise ValueError("Mix-Piece source descriptors differ")
    for name in names - {"times"}:
        dims, dtype, length = d[name]
        if len(dims) != 1 or dtype != np.uint8 or not 0 < length <= MAX_STREAM_BYTES:
            raise ValueError("Mix-Piece components must be bounded byte vectors")
    raw = info["uncompressed_payload_bytes"]
    if raw != info["payload_bytes"] or n * t * 3 * 4 * 5 + raw * 4 + (20 << 20) > max_work_bytes:
        raise MemoryError("Mix-Piece output workspace exceeds budget")
    a, _ = container.unpack(blob, max_bytes=raw)
    for axis in range(3):
        _native(a[f"stream{axis}"].tobytes(), n, t, m["scalar_tolerance"], m["profile"])
    faces = mesh_identity(a, n, label='Mix-Piece', strict_metadata=True)
    return a, m, faces


def _decode(blob, binary, digest, dependencies, max_work_bytes, budget):
    import numpy as np
    from trajectory_codec.mesh_archive import MeshRecord

    a, m, faces = _unpack(blob, max_work_bytes)
    if digest != m["binary_sha256"] or dependencies != m["decoder_files_sha256"]:
        raise ValueError("Mix-Piece decoder binary/dependencies differ from archived identity")
    n, t, _ = m["shape"]
    result = np.empty((n, t, 3), np.float32)
    with tempfile.TemporaryDirectory(prefix="mixpiece-decode-") as temp:
        directory = Path(temp)
        for axis in range(3):
            source = directory / "stream.mixp"
            target = directory / "restored.f64"
            source.write_bytes(a[f"stream{axis}"].tobytes())
            _run([binary, "decode", source, target], directory, budget, n * t * 8)
            if not target.is_file() or target.stat().st_size != n * t * 8:
                raise ValueError("Mix-Piece decoder output size differs")
            values = np.fromfile(target, dtype="<f8").reshape(n, t)
            with np.errstate(over="ignore", invalid="ignore"):
                result[:, :, axis] = values
            source.unlink()
            target.unlink()
    if not np.all(np.isfinite(result)):
        raise ValueError("Mix-Piece decoded nonfinite float32 XYZ")
    if _binary(binary)[1] != digest or _dependencies(binary) != dependencies:
        raise ValueError("Mix-Piece decoder artifact changed during decoding")
    return MeshRecord(result, a["times"].copy(), faces.copy(), m)


def decode_archive(blob, *, binary, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=88):
    from trajectory_codec import container, mesh_topology_envelope as topology_transport

    metadata = container.packet_info(blob)['metadata']
    if isinstance(metadata, dict) and metadata.get('kind') == topology_transport.KIND:
        return topology_transport.decode_archive(
            blob,
            binary=binary,
            max_work_bytes=max_work_bytes,
            wall_seconds=wall_seconds,
            allowed_inner_kinds=('mixpiece-mesh-reference',),
        )
    budget = _Budget(wall_seconds)
    binary, digest = _binary(binary)
    dependencies = _dependencies(binary)
    return _decode(blob, binary, digest, dependencies, _budget(max_work_bytes), budget)


def _encode_payload(
    X,
    times,
    triangles,
    epsilon,
    *,
    binary,
    profile,
    author_commit=AUTHOR_COMMIT,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
):
    import numpy as np
    from trajectory_codec import api, container, mesh_metrics

    budget = _Budget(wall_seconds)
    max_work_bytes = _budget(max_work_bytes)
    clock, faces, own = _inputs(X, times, triangles, epsilon, max_work_bytes)
    if profile not in PROFILES or author_commit != AUTHOR_COMMIT:
        raise ValueError("Expected frozen Mix-Piece profile and author commit")
    epsilon = float(epsilon)
    scalar = _scalar(epsilon)
    binary, digest = _binary(binary)
    dependencies = _dependencies(binary)
    for first in range(0, len(X), 128):
        if np.max(np.abs(X[first : first + 128].astype(np.float64))) / scalar > 1 << 29:
            raise ValueError("Mix-Piece integer quantization range exceeded")
    n, t, _ = X.shape
    arrays = {}
    total = 0
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="mixpiece-encode-") as temp:
        directory = Path(temp)
        for axis in range(3):
            source = directory / "input.f64"
            target = directory / "stream.mixp"
            np.ascontiguousarray(X[:, :, axis], dtype="<f8").tofile(source)
            _run(
                [binary, "encode", source, target, n, t, format(scalar, ".17g"), profile],
                directory,
                budget,
                MAX_STREAM_BYTES - total,
            )
            if not target.is_file() or not 0 < target.stat().st_size <= MAX_STREAM_BYTES - total:
                raise ValueError("Mix-Piece encoder produced no bounded stream")
            payload = target.read_bytes()
            _native(payload, n, t, scalar, profile)
            total += len(payload)
            arrays[f"stream{axis}"] = np.frombuffer(payload, np.uint8)
            source.unlink()
            target.unlink()
    if _binary(binary)[1] != digest or _dependencies(binary) != dependencies:
        raise ValueError("Mix-Piece author artifacts changed during encoding")
    topology = container.pack({"triangles": faces}, dict(schema=1, vertices=n), compression="zstd")
    if own + (total + len(topology) + clock.nbytes) * 4 > max_work_bytes:
        raise MemoryError("Mix-Piece complete archive exceeds workspace")
    arrays.update(times=clock, topology=np.frombuffer(topology, np.uint8))
    metadata = _metadata(X.shape, profile, epsilon, digest, dependencies)
    blob = container.pack(arrays, metadata, compression="none")
    encode_seconds = time.monotonic() - started
    budget.remaining()
    metrics = dict(
        method="Mix-Piece author numerical core with bounded Java I/O transport",
        profile=profile,
        layout=profile,
        author_commit=AUTHOR_COMMIT,
        binary_sha256=digest,
        decoder_files_sha256=dependencies,
        complete_bytes=len(blob),
        author_stream_bytes=total,
        raw_coordinate_bytes=int(X.nbytes),
        raw_geometry_bytes=int(X.nbytes + clock.nbytes + faces.nbytes),
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        visible_samples=int(n * t),
        full_coverage=True,
        audit_passed=False,
        audit_status="unverified-private-payload",
        epsilon=epsilon,
        max_error=None,
        rms_error=None,
        encode_seconds=encode_seconds,
        decode_seconds=0.0,
        audit_seconds=0.0,
        normal_metrics=None,
        options=dict(scalar_tolerance=scalar, layout=profile),
        byte_scope="All author scalar streams, native headers/models/groups, exact physical times, one lossless face array and wrapper metadata",
        prediction_context="Independent XYZ sample-index series; flat-nt may fit across original track boundaries; per-track restarts each trajectory",
        total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu,
    )
    return blob, metrics


def encode_candidate(
    X,
    times,
    triangles,
    epsilon,
    *,
    binary,
    profile,
    author_commit=AUTHOR_COMMIT,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
):
    """Return a complete public packet preserving the exact source face dtype."""
    from trajectory_codec import mesh_identity

    budget = _Budget(wall_seconds)
    work = _budget(max_work_bytes)
    original_faces = mesh_identity.capture_faces(
        triangles, X.shape[0] if getattr(X, 'ndim', 0) == 3 else 0, max_work_bytes=work
    )
    clock, canonical_faces, *_ = _inputs(X, times, original_faces, epsilon, work)
    payload_work = work - original_faces.nbytes - canonical_faces.nbytes - clock.nbytes
    if payload_work < 1 << 20:
        raise MemoryError('Original topology snapshot exhausts public mesh workspace')
    left, cpu = budget.remaining()
    blob, metrics = _encode_payload(
        X,
        clock,
        canonical_faces,
        epsilon,
        binary=binary,
        profile=profile,
        author_commit=author_commit,
        max_work_bytes=payload_work,
        wall_seconds=min(left, cpu),
    )
    left, cpu = budget.remaining()
    blob, metrics = mesh_identity.finalize(
        blob,
        X,
        clock,
        original_faces,
        epsilon,
        binary=binary,
        max_work_bytes=payload_work,
        wall_seconds=min(left, cpu),
        normal_diagnostics=True,
        metrics=metrics,
    )
    metrics.update(
        raw_geometry_bytes=int(X.nbytes + clock.nbytes + original_faces.nbytes),
        raw_topology_bytes=int(original_faces.nbytes),
        total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu,
    )
    budget.remaining()
    return blob, metrics
