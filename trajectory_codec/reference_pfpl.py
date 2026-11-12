"""Bounded optional PFPL author-core reference, with complete geometry archives.

The external binary includes the unchanged upstream f32 ABS numerical cores.
Its safety/I/O driver executes each core once, validates native chunk lengths,
uses correctly sized buffers, and initializes unused native-header padding.
This is an author-core transport adaptation, not the stock nine-run CLI.
"""

from __future__ import annotations
import json, math, struct, tempfile, time
from pathlib import Path
from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime, sha as _sha
from trajectory_common.reference_transport import (
    pack_mesh_reference as _pack,
    unpack_mesh_reference as _unpack_common,
)

_runtime = ReferenceRuntime(ReferencePolicy("PFPL"))
_Budget = _runtime.budget
_binary = _runtime.binary
_work = _runtime.work
_shape = _runtime.shape
_inputs = _runtime.inputs
_run = _runtime.run

AUTHOR_COMMIT = "36f5aaef42744ed78b4d1525b03a7fb2168b363c"
PROFILES = ("abs-serial",)
DEFAULT_WORK_BYTES = 256 << 20
MAX_STREAM_BYTES = 32 << 20
METHOD = "PFPL authored f32 ABS serial core with safe native-file transport"


def _hex(value, length):
    return (
        isinstance(value, str)
        and len(value) == length
        and all(c in "0123456789abcdef" for c in value)
    )


def _tolerance(epsilon):
    import numpy as np

    scalar = math.nextafter(float(epsilon) / math.sqrt(3), 0.0)
    if scalar <= 0 or scalar > float(np.finfo(np.float32).max):
        raise ValueError("PFPL scalar tolerance is outside finite positive float32 range")
    effective = np.float32(scalar)
    if float(effective) > scalar:
        effective = np.nextafter(effective, np.float32(0))
    if float(effective) < float(np.finfo(np.float32).tiny):
        raise ValueError("PFPL requires a normal positive float32 scalar tolerance")
    return scalar, float(effective)


def _validate(m):
    if (
        m.get("layout") != "planes-nt"
        or m.get("execution") != "serial-one-invocation"
        or m.get("native_format") != "PFPL-f32-ABS-chunk16384"
        or isinstance(m.get("effective_scalar_tolerance_f32"), bool)
        or not isinstance(m.get("effective_scalar_tolerance_f32"), (int, float))
        or m.get("effective_scalar_tolerance_f32") != _tolerance(m["epsilon"])[1]
    ):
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
    if any(v == 0 or v > min(16384, size - i * 16384) for i, v in enumerate(lengths)) or head + sum(
        lengths
    ) != len(payload):
        raise ValueError("PFPL native chunk lengths/trailing bytes differ")


def _decode(blob, binary, digest, max_work_bytes, budget):
    import numpy as np
    from trajectory_codec.mesh_archive import MeshRecord

    arrays, m, faces = _unpack_common(
        blob,
        max_work_bytes,
        kind="pfpl-mesh-reference",
        method=METHOD,
        profiles=PROFILES,
        validate=_validate,
    )
    if m["binary_sha256"] != digest:
        raise ValueError("PFPL decoder binary differs from archived identity")
    n, t, _ = m["shape"]
    result = np.empty((n, t, 3), np.float32)
    with tempfile.TemporaryDirectory(prefix="pfpl-decode-") as temp:
        directory = Path(temp)
        for axis in range(3):
            payload = arrays[f"stream{axis}"].tobytes()
            _native(payload, n * t * 4, m["effective_scalar_tolerance_f32"])
            source, target = directory / "stream.pfpl", directory / "restored.f32"
            source.write_bytes(payload)
            _run([binary, "decode", source, target], directory, budget, n * t * 4)
            if not target.is_file() or target.stat().st_size != n * t * 4:
                raise ValueError("PFPL decoder output size differs")
            a = np.fromfile(target, dtype="<f4").reshape(n, t)
            if not np.all(np.isfinite(a)):
                raise ValueError("PFPL decoded nonfinite XYZ")
            result[:, :, axis] = a
            source.unlink()
            target.unlink()
    if _binary(binary)[1] != digest:
        raise ValueError("PFPL binary changed during decoding")
    return MeshRecord(result, arrays["times"].copy(), faces.copy(), m)


def decode_archive(blob, *, binary, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=88):
    from trajectory_codec import container, mesh_topology_envelope as topology_transport

    metadata = container.packet_info(blob)['metadata']
    if isinstance(metadata, dict) and metadata.get('kind') == topology_transport.KIND:
        return topology_transport.decode_archive(
            blob,
            binary=binary,
            max_work_bytes=max_work_bytes,
            wall_seconds=wall_seconds,
            allowed_inner_kinds=('pfpl-mesh-reference',),
        )
    budget = _Budget(wall_seconds)
    binary, digest = _binary(binary)
    return _decode(blob, binary, digest, _work(max_work_bytes), budget)


def _encode_payload(
    X,
    times,
    triangles,
    epsilon,
    *,
    binary,
    profile="abs-serial",
    author_commit=AUTHOR_COMMIT,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
):
    import numpy as np

    budget = _Budget(wall_seconds)
    max_work_bytes = _work(max_work_bytes)
    clock, faces, own = _inputs(X, times, triangles, epsilon, max_work_bytes)
    if profile not in PROFILES:
        raise ValueError("Unknown frozen PFPL profile")
    if not _hex(author_commit, 40):
        raise ValueError("Expected pinned PFPL author commit")
    binary, digest = _binary(binary)
    epsilon = float(epsilon)
    scalar, effective = _tolerance(epsilon)
    started = time.monotonic()
    arrays = {}
    total = 0
    with tempfile.TemporaryDirectory(prefix="pfpl-encode-") as temp:
        directory = Path(temp)
        for axis in range(3):
            source, target = directory / "input.f32", directory / "stream.pfpl"
            np.ascontiguousarray(X[:, :, axis], dtype="<f4").tofile(source)
            _run(
                [binary, "encode", source, target, format(effective, ".17g")],
                directory,
                budget,
                MAX_STREAM_BYTES - total,
            )
            if not target.is_file() or not 0 < target.stat().st_size <= MAX_STREAM_BYTES - total:
                raise ValueError("PFPL encoder produced no bounded native stream")
            payload = target.read_bytes()
            _native(payload, X.shape[0] * X.shape[1] * 4, effective)
            total += len(payload)
            arrays[f"stream{axis}"] = np.frombuffer(payload, np.uint8)
            source.unlink()
            target.unlink()
    if _binary(binary)[1] != digest:
        raise ValueError("PFPL binary changed during encoding")
    metadata = dict(
        schema=1,
        kind="pfpl-mesh-reference",
        method=METHOD,
        shape=list(X.shape),
        dtype="<f4",
        full_coverage=True,
        profile=profile,
        layout="planes-nt",
        execution="serial-one-invocation",
        native_format="PFPL-f32-ABS-chunk16384",
        author_commit=author_commit,
        binary_sha256=digest,
        epsilon=epsilon,
        scalar_tolerance=scalar,
        effective_scalar_tolerance_f32=effective,
        topology="lossless-original-vertex-indices",
        external_decoder_required=True,
    )
    blob, metrics = _pack(
        X, clock, faces, arrays, metadata, total, own, started, digest, max_work_bytes, budget
    )
    metrics["options"] = dict(
        scalar_tolerance=scalar,
        effective_scalar_tolerance_f32=effective,
        chunk_bytes=16384,
        invocations=1,
        threads=1,
    )
    return blob, metrics


def encode_candidate(
    X,
    times,
    triangles,
    epsilon,
    *,
    binary,
    profile="abs-serial",
    author_commit=AUTHOR_COMMIT,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
):
    """Return a complete public packet preserving the exact source face dtype."""
    from trajectory_codec import mesh_identity

    budget = _Budget(wall_seconds)
    work = _work(max_work_bytes)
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
