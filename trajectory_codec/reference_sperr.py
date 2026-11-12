"""Optional bounded reference to the unchanged official SPERR 2D CLI.

Two predeclared original-order scalar-plane layouts may compete on calibration.
Every complete file is freshly decoded without source-array access, then the
float32 geometry is audited against all original XYZ/time/topology samples.
"""

from __future__ import annotations
import math, struct, tempfile, time
from pathlib import Path
from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime, sha as _sha

_runtime = ReferenceRuntime(ReferencePolicy('SPERR'))
_Budget = _runtime.budget
_binary = _runtime.binary
_work = _runtime.work
_shape = _runtime.shape
_inputs = _runtime.inputs
_run = _runtime.run
from trajectory_common.reference_transport import (
    pack_mesh_reference as _pack,
    hexadecimal as _hex,
    unpack_mesh_reference as _unpack_common,
)

AUTHOR_COMMIT = "9a16ab0ea3af8f4d534634a51d51d65acb9fcb37"
PROFILES = ("planes-nt", "planes-tn")
DEFAULT_WORK_BYTES = 256 << 20
MAX_STREAM_BYTES = 32 << 20
METHOD = "SPERR official 2D CPU CLI, absolute pointwise error"


def _validate(m):
    if (
        m.get("layout") != m["profile"]
        or m.get("quality_mode") != "absolute-PWE"
        or m.get("native_format") != "SPERR-2D-major0-f32"
        or type(m.get("threads")) is not int
        or m.get("threads") != 1
    ):
        raise ValueError("Malformed SPERR frozen method settings")


def _spec(shape, profile):
    n, t, _ = shape
    return ((n, t), (t, n)) if profile == "planes-nt" else ((t, n), (n, t))


def _native(payload, dims):
    if (
        len(payload) <= 10
        or payload[:2] != b"\x00\x20"
        or struct.unpack_from("<II", payload, 2) != dims
    ):
        raise ValueError("SPERR native version/float type/dimensions differ from archive")


def _decode(blob, binary, digest, max_work_bytes, budget):
    import numpy as np
    from trajectory_codec.mesh_archive import MeshRecord

    arrays, m, faces = _unpack_common(
        blob,
        max_work_bytes,
        kind="sperr-mesh-reference",
        method=METHOD,
        profiles=PROFILES,
        validate=_validate,
    )
    if m["binary_sha256"] != digest:
        raise ValueError("SPERR decoder binary differs from archived identity")
    n, t, _ = m["shape"]
    shape, dims = _spec(m["shape"], m["profile"])
    result = np.empty((n, t, 3), np.float32)
    with tempfile.TemporaryDirectory(prefix="sperr-decode-") as temp:
        directory = Path(temp)
        for axis in range(3):
            payload = arrays[f"stream{axis}"].tobytes()
            _native(payload, dims)
            source, target = directory / "stream.sperr", directory / "restored.f32"
            source.write_bytes(payload)
            _run([binary, source, "-d", "--decomp_f", target], directory, budget, n * t * 4)
            if not target.is_file() or target.stat().st_size != n * t * 4:
                raise ValueError("SPERR decoder output size differs")
            a = np.fromfile(target, dtype="<f4").reshape(shape)
            if not np.all(np.isfinite(a)):
                raise ValueError("SPERR decoded nonfinite XYZ")
            result[:, :, axis] = a if m["profile"] == "planes-nt" else a.T
            source.unlink()
            target.unlink()
    if _binary(binary)[1] != digest:
        raise ValueError("SPERR binary changed during decoding")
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
            allowed_inner_kinds=('sperr-mesh-reference',),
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
    profile="planes-nt",
    author_commit=AUTHOR_COMMIT,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
):
    import numpy as np

    budget = _Budget(wall_seconds)
    max_work_bytes = _work(max_work_bytes)
    clock, faces, own = _inputs(X, times, triangles, epsilon, max_work_bytes)
    if profile not in PROFILES:
        raise ValueError("Unknown frozen SPERR profile")
    if not _hex(author_commit, 40):
        raise ValueError("Expected pinned SPERR author commit")
    binary, digest = _binary(binary)
    epsilon = float(epsilon)
    scalar = math.nextafter(epsilon / math.sqrt(3), 0.0)
    if scalar <= 0:
        raise ValueError("epsilon too small for a positive scalar tolerance")
    shape, dims = _spec(X.shape, profile)
    started = time.monotonic()
    arrays = {}
    total = 0
    with tempfile.TemporaryDirectory(prefix="sperr-encode-") as temp:
        directory = Path(temp)
        for axis in range(3):
            source, target = directory / "input.f32", directory / "stream.sperr"
            plane = X[:, :, axis] if profile == "planes-nt" else X[:, :, axis].T
            np.ascontiguousarray(plane, dtype="<f4").tofile(source)
            _run(
                [
                    binary,
                    source,
                    "-c",
                    "--ftype",
                    32,
                    "--dims",
                    *dims,
                    "--pwe",
                    format(scalar, ".17g"),
                    "--bitstream",
                    target,
                ],
                directory,
                budget,
                MAX_STREAM_BYTES - total,
            )
            if not target.is_file() or not 0 < target.stat().st_size <= MAX_STREAM_BYTES - total:
                raise ValueError("SPERR encoder produced no bounded native stream")
            payload = target.read_bytes()
            _native(payload, dims)
            total += len(payload)
            arrays[f"stream{axis}"] = np.frombuffer(payload, np.uint8)
            source.unlink()
            target.unlink()
    if _binary(binary)[1] != digest:
        raise ValueError("SPERR binary changed during encoding")
    metadata = dict(
        schema=1,
        kind="sperr-mesh-reference",
        method=METHOD,
        shape=list(X.shape),
        dtype="<f4",
        full_coverage=True,
        profile=profile,
        layout=profile,
        quality_mode="absolute-PWE",
        threads=1,
        native_format="SPERR-2D-major0-f32",
        author_commit=author_commit,
        binary_sha256=digest,
        epsilon=epsilon,
        scalar_tolerance=scalar,
        topology="lossless-original-vertex-indices",
        external_decoder_required=True,
    )
    blob, metrics = _pack(
        X, clock, faces, arrays, metadata, total, own, started, digest, max_work_bytes, budget
    )
    metrics["options"] = dict(
        scalar_tolerance=scalar, quality_mode="absolute-PWE", dimensions=list(dims), threads=1
    )
    return blob, metrics


def encode_candidate(
    X,
    times,
    triangles,
    epsilon,
    *,
    binary,
    profile="planes-nt",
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
