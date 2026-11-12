"""Bounded stream transport adapter to the pinned official MDZ algorithms.

The upstream benchmark computes compressed sizes in memory. Our external C++
transport retains the authored adaptive selection/predictors and serializes every
native batch, method/cluster setting and exact shared first-frame predictor.
It is an author-algorithm adaptation, not the original standalone CLI format.
"""

from __future__ import annotations
import json, math, tempfile, time
from pathlib import Path
from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime, sha as _sha
from trajectory_common.reference_transport import mesh_identity
from trajectory_common.mdz_policy import unsafe_full_probe

_runtime = ReferenceRuntime(ReferencePolicy('MDZ'))
_Budget = _runtime.budget
_binary = _runtime.binary
_work = _runtime.work
_shape = _runtime.shape
_inputs = _runtime.inputs
_run = _runtime.run

DEFAULT_WORK_BYTES = 256 << 20
MAX_STREAM_BYTES = 32 << 20
AUTHOR_COMMIT = "db2eca3ea8ae526ee1328649a1caf1a691b45873"
PROFILES = {"adp-batch10": 10, "adp-full": 0}


def _unpack(blob, max_work_bytes):
    import numpy as np
    from trajectory_codec import container, mesh_archive

    if not isinstance(blob, bytes) or len(blob) > MAX_STREAM_BYTES + (2 << 20):
        raise ValueError("Expected a bounded complete MDZ geometry archive")
    info, descriptors = mesh_archive._layout(blob)
    _, header_size, _ = container.PREFIX.unpack_from(blob)
    header = json.loads(blob[container.PREFIX.size : container.PREFIX.size + header_size])
    m = info["metadata"]
    if (
        header.get("compression") != "none"
        or not isinstance(m, dict)
        or m.get("schema") != 1
        or m.get("kind") != "mdz-mesh-reference"
        or m.get("dtype") != "<f4"
        or m.get("full_coverage") is not True
        or m.get("profile") not in PROFILES
        or m.get("batch_size") != PROFILES.get(m.get("profile"))
        or m.get("adaptive_method") != -1
        or m.get("block_size") != 128
        or m.get("quantbin_count") != 1024
    ):
        raise ValueError("Unsupported MDZ geometry archive")
    n, t, _ = _shape(m.get("shape"))
    specs = [((t, n), (t, n))] * 3
    if m.get("layout") != "planes-tn":
        raise ValueError("MDZ archive changed scalar-plane ordering")
    if (
        not isinstance(m.get("binary_sha256"), str)
        or len(m["binary_sha256"]) != 64
        or any(c not in "0123456789abcdef" for c in m["binary_sha256"])
        or not isinstance(m.get("author_commit"), str)
        or len(m["author_commit"]) != 40
        or any(c not in "0123456789abcdef" for c in m["author_commit"])
        or isinstance(m.get("epsilon"), bool)
        or not isinstance(m.get("epsilon"), (int, float))
        or not math.isfinite(m["epsilon"])
        or m["epsilon"] <= 0
        or m.get("scalar_tolerance") != math.nextafter(m["epsilon"] / math.sqrt(3), 0.0)
    ):
        raise ValueError("Malformed MDZ method/quality identity")
    expected = {"topology", "times", *(f"stream{i}" for i in range(len(specs)))}
    if set(descriptors) != expected or descriptors["times"] != ((t,), np.dtype("<f8"), t * 8):
        raise ValueError("MDZ archive array descriptors differ from source identity")
    for name in expected - {"times"}:
        shape, dtype, length = descriptors[name]
        if len(shape) != 1 or dtype != np.uint8 or not 0 < length <= MAX_STREAM_BYTES:
            raise ValueError("MDZ nested streams must be bounded byte vectors")
    raw = info["uncompressed_payload_bytes"]
    if (
        raw != info["payload_bytes"]
        or raw > MAX_STREAM_BYTES + (1 << 20)
        or n * t * 3 * 4 * 4 + raw * 4 + (16 << 20) > max_work_bytes
    ):
        raise MemoryError("MDZ archive/output workspace exceeds budget")
    arrays, metadata = container.unpack(blob, max_bytes=raw)
    faces = mesh_identity(arrays, n, label='MDZ')
    return arrays, metadata, faces, specs


def _decode(blob, binary, digest, max_work_bytes, budget):
    import numpy as np
    from trajectory_codec.mesh_archive import MeshRecord

    arrays, m, faces, specs = _unpack(blob, max_work_bytes)
    if digest != m["binary_sha256"]:
        raise ValueError("MDZ decoder binary differs from archived identity")
    n, t, _ = m["shape"]
    result = np.empty((n, t, 3), np.float32)
    with tempfile.TemporaryDirectory(prefix="mdz-decode-") as temp:
        directory = Path(temp)
        for axis in range(3):
            stream = directory / "stream.mdzp"
            target = directory / "restored.f32"
            stream.write_bytes(arrays[f"stream{axis}"].tobytes())
            _run([binary, "decode", stream, target], directory, budget, n * t * 4)
            if not target.is_file() or target.stat().st_size != n * t * 4:
                raise ValueError("MDZ decoder output size differs")
            a = np.fromfile(target, dtype="<f4").reshape(t, n)
            if not np.all(np.isfinite(a)):
                raise ValueError("MDZ decoded nonfinite XYZ")
            result[:, :, axis] = a.T
            stream.unlink()
            target.unlink()
    if _binary(binary)[1] != digest:
        raise ValueError("MDZ binary changed during decoding")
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
            allowed_inner_kinds=('mdz-mesh-reference',),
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
    profile,
    author_commit=AUTHOR_COMMIT,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
    _context=None,
    _max_bytes=None,
):
    import numpy as np
    from trajectory_codec import container
    from trajectory_common.reference_encoding import EncodingWork, validate_byte_limit

    validate_byte_limit(_max_bytes)
    context = _context or EncodingWork((0, 0, 0), 0, max_work_bytes)
    context.increment("payload_builds")
    budget = _Budget(wall_seconds)
    max_work_bytes = _work(max_work_bytes)
    clock, faces, own = _inputs(X, times, triangles, epsilon, max_work_bytes)
    if profile not in PROFILES:
        raise ValueError("Unknown frozen MDZ profile")
    if profile == 'adp-full' and unsafe_full_probe(X.shape[1]):
        raise ValueError(
            'MDZ adp-full has an unsafe adaptive probe on11..18 frames; use adp-batch10'
        )
    if (
        not isinstance(author_commit, str)
        or len(author_commit) != 40
        or any(c not in "0123456789abcdef" for c in author_commit)
    ):
        raise ValueError("Expected pinned MDZ author commit")
    binary, digest = _binary(binary)
    epsilon = float(epsilon)
    scalar = math.nextafter(epsilon / math.sqrt(3), 0.0)
    if scalar <= 0:
        raise ValueError("epsilon too small for scalar bound")
    n, t, _ = X.shape
    arrays = {}
    total = 0
    started = time.monotonic()
    # These bytes appear unchanged in the uncompressed complete container.
    # Omit all undecided streams and framing from the lower bound.
    topology = context.topology(faces, n) if _max_bytes is not None else None
    mandatory = len(topology) + clock.nbytes if topology is not None else 0
    if topology is not None and own + mandatory * 4 > max_work_bytes:
        raise MemoryError('MDZ mandatory archive bytes exceed workspace')
    context.check_bound(mandatory, _max_bytes, 'mdz mandatory clock/topology')
    with tempfile.TemporaryDirectory(prefix="mdz-encode-") as temp:
        directory = Path(temp)
        for axis in range(3):
            source = directory / "input.f32"
            target = directory / "stream.mdzp"
            np.ascontiguousarray(X[:, :, axis].T, dtype="<f4").tofile(source)
            context.increment("author_encode_streams")
            _run(
                [
                    binary,
                    "encode",
                    source,
                    target,
                    t,
                    n,
                    format(scalar, ".17g"),
                    PROFILES[profile],
                    -1,
                ],
                directory,
                budget,
                MAX_STREAM_BYTES - total,
            )
            if not target.is_file() or not 0 < target.stat().st_size <= MAX_STREAM_BYTES - total:
                raise ValueError("MDZ encoder produced no bounded stream")
            payload = target.read_bytes()
            total += len(payload)
            arrays[f"stream{axis}"] = np.frombuffer(payload, np.uint8)
            source.unlink()
            target.unlink()
            context.check_bound(mandatory + total, _max_bytes, f'mdz completed axis {axis}')
    if _binary(binary)[1] != digest:
        raise ValueError("MDZ binary changed during encoding")
    if topology is None:
        topology = context.topology(faces, n)
    if own + (total + len(topology) + clock.nbytes) * 4 > max_work_bytes:
        raise MemoryError("MDZ complete archive exceeds workspace")
    arrays.update(times=clock, topology=np.frombuffer(topology, np.uint8))
    metadata = dict(
        schema=1,
        kind="mdz-mesh-reference",
        shape=list(X.shape),
        dtype="<f4",
        full_coverage=True,
        layout="planes-tn",
        profile=profile,
        batch_size=PROFILES[profile],
        adaptive_method=-1,
        block_size=128,
        quantbin_count=1024,
        author_commit=author_commit,
        binary_sha256=digest,
        epsilon=epsilon,
        scalar_tolerance=scalar,
        method="MDZ authored adaptive algorithm with self-contained transport",
        external_decoder_required=True,
        seed_scope="Exact first-frame scalar positions are included losslessly when MT uses them; selected methods and cluster levels are transmitted",
    )
    blob = container.pack(arrays, metadata, compression="none")
    encode_seconds = time.monotonic() - started
    metrics = dict(
        method=metadata["method"],
        profile=profile,
        layout="planes-tn",
        author_commit=author_commit,
        binary_sha256=digest,
        options=dict(
            batch_size=PROFILES[profile],
            method=-1,
            block_size=128,
            quantbin_count=1024,
            scalar_tolerance=scalar,
        ),
        complete_bytes=len(blob),
        author_stream_bytes=total,
        raw_coordinate_bytes=int(X.nbytes),
        raw_geometry_bytes=int(X.nbytes + clock.nbytes + faces.nbytes),
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        visible_samples=int(n * t),
        full_coverage=True,
        audit_passed=False,
        audit_status="unverified-payload",
        epsilon=epsilon,
        max_error=None,
        rms_error=None,
        encode_seconds=encode_seconds,
        decode_seconds=0.0,
        audit_seconds=0.0,
        normal_metrics=None,
        normal_diagnostics_performed=False,
        scalar_error_scope="eps/sqrt(3) absolute per scalar, rounded toward zero; complete XYZ source audit required",
        byte_scope="Complete authored MDZ native batches, selected methods, cluster levels, exact predictor seeds, times, static faces and transport headers",
        prediction_context="Whole original-order scalar planes (T,N), adaptive batch profile frozen on calibration",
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
    normal_diagnostics=True,
    _context=None,
):
    """Build, freshly decode and independently audit a complete source archive."""
    from trajectory_common.reference_encoding import EncodingWork, boolean

    boolean(normal_diagnostics, 'normal_diagnostics')
    budget = _Budget(wall_seconds)
    work = _work(max_work_bytes)
    from trajectory_codec import mesh_identity

    original_faces = mesh_identity.capture_faces(
        triangles, X.shape[0] if getattr(X, 'ndim', 0) == 3 else 0, max_work_bytes=work
    )
    clock, canonical_faces, *_ = _inputs(X, times, original_faces, epsilon, work)
    payload_work = work - original_faces.nbytes - canonical_faces.nbytes - clock.nbytes
    if payload_work < 1 << 20:
        raise MemoryError('Original topology snapshot exhausts public mesh workspace')
    context = _context or EncodingWork((0, 0, 0), 0, work)
    before = context.snapshot()
    blob, metrics = _encode_payload(
        X,
        clock,
        canonical_faces,
        epsilon,
        binary=binary,
        profile=profile,
        author_commit=author_commit,
        max_work_bytes=payload_work,
        wall_seconds=budget.remaining()[0],
        _context=context,
    )
    binary, digest = _binary(binary)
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
        normal_diagnostics=normal_diagnostics,
        metrics=metrics,
        audit_counter=context.increment,
    )
    budget.remaining()
    metrics.update(
        raw_geometry_bytes=int(X.nbytes + clock.nbytes + original_faces.nbytes),
        raw_topology_bytes=int(original_faces.nbytes),
        execution_counters=context.delta(before),
        total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu,
    )
    return blob, metrics
