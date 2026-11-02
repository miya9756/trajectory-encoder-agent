"""Bounded adapter to the unmodified HPEZ / QoZ 2.0 author executable.

This optional scientific-array reference is not a native mesh codec or a
reimplementation of HPEZ. The caller must additionally install whole-process
limits. Every accepted result freshly decodes complete author streams and audits
all original float32 vertex samples; topology and clocks are lossless.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import tempfile
import time

LAYOUTS = ("planes-nt", "planes-tn", "joint-dnt")
DEFAULT_WORK_BYTES = 256 << 20
MAX_STREAM_BYTES = 32 << 20
MAX_TRANSIENT_BYTES = 96 << 20
MAX_BINARY_BYTES = 64 << 20
AUTHOR_COMMIT = "a506cb0b1599f810c6f56e75edfdc418f9fd226f"


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _binary(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file() or not os.access(path, os.X_OK) or not 0 < path.stat().st_size <= MAX_BINARY_BYTES:
        raise ValueError("Expected a bounded executable HPEZ author binary")
    return path, _sha(path)


def _work(value):
    if type(value) is not int or not 1 << 20 <= value <= 2 << 30:
        raise ValueError("max_work_bytes must be an integer from 1 MiB to 2 GiB")
    return value


class _Budget:
    def __init__(self, wall_seconds):
        if isinstance(wall_seconds, bool) or not isinstance(wall_seconds, (int, float)) or not math.isfinite(wall_seconds) or wall_seconds <= 0:
            raise ValueError("wall_seconds must be finite and positive")
        self.deadline = time.monotonic() + wall_seconds
        self.start_cpu = self.cpu()
        self.commands = []

    @staticmethod
    def cpu():
        a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
        return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime

    def remaining(self):
        wall = self.deadline - time.monotonic()
        cpu = 90 - (self.cpu() - self.start_cpu)
        if wall <= 0 or cpu < 1:
            raise TimeoutError("HPEZ whole-candidate CPU/wall budget exhausted")
        return wall, max(1, math.floor(cpu))


def _run(command, directory, budget, file_limit):
    wall, cpu = budget.remaining()
    file_limit = min(MAX_STREAM_BYTES, int(file_limit))
    if file_limit < 1:
        raise MemoryError("HPEZ stream/disk allowance exhausted")
    # The author CLI also writes diagnostics: tiny numerical fixtures still
    # need a bounded log allowance independent of their decoded byte count.
    file_limit = max(64 << 10, file_limit)

    def child_limits():
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        for what, requested in ((resource.RLIMIT_AS, 1 << 30),
                                (resource.RLIMIT_CPU, cpu),
                                (resource.RLIMIT_FSIZE, file_limit)):
            _, hard = resource.getrlimit(what)
            value = requested if hard == resource.RLIM_INFINITY else min(requested, hard)
            resource.setrlimit(what, (value, value))

    env = dict(os.environ)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "OMP_THREAD_LIMIT"):
        env[name] = "1"
    log = directory / "author.log"
    if log.exists():
        raise ValueError("HPEZ log path must be fresh")
    budget.commands.append([str(a) for a in command])
    started = time.monotonic()
    try:
        with log.open("xb") as handle:
            run = subprocess.run([str(a) for a in command], cwd=directory, env=env,
                                 stdin=subprocess.DEVNULL, stdout=handle,
                                 stderr=subprocess.STDOUT, timeout=wall,
                                 preexec_fn=child_limits, check=False)
        elapsed = time.monotonic() - started
        if run.returncode:
            with log.open("rb") as handle:
                handle.seek(max(0, log.stat().st_size - 2048))
                reason = handle.read(2048).decode(errors="replace")
            raise RuntimeError(f"HPEZ author executable exited {run.returncode}: {reason}")
        if sum(p.stat().st_size for p in directory.iterdir() if p.is_file()) > MAX_TRANSIENT_BYTES:
            raise MemoryError("HPEZ temporary files exceed 96 MiB")
        budget.remaining()
        return elapsed
    except subprocess.TimeoutExpired as error:
        raise TimeoutError("HPEZ author command exceeded whole-candidate wall deadline") from error
    finally:
        log.unlink(missing_ok=True)


def _shape(shape):
    if (not isinstance(shape, (list, tuple)) or len(shape) != 3
            or any(type(v) is not int for v in shape)):
        raise ValueError("Expected an explicit mesh source shape")
    n, t, d = shape
    if not 1 <= n <= 8192 or not 1 <= t <= 4096 or n * t > 1_048_576 or d != 3:
        raise ValueError("HPEZ mesh shape exceeds the bounded reference interface")
    return n, t, d


def _inputs(X, times, triangles, epsilon, max_work_bytes):
    import numpy as np
    if not isinstance(X, np.ndarray) or X.dtype != np.float32 or X.ndim != 3:
        raise ValueError("HPEZ reference requires float32 XYZ ndarray input")
    n, t, _ = _shape(list(X.shape))
    if (not isinstance(triangles, np.ndarray) or triangles.ndim != 2
            or triangles.shape[1] != 3 or triangles.dtype.kind not in "iu"
            or not 1 <= len(triangles) <= 16384):
        raise ValueError("Expected bounded integer triangle connectivity")
    own = X.nbytes * 4 + n * t * 16 + len(triangles) * t * 16 + (16 << 20)
    if own > max_work_bytes:
        raise MemoryError("HPEZ full-field audit preflight exceeds workspace")
    if (isinstance(epsilon, (bool, np.bool_)) or not isinstance(epsilon, (int, float, np.number))
            or not math.isfinite(float(epsilon)) or epsilon <= 0):
        raise ValueError("epsilon must be finite and positive")
    if (triangles.min() < 0 or triangles.max() >= n
            or np.any(triangles[:, 0] == triangles[:, 1])
            or np.any(triangles[:, 1] == triangles[:, 2])
            or np.any(triangles[:, 0] == triangles[:, 2])):
        raise ValueError("Triangle indices must name distinct original vertices")
    clock = np.asarray(times)
    if (clock.shape != (t,) or clock.dtype != np.float64
            or not np.all(np.isfinite(clock)) or not np.all(clock[1:] > clock[:-1])):
        raise ValueError("Expected exact float64 strictly increasing timestamps")
    for first in range(0, n, 128):
        if not np.all(np.isfinite(X[first:first + 128])):
            raise ValueError("HPEZ mesh reference requires every vertex at every time")
    return np.ascontiguousarray(clock, dtype="<f8"), np.ascontiguousarray(triangles, dtype="<u4"), own


def _stream_specs(shape, layout):
    n, t, _ = _shape(shape)
    if layout == "planes-nt":
        return [((n, t), (t, n))] * 3
    if layout == "planes-tn":
        return [((t, n), (n, t))] * 3
    if layout == "joint-dnt":
        return [((3, n, t), (t, n, 3))]
    raise ValueError("Unknown frozen HPEZ layout")


def _unpack(blob, max_work_bytes):
    import numpy as np
    from trajectory_codec import container, mesh_archive
    if not isinstance(blob, bytes) or len(blob) > MAX_STREAM_BYTES + (2 << 20):
        raise ValueError("Expected a bounded complete HPEZ geometry archive")
    info, descriptors = mesh_archive._layout(blob)
    _, header_size, _ = container.PREFIX.unpack_from(blob)
    header = json.loads(blob[container.PREFIX.size:container.PREFIX.size + header_size])
    m = info["metadata"]
    if (header.get("compression") != "none" or not isinstance(m, dict)
            or m.get("schema") != 1 or m.get("kind") != "hpez-mesh-reference"
            or m.get("dtype") != "<f4" or m.get("full_coverage") is not True
            or m.get("quality_level") != 4 or m.get("tuning_target") != "CR"):
        raise ValueError("Unsupported HPEZ geometry archive")
    n, t, _ = _shape(m.get("shape"))
    specs = _stream_specs(m["shape"], m.get("layout"))
    if (not isinstance(m.get("binary_sha256"), str) or len(m["binary_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in m["binary_sha256"])
            or not isinstance(m.get("author_commit"), str) or len(m["author_commit"]) != 40
            or any(c not in "0123456789abcdef" for c in m["author_commit"])
            or isinstance(m.get("epsilon"), bool)
            or not isinstance(m.get("epsilon"), (int, float))
            or not math.isfinite(m["epsilon"]) or m["epsilon"] <= 0
            or m.get("scalar_tolerance") != math.nextafter(m["epsilon"] / math.sqrt(3), 0.0)):
        raise ValueError("Malformed HPEZ method/quality identity")
    expected = {"topology", "times", *(f"stream{i}" for i in range(len(specs)))}
    if set(descriptors) != expected or descriptors["times"] != ((t,), np.dtype("<f8"), t * 8):
        raise ValueError("HPEZ archive array descriptors differ from source identity")
    for name in expected - {"times"}:
        shape, dtype, length = descriptors[name]
        if len(shape) != 1 or dtype != np.uint8 or not 0 < length <= MAX_STREAM_BYTES:
            raise ValueError("HPEZ nested streams must be bounded byte vectors")
    raw = info["uncompressed_payload_bytes"]
    if (raw != info["payload_bytes"] or raw > MAX_STREAM_BYTES + (1 << 20)
            or n * t * 3 * 4 * 4 + raw * 4 + (16 << 20) > max_work_bytes):
        raise MemoryError("HPEZ archive/output workspace exceeds budget")
    arrays, metadata = container.unpack(blob, max_bytes=raw)
    topology = arrays["topology"].tobytes()
    ti, td = mesh_archive._layout(topology)
    tm = ti["metadata"]
    if (not isinstance(tm, dict) or tm.get("schema") != 1 or tm.get("vertices") != n
            or set(td) != {"triangles"}):
        raise ValueError("Malformed exact HPEZ mesh topology")
    shape, dtype, length = td["triangles"]
    if len(shape) != 2 or shape[1] != 3 or not 1 <= shape[0] <= 16384 or dtype != np.dtype("<u4"):
        raise ValueError("Malformed triangle identity in HPEZ archive")
    faces, _ = container.unpack(topology, max_bytes=length)
    faces = faces["triangles"]
    if (faces.max() >= n or np.any(faces[:, 0] == faces[:, 1])
            or np.any(faces[:, 1] == faces[:, 2]) or np.any(faces[:, 0] == faces[:, 2])):
        raise ValueError("HPEZ archive changed original triangle index domain")
    clock = arrays["times"]
    if not np.all(np.isfinite(clock)) or not np.all(clock[1:] > clock[:-1]):
        raise ValueError("Malformed exact HPEZ timestamps")
    return arrays, metadata, faces, specs


def _decode(blob, binary, digest, max_work_bytes, budget):
    import numpy as np
    from trajectory_codec.mesh_archive import MeshRecord
    arrays, m, faces, specs = _unpack(blob, max_work_bytes)
    if digest != m["binary_sha256"]:
        raise ValueError("HPEZ decoder binary differs from the archived identity")
    n, t, _ = m["shape"]
    result = np.empty((n, t, 3), np.float32)
    with tempfile.TemporaryDirectory(prefix="hpez-decode-") as temp:
        directory = Path(temp)
        for i, (shape, dims) in enumerate(specs):
            stream = directory / "stream.qoz"
            target = directory / "restored.f32"
            stream.write_bytes(arrays[f"stream{i}"].tobytes())
            expected = math.prod(shape) * 4
            _run([binary, "-f", "-z", stream, "-o", target, f"-{len(dims)}", *dims],
                 directory, budget, expected)
            if not target.is_file() or target.stat().st_size != expected:
                raise ValueError("HPEZ author decoder returned the wrong output size")
            a = np.fromfile(target, dtype="<f4").reshape(shape)
            if not np.all(np.isfinite(a)):
                raise ValueError("HPEZ decoded a nonfinite source position")
            if m["layout"] == "planes-nt":
                result[:, :, i] = a
            elif m["layout"] == "planes-tn":
                result[:, :, i] = a.T
            else:
                result[:] = a.transpose(1, 2, 0)
            del a
            stream.unlink()
            target.unlink()
    if _sha(binary) != digest:
        raise ValueError("HPEZ decoder binary changed during decoding")
    return MeshRecord(result, arrays["times"].copy(), faces.copy(), m)


def decode_archive(blob, *, binary, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=120):
    """Decode from complete archive and pinned author executable only."""
    budget = _Budget(wall_seconds)
    binary, digest = _binary(binary)
    return _decode(blob, binary, digest, _work(max_work_bytes), budget)


def encode_candidate(X, times, triangles, epsilon, *, binary, layout,
                     author_commit=AUTHOR_COMMIT, max_work_bytes=DEFAULT_WORK_BYTES,
                     wall_seconds=120):
    """Run official full-q4 HPEZ, frame complete bytes, freshly decode and audit."""
    import numpy as np
    from trajectory_codec import api, container, mesh_metrics
    budget = _Budget(wall_seconds)
    max_work_bytes = _work(max_work_bytes)
    clock, faces, own = _inputs(X, times, triangles, epsilon, max_work_bytes)
    specs = _stream_specs(list(X.shape), layout)
    if not isinstance(author_commit, str) or len(author_commit) != 40 or any(c not in "0123456789abcdef" for c in author_commit):
        raise ValueError("Expected a pinned 40-hex author commit")
    binary, digest = _binary(binary)
    epsilon = float(epsilon)
    scalar = math.nextafter(epsilon / math.sqrt(3), 0.0)
    if scalar <= 0:
        raise ValueError("epsilon is too small for a positive scalar tolerance")
    started = time.monotonic()
    arrays = {}
    total = 0
    with tempfile.TemporaryDirectory(prefix="hpez-encode-") as temp:
        directory = Path(temp)
        for i, (shape, dims) in enumerate(specs):
            if layout == "joint-dnt":
                a = np.ascontiguousarray(X.transpose(2, 0, 1), dtype="<f4")
            else:
                a = np.ascontiguousarray(X[:, :, i] if layout == "planes-nt" else X[:, :, i].T, dtype="<f4")
            source, target = directory / "input.f32", directory / "stream.qoz"
            a.tofile(source)
            del a
            _run([binary, "-f", "-i", source, "-z", target, f"-{len(dims)}", *dims,
                  "-M", "ABS", format(scalar, ".17g"), "-q", "4", "-T", "CR"],
                 directory, budget, MAX_STREAM_BYTES - total)
            if not target.is_file() or not 0 < target.stat().st_size <= MAX_STREAM_BYTES - total:
                raise ValueError("HPEZ author encoder produced no bounded stream")
            payload = target.read_bytes()
            total += len(payload)
            arrays[f"stream{i}"] = np.frombuffer(payload, np.uint8)
            source.unlink()
            target.unlink()
    if _sha(binary) != digest:
        raise ValueError("HPEZ author binary changed during encoding")
    topology = container.pack({"triangles": faces}, dict(schema=1, vertices=len(X)), compression="zstd")
    if own + (total + len(topology) + clock.nbytes) * 4 > max_work_bytes:
        raise MemoryError("Complete HPEZ archive serialization exceeds workspace")
    arrays.update(times=clock, topology=np.frombuffer(topology, np.uint8))
    metadata = dict(schema=1, kind="hpez-mesh-reference", shape=list(X.shape), dtype="<f4",
                    full_coverage=True, layout=layout, quality_level=4, tuning_target="CR",
                    author_commit=author_commit, binary_sha256=digest, epsilon=epsilon,
                    scalar_tolerance=scalar, topology="lossless-original-vertex-indices",
                    method="HPEZ/QoZ2 full-q4", external_decoder_required=True)
    blob = container.pack(arrays, metadata, compression="none")
    encode_seconds = time.monotonic() - started
    started = time.monotonic()
    restored = _decode(blob, binary, digest, max_work_bytes, budget)
    decode_seconds = time.monotonic() - started
    started = time.monotonic()
    if (restored.positions.dtype != X.dtype or restored.positions.shape != X.shape
            or not np.array_equal(restored.times, clock) or not np.array_equal(restored.triangles, faces)):
        raise ValueError("HPEZ archive changed mesh/source identities")
    valid = np.ones(X.shape[:2], bool)
    quality = api.audit(X, restored.positions, valid, epsilon)
    if not quality["passed"]:
        raise ValueError(f"HPEZ fresh Euclidean error {quality['max_error']} exceeds epsilon {epsilon}")
    normals = mesh_metrics.compare_mesh(X, restored.positions, faces, times=clock, max_work_bytes=max_work_bytes)
    if normals["max_error"] > epsilon:
        raise ValueError("HPEZ independent mesh audit exceeded epsilon")
    audit_seconds = time.monotonic() - started
    budget.remaining()
    metrics = dict(method="HPEZ/QoZ2 full-q4", layout=layout, options=dict(quality_level=4, tuning_target="CR", scalar_tolerance=scalar),
                   author_commit=author_commit, binary_sha256=digest, complete_bytes=len(blob),
                   author_stream_bytes=total, raw_coordinate_bytes=int(X.nbytes),
                   raw_geometry_bytes=int(X.nbytes + clock.nbytes + faces.nbytes),
                   source_shape=list(X.shape), source_dtype=X.dtype.str, visible_samples=int(X.shape[0] * X.shape[1]),
                   full_coverage=True, audit_passed=True, epsilon=epsilon,
                   max_error=quality["max_error"], rms_error=quality["rms_error"],
                   encode_seconds=encode_seconds, decode_seconds=decode_seconds, audit_seconds=audit_seconds,
                   normal_metrics=normals, scalar_error_scope="per scalar coordinate; epsilon/sqrt(3), rounded toward zero",
                   error_scope="all original float32 vertex samples at original times",
                   byte_scope="complete author streams plus exact times, static faces and wrapper metadata",
                   prediction_context="whole field, frozen original vertex order; no vertex permutation stored",
                   total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu)
    metrics.update({key: value for key, value in normals.items() if key.startswith("normal_")})
    return blob, metrics
