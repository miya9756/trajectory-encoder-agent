"""Topology-aware integer prediction reference for bounded full mesh sequences.

This is a simple deterministic reference, not a published mesh codec or a claim
of state of the art. Actual triangle edges define a BFS forest. Quantized vertex
coordinates are differenced against parents, then along time (order one/two).
All integer transforms are reversible; loss comes only from audited quantization.
The complete packet stores source times, exact face indices, tree and permutation.
Unlike independent 128-track packets this reference uses a whole-field graph.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from trajectory_codec import container

METHOD = "mesh-graph"
KIND = "fixed-topology-mesh-graph"
DEFAULT_WORK_BYTES = 256 << 20
MAX_VERTICES = 8192
MAX_FRAMES = 4096
MAX_SLOTS = 1_048_576
MAX_FACES = 131072
# Keep every integer intermediate far from int64 overflow, including differencing
# and up to 4096-step prefix sums. Smaller tolerances can retain the raw witness.
QUANT_LIMIT = 1 << 43
DIFFERENCE_LIMIT = 1 << 49


@dataclass(frozen=True)
class GraphRecord:
    positions: np.ndarray
    times: np.ndarray
    triangles: np.ndarray
    metadata: dict


def _shape(value):
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 3
        or any(type(n) is not int or n < 1 for n in value)
        or value[2] != 3
        or value[0] > MAX_VERTICES
        or value[1] > MAX_FRAMES
        or value[0] * value[1] > MAX_SLOTS
    ):
        raise ValueError("mesh-graph exceeds XYZ/8192-vertex/4096-frame/1048576-slot caps")
    return tuple(value)


def _guard(shape, faces, budget):
    if type(budget) is not int or budget < 1 << 20:
        raise ValueError("mesh-graph workspace must be at least 1 MiB")
    if type(faces) is not int or not 1 <= faces <= MAX_FACES:
        raise ValueError("mesh-graph requires a bounded nonempty face array")
    # Includes live source/quantized/output/candidate copies and conservatively
    # budgets Python set/int adjacency overhead. Hard process caps remain useful.
    need = math.prod(shape) * 64 + faces * 1024 + shape[0] * 1024 + (8 << 20)
    if need > budget:
        raise MemoryError("mesh-graph workspace exceeds the supplied budget")


def _faces(triangles, vertices):
    a = np.asarray(triangles)
    if (
        a.ndim != 2
        or a.shape[1] != 3
        or a.dtype.kind not in "iu"
        or not 1 <= len(a) <= MAX_FACES
        or np.any(a < 0)
        or np.any(a >= vertices)
        or np.any(a[:, 0] == a[:, 1])
        or np.any(a[:, 1] == a[:, 2])
        or np.any(a[:, 0] == a[:, 2])
    ):
        raise ValueError("mesh-graph faces must contain valid distinct original vertex indices")
    return np.ascontiguousarray(a, dtype="<u4")


def _times(value, frames):
    value = np.asarray(value, np.float64)
    if value.shape != (frames,) or not np.all(np.isfinite(value)) or np.any(np.diff(value) <= 0):
        raise ValueError("mesh-graph times must be finite and strictly increasing")
    return value


def tree(triangles, vertices):
    """Stable BFS forest over true face edges, including isolated vertices."""
    if type(vertices) is not int or not 1 <= vertices <= MAX_VERTICES:
        raise ValueError("Invalid graph vertex count")
    faces = _faces(triangles, vertices)
    adjacency = [set() for _ in range(vertices)]
    for face in faces:
        a, b, c = map(int, face)
        adjacency[a].update((b, c))
        adjacency[b].update((a, c))
        adjacency[c].update((a, b))
    parent = np.full(vertices, -1, np.int32)
    visited = np.zeros(vertices, bool)
    order = []
    for root in range(vertices):
        if visited[root]:
            continue
        visited[root] = True
        queue = deque([root])
        while queue:
            vertex = queue.popleft()
            order.append(vertex)
            for neighbor in sorted(adjacency[vertex]):
                if not visited[neighbor]:
                    visited[neighbor] = True
                    parent[neighbor] = vertex
                    queue.append(neighbor)
    return parent, np.asarray(order, np.int32)


def _peak(values):
    return max(abs(int(np.min(values, initial=0))), abs(int(np.max(values, initial=0))))


def _difference(values, order):
    out = values.copy()
    for _ in range(order):
        previous = out.copy()
        out[:, 1:] = previous[:, 1:] - previous[:, :-1]
        out[:, 0] = previous[:, 0]
    return out


def _restore(values, order):
    out = values.astype(np.int64)
    for _ in range(order):
        if _peak(out) >= DIFFERENCE_LIMIT:
            raise ValueError("Graph differences exceed the safe integer bound")
        # DIFFERENCE_LIMIT * MAX_FRAMES < 2**63, so this prefix sum cannot wrap.
        out = np.cumsum(out, axis=1, dtype=np.int64)
    if _peak(out) >= DIFFERENCE_LIMIT:
        raise ValueError("Restored graph differences exceed the safe bound")
    return out


def _passed(source, restored, epsilon):
    for first in range(0, len(source), 128):
        with np.errstate(over="ignore", invalid="ignore"):
            e = np.hypot.reduce(
                source[first : first + 128].astype(np.float64)
                - restored[first : first + 128].astype(np.float64),
                axis=2,
            )
        if not np.all(np.isfinite(e)) or np.any(e > epsilon):
            return False
    return True


def encode(
    X, times, triangles, epsilon, *, max_work_bytes=DEFAULT_WORK_BYTES, temporal_orders=(1, 2)
):
    """Return the smallest freshly audited complete packet, with a raw witness."""
    shape = _shape(list(np.shape(X)))
    face_shape = np.shape(triangles)
    if len(face_shape) != 2 or face_shape[1] != 3:
        raise ValueError("Expected (faces,3) topology")
    _guard(shape, face_shape[0], max_work_bytes)
    if isinstance(epsilon, (bool, np.bool_)) or not math.isfinite(float(epsilon)) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    orders = tuple(dict.fromkeys(temporal_orders))
    if not 1 <= len(orders) <= 2 or any(type(k) is not int or k not in (1, 2) for k in orders):
        raise ValueError("Graph temporal orders must be a bounded subset of (1,2)")
    X = np.asarray(X)
    if X.dtype not in (np.dtype("float32"), np.dtype("float64")) or not np.all(np.isfinite(X)):
        raise ValueError("mesh-graph requires fully visible finite float32/64 XYZ")
    from trajectory_codec.mesh.mesh_identity import capture_faces, finalize, MeshSourceError

    original_faces = capture_faces(triangles, shape[0], max_work_bytes=max_work_bytes)
    times = _times(times, shape[1])
    faces = _faces(triangles, shape[0])
    base = dict(
        schema=1,
        kind=KIND,
        method=METHOD,
        shape=list(shape),
        dtype=X.dtype.str,
        face_count=len(faces),
        epsilon=float(epsilon),
        full_coverage=True,
        scope="whole-field-bfs-reference",
        attributes="positions-and-static-faces-only",
    )
    raw_meta = dict(base, mode="raw", temporal_order=0)
    best = container.pack(
        dict(positions=X, times=times, triangles=faces), raw_meta, compression="zstd"
    )
    best, _ = finalize(
        best, X, times, original_faces, float(epsilon), max_work_bytes=max_work_bytes
    )
    q = float(epsilon) * (1.9 / math.sqrt(3))
    origin = X[0, 0].astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        quantized = np.rint((X.astype(np.float64) - origin) / q)
    if (
        not q > 0
        or not math.isfinite(q)
        or not np.all(np.isfinite(quantized))
        or np.max(np.abs(quantized), initial=0) >= QUANT_LIMIT
    ):
        return best
    quantized = quantized.astype(np.int64)
    parent, order = tree(faces, shape[0])
    spatial = quantized.copy()
    has_parent = np.flatnonzero(parent >= 0)
    spatial[has_parent] -= quantized[parent[has_parent]]
    spatial = spatial[order]
    for degree in orders:
        values = _difference(spatial, degree)
        values = values.astype(np.int32 if _peak(values) < 1 << 29 else np.int64)
        metadata = dict(
            base,
            mode="graph",
            temporal_order=degree,
            q=q,
            quant_limit=QUANT_LIMIT,
            tree="deterministic-bfs-triangle-edges",
        )
        candidate = container.pack(
            dict(
                values=values,
                parent=parent,
                order=order,
                origin=origin,
                times=times,
                triangles=faces,
            ),
            metadata,
            compression="zstd",
        )
        try:
            candidate, _ = finalize(
                candidate,
                X,
                times,
                original_faces,
                float(epsilon),
                max_work_bytes=max_work_bytes - len(best),
            )
        except MeshSourceError:
            continue
        if len(candidate) < len(best):
            best = candidate
    return best


def decode(blob, *, max_work_bytes=DEFAULT_WORK_BYTES):
    """Decode with pre-decompression allocation guards and strict tree validation."""
    info = container.packet_info(blob)
    meta = info.get("metadata")
    if isinstance(meta, dict) and meta.get('kind') == 'mesh-topology-dtype-envelope-v1':
        from trajectory_codec.mesh.mesh_topology_envelope import decode_archive

        return decode_archive(blob, max_work_bytes=max_work_bytes, allowed_inner_kinds=(KIND,))
    if (
        not isinstance(meta, dict)
        or meta.get("schema") != 1
        or meta.get("kind") != KIND
        or meta.get("method") != METHOD
        or meta.get("full_coverage") is not True
    ):
        raise ValueError("Unsupported mesh-graph packet")
    shape = _shape(meta.get("shape"))
    _guard(shape, meta.get("face_count"), max_work_bytes)
    if meta.get("dtype") not in ("<f4", "<f8"):
        raise ValueError("Invalid graph source dtype")
    dtype = np.dtype(meta["dtype"])
    epsilon = meta.get("epsilon")
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not math.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise ValueError("Invalid graph epsilon")
    if len(blob) * 4 + (8 << 20) > max_work_bytes:
        raise MemoryError("Graph packet copies exceed workspace")
    mode = meta.get("mode")
    common_bytes = shape[1] * 8 + meta["face_count"] * 3 * 4
    maximum_payload = common_bytes + math.prod(shape) * (dtype.itemsize if mode == "raw" else 8)
    if mode == "graph":
        maximum_payload += shape[0] * 8 + 3 * 8
    if (
        mode not in ("raw", "graph")
        or type(info.get("uncompressed_payload_bytes")) is not int
        or not 0 <= info["uncompressed_payload_bytes"] <= maximum_payload
    ):
        raise ValueError("Graph decompressed size exceeds its bounded numerical records")
    a, checked = container.unpack(blob, max_bytes=min(max_work_bytes, maximum_payload))
    faces = _faces(a.get("triangles"), shape[0])
    times = _times(a.get("times"), shape[1])
    if len(faces) != meta["face_count"]:
        raise ValueError("Graph face count differs")
    if mode == "raw":
        if set(a) != {"positions", "times", "triangles"} or meta.get("temporal_order") != 0:
            raise ValueError("Malformed raw graph witness")
        positions = a["positions"]
        if (
            positions.shape != shape
            or positions.dtype != dtype
            or not np.all(np.isfinite(positions))
        ):
            raise ValueError("Malformed graph raw coordinates")
    elif mode == "graph":
        if set(a) != {"values", "parent", "order", "origin", "times", "triangles"}:
            raise ValueError("Malformed graph arrays")
        degree = meta.get("temporal_order")
        q = meta.get("q")
        if (
            type(degree) is not int
            or degree not in (1, 2)
            or isinstance(q, bool)
            or not isinstance(q, (int, float))
            or not math.isfinite(q)
            or q <= 0
            or meta.get("quant_limit") != QUANT_LIMIT
        ):
            raise ValueError("Malformed graph quantization/difference metadata")
        parent, order, origin, values = (a[k] for k in ("parent", "order", "origin", "values"))
        if (
            parent.dtype != np.int32
            or order.dtype != np.int32
            or parent.shape != (shape[0],)
            or order.shape != parent.shape
            or origin.dtype != np.float64
            or origin.shape != (3,)
            or not np.all(np.isfinite(origin))
            or values.shape != shape
            or values.dtype not in (np.dtype("int32"), np.dtype("int64"))
        ):
            raise ValueError("Malformed graph numerical records")
        expected_parent, expected_order = tree(faces, shape[0])
        if not np.array_equal(parent, expected_parent) or not np.array_equal(order, expected_order):
            raise ValueError("Stored graph tree differs from deterministic triangle-edge forest")
        spatial = _restore(values, degree)
        coordinates = np.empty(shape, np.int64)
        for encoded_row, vertex in enumerate(order):
            p = parent[vertex]
            row = spatial[encoded_row] if p < 0 else spatial[encoded_row] + coordinates[p]
            if _peak(row) >= QUANT_LIMIT:
                raise ValueError("Decoded graph coordinates exceed the safe range")
            coordinates[vertex] = row
        with np.errstate(over="ignore", invalid="ignore"):
            positions = (coordinates.astype(np.float64) * q + origin).astype(dtype)
        if not np.all(np.isfinite(positions)):
            raise ValueError("Graph reconstruction exceeds finite source dtype")
    else:
        raise ValueError("Unknown graph coordinate mode")
    return GraphRecord(positions, times, faces, dict(checked, archive_bytes=len(blob)))
