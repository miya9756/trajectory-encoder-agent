"""Bounded fixed-connectivity mesh wrapper around native trajectory archives.

Triangle indices are lossless and stored once. Vertex rows keep their original
identity and every frame must be visible. The wrapper adds no geometry loss.
The convenience decoder materializes a bounded field; native .trc processing
remains the streaming route for larger trajectory collections.
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import struct
import tempfile

MAGIC = b'TRCSTREAM1\n'
U64 = struct.Struct('<Q')
DEFAULT_WORK_BYTES = 256 << 20


@dataclass(frozen=True)
class MeshRecord:
    positions: object
    times: object
    triangles: object
    metadata: dict


def _budget(value):
    if type(value) is not int or value < 1 << 20:
        raise ValueError('Mesh workspace must be at least 1 MiB')
    return value


def _layout(blob):
    """Inspect numerical descriptors before permitting payload decompression."""
    import numpy as np
    from trajectory_codec import container

    # packet_info validates framing and the bounded JSON header first.
    try:
        info = container.packet_info(blob)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError('Malformed mesh packet header') from error
    _, size, _ = container.PREFIX.unpack_from(blob)
    h = json.loads(blob[container.PREFIX.size : container.PREFIX.size + size])
    rows = h.get('arrays')
    raw = h.get('raw_bytes')
    if (
        h.get('version') != 1
        or h.get('compression') not in ('none', 'zstd')
        or type(raw) is not int
        or raw < 0
        or not isinstance(rows, list)
        or not 1 <= len(rows) <= 8
    ):
        raise ValueError('Malformed mesh packet layout')
    descriptors = {}
    offset = 0
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Malformed mesh array descriptor')
        name = row.get('name')
        shape = row.get('shape')
        value = row.get('dtype')
        if (
            not isinstance(name, str)
            or name in descriptors
            or not isinstance(value, str)
            or not isinstance(shape, list)
            or len(shape) > 3
            or any(type(n) is not int or n < 0 for n in shape)
        ):
            raise ValueError('Malformed mesh array identity')
        try:
            dtype = np.dtype(value)
        except (ValueError, TypeError) as error:
            raise ValueError('Invalid mesh array dtype') from error
        length = math.prod(shape) * dtype.itemsize
        if (
            dtype.kind not in 'biuf'
            or dtype.hasobject
            or type(row.get('offset')) is not int
            or type(row.get('bytes')) is not int
            or row['offset'] != offset
            or row['bytes'] != length
            or offset + length > raw
        ):
            raise ValueError('Malformed mesh array extent')
        descriptors[name] = (tuple(shape), dtype, length)
        offset += length
    if offset != raw:
        raise ValueError('Mesh payload contains undescribed bytes')
    return info, descriptors


def _identity(m):
    from trajectory_codec.api import _shape
    import numpy as np

    if (
        not isinstance(m, dict)
        or m.get('schema') != 1
        or m.get('kind') != 'fixed-topology-mesh'
        or m.get('full_coverage') is not True
        or not isinstance(m.get('dtype'), str)
    ):
        raise ValueError('Unsupported fixed-topology mesh archive')
    shape = _shape(m.get('shape'))
    try:
        dtype = np.dtype(m['dtype'])
    except (ValueError, TypeError) as error:
        raise ValueError('Invalid mesh source dtype') from error
    if shape[2] != 3 or shape[1] > 4096 or dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('Invalid outer mesh source identity')
    return shape, dtype


def _header(native, budget):
    from trajectory_codec.api import _shape
    import numpy as np

    if (
        len(native) > budget
        or not bytes(native[: len(MAGIC)]) == MAGIC
        or len(native) < len(MAGIC) + 8
    ):
        raise ValueError('Expected a bounded native TRCSTREAM1 archive')
    (n,) = U64.unpack_from(native, len(MAGIC))
    first = len(MAGIC) + 8
    if not 2 <= n <= 1 << 20 or first + n > len(native):
        raise ValueError('Invalid native mesh-trajectory header length')
    h = json.loads(bytes(native[first : first + n]))
    if not isinstance(h, dict) or not isinstance(h.get('dtype'), str):
        raise ValueError('Native mesh identity must be an object with an explicit dtype')
    shape = _shape(h.get('shape'))
    if shape[2] != 3 or shape[1] > 4096 or h.get('version') != 1:
        raise ValueError('Mesh trajectories require version1 XYZ and at most 4096 frames')
    dtype = np.dtype(h.get('dtype'))
    if dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('Mesh source dtype must be float32/64')
    batch = h.get('batch_tracks')
    if type(batch) is not int or not 1 <= batch <= 4096:
        raise ValueError('Invalid mesh trajectory batch width')
    return h, shape, dtype, first + n


def _triangles(value, vertices, budget):
    import numpy as np

    a = np.asarray(value)
    if (
        a.ndim != 2
        or a.shape[1] != 3
        or not len(a)
        or a.dtype.kind not in 'iu'
        or a.nbytes * 4 > budget
    ):
        raise ValueError('Triangles must be a bounded nonempty integer (faces,3) array')
    if np.any(a < 0) or np.any(a >= vertices) or vertices > 2**32:
        raise ValueError('Triangle vertex index is outside the original vertex array')
    if np.any(a[:, 0] == a[:, 1]) or np.any(a[:, 1] == a[:, 2]) or np.any(a[:, 0] == a[:, 2]):
        raise ValueError('A triangle repeats a vertex index')
    return np.ascontiguousarray(a, dtype='<u4')


def native_archive(packets, shape, dtype, batch_tracks=128, *, max_work_bytes=DEFAULT_WORK_BYTES):
    """Frame complete independently audited packets, without extra compression."""
    from trajectory_codec.api import _shape
    import numpy as np

    budget = _budget(max_work_bytes)
    shape = _shape(list(shape))
    if (
        shape[2] != 3
        or shape[1] > 4096
        or np.dtype(dtype) not in (np.dtype('float32'), np.dtype('float64'))
    ):
        raise ValueError('Invalid native mesh source identity')
    if (
        type(batch_tracks) is not int
        or not 1 <= batch_tracks <= 4096
        or not isinstance(packets, (list, tuple))
    ):
        raise ValueError('Mesh packets need a bounded list and batch width')
    if len(packets) != (shape[0] + batch_tracks - 1) // batch_tracks:
        raise ValueError('Mesh packet count differs from the batch partition')
    if (
        any(not isinstance(p, (bytes, bytearray)) for p in packets)
        or sum(len(p) + 8 for p in packets) * 3 + (1 << 20) > budget
    ):
        raise MemoryError('Native mesh framing exceeds workspace')
    header = json.dumps(
        dict(version=1, shape=list(shape), dtype=np.dtype(dtype).str, batch_tracks=batch_tracks),
        separators=(',', ':'),
    ).encode()
    return MAGIC + U64.pack(len(header)) + header + b''.join(U64.pack(len(p)) + p for p in packets)


def pack_mesh(native, triangles, *, max_work_bytes=DEFAULT_WORK_BYTES):
    """Wrap a native archive and static faces. Caller must audit source fidelity."""
    import numpy as np
    from trajectory_codec import container

    budget = _budget(max_work_bytes)
    h, shape, dtype, _ = _header(native, budget)
    from trajectory_codec.mesh.mesh_identity import capture_faces

    original_faces = capture_faces(triangles, shape[0], max_work_bytes=budget)
    faces = _triangles(triangles, shape[0], budget)
    if len(native) * 5 + faces.nbytes * 8 + (2 << 20) > budget:
        raise MemoryError('Mesh serialization exceeds workspace; use a smaller field')
    topology = container.pack(
        {'triangles': faces}, dict(schema=1, vertices=shape[0]), compression='zstd'
    )
    blob = container.pack(
        dict(
            topology=np.frombuffer(topology, dtype=np.uint8),
            trajectories=np.frombuffer(native, dtype=np.uint8),
        ),
        dict(
            schema=1,
            kind='fixed-topology-mesh',
            shape=list(shape),
            dtype=dtype.str,
            full_coverage=True,
            topology='lossless-original-vertex-indices',
            attributes='positions-and-static-faces-only',
        ),
        compression='none',
    )
    from trajectory_codec.mesh.mesh_topology_envelope import wrap

    return wrap(blob, original_faces, max_work_bytes=budget)


def unpack_mesh(blob, *, max_work_bytes=DEFAULT_WORK_BYTES, threads=1):
    """Freshly decode all vertices with guards before dense output allocation."""
    import numpy as np
    from trajectory_codec import api, container

    budget = _budget(max_work_bytes)
    if type(threads) is not int or not 1 <= threads <= 8:
        raise ValueError('Mesh decoder threads must be in [1,8]')
    if len(blob) * 4 + (2 << 20) > budget:
        raise MemoryError('Mesh archive copies exceed decoder workspace')
    try:
        meta = container.packet_info(blob).get('metadata')
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError('Malformed mesh packet header') from error
    if not isinstance(meta, dict):
        raise ValueError('Mesh metadata must be an object')
    if meta.get('kind') == 'mesh-topology-dtype-envelope-v1':
        from trajectory_codec.mesh.mesh_topology_envelope import decode_archive

        return decode_archive(
            blob,
            max_work_bytes=budget,
            threads=threads,
            allowed_inner_kinds=('fixed-topology-mesh', 'fixed-topology-mesh-graph'),
        )
    if meta.get('kind') == 'fixed-topology-mesh-graph':
        from trajectory_codec.mesh import mesh_graph

        d = mesh_graph.decode(blob, max_work_bytes=budget)
        return MeshRecord(d.positions, d.times, d.triangles, d.metadata)
    shape, dtype = _identity(meta)
    info, layout = _layout(blob)
    if set(layout) != {'topology', 'trajectories'} or any(
        len(s) != 1 or d != np.uint8 for s, d, _ in layout.values()
    ):
        raise ValueError('Malformed nested mesh byte array descriptors')
    # A compressed outer wrapper may be much smaller than its live payload.
    archive_bytes = max(len(blob), info['uncompressed_payload_bytes'])
    need = math.prod(shape) * dtype.itemsize * 4 + archive_bytes * 4 + (8 << 20)
    if need > budget:
        raise MemoryError('Dense mesh output exceeds decoder workspace')
    a, m = container.unpack(blob, max_bytes=archive_bytes)
    for key in a:
        if a[key].dtype != np.uint8 or a[key].ndim != 1:
            raise ValueError('Malformed nested mesh byte array')
    native = a['trajectories']
    header, native_shape, native_dtype, offset = _header(native, budget)
    if native_shape != shape or native_dtype != dtype or dtype.str != m.get('dtype'):
        raise ValueError('Outer mesh identity differs from trajectory archive')
    live = math.prod(shape) * dtype.itemsize * 3 + archive_bytes * 4 + (4 << 20)
    remaining = budget - live
    if remaining < 1 << 20:
        raise MemoryError('Nested mesh decoding exceeds remaining workspace')
    topology = a['topology'].tobytes()
    ti, tl = _layout(topology)
    tm = ti.get('metadata')
    if (
        not isinstance(tm, dict)
        or set(tl) != {'triangles'}
        or tm.get('schema') != 1
        or tm.get('vertices') != shape[0]
    ):
        raise ValueError('Malformed static mesh topology')
    face_shape, face_dtype, face_bytes = tl['triangles']
    if (
        len(face_shape) != 2
        or face_shape[1] != 3
        or not face_shape[0]
        or face_dtype.kind not in 'iu'
    ):
        raise ValueError('Malformed static mesh triangle descriptor')
    topology_work = face_bytes * 4 + math.prod(face_shape) * 4 * 4
    if topology_work > remaining:
        raise MemoryError('Static mesh topology exceeds remaining workspace')
    ta, tm = container.unpack(topology, max_bytes=face_bytes)
    if (
        not isinstance(tm, dict)
        or set(ta) != {'triangles'}
        or tm.get('schema') != 1
        or tm.get('vertices') != shape[0]
    ):
        raise ValueError('Malformed static mesh topology')
    triangles = _triangles(ta['triangles'], shape[0], remaining)
    remaining -= topology_work
    if remaining < 1 << 20:
        raise MemoryError('Mesh topology leaves insufficient packet workspace')
    result = np.empty(shape, dtype=dtype)
    times = None
    row = packets = 0
    while offset < len(native):
        if offset + 8 > len(native):
            raise ValueError('Truncated mesh packet length')
        (size,) = U64.unpack_from(native, offset)
        offset += 8
        if size < 16 or size > budget or offset + size > len(native):
            raise ValueError('Truncated or oversized mesh trajectory packet')
        packet = native[offset : offset + size].tobytes()
        pm = container.packet_info(packet).get('metadata')
        expected = min(header['batch_tracks'], shape[0] - row)
        if (
            not isinstance(pm, dict)
            or pm.get('shape') != [expected, shape[1], 3]
            or pm.get('dtype') != dtype.str
        ):
            raise ValueError('Mesh packet identity differs from the expected batch')
        d = api.decode(packet, threads=threads, max_work_bytes=remaining)
        offset += size
        n = len(d.positions)
        if (
            n != expected
            or d.positions.shape != (n, shape[1], 3)
            or d.positions.dtype != dtype
            or not np.all(d.valid)
            or d.retained_tracks is not None
            or not np.all(np.isfinite(d.positions))
        ):
            raise ValueError('Mesh packet changed vertices, dtype or full coverage')
        if times is None:
            times = d.times.copy()
        elif not np.array_equal(times, d.times):
            raise ValueError('Mesh packet timestamps differ')
        result[row : row + n] = d.positions
        row += n
        packets += 1
    if row != shape[0]:
        raise ValueError('Mesh packets do not cover every original vertex')
    return MeshRecord(result, times, triangles, dict(m, packets=packets, archive_bytes=len(blob)))


def _publish_arrays(outputs):
    """Write all new files before linking; roll back only our own publications."""
    temporary = []
    published = []
    try:
        for dst, writer in outputs:
            if dst.exists() or dst.is_symlink():
                raise ValueError('Mesh output must be new')
            dst.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(prefix='.mesh-', dir=dst.parent, delete=False) as f:
                tmp = Path(f.name)
                temporary.append(tmp)
                writer(f)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, 0o644)
        for (dst, _), tmp in zip(outputs, temporary):
            os.link(tmp, dst)
            published.append((dst, tmp))
    except BaseException:
        for dst, tmp in published:
            if dst.exists() and os.path.samestat(dst.stat(), tmp.stat()):
                dst.unlink()
        raise
    finally:
        for p in temporary:
            p.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('pack', 'decode'):
        s = sub.add_parser(name)
        s.add_argument('input', type=Path)
        s.add_argument('-o', '--output', type=Path, required=True)
        s.add_argument('--memory-mib', type=int, default=2048)
        s.add_argument('--work-mib', type=int, default=256)
        s.add_argument('--cpu-seconds', type=int, default=120)
        if name == 'pack':
            s.add_argument('--triangles', type=Path, required=True)
    args = p.parse_args()
    from trajectory_codec.cli import set_limits

    set_limits(1, args.memory_mib, args.cpu_seconds)
    import numpy as np

    try:
        budget = _budget(args.work_mib << 20)
        if args.output.exists():
            raise ValueError('Output must be new')
        if args.input.stat().st_size > budget // 4:
            raise MemoryError('Input exceeds bounded mesh convenience interface')
        if args.command == 'pack':
            if args.triangles.stat().st_size > budget // 4:
                raise MemoryError('Topology input exceeds workspace')
            faces = np.load(args.triangles, allow_pickle=False)
            blob = pack_mesh(args.input.read_bytes(), faces, max_work_bytes=budget)
            # Validate full coverage and static topology before publication.
            unpack_mesh(blob, max_work_bytes=budget)
            _publish_arrays([(args.output, lambda f: f.write(blob))])
            print(json.dumps(dict(output=str(args.output), bytes=len(blob))))
        else:
            record = unpack_mesh(args.input.read_bytes(), max_work_bytes=budget)
            sides = [
                args.output.with_suffix('.times.npy'),
                args.output.with_suffix('.triangles.npy'),
            ]
            if any(x.exists() for x in sides):
                raise ValueError('Mesh sidecar output must be new')
            _publish_arrays(
                [
                    (path, lambda f, value=value: np.save(f, value, allow_pickle=False))
                    for path, value in zip(
                        [args.output, *sides], [record.positions, record.times, record.triangles]
                    )
                ]
            )
            print(json.dumps(dict(output=str(args.output), shape=list(record.positions.shape))))
    except (OSError, ValueError, MemoryError) as e:
        p.exit(2, 'mesh_archive: ' + str(e) + '\n')


if __name__ == '__main__':
    main()
