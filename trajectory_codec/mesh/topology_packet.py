"""The triangle list of a mesh archive, exact and in its original order.

``legacy`` is the packet every mesh archive has used: the ``(faces, 3)`` uint32
array under Zstandard, about 38 bits per triangle on the meshes we measured.
``compact`` keeps the list bit for bit, row order and corner order included,
and stores it as whichever of three packets is smallest:

``legacy``
    as above, so ``compact`` is never larger.
``delta``
    the first corner as its difference from the previous triangle's, the second
    against the first, the third against the second.
``neighbour``
    the first corner as in ``delta``. The second corner is a position in the
    list of vertices already seen sharing an edge with the first, or else its
    difference from the first. The third is a position in the neighbours of the
    first two (common neighbours first), or else its difference from the first.
    Every triangle then adds its three edges, most recent first, at most
    ``NEIGHBOURS`` per vertex. The decoder rebuilds the same lists from the
    triangles it has already decoded, so they cost nothing.

Nothing is assumed about the mesh: any non-negative indices round-trip, and
``pack`` decodes each packet it offers and compares it with the input. Index
range and degenerate triangles remain the caller's checks.

No numerical package is imported at module level.
"""

from __future__ import annotations

STORAGES = ('legacy', 'compact')
CODINGS = ('delta', 'neighbour')
NEIGHBOURS = 32
ESCAPE = 255
# The neighbour coding walks the list in Python; larger lists use ``delta``.
NEIGHBOUR_MAX_FACES = 1 << 17
MAX_FACES = 1 << 22
_NAMES = {'delta': ('a', 'b', 'c'), 'neighbour': ('a', 'b', 'c', 'second', 'third')}


def _metadata(vertices, faces, coding):
    return dict(schema=2, vertices=vertices, faces=faces, coding=coding)


def _planes(values):
    """Zigzag integers as the byte planes of the narrowest unsigned type."""
    import numpy as np

    v = np.asarray(values, np.int64)
    z = ((v << 1) ^ (v >> 63)).astype(np.uint64)
    peak = int(z.max()) if z.size else 0
    width = 1 if peak < 1 << 8 else 2 if peak < 1 << 16 else 4 if peak < 1 << 32 else 8
    raw = z.astype('<u%d' % width).view(np.uint8).reshape(-1, width)
    return np.ascontiguousarray(raw.T)


def _integers(planes):
    import numpy as np

    width, count = planes.shape
    raw = np.ascontiguousarray(planes.T).reshape(-1)
    z = raw.view('<u%d' % width).astype(np.uint64) if count else np.zeros(0, np.uint64)
    return (z >> np.uint64(1)).astype(np.int64) ^ -(z & np.uint64(1)).astype(np.int64)


def _candidates(first, second, a, b):
    """Neighbours of the first two corners: shared ones, then the rest of each."""
    return (
        [v for v in first if v in second]
        + [v for v in first if v not in second and v != b]
        + [v for v in second if v not in first and v != a]
    )


def _touch(lists, u, v):
    row = lists.setdefault(u, [])
    if v in row:
        row.remove(v)
    row.insert(0, v)
    if len(row) > NEIGHBOURS:
        row.pop()


def _link(lists, a, b, c):
    for u, v in ((a, b), (b, a), (b, c), (c, b), (a, c), (c, a)):
        _touch(lists, u, v)


def _delta_arrays(faces):
    import numpy as np

    f = faces.astype(np.int64)
    return dict(
        a=_planes(np.diff(f[:, 0], prepend=0)),
        b=_planes(f[:, 1] - f[:, 0]),
        c=_planes(f[:, 2] - f[:, 1]),
    )


def _neighbour_arrays(faces):
    import numpy as np

    f = faces.astype(np.int64)
    lists = {}
    second, third = bytearray(), bytearray()
    far_b, far_c = [], []
    for a, b, c in f.tolist():
        first = lists.get(a, ())
        if b in first:
            second.append(first.index(b))
        else:
            second.append(ESCAPE)
            far_b.append(b - a)
        options = _candidates(first, lists.get(b, ()), a, b)
        if c in options:
            third.append(options.index(c))
        else:
            third.append(ESCAPE)
            far_c.append(c - a)
        _link(lists, a, b, c)
    return dict(
        a=_planes(np.diff(f[:, 0], prepend=0)),
        b=_planes(far_b),
        c=_planes(far_c),
        second=np.frombuffer(bytes(second), np.uint8),
        third=np.frombuffer(bytes(third), np.uint8),
    )


def _delta_faces(arrays, count):
    import numpy as np

    a, b, c = (_integers(arrays[name]) for name in ('a', 'b', 'c'))
    if not len(a) == len(b) == len(c) == count:
        raise ValueError('Triangle packet streams differ from the stored triangle count')
    first = np.cumsum(a)
    second = first + b
    return np.stack([first, second, second + c], axis=1)


def _neighbour_faces(arrays, count):
    import numpy as np

    step = _integers(arrays['a'])
    far_b, far_c = _integers(arrays['b']).tolist(), _integers(arrays['c']).tolist()
    second, third = arrays['second'].tolist(), arrays['third'].tolist()
    if not len(step) == len(second) == len(third) == count:
        raise ValueError('Triangle packet streams differ from the stored triangle count')
    if second.count(ESCAPE) != len(far_b) or third.count(ESCAPE) != len(far_c):
        raise ValueError('Triangle packet escapes differ from its explicit corners')
    lists = {}
    out = np.empty((count, 3), np.int64)
    at_b = at_c = 0
    for index, (a, rank_b, rank_c) in enumerate(zip(np.cumsum(step).tolist(), second, third)):
        first = lists.get(a, ())
        if rank_b == ESCAPE:
            b = a + far_b[at_b]
            at_b += 1
        elif rank_b < len(first):
            b = first[rank_b]
        else:
            raise ValueError('Triangle packet names a neighbour that does not exist')
        if rank_c == ESCAPE:
            c = a + far_c[at_c]
            at_c += 1
        else:
            options = _candidates(first, lists.get(b, ()), a, b)
            if rank_c >= len(options):
                raise ValueError('Triangle packet names a neighbour that does not exist')
            c = options[rank_c]
        out[index] = (a, b, c)
        _link(lists, a, b, c)
    return out


def _legacy(faces, vertices):
    from trajectory_codec import container

    return container.pack(
        {'triangles': faces}, dict(schema=1, vertices=vertices), compression='zstd'
    )


def pack(faces, vertices, *, storage='legacy'):
    """Serialize little-endian uint32 ``faces[f, 3]``; ``legacy`` bytes are unchanged."""
    import numpy as np
    from trajectory_codec import container

    if storage not in STORAGES:
        raise ValueError('Unknown triangle storage: ' + str(storage))
    if (
        not isinstance(faces, np.ndarray)
        or faces.dtype != np.dtype('<u4')
        or faces.ndim != 2
        or faces.shape[1] != 3
        or type(vertices) is not int
        or vertices < 1
    ):
        raise ValueError('Triangles must be a little-endian uint32 (faces, 3) array')
    best = _legacy(faces, vertices)
    count = len(faces)
    if storage == 'legacy' or not 1 <= count <= MAX_FACES:
        return best
    for coding in CODINGS:
        if coding == 'neighbour' and count > NEIGHBOUR_MAX_FACES:
            continue
        arrays = _delta_arrays(faces) if coding == 'delta' else _neighbour_arrays(faces)
        packet = container.pack(
            arrays, _metadata(vertices, count, coding), compression='zstd', level=19
        )
        if len(packet) >= len(best):
            continue
        # Offer only what decodes back to the input.
        if not np.array_equal(unpack(packet, vertices, max_faces=count), faces):
            raise ValueError('Compact triangle packet failed its own round trip')
        best = packet
    return best


def unpack(blob, vertices, *, max_faces=MAX_FACES, strict_metadata=False):
    """Return the exact uint32 ``(faces, 3)`` array of a legacy or compact packet."""
    import numpy as np
    from trajectory_codec import container

    if not isinstance(blob, bytes) or type(max_faces) is not int or not 1 <= max_faces <= MAX_FACES:
        raise ValueError('Expected a bounded triangle packet')
    info, descriptors = container.layout(blob, max_arrays=8, max_rank=3)[:2]
    metadata = info['metadata']
    if not isinstance(metadata, dict) or metadata.get('vertices') != vertices:
        raise ValueError('Malformed exact mesh topology')
    if metadata.get('schema') == 1:
        if (strict_metadata and metadata != dict(schema=1, vertices=vertices)) or set(
            descriptors
        ) != {'triangles'}:
            raise ValueError('Malformed exact mesh topology')
        shape, dtype, length = descriptors['triangles']
        if (
            len(shape) != 2
            or shape[1] != 3
            or not 1 <= shape[0] <= max_faces
            or dtype != np.dtype('<u4')
        ):
            raise ValueError('Malformed exact triangle identity')
        return container.unpack(blob, max_bytes=length)[0]['triangles']
    coding, count = metadata.get('coding'), metadata.get('faces')
    if (
        coding not in CODINGS
        or type(count) is not int
        or not 1 <= count <= max_faces
        or (coding == 'neighbour' and count > NEIGHBOUR_MAX_FACES)
        or metadata != _metadata(vertices, count, coding)
        or set(descriptors) != set(_NAMES[coding])
    ):
        raise ValueError('Malformed compact mesh topology')
    total = 0
    for name, (shape, dtype, length) in descriptors.items():
        ranks = name in ('second', 'third')
        if (
            dtype != np.uint8
            or len(shape) != (1 if ranks else 2)
            or (ranks and shape[0] != count)
            or (not ranks and (shape[0] not in (1, 2, 4, 8) or shape[1] > count))
            or (name == 'a' and shape[1] != count)
        ):
            raise ValueError('Malformed compact triangle stream')
        total += length
    arrays = container.unpack(blob, max_bytes=total)[0]
    faces = (_delta_faces if coding == 'delta' else _neighbour_faces)(arrays, count)
    if faces.min() < 0 or faces.max() >= 1 << 32:
        raise ValueError('Compact triangle packet leaves the uint32 index range')
    return np.ascontiguousarray(faces, dtype='<u4')
