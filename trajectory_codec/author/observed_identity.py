"""The exact side information of an observed-field author archive.

An observed archive returns the clock, the visibility mask, the original row
identities, the optional labels and the routes (which stored row is which
original row) exactly. ``legacy`` is the packet these archives have always
carried: the arrays as they are, under Zstandard. Identities and routes are
then four bytes each of near-incompressible ascending integers, about five
bytes per row together.

``compact`` holds the same values. Identities and routes are stored as the
difference between successive rows, in byte planes under a stronger
Zstandard setting; an ascending list then costs about a byte per row and a
list of consecutive rows almost nothing. Clock, mask and labels are unchanged.
Differences are taken modulo 2**64, so every 64-bit identity round-trips.

No numerical package is imported at module level.
"""

from __future__ import annotations

from trajectory_codec.integer_planes import integers, planes

KIND = 'observed-reference-identity'
STORAGES = ('legacy', 'compact')
CODING = 'row-differences-in-byte-planes'
_REQUIRED = {'times', 'valid', 'track_ids', 'routes'}
_DELTA = ('track_ids', 'routes')


def _differences(values):
    """Byte planes of successive differences, taken modulo 2**64."""
    import numpy as np

    wide = values.astype(np.int64 if values.dtype.kind == 'i' else np.uint64).view(np.uint64)
    return planes(np.diff(wide, prepend=np.uint64(0)).view(np.int64))


def _restore(value, dtype, label):
    import numpy as np

    wide = np.cumsum(integers(value).view(np.uint64), dtype=np.uint64)
    out = wide.view(np.int64).astype(dtype) if dtype.kind == 'i' else wide.astype(dtype)
    back = out.astype(np.int64 if dtype.kind == 'i' else np.uint64).view(np.uint64)
    if not np.array_equal(back, wide):
        raise ValueError('Compact observed ' + label + ' leave their original integer type')
    return np.ascontiguousarray(out)


def pack(side, *, storage='legacy'):
    """Serialize ``times``, ``valid``, ``track_ids``, ``routes`` and optional ``organ_labels``."""
    import numpy as np
    from trajectory_codec import container

    if storage not in STORAGES:
        raise ValueError('Unknown observed identity storage: ' + str(storage))
    if set(side) not in (_REQUIRED, _REQUIRED | {'organ_labels'}):
        raise ValueError('Observed identity fields differ')
    if storage == 'legacy':
        return container.pack(side, dict(schema=1, kind=KIND), compression='zstd')
    arrays = {key: value for key, value in side.items() if key not in _DELTA}
    dtypes = {}
    for key in _DELTA:
        value = np.asarray(side[key])
        if value.ndim != 1 or value.dtype.kind not in 'iu' or value.dtype.itemsize > 8:
            raise ValueError('Compact observed identity needs one-dimensional integer rows')
        dtypes[key] = value.dtype.str
        arrays[key] = _differences(value)
    return container.pack(
        arrays,
        dict(schema=2, kind=KIND, coding=CODING, dtypes=dtypes),
        compression='zstd',
        level=19,
    )


def unpack(blob, tracks, frames, *, max_bytes, max_routes):
    """Validate either packet and return its arrays with their original types."""
    import numpy as np
    from trajectory_codec import container

    if not isinstance(blob, bytes) or not 0 < len(blob) <= max_bytes:
        raise ValueError('Malformed observed reference identity packet')
    info, descriptors, header = container.layout(blob, max_arrays=6, max_rank=3)
    if header['raw_bytes'] > max_bytes:
        raise ValueError('Malformed observed reference identity packet')
    metadata = info['metadata']
    compact = metadata != dict(schema=1, kind=KIND)
    if compact:
        dtypes = metadata.get('dtypes') if isinstance(metadata, dict) else None
        if (
            not isinstance(dtypes, dict)
            or set(dtypes) != set(_DELTA)
            or metadata != dict(schema=2, kind=KIND, coding=CODING, dtypes=dtypes)
        ):
            raise ValueError('Malformed observed reference identity packet')
    if set(descriptors) not in (_REQUIRED, _REQUIRED | {'organ_labels'}):
        raise ValueError('Observed reference identity fields differ')
    if descriptors['times'] != ((frames,), np.dtype('<f8'), frames * 8) or descriptors['valid'] != (
        (tracks, frames),
        np.dtype('bool'),
        tracks * frames,
    ):
        raise ValueError('Observed reference clock/mask descriptors differ')
    if 'organ_labels' in descriptors:
        shape, dtype, _ = descriptors['organ_labels']
        if shape != (tracks,) or dtype.kind not in 'iu' or dtype.itemsize > 8:
            raise ValueError('Malformed exact original row metadata')
    if not compact:
        route_shape, route_dtype, route_length = descriptors['routes']
        if len(route_shape) != 1 or route_dtype != np.dtype('<u4') or route_length > max_routes * 4:
            raise ValueError('Malformed bounded original-row routes')
        shape, dtype, _ = descriptors['track_ids']
        if shape != (tracks,) or dtype.kind not in 'iu' or dtype.itemsize > 8:
            raise ValueError('Malformed exact original row metadata')
        return container.unpack(blob, max_bytes=max_bytes)[0]
    kinds = {}
    for key in _DELTA:
        try:
            kinds[key] = np.dtype(dtypes[key]) if isinstance(dtypes[key], str) else None
        except TypeError:
            kinds[key] = None
        shape, dtype, _ = descriptors[key]
        limit = tracks if key == 'track_ids' else max_routes
        if (
            kinds[key] is None
            or kinds[key].kind not in 'iu'
            or kinds[key].itemsize > 8
            or kinds[key].str != dtypes[key]
            or dtype != np.uint8
            or len(shape) != 2
            or shape[0] not in (1, 2, 4, 8)
            or shape[1] > limit
            or (key == 'track_ids' and shape[1] != tracks)
        ):
            raise ValueError('Malformed compact observed identity rows')
    if kinds['routes'] != np.dtype('<u4'):
        raise ValueError('Malformed bounded original-row routes')
    arrays = container.unpack(blob, max_bytes=max_bytes)[0]
    for key in _DELTA:
        arrays[key] = _restore(arrays[key], kinds[key], key.replace('_', ' '))
    return arrays
