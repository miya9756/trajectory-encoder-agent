"""What a ``.tgs`` file stores once: appearance, the static rows and the row order.

Appearance (every row, in stored order), one TEA packet:

- log-scales: three codes into one 256-entry codebook of float32 log-scales;
- the SH DC term: three codes into one 256-entry codebook;
- opacity: the sigmoid of the stored logit, in 8 bits;
- the SH rest coefficients (degree 1 to 3): a k-means palette of int8 codes with
  one float32 scale per coefficient, and a 16-bit palette label per row.

A codebook is a one-dimensional k-means over all values of its attribute,
started at quantiles, so it follows the distribution instead of the range.
None of these attributes moves in a scene of this scope; each is reported
against its source per attribute.

In a file whose Gaussians change size, the scale is a block field instead, and
the appearance packet holds no log-scales. In a file whose base colour changes,
the SH DC is a block field instead, the appearance packet holds no DC, and its
palette codes the rest coefficients the caller holds still (their time mean).

Static rows: the frame-0 position and rotation vector (and scale and SH DC, when
the file has those fields) of every static row on a grid of step ``2 h / sqrt(3) * 0.999`` from a stored origin, ``h`` half the
field's bound, so a decoded value ``float32(origin + q * step)`` lies within
``h`` of frame 0. The integers are stored as differences along the stored
order, in byte planes. The caller keeps a row static only if the decoded
value also lies within the whole bound at every frame.

Row order: for every stored row, the original row it holds.

No numerical package is imported at module level.
"""

from __future__ import annotations

import math

STEP_FRACTION = 0.999
BOOK = 256
SH_CODE = 127
ATTRIBUTES_KIND = 'tgs-reference-attributes'
STATIC_KIND = 'tgs-static-rows'
ORDER_KIND = 'tgs-row-order'
STATIC_FIELDS = (
    ('position', ('px', 'py', 'pz')),
    ('rotvec', ('rx', 'ry', 'rz')),
    ('scale', ('sx', 'sy', 'sz')),
    ('dc', ('cr', 'cg', 'cb')),
)
SCALE_CODES = 'log-scale codes into scale_book'
SCALE_FIELD = 'none: the scale field and the static rows hold the linear scale'
DC_CODES = 'SH DC codes into dc_book'
DC_FIELD = 'none: the dc field and the static rows hold the SH DC'


def grid_step(half_bound):
    return 2.0 * half_bound / math.sqrt(3.0) * STEP_FRACTION


def codebook(values, entries=BOOK, iterations=40):
    """``(book float32[entries], codes uint8)``: a 1-D k-means codebook and its codes."""
    import numpy as np

    flat = values.astype(np.float64).reshape(-1)
    v = np.sort(flat)
    picks = np.linspace(0, len(v) - 1, entries).round().astype(np.int64)
    centres = np.unique(v[picks])
    for _ in range(iterations):
        edges = (centres[1:] + centres[:-1]) / 2
        label = np.searchsorted(edges, v)
        counts = np.bincount(label, minlength=len(centres))
        sums = np.bincount(label, weights=v, minlength=len(centres))
        new = centres.copy()
        new[counts > 0] = sums[counts > 0] / counts[counts > 0]
        if np.array_equal(new, centres):
            break
        centres = new
    book = np.unique(centres.astype(np.float32))
    edges = (book[1:].astype(np.float64) + book[:-1].astype(np.float64)) / 2
    codes = np.searchsorted(edges, flat).astype(np.uint8).reshape(values.shape)
    padded = np.full(entries, book[-1], np.float32)
    padded[: len(book)] = book
    return padded, codes


def _sigmoid(x):
    import numpy as np

    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))


def encode_attributes(
    ply,
    order,
    *,
    palette_entries,
    iterations,
    seed=0,
    deadline=None,
    scale_field=False,
    dc_field=False,
    rest=None,
):
    """``(packet, report)`` of the appearance of the rows ``order`` of a read PLY.

    With ``scale_field`` the log-scales are left out: the file codes the scale over time;
    with ``dc_field`` the SH DC is left out likewise. ``rest`` (rows, 3, k), in the cloud's
    row order, replaces the cloud's SH rest coefficients: the values a file with a dc field
    holds still.
    """
    import numpy as np

    from trajectory_codec import container
    from trajectory_codec.primitives.sh_palette import kmeans
    from trajectory_codec.splats.ply import sh_degree

    n = len(order)
    if rest is None:
        rest = ply['rest']
    elif rest.shape != ply['rest'].shape:
        raise ValueError('The rest coefficients held still differ in shape from the cloud\'s')
    alpha = _sigmoid(ply['opacity'][order])
    opacity = np.clip(np.rint(alpha * 255), 0, 255).astype(np.uint8)
    arrays = dict(opacity=opacity)
    if not dc_field:
        dc_book, dc = codebook(ply['dc'][order])
        arrays = dict(dc=np.ascontiguousarray(dc.T), dc_book=dc_book, **arrays)
    degree = sh_degree(rest)
    report = dict(rows=n, sh_degree=degree)
    if not scale_field:
        scale_book, scale = codebook(ply['scale'][order])
        arrays = dict(scale=np.ascontiguousarray(scale.T), scale_book=scale_book, **arrays)
        report['log_scale_max_error'] = float(
            np.abs(scale_book[scale].astype(np.float64) - ply['scale'][order]).max()
        )
    if not dc_field:
        report['dc_max_error'] = float(
            np.abs(dc_book[dc].astype(np.float64) - ply['dc'][order]).max()
        )
    report['opacity_max_error'] = float(np.abs(opacity / 255.0 - alpha).max())
    meta = dict(
        schema=1,
        kind=ATTRIBUTES_KIND,
        rows=n,
        sh_degree=degree,
        scale=SCALE_FIELD if scale_field else SCALE_CODES,
        dc=DC_FIELD if dc_field else DC_CODES,
        opacity='round(255 * sigmoid(logit))',
        palette_entries=0,
    )
    if degree:
        rest = np.ascontiguousarray(rest[order].reshape(n, -1), np.float32)
        k = min(palette_entries, n)
        centres, labels = kmeans(rest, k, iterations, seed=seed, deadline=deadline)
        peak = np.abs(centres).max(axis=0).astype(np.float32)
        peak[peak == 0] = 1.0
        codes = np.clip(np.rint(centres / peak * SH_CODE), -SH_CODE, SH_CODE).astype(np.int8)
        labels = labels.astype('<u2')
        arrays.update(
            sh_palette=codes,
            sh_scale=peak,
            sh_label=np.ascontiguousarray(labels.view(np.uint8).reshape(n, 2).T),
        )
        meta.update(
            palette_entries=k,
            sh_rest='palette[label] * sh_scale / 127, coefficients in PLY order (colour-major)',
        )
        decoded = codes[labels].astype(np.float32) * (peak / np.float32(SH_CODE))
        error = decoded.astype(np.float64) - rest
        report.update(
            palette_entries=k,
            sh_rest_rms_error=float(np.sqrt(np.mean(error * error))),
            sh_rest_rms=float(np.sqrt(np.mean(rest.astype(np.float64) ** 2))),
            sh_rest_max_error=float(np.abs(error).max()),
        )
    packet = container.pack(arrays, meta, compression='zstd', level=19)
    report['bytes'] = len(packet)
    return packet, report


def decode_attributes(packet, rows):
    """The appearance of ``rows`` stored rows: a dict of float32 arrays."""
    import numpy as np

    from trajectory_codec import container

    info, descriptors = container.layout(packet, max_arrays=8, max_rank=2)[:2]
    meta = info['metadata']
    if not isinstance(meta, dict) or meta.get('kind') != ATTRIBUTES_KIND or meta['rows'] != rows:
        raise ValueError('Not the .tgs appearance of %d rows' % rows)
    degree, k = meta['sh_degree'], meta['palette_entries']
    if meta.get('scale') not in (SCALE_CODES, SCALE_FIELD) or meta.get('dc') not in (
        DC_CODES,
        DC_FIELD,
    ):
        raise ValueError('Malformed .tgs appearance packet')
    coded = meta['scale'] == SCALE_CODES
    coded_dc = meta['dc'] == DC_CODES
    coefficients = 3 * ((degree + 1) ** 2 - 1)
    expected = {'opacity': ((rows,), np.dtype('u1'))}
    if coded_dc:
        expected.update(dc=((3, rows), np.dtype('u1')), dc_book=((BOOK,), np.dtype('<f4')))
    if coded:
        expected.update(scale=((3, rows), np.dtype('u1')), scale_book=((BOOK,), np.dtype('<f4')))
    if degree:
        expected.update(
            sh_palette=((k, coefficients), np.dtype('i1')),
            sh_scale=((coefficients,), np.dtype('<f4')),
            sh_label=((2, rows), np.dtype('u1')),
        )
    if {name: (d[0], d[1]) for name, d in descriptors.items()} != expected:
        raise ValueError('Malformed .tgs appearance packet')
    a = container.unpack(packet, max_bytes=info['uncompressed_payload_bytes'])[0]
    out = dict(
        log_scale=a['scale_book'][a['scale'].T] if coded else None,
        dc=a['dc_book'][a['dc'].T] if coded_dc else None,
        opacity=(a['opacity'].astype(np.float32) / np.float32(255)),
        sh_degree=degree,
    )
    if degree:
        labels = a['sh_label'][0].astype(np.int64) | (a['sh_label'][1].astype(np.int64) << 8)
        if labels.max(initial=0) >= k:
            raise ValueError('A .tgs palette label is out of range')
        out['rest'] = (
            a['sh_palette'][labels].astype(np.float32) * (a['sh_scale'] / np.float32(SH_CODE))
        ).reshape(rows, 3, -1)
    return out


def quantize(values, origin, step):
    """``(q int64, decoded float32)`` of ``values`` on the grid."""
    import numpy as np

    q = np.rint((values.astype(np.float64) - origin) / step).astype(np.int64)
    return q, dequantize(q, origin, step)


def dequantize(q, origin, step):
    import numpy as np

    return (np.asarray(origin, np.float64)[None, :] + q * step).astype(np.float32)


def static_grid(values, half_bound):
    """The origin and step of the grid of one static field."""
    import numpy as np

    return [float(v) for v in values.astype(np.float64).min(axis=0)], grid_step(half_bound)


def encode_static(state, grids):
    """The packet of the static rows' frame-0 state.

    ``state`` maps each field (position, rotvec and optionally scale and dc) to its
    ``(rows, 3)`` frame-0 values; ``grids`` comes from ``static_grid``.
    """
    import numpy as np

    from trajectory_codec import container
    from trajectory_codec.integer_planes import planes

    rows = len(state['position'])
    arrays, meta = {}, dict(schema=1, kind=STATIC_KIND, rows=rows)
    for field, names in STATIC_FIELDS:
        if field not in state:
            continue
        values = state[field]
        origin, step = grids[field]
        q = quantize(values, origin, step)[0]
        for axis, name in enumerate(names):
            column = planes(np.diff(q[:, axis], prepend=0))
            if column.shape[0] > 4:
                raise ValueError('A static grid needs more than 32 bits')
            arrays[name] = column
        meta[field] = dict(origin=origin, step=step)
    return container.pack(arrays, meta, compression='zstd', level=19)


def decode_static(packet, rows):
    """Per field, float32 ``(rows, 3)``: the frame-0 state of the static rows."""
    import numpy as np

    from trajectory_codec import container
    from trajectory_codec.integer_planes import integers

    info, descriptors = container.layout(packet, max_arrays=12, max_rank=2)[:2]
    meta = info['metadata']
    if not isinstance(meta, dict) or meta.get('kind') != STATIC_KIND or meta['rows'] != rows:
        raise ValueError('Not the .tgs static part of %d rows' % rows)
    fields = [(f, g) for f, g in STATIC_FIELDS if f in meta]
    names = {name for _, group in fields for name in group}
    if (
        [f for f, _ in fields][:2] != ['position', 'rotvec']
        or set(descriptors) != names
        or any(
            d[1] != np.uint8 or len(d[0]) != 2 or d[0][0] not in (1, 2, 4) or d[0][1] != rows
            for d in descriptors.values()
        )
    ):
        raise ValueError('Malformed .tgs static packet')
    arrays = container.unpack(packet, max_bytes=info['uncompressed_payload_bytes'])[0]
    out = {}
    for field, group in fields:
        grid = meta[field]
        q = np.stack([np.cumsum(integers(arrays[name])) for name in group], axis=1)
        out[field] = dequantize(q, grid['origin'], grid['step'])
    return out


def encode_order(order):
    from trajectory_codec import container
    from trajectory_codec.integer_planes import planes

    return container.pack(
        dict(order=planes(order)),
        dict(schema=1, kind=ORDER_KIND, rows=len(order)),
        compression='zstd',
        level=19,
    )


def decode_order(packet, rows):
    """For every stored row, the original row it holds; a permutation is required."""
    import numpy as np

    from trajectory_codec import container
    from trajectory_codec.integer_planes import integers

    arrays, meta = container.unpack(packet, max_bytes=rows * 8 + 64)
    if meta != dict(schema=1, kind=ORDER_KIND, rows=rows) or set(arrays) != {'order'}:
        raise ValueError('Malformed .tgs row order')
    order = integers(arrays['order'])
    if len(order) != rows or not np.array_equal(np.sort(order), np.arange(rows)):
        raise ValueError('The .tgs row order is not a permutation')
    return order
