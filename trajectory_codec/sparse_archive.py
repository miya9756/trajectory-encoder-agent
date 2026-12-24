"""An exact base and a sparse correction: the residual stage ``sparse``.

A bounded-error archive has to place every decoded sample within ``epsilon``
of its source in Euclidean distance. A coder that quantizes every coordinate
pays for every coordinate, including those of the many samples a good base
already places inside that sphere. This stage pays only for the others.

Per group of rows that are visible over the same interval:

1. an optional Morton order of the rows, stored;
2. an exact integer base (``integer_basis``, ``layered_base``), fitted to the
   group, serialized and decoded. Its coefficients may be stored coarsely,
   because what a coarser base misses is corrected in step 3: the encoder
   serializes the one fit at several coefficient steps and keeps the step
   whose model and corrections are smallest together. The coefficients of a
   row may be predicted from earlier rows (``row_prediction``): the nearest
   ones in the leading coefficients, which the decoder finds itself, or on a
   mesh the neighbours along the triangles. The storage that is smallest at
   the finest step is kept;
3. for each sample, a small integer vector ``k``: the decoder forms
   ``float32(base + k * step)``. ``k`` is zero wherever that already lies
   within ``epsilon`` of the source. Elsewhere the worst coordinate is corrected
   first, then the next, and if that does not suffice all three are rounded to
   the cube of side ``step`` whose corners lie inside the sphere.

Only the samples with a nonzero ``k`` are stored, as their positions in the
stored order (differences in byte planes) and their three components. The
encoder tests the very float32 value the decoder will form, so the bound holds
by construction and no margin is reserved for it; the usual fresh decode and
audit follow all the same.

Everything is integer arithmetic or a fixed sequence of double-precision
operations: the archive decodes to the same bits on every machine and needs no
external program. Clock, visibility, row identities, labels and, for a mesh,
the triangle list come back exactly, in the compact side-information packets.

No numerical package is imported at module level.
"""

from __future__ import annotations

import math
import time

from trajectory_common.budget import DEFAULT_WORK_BYTES, work_bytes
from trajectory_codec.field import Field

KIND = 'base-sparse-v1'
ORDERS = ('given', 'morton')
MAX_TRACKS = 8192
MAX_FRAMES = 4096
MAX_SAMPLES = 1_048_576
MAX_GROUPS = 512
MAX_ROUTES = 65536
MAX_ARCHIVE_BYTES = 64 << 20
MAX_IDENTITY_BYTES = 2 << 20
MAX_MODEL_BYTES = 2 << 20
MAX_FACES = 1 << 22
MAX_CORRECTION = 1 << 20
MIN_SAMPLES = 64
STEP_FRACTION = 0.999
# Coefficient steps of the linear base, in tolerances, tried from fine to coarse.
COEFFICIENT_FACTORS = (1.0, 2.0, 3.0, 4.0, 6.0)
# Different exact formulas for a Euclidean norm may differ in the last bit.
LIMIT_FRACTION = 1 - 1e-9
# The base models admit at most this workspace. A larger declared budget is
# not an error: the model is given its own cap, the rest stays the caller's.
MODEL_WORK_BYTES = DEFAULT_WORK_BYTES
_NAMES = ('cells', 'kx', 'ky', 'kz')


def bases():
    """Every base profile this stage can stand on."""
    from trajectory_codec.native import integer_basis, layered_base

    return integer_basis.PROFILES + (integer_basis.COMPUTED,) + layered_base.PROFILES


def _codec(base):
    from trajectory_codec.native import integer_basis, layered_base

    linear = integer_basis.PROFILES + (integer_basis.COMPUTED,)
    return integer_basis if base in linear else layered_base


def _decode_model(codec, model, shape, base, work, near):
    """A base model, with the row neighbours a mesh gives its linear part."""
    work = min(work, MODEL_WORK_BYTES)
    if near is None:
        return codec.decode_model(model, shape, base, work)
    return codec.decode_model(model, shape, base, work, near)


def _step(epsilon):
    return 2 * epsilon / math.sqrt(3) * STEP_FRACTION


def _need(shape, decoding=False):
    """Dense double and integer copies of the field while encoding or decoding."""
    n, t, _ = shape
    return n * t * 3 * 8 * (4 if decoding else 7) + ((16 if decoding else 32) << 20)


def _raw(rows, frames):
    return rows < 2 or frames < 2 or rows * frames < MIN_SAMPLES


def _groups(valid):
    """Interval groups of a mask, with the storage each one gets, and the routes."""
    import numpy as np
    from trajectory_codec.visibility import interval_groups

    groups, routes = [], []
    found = interval_groups(valid, max_groups=MAX_GROUPS, max_routes=MAX_ROUTES)[0]
    for start, stop, rows in found:
        groups.append(
            dict(
                start=start,
                stop=stop,
                route_start=len(routes),
                rows=len(rows),
                storage='raw' if _raw(len(rows), stop - start) else 'sparse',
            )
        )
        routes.extend(rows)
    return groups, np.asarray(routes, dtype='<u4')


def _metadata(shape, epsilon, order, base, groups, triangles):
    return dict(
        schema=1,
        kind=KIND,
        shape=list(shape),
        dtype='<f4',
        epsilon=epsilon,
        order=order,
        base=base,
        step=_step(epsilon),
        groups=groups,
        triangles=triangles,
        full_coverage=True,
        external_decoder_required=False,
    )


def _formed(prediction, k, step):
    """The float32 values the decoder forms, as float64 for comparison."""
    import numpy as np

    return (prediction + k * step).astype(np.float32).astype(np.float64)


def _corrections(part, prediction, epsilon, step):
    """The smallest integer corrections that put every formed sample within epsilon."""
    import numpy as np

    source = part.astype(np.float64)
    limit = epsilon * LIMIT_FRACTION
    k = np.zeros(part.shape, np.int32)
    for attempt in range(4):
        difference = source - _formed(prediction, k, step)
        outside = np.hypot.reduce(difference, axis=-1) > limit
        if not outside.any():
            return k
        wrong = difference[outside]
        chosen = k[outside]
        if attempt < 3:
            # One coordinate at a time, the worst first: most samples need one.
            axis = np.abs(wrong).argmax(axis=1)
            pick = np.arange(len(wrong))
            chosen[pick, axis] += np.rint(wrong[pick, axis] / step).astype(np.int32)
        else:
            # The cube with its corners inside the sphere always suffices.
            chosen = np.rint((source[outside] - prediction[outside]) / step).astype(np.int32)
        k[outside] = chosen
    difference = source - _formed(prediction, k, step)
    if (np.hypot.reduce(difference, axis=-1) > limit).any():
        raise ValueError('Sparse corrections cannot reach epsilon at this float32 magnitude')
    return k


def _pack_corrections(parts):
    """One packet for all groups: positions of nonzero corrections and their components."""
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.integer_planes import planes

    flat = (
        np.concatenate([k.reshape(-1, 3) for k in parts]) if parts else np.zeros((0, 3), np.int32)
    )
    if flat.size and int(np.abs(flat).max()) > MAX_CORRECTION:
        raise ValueError('Sparse correction exceeds its bound; the base is unusable here')
    cells = np.flatnonzero((flat != 0).any(axis=1))
    values = flat[cells]
    arrays = dict(cells=planes(np.diff(cells, prepend=0)))
    for axis, name in enumerate(_NAMES[1:]):
        arrays[name] = planes(values[:, axis])
    return container.pack(
        arrays,
        dict(schema=1, kind='sparse-corrections', samples=int(len(flat)), count=int(len(cells))),
        compression='zstd',
        level=19,
    ), int(len(cells))


def _unpack_corrections(blob, samples, max_bytes):
    """Dense ``int32[samples, 3]`` corrections of a validated packet."""
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.integer_planes import integers

    info, descriptors, header = container.layout(blob, max_arrays=4, max_rank=2)
    meta = info['metadata']
    count = meta.get('count') if isinstance(meta, dict) else None
    if (
        type(count) is not int
        or not 0 <= count <= samples
        or meta != dict(schema=1, kind='sparse-corrections', samples=samples, count=count)
        or set(descriptors) != set(_NAMES)
        or header['raw_bytes'] > max_bytes
        or any(
            dtype != np.uint8
            or len(shape) != 2
            or shape[0] not in (1, 2, 4, 8)
            or shape[1] != count
            for shape, dtype, _ in descriptors.values()
        )
    ):
        raise ValueError('Malformed sparse correction packet')
    arrays = container.unpack(blob, max_bytes=max_bytes)[0]
    steps = integers(arrays['cells'])
    if count and (steps[0] < 0 or (steps[1:] <= 0).any()):
        raise ValueError('Sparse correction positions must ascend')
    cells = np.cumsum(steps)
    if count and cells[-1] >= samples:
        raise ValueError('Sparse correction lies outside the field')
    values = np.stack([integers(arrays[name]) for name in _NAMES[1:]], axis=1)
    if count and (
        int(np.abs(values).max()) > MAX_CORRECTION or not (values != 0).any(axis=1).all()
    ):
        raise ValueError('Malformed sparse correction values')
    dense = np.zeros((samples, 3), np.int32)
    dense[cells] = values
    return dense


def _inputs(X, times, valid, epsilon, track_ids, organ_labels, triangles, order, base, work):
    import numpy as np
    from trajectory_codec.mesh import mesh_identity

    if not isinstance(X, np.ndarray) or X.dtype != np.float32 or X.ndim != 3 or X.shape[2] != 3:
        raise ValueError('The sparse stage requires float32 (tracks, frames, 3) positions')
    n, t, _ = X.shape
    if not 1 <= n <= MAX_TRACKS or not 1 <= t <= MAX_FRAMES or n * t > MAX_SAMPLES:
        raise ValueError('Field exceeds the bounded track, frame or sample limit')
    if order not in ORDERS or base not in bases():
        raise ValueError('Unknown order or base for the sparse stage')
    if _need(X.shape) > work:
        raise MemoryError('Sparse stage workspace exceeds budget')
    if (
        isinstance(epsilon, (bool, np.bool_))
        or not isinstance(epsilon, (int, float, np.number))
        or not math.isfinite(float(epsilon))
        or epsilon <= 0
    ):
        raise ValueError('epsilon must be finite and positive')
    if (
        not isinstance(times, np.ndarray)
        or times.dtype != np.float64
        or times.shape != (t,)
        or not np.all(np.isfinite(times))
        or not np.all(times[1:] > times[:-1])
    ):
        raise ValueError('Expected exact float64 strictly increasing timestamps')
    if valid is None:
        valid = np.ones((n, t), bool)
    if not isinstance(valid, np.ndarray) or valid.dtype != np.bool_ or valid.shape != (n, t):
        raise ValueError('Expected original boolean visibility')
    for first in range(0, n, 128):
        if not np.all(np.isfinite(X[first : first + 128][valid[first : first + 128]])):
            raise ValueError('Every observed original position must be finite')
    ids = np.arange(n, dtype=np.uint32) if track_ids is None else track_ids
    for value, label, unique in ((ids, 'track IDs', True), (organ_labels, 'labels', False)):
        if value is None:
            continue
        if (
            not isinstance(value, np.ndarray)
            or value.shape != (n,)
            or value.dtype.kind not in 'iu'
            or value.dtype.itemsize > 8
            or (unique and len(np.unique(value)) != n)
        ):
            raise ValueError('Expected exact integer ' + label + ' per original row')
    faces = None
    if triangles is not None:
        if not valid.all() or track_ids is not None or organ_labels is not None:
            raise ValueError('A mesh is fully visible and carries no row identities')
        faces = mesh_identity.faces(triangles, n, max_work_bytes=work)
        if len(faces) > MAX_FACES:
            raise ValueError('Mesh has more triangles than the packet admits')
    return np.ascontiguousarray(times, dtype='<f8'), np.ascontiguousarray(valid), ids, faces


def encode_candidate(
    X,
    times,
    valid,
    epsilon,
    *,
    order='given',
    base='basis64',
    track_ids=None,
    organ_labels=None,
    triangles=None,
    max_work_bytes=DEFAULT_WORK_BYTES,
    reuse=None,
):
    """Encode, freshly decode and audit; return ``(bytes, metrics)``.

    With ``triangles`` the field is a mesh and decodes to a mesh record;
    otherwise it is an observed field with its identities, labels and mask.
    ``reuse`` is a selection's own bounded cache: a rig already fitted to this
    field for another pipeline is taken from it instead of being fitted again.
    """
    import numpy as np
    from trajectory_codec import api, container, row_prediction
    from trajectory_codec.author import observed_identity
    from trajectory_codec.integer_planes import planes
    from trajectory_codec.mesh import topology_packet
    from trajectory_codec.native import integer_basis, integer_rig, layered_base, ordering

    work = work_bytes(max_work_bytes)
    began = time.monotonic()
    clock, mask, ids, faces = _inputs(
        X, times, valid, epsilon, track_ids, organ_labels, triangles, order, base, work
    )
    epsilon = float(epsilon)
    step = _step(epsilon)
    groups, routes = _groups(mask)
    codec = _codec(base)
    arrays = {}
    corrections, permutations, ranks = [], [], []
    model_bytes = raw_samples = 0
    for index, group in enumerate(groups):
        rows = routes[group['route_start'] : group['route_start'] + group['rows']]
        start, stop = group['start'], group['stop']
        part = np.ascontiguousarray(X[rows, start:stop], dtype='<f4')
        if group['storage'] == 'raw':
            arrays['g%04d_raw' % index] = part
            raw_samples += part.shape[0] * part.shape[1]
            continue
        if order == 'morton':
            permutation = np.asarray(
                ordering.order(
                    part,
                    clock[start:stop],
                    np.ones(part.shape[:2], bool),
                    mode='morton',
                    max_work_bytes=work,
                )[0],
                dtype=np.int64,
            )
            if not np.array_equal(np.sort(permutation), np.arange(len(part))):
                raise ValueError('Row order must name each row of its group exactly once')
            permutations.append(permutation)
            part = np.ascontiguousarray(part[permutation])
        room = min(work - X.nbytes * 2, MODEL_WORK_BYTES)
        options = dict(max_work_bytes=room)
        if base not in integer_rig.PROFILES:
            # The linear base may predict coefficients from rows the decoder finds itself.
            options['nearest'] = True
        near = None
        if faces is not None and base not in integer_rig.PROFILES:
            # A mesh is one group of all its vertices: its triangles say which
            # stored rows are neighbours, and the decoder has them too.
            near = row_prediction.earlier_neighbours(
                faces, len(part), permutations[-1] if order == 'morton' else None
            )
            options['neighbours'] = near
        if reuse is not None and codec is layered_base:
            rig = codec.rig_of(base)
            options['rig_model'] = reuse.base_model(
                rig, epsilon, part, lambda: codec.fit_model(part, rig, epsilon, max_work_bytes=room)
            )
        if base == integer_basis.COMPUTED:
            # The rank is read from the spectrum of this group, for this correction.
            ranks.append({})
            options.update(correction_step=step, record=ranks[-1])
        # The base may be stored coarsely: what it then misses costs a
        # correction. Measure each coefficient step from one fit, from fine to
        # coarse, and stop when a coarser step no longer pays.
        best = None
        for model in codec.iter_models(part, base, epsilon, COEFFICIENT_FACTORS, **options):
            if len(model) > MAX_MODEL_BYTES:
                raise MemoryError('Base model exceeds its packet cap')
            # Corrections are formed against the base as the decoder will decode it.
            decoded, features = _decode_model(codec, model, part.shape, base, room, near)
            prediction = codec.predict(decoded, features)
            k = _corrections(part, prediction, epsilon, step)
            del decoded, prediction
            size = len(model) + len(_pack_corrections([k])[0])
            if best is not None and size >= best[0]:
                break
            best = (size, model, k)
        _, model, k = best
        model_bytes += len(model)
        arrays['g%04d_model' % index] = np.frombuffer(model, np.uint8)
        corrections.append(k)
    packet, count = _pack_corrections(corrections)
    arrays['corrections'] = np.frombuffer(packet, np.uint8)
    order_bytes = 0
    if permutations:
        orders = container.pack(
            dict(permutation=planes(np.concatenate(permutations))),
            dict(schema=1, kind='sparse-group-orders'),
            compression='zstd',
            level=19,
        )
        order_bytes = len(orders)
        arrays['orders'] = np.frombuffer(orders, np.uint8)
    side = dict(times=clock, valid=mask, track_ids=ids, routes=routes)
    if organ_labels is not None:
        side['organ_labels'] = organ_labels
    identity = observed_identity.pack(side, storage='compact')
    if len(identity) > MAX_IDENTITY_BYTES:
        raise MemoryError('Exact identity side information exceeds cap')
    arrays['identity'] = np.frombuffer(identity, np.uint8)
    topology = None
    topology_bytes = 0
    if faces is not None:
        packed = topology_packet.pack(
            np.ascontiguousarray(faces, dtype='<u4'), len(X), storage='compact'
        )
        topology_bytes = len(packed)
        arrays['topology'] = np.frombuffer(packed, np.uint8)
        topology = dict(faces=int(len(faces)), dtype=faces.dtype.str)
    blob = container.pack(
        arrays, _metadata(X.shape, epsilon, order, base, groups, topology), compression='none'
    )
    if len(blob) > MAX_ARCHIVE_BYTES:
        raise MemoryError('Complete sparse-stage archive exceeds its cap')
    encode_seconds = time.monotonic() - began
    began = time.monotonic()
    restored = decode_archive(blob, max_work_bytes=work)
    decode_seconds = time.monotonic() - began
    if (
        restored.positions.shape != X.shape
        or restored.positions.dtype != X.dtype
        or restored.times.tobytes() != clock.tobytes()
        or not np.all(np.isnan(restored.positions[~mask]))
    ):
        raise ValueError('The sparse stage changed shape, dtype, clock or hidden samples')
    if faces is None:
        if (
            not np.array_equal(restored.valid, mask)
            or restored.track_ids.dtype != ids.dtype
            or restored.track_ids.tobytes() != ids.tobytes()
            or (organ_labels is None) != (restored.labels is None)
            or organ_labels is not None
            and (
                restored.labels.dtype != organ_labels.dtype
                or restored.labels.tobytes() != organ_labels.tobytes()
            )
        ):
            raise ValueError('The sparse stage changed visibility or row identity')
    elif restored.triangles.dtype != faces.dtype or restored.triangles.tobytes() != faces.tobytes():
        raise ValueError('The sparse stage changed the triangle list')
    quality = api.audit(X, restored.positions, mask, epsilon)
    if not quality['passed']:
        raise ValueError('Sparse-stage fresh original-source Euclidean audit failed')
    samples = int(
        sum(g['rows'] * (g['stop'] - g['start']) for g in groups if g['storage'] == 'sparse')
    )
    return blob, dict(
        method='Exact integer base with sparse corrections',
        order=order,
        base=base,
        complete_bytes=len(blob),
        model_bytes=model_bytes,
        correction_bytes=len(packet),
        corrected_samples=count,
        corrected_fraction=count / samples if samples else 0.0,
        order_packet_bytes=order_bytes,
        identity_packet_bytes=len(identity),
        topology_bytes=topology_bytes,
        exact_fallback_observations=raw_samples,
        visibility_groups=len(groups),
        base_ranks=[row['rank'] for row in ranks],
        visible_samples=int(mask.sum()),
        raw_coordinate_bytes=int(X.nbytes),
        full_coverage=True,
        audit_passed=True,
        epsilon=epsilon,
        max_error=quality['max_error'],
        rms_error=quality['rms_error'],
        p99_error=quality['p99_error'],
        encode_seconds=encode_seconds,
        decode_seconds=decode_seconds,
        external_decoder_required=False,
        byte_scope='Complete base models, sparse corrections, row orders, exact clock, mask, identities, labels, routes, triangles and all framing',
        error_scope='Every original observed float32 XYZ sample against the float32 value the decoder forms; hidden samples NaN',
    )


def _open(blob, max_work_bytes):
    """Validate the container and its identity; return everything decoding needs."""
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.author import observed_identity

    work = work_bytes(max_work_bytes)
    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_ARCHIVE_BYTES:
        raise ValueError('Expected a bounded sparse-stage archive')
    info, descriptors, header = container.layout(blob, max_arrays=2 * MAX_GROUPS + 4, max_rank=3)
    meta = info['metadata']
    if not isinstance(meta, dict) or meta.get('kind') != KIND:
        raise ValueError('Not a sparse-stage archive')
    shape, epsilon, groups = meta.get('shape'), meta.get('epsilon'), meta.get('groups')
    triangles = meta.get('triangles')
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or any(type(v) is not int for v in shape)
        or not 1 <= shape[0] <= MAX_TRACKS
        or not 1 <= shape[1] <= MAX_FRAMES
        or shape[0] * shape[1] > MAX_SAMPLES
        or shape[2] != 3
        or isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not math.isfinite(epsilon)
        or epsilon <= 0
        or meta.get('order') not in ORDERS
        or meta.get('base') not in bases()
        or not isinstance(groups, list)
        or len(groups) > MAX_GROUPS
        or header['compression'] != 'none'
        or info['uncompressed_payload_bytes'] != info['payload_bytes']
    ):
        raise ValueError('Malformed sparse-stage identity')
    if triangles is not None:
        try:
            kind = np.dtype(triangles['dtype']) if isinstance(triangles, dict) else None
        except (TypeError, KeyError):
            kind = None
        if (
            kind is None
            or set(triangles) != {'faces', 'dtype'}
            or type(triangles['faces']) is not int
            or not 1 <= triangles['faces'] <= MAX_FACES
            or kind.kind not in 'iu'
            or kind.itemsize not in (1, 2, 4, 8)
            or kind.str != triangles['dtype']
        ):
            raise ValueError('Malformed sparse-stage triangle identity')
    if meta != _metadata(shape, epsilon, meta['order'], meta['base'], groups, triangles):
        raise ValueError('Changed sparse-stage identity')
    if _need(shape, decoding=True) + len(blob) * 2 > work:
        raise MemoryError('Sparse-stage decoding workspace exceeds budget')
    if any(
        dtype != (np.dtype('<f4') if name.endswith('_raw') else np.uint8)
        or len(dims) != (3 if name.endswith('_raw') else 1)
        or extent < 1
        for name, (dims, dtype, extent) in descriptors.items()
    ):
        raise ValueError('Malformed sparse-stage components')
    arrays, _ = container.unpack(blob, max_bytes=info['payload_bytes'])
    if 'identity' not in arrays or arrays['identity'].nbytes > MAX_IDENTITY_BYTES:
        raise ValueError('Missing sparse-stage identity')
    identity = observed_identity.unpack(
        arrays['identity'].tobytes(),
        shape[0],
        shape[1],
        max_bytes=MAX_IDENTITY_BYTES,
        max_routes=MAX_ROUTES,
    )
    clock, mask = identity['times'], identity['valid']
    if not np.all(np.isfinite(clock)) or not np.all(clock[1:] > clock[:-1]):
        raise ValueError('Malformed exact timestamps')
    expected, routes = _groups(mask)
    if groups != expected or identity['routes'].tobytes() != routes.tobytes():
        raise ValueError('Sparse-stage groups differ from the stored visibility')
    ids = identity['track_ids']
    if len(np.unique(ids)) != shape[0]:
        raise ValueError('Original track IDs must be unique')
    names = {'identity', 'corrections'}
    names |= {'g%04d_raw' % i for i, g in enumerate(groups) if g['storage'] == 'raw'}
    names |= {'g%04d_model' % i for i, g in enumerate(groups) if g['storage'] == 'sparse'}
    if meta['order'] == 'morton' and any(g['storage'] == 'sparse' for g in groups):
        names.add('orders')
    if triangles is not None:
        names.add('topology')
    if set(arrays) != names:
        raise ValueError('Unexpected sparse-stage components')
    return meta, arrays, identity, groups, routes, work


def decode_archive(blob, *, max_work_bytes=DEFAULT_WORK_BYTES, threads=1):
    """Restore the field from the archive alone; no external program is involved."""
    if threads != 1:
        raise ValueError('The sparse stage decodes on one thread')
    import numpy as np
    from trajectory_codec import container, row_prediction
    from trajectory_codec.integer_planes import integers
    from trajectory_codec.mesh import topology_packet
    from trajectory_codec.native import integer_rig

    meta, arrays, identity, groups, routes, work = _open(blob, max_work_bytes)
    n, t, _ = meta['shape']
    step, base = meta['step'], meta['base']
    codec = _codec(base)
    faces = None
    if meta['triangles'] is not None:
        faces = topology_packet.unpack(
            arrays['topology'].tobytes(), n, max_faces=meta['triangles']['faces']
        )
        kind = np.dtype(meta['triangles']['dtype'])
        if (
            len(faces) != meta['triangles']['faces']
            or int(faces.max()) >= n
            or int(faces.max()) > np.iinfo(kind).max
            or not identity['valid'].all()
        ):
            raise ValueError('Sparse-stage triangles differ from the stored identity')
    sparse = [g for g in groups if g['storage'] == 'sparse']
    samples = sum(g['rows'] * (g['stop'] - g['start']) for g in sparse)
    corrections = _unpack_corrections(arrays['corrections'].tobytes(), samples, samples * 32 + 4096)
    permutation = None
    if 'orders' in arrays:
        packed = arrays['orders'].tobytes()
        info, descriptors, _ = container.layout(packed, max_arrays=1, max_rank=2)
        total = sum(g['rows'] for g in sparse)
        if info['metadata'] != dict(schema=1, kind='sparse-group-orders') or set(descriptors) != {
            'permutation'
        }:
            raise ValueError('Malformed sparse-stage row orders')
        permutation = integers(container.unpack(packed, max_bytes=total * 8 + 64)[0]['permutation'])
        if len(permutation) != total:
            raise ValueError('Sparse-stage row orders differ from their groups')
    positions = np.full((n, t, 3), np.nan, np.float32)
    at = row_at = 0
    for index, group in enumerate(groups):
        rows = routes[group['route_start'] : group['route_start'] + group['rows']]
        start, stop = group['start'], group['stop']
        shape = (group['rows'], stop - start, 3)
        if group['storage'] == 'raw':
            part = arrays['g%04d_raw' % index]
            if part.shape != shape or not np.all(np.isfinite(part)):
                raise ValueError('Malformed exact sparse-stage group')
            positions[rows, start:stop] = part
            continue
        model = arrays['g%04d_model' % index].tobytes()
        if len(model) > MAX_MODEL_BYTES:
            raise ValueError('Base model exceeds its packet cap')
        order = None
        if permutation is not None:
            order = permutation[row_at : row_at + shape[0]]
            row_at += shape[0]
            if not np.array_equal(np.sort(order), np.arange(shape[0])):
                raise ValueError('Row order must name each row of its group exactly once')
        near = None
        if faces is not None and base not in integer_rig.PROFILES:
            if shape[0] != n:
                raise ValueError('A mesh is one group of all its vertices')
            near = row_prediction.earlier_neighbours(faces, n, order)
        decoded, features = _decode_model(codec, model, shape, base, work, near)
        count = shape[0] * shape[1]
        k = corrections[at : at + count].reshape(shape)
        at += count
        part = (codec.predict(decoded, features) + k * step).astype(np.float32)
        if not np.all(np.isfinite(part)):
            raise ValueError('The sparse stage reconstructed nonfinite samples')
        if order is None:
            positions[rows, start:stop] = part
        else:
            positions[rows[order], start:stop] = part
    clock = identity['times'].copy()
    if faces is not None:
        return Field(
            positions, clock, triangles=np.ascontiguousarray(faces.astype(kind)), metadata=meta
        )
    return Field(
        positions,
        clock,
        identity['valid'].copy(),
        track_ids=identity['track_ids'].copy(),
        labels=None if 'organ_labels' not in identity else identity['organ_labels'].copy(),
        metadata=meta,
    )
