"""A mesh larger than one bounded selection: tiled vertices, and the triangles once.

No base or order of the staged pipelines reads the triangles; they are side
information that has to come back exactly. A mesh above the selector's vertex
limit is therefore cut like any large point field: ``tiled_field`` sorts the
vertices along a Morton curve, cuts the order into spatial tiles and runs one
complete observed-field selection per tile, with each tile's own winner, fresh
decode and audit. The triangle list is not cut at all. It is stored once for
the whole mesh in the compact triangle packet, in its original row order,
corner order and integer type, so no triangle is lost, duplicated or stored
raw because its corners fell into different tiles.

The archive is a container of the tiled field and the triangle packet, both
unchanged and both counted. After packing, the complete archive is decoded
again and every vertex sample and the triangle bytes are compared with the
source. Like a tiled field, it is a container of archives: the decoder registry
routes it to :func:`decode_tiled_mesh`, so ``trajectory_agent.archive`` and the
player open it too.

No numerical package is imported at module level.
"""

from __future__ import annotations

import time

from trajectory_common import catalogue
from trajectory_common.budget import DEFAULT_WORK_BYTES, work_bytes
from trajectory_codec.field import Field
from . import observed, tiled_field

KIND = 'tiled-mesh-v1'
TRIANGLES = 'compact-original-order-and-dtype'
MAX_ARCHIVE_BYTES = tiled_field.MAX_ARCHIVE_BYTES
MAX_TOPOLOGY_BYTES = 256 << 20
DEFAULT_PROFILE = catalogue.TILED_MESH_PROFILE


def _metadata(shape, dtype, faces, face_dtype):
    return dict(
        schema=1,
        kind=KIND,
        shape=list(shape),
        dtype=dtype,
        faces=faces,
        topology_dtype=face_dtype,
        triangles=TRIANGLES,
    )


def _open(blob, max_work_bytes):
    """Validate the outer container; return its metadata, field archive and triangle packet."""
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.mesh import topology_packet

    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_ARCHIVE_BYTES:
        raise ValueError('Expected a bounded tiled mesh archive')
    info, descriptors, header = container.layout(blob, max_arrays=2, max_rank=1)
    meta = info['metadata']
    if not isinstance(meta, dict) or meta.get('kind') != KIND:
        raise ValueError('Not a tiled mesh archive')
    shape, faces, face_dtype = meta.get('shape'), meta.get('faces'), meta.get('topology_dtype')
    try:
        kind = np.dtype(face_dtype) if isinstance(face_dtype, str) else None
    except TypeError:
        kind = None
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or any(type(v) is not int for v in shape)
        or not 1 <= shape[0] <= tiled_field.MAX_TRACKS
        or not 1 <= shape[1] <= observed.MAX_FRAMES
        or shape[2] != 3
        or meta.get('dtype') not in ('<f4', '<f8')
        or type(faces) is not int
        or not 1 <= faces <= topology_packet.MAX_FACES
        or kind is None
        or kind.kind not in 'iu'
        or kind.itemsize not in (1, 2, 4, 8)
        or kind.str != face_dtype
        or meta != _metadata(shape, meta['dtype'], faces, face_dtype)
        or header['compression'] != 'none'
        or set(descriptors) != {'field', 'topology'}
        or any(
            len(dims) != 1 or dtype != np.uint8 or extent < 1
            for dims, dtype, extent in descriptors.values()
        )
        or descriptors['topology'][2] > MAX_TOPOLOGY_BYTES
    ):
        raise ValueError('Malformed tiled mesh identity')
    if len(blob) * 2 + faces * 48 + (16 << 20) > max_work_bytes:
        raise MemoryError('Tiled mesh archive exceeds the declared workspace')
    arrays, _ = container.unpack(blob, max_bytes=info['payload_bytes'])
    return meta, arrays['field'].tobytes(), arrays['topology'].tobytes()


def _triangles(meta, packet):
    """The exact original triangle array: values, row order, corner order and dtype."""
    import numpy as np
    from trajectory_codec.mesh import topology_packet

    faces = topology_packet.unpack(packet, meta['shape'][0], max_faces=meta['faces'])
    if len(faces) != meta['faces'] or int(faces.max()) >= meta['shape'][0]:
        raise ValueError('Tiled mesh triangles differ from the stored identity')
    kind = np.dtype(meta['topology_dtype'])
    if int(faces.max()) > np.iinfo(kind).max:
        raise ValueError('Tiled mesh triangle indices exceed their original integer type')
    return np.ascontiguousarray(faces.astype(kind))


def decode_tiled_mesh(
    blob,
    *,
    decoder_binaries=None,
    max_work_bytes=tiled_field.DEFAULT_FIELD_WORK_BYTES,
    tile_work_bytes=DEFAULT_WORK_BYTES,
    tile_wall_seconds=88,
    deadline=None,
):
    """Assemble the mesh; the declared workspace must hold the dense positions.

    ``deadline`` (``time.monotonic()``) bounds the decode of all the tiles together.
    """
    import numpy as np

    work_bytes(max_work_bytes)
    meta, field, packet = _open(blob, max_work_bytes)
    faces = _triangles(meta, packet)
    held = len(blob) + faces.nbytes
    record = tiled_field.decode_tiled_field(
        field,
        decoder_binaries=decoder_binaries,
        max_work_bytes=max_work_bytes - held,
        tile_work_bytes=tile_work_bytes,
        tile_wall_seconds=tile_wall_seconds,
        deadline=deadline,
    )
    n = meta['shape'][0]
    if (
        list(record.positions.shape) != meta['shape']
        or record.positions.dtype.str != meta['dtype']
        or not bool(record.valid.all())
        or not np.array_equal(record.track_ids, np.arange(n, dtype=record.track_ids.dtype))
        or record.labels is not None
    ):
        raise ValueError('The tiled field of a mesh must hold every vertex at every frame')
    return Field(record.positions, record.times, triangles=faces, metadata=dict(kind=KIND))


def select_tiled_mesh(
    X,
    times,
    triangles,
    epsilon,
    *,
    decoder_binaries=None,
    profile=DEFAULT_PROFILE,
    candidates=None,
    tile_tracks=None,
    order=None,
    max_work_bytes=tiled_field.DEFAULT_FIELD_WORK_BYTES,
    tile_work_bytes=None,
    tile_wall_seconds=120,
    wall_seconds=3600,
    progress=None,
):
    """Select every spatial tile of the vertices, store the triangles once, audit the whole.

    Returns ``(blob, plan)``. ``profile`` and ``candidates`` are observed-field
    ones and apply to every tile. ``order`` is how the vertices are cut,
    ``'morton'`` or ``'given'``; by default the cut that separates fewer
    triangles is taken, which costs no encoding. A tile without an accepted
    winner raises ``observed.FieldSelectionFailure`` (or the timeout) with the
    plan so far.
    """
    import numpy as np
    from trajectory_codec import api, container
    from trajectory_codec.mesh import mesh_identity, topology_packet

    started = time.monotonic()
    work_bytes(max_work_bytes)
    if (
        not isinstance(X, np.ndarray)
        or X.ndim != 3
        or X.shape[2] != 3
        or X.dtype not in (np.dtype('float32'), np.dtype('float64'))
    ):
        raise ValueError('Tiled meshes require a float32/64 (vertices,frames,3) ndarray')
    n, frames, _ = X.shape
    original = mesh_identity.faces(triangles, n, max_work_bytes=max_work_bytes)
    if len(original) > topology_packet.MAX_FACES:
        raise ValueError('Tiled mesh has more triangles than its packet admits')
    for first in range(0, n, 4096):
        if not np.all(np.isfinite(X[first : first + 4096])):
            raise ValueError('A mesh requires finite positions for every vertex at every frame')
    clock = np.arange(frames, dtype=np.float64) if times is None else times
    packet = topology_packet.pack(np.ascontiguousarray(original, dtype='<u4'), n, storage='compact')
    if len(packet) > MAX_TOPOLOGY_BYTES:
        raise MemoryError('Tiled mesh triangle packet exceeds its cap')
    held = len(packet) + original.nbytes * 2
    # A mesh says which of its vertices belong together: prefer the cut that
    # leaves fewer triangles with corners in different tiles.
    size = tiled_field.tile_tracks_for(frames) if tile_tracks is None else tile_tracks
    crossing = {}
    for name in tiled_field.ORDERS:
        owner = np.empty(n, np.int32)
        for index, rows in enumerate(tiled_field.plan_tiles(X, None, size, name)):
            owner[rows] = index
        corners = owner[original]
        crossing[name] = int(np.any(corners != corners[:, :1], axis=1).sum())
    if order is None:
        order = min(tiled_field.ORDERS, key=lambda name: crossing[name])
    elif order not in tiled_field.ORDERS:
        raise ValueError('Unknown tile order: ' + str(order))
    if tile_work_bytes is None:
        tile_work_bytes = tiled_field.tile_workspace(max_work_bytes - held)
    field, field_plan = tiled_field.select_tiled_field(
        X,
        clock,
        np.ones((n, frames), bool),
        epsilon,
        decoder_binaries=decoder_binaries,
        profile=profile,
        candidates=candidates,
        tile_tracks=tile_tracks,
        max_work_bytes=max_work_bytes - held,
        tile_work_bytes=tile_work_bytes,
        tile_wall_seconds=tile_wall_seconds,
        wall_seconds=wall_seconds,
        progress=progress,
        # A new format with nothing earlier to reproduce: the compact identity.
        identity_storage='compact',
        order=order,
    )
    blob = container.pack(
        dict(field=np.frombuffer(field, np.uint8), topology=np.frombuffer(packet, np.uint8)),
        _metadata(X.shape, X.dtype.str, len(original), original.dtype.str),
        compression='none',
    )
    if len(blob) > MAX_ARCHIVE_BYTES:
        raise MemoryError('Tiled mesh archive exceeds its cap')
    plan = dict(
        schema=1,
        kind='tiled-mesh-plan',
        shape=list(X.shape),
        dtype=X.dtype.str,
        faces=len(original),
        topology_dtype=original.dtype.str,
        epsilon=float(epsilon),
        status='failed',
        partition=dict(order=order, triangles_across_tiles=crossing),
        field=field_plan,
    )
    del field
    try:
        # The complete archive once more: every vertex sample and the triangle bytes.
        record = decode_tiled_mesh(
            blob,
            decoder_binaries=decoder_binaries,
            max_work_bytes=max_work_bytes,
            tile_work_bytes=tile_work_bytes,
        )
        if (
            record.positions.shape != X.shape
            or record.positions.dtype != X.dtype
            or record.times.tobytes() != np.ascontiguousarray(clock, dtype=np.float64).tobytes()
        ):
            raise ValueError('Decoded tiled mesh changed shape, dtype or clock')
        mesh_identity.audit_faces(
            record.triangles, original, vertices=n, max_work_bytes=max_work_bytes
        )
        worst = squared = 0.0
        for first in range(0, n, 4096):
            part = slice(first, first + 4096)
            quality = api.audit(
                X[part], record.positions[part], np.ones((len(X[part]), frames), bool), epsilon
            )
            if not quality['passed']:
                raise ValueError('Decoded tiled mesh exceeds epsilon')
            worst = max(worst, quality['max_error'])
            squared += quality['rms_error'] ** 2 * len(X[part]) * frames
    except Exception as error:
        plan.update(error_type=type(error).__name__, error=str(error)[:2048])
        raise observed.FieldSelectionFailure(str(error), plan) from error
    topology = container.packet_info(packet)['metadata']
    plan.update(
        status='selected',
        complete_bytes=len(blob),
        field_bytes=field_plan['complete_bytes'],
        topology_bytes=len(packet),
        topology_coding=topology.get('coding', 'legacy'),
        bits_per_triangle=8 * len(packet) / len(original),
        framing_bytes=len(blob) - field_plan['complete_bytes'] - len(packet),
        bits_per_position=8 * len(blob) / (n * frames),
        winners=field_plan['winners'],
        independent_audit=dict(
            audit_passed=True,
            full_coverage=True,
            max_error=worst,
            rms_error=(squared / (n * frames)) ** 0.5,
            triangles_exact=True,
            error_scope='every original vertex sample and the exact triangle bytes, decoded from the complete archive',
        ),
        elapsed_seconds=time.monotonic() - started,
    )
    return blob, plan
