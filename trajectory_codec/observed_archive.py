"""Bounded native archives with explicit original row/organ identity.

The numerical packets are the ordinary ``trajectory_codec.api`` formats. This
layer frames their exact clock and visibility per batch, and stores explicit
integer track IDs and optional organ labels once. It adds no geometry loss.
Legacy uint32 identities retain their version-1 bytes. A version-2 identity
sidepacket preserves absent labels and other signed/unsigned integer dtypes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

DEFAULT_WORK_BYTES = 256 << 20


@dataclass(frozen=True)
class ObservedRecord:
    positions: object
    times: object
    valid: object
    track_ids: object
    organ_labels: object
    metadata: dict


def _budget(value):
    if type(value) is not int or not 1 << 20 <= value <= DEFAULT_WORK_BYTES:
        raise ValueError('Observed archive workspace must be from 1 to 256 MiB')
    return value


def _identity(track_ids, organ_labels, tracks):
    import numpy as np

    arrays = (track_ids,) if organ_labels is None else (track_ids, organ_labels)
    if any(
        not isinstance(a, np.ndarray)
        or a.shape != (tracks,)
        or a.dtype.kind not in 'iu'
        or a.dtype.itemsize not in (1, 2, 4, 8)
        or not a.dtype.isnative
        for a in arrays
    ):
        raise ValueError(
            'Expected exact native-endian integer track IDs and optional integer organ labels'
        )
    if len(np.unique(track_ids)) != tracks:
        raise ValueError('Original track IDs must be unique')


def decode_archive(blob, *, max_work_bytes=DEFAULT_WORK_BYTES, threads=1):
    """Decode source-free, retaining exact IDs, labels, visibility and clock."""
    import numpy as np
    from trajectory_codec import api, container
    from trajectory_codec.mesh import mesh_archive

    budget = _budget(max_work_bytes)
    if type(threads) is not int or threads != 1:
        raise ValueError('Observed archives use exactly one numerical thread')
    if not isinstance(blob, bytes) or len(blob) * 4 + (8 << 20) > budget:
        raise MemoryError('Observed native archive copies exceed workspace')
    info, descriptors = mesh_archive._layout(blob)
    meta = info['metadata']
    if (
        not isinstance(meta, dict)
        or meta.get('kind') != 'observed-native'
        or type(meta.get('schema')) is not int
        or meta['schema'] != 1
        or meta.get('full_coverage') is not True
        or set(descriptors) != {'identity', 'trajectories'}
        or any(len(s) != 1 or d != np.uint8 for s, d, _ in descriptors.values())
        or info['uncompressed_payload_bytes'] != info['payload_bytes']
        or info['uncompressed_payload_bytes'] > budget // 4
    ):
        raise ValueError('Malformed observed native archive')
    # The original format has an uncompressed outer payload. Checking the
    # declared compression as well prevents a compressed same-length impostor.
    import json

    _, header_size, _ = container.PREFIX.unpack_from(blob)
    header_meta = json.loads(blob[container.PREFIX.size : container.PREFIX.size + header_size])
    if header_meta.get('compression') != 'none':
        raise ValueError('Observed native outer payload must be uncompressed')
    arrays, _ = container.unpack(blob, max_bytes=budget // 4)
    native = arrays['trajectories']
    header, shape, dtype, offset = mesh_archive._header(native, budget)
    if (
        math.prod(shape[:2]) > 1_048_576
        or list(shape) != meta.get('shape')
        or dtype.str != meta.get('dtype')
        or math.prod(shape) * dtype.itemsize * 8 + len(blob) * 4 + (16 << 20) > budget
    ):
        raise MemoryError('Observed native dense output exceeds bounded scope')
    identity_blob = arrays['identity'].tobytes()
    ii, dd = mesh_archive._layout(identity_blob)
    identity_schema = meta.get('identity_schema', 1)
    if type(identity_schema) is not int or identity_schema not in (1, 2):
        raise ValueError('Unsupported observed identity schema')
    if identity_schema == 1:
        if (
            ii['metadata'] != {'schema': 1, 'kind': 'original-row-and-organ-identity'}
            or set(dd) != {'track_ids', 'organ_labels'}
            or any(
                s != (shape[0],) or d != np.dtype('<u4') or length != shape[0] * 4
                for s, d, length in dd.values()
            )
        ):
            raise ValueError('Malformed exact row/organ identity sidepacket')
    else:
        im = ii['metadata']
        if (
            not isinstance(im, dict)
            or type(im.get('schema')) is not int
            or im['schema'] != 2
            or im.get('kind') != 'original-observed-row-identity'
            or type(im.get('organ_labels_present')) is not bool
            or set(im) != {'schema', 'kind', 'organ_labels_present'}
            or set(dd)
            != ({'track_ids', 'organ_labels'} if im['organ_labels_present'] else {'track_ids'})
            or any(
                s != (shape[0],)
                or d.kind not in 'iu'
                or d.itemsize not in (1, 2, 4, 8)
                or length != shape[0] * d.itemsize
                for s, d, length in dd.values()
            )
        ):
            raise ValueError('Malformed version-2 observed identity sidepacket')
    identity, _ = container.unpack(identity_blob, max_bytes=shape[0] * 16)
    _identity(identity['track_ids'], identity.get('organ_labels'), shape[0])
    live = (
        math.prod(shape) * dtype.itemsize * 3 + math.prod(shape[:2]) * 2 + len(blob) * 4 + (8 << 20)
    )
    remaining = budget - live
    if remaining < 1 << 20:
        raise MemoryError('Observed native outputs leave insufficient nested packet workspace')
    positions = np.full(shape, np.nan, dtype=dtype)
    valid = np.zeros(shape[:2], dtype=bool)
    clock = None
    row = packets = 0
    while offset < len(native):
        if offset + 8 > len(native) or row >= shape[0]:
            raise ValueError('Truncated or extra observed native packet')
        (size,) = mesh_archive.U64.unpack_from(native, offset)
        offset += 8
        if size < 16 or offset + size > len(native):
            raise ValueError('Truncated observed native packet')
        count = min(header['batch_tracks'], shape[0] - row)
        packet = native[offset : offset + size].tobytes()
        metadata = container.packet_info(packet)['metadata']
        if (
            not isinstance(metadata, dict)
            or metadata.get('shape') != [count, shape[1], shape[2]]
            or metadata.get('dtype') != dtype.str
        ):
            raise ValueError('Observed native packet identity differs from original partition')
        record = api.decode(packet, threads=1, max_work_bytes=remaining)
        offset += size
        if (
            record.positions.shape != (count, shape[1], shape[2])
            or record.positions.dtype != dtype
            or record.valid.shape != (count, shape[1])
            or record.valid.dtype != np.bool_
            or record.retained_tracks is not None
            or record.source_valid is not None
            or record.times.dtype != np.float64
            or record.times.shape != (shape[1],)
            or not np.isnan(record.positions[~record.valid]).all()
        ):
            raise ValueError('Observed native packet changed source coverage/dtype')
        if clock is None:
            clock = record.times
        elif record.times.tobytes() != clock.tobytes():
            raise ValueError('Observed native packet clocks differ')
        positions[row : row + count] = record.positions
        valid[row : row + count] = record.valid
        row += count
        packets += 1
    if (
        row != shape[0]
        or packets != (shape[0] + header['batch_tracks'] - 1) // header['batch_tracks']
    ):
        raise ValueError('Observed native packet partition differs')
    return ObservedRecord(
        positions, clock, valid, identity['track_ids'], identity.get('organ_labels'), meta
    )


def encode_candidate(
    X,
    times,
    valid,
    epsilon,
    *,
    method,
    track_ids,
    organ_labels=None,
    options=None,
    batch_tracks=128,
    max_work_bytes=DEFAULT_WORK_BYTES,
    threads=1,
):
    """Encode and audit a complete bounded field without dropping observations."""
    import numpy as np
    from trajectory_codec import api, container
    from trajectory_codec.mesh import mesh_archive

    budget = _budget(max_work_bytes)
    if type(threads) is not int or threads != 1:
        raise ValueError('Observed archives use exactly one numerical thread')
    if type(batch_tracks) is not int or not 1 <= batch_tracks <= 4096:
        raise ValueError('batch_tracks must be an integer in [1,4096]')
    if options is not None and not isinstance(options, dict):
        raise ValueError('Native encoding options must be an explicit dictionary')
    options = {} if options is None else dict(options)
    if any(key in options for key in ('verify', 'threads', 'max_work_bytes', 'drop_fraction')):
        raise ValueError('Observed archive controls require strict verified coverage')
    # Bound caller-owned ndarray shape and all declared framing copies before
    # api._inputs creates its dense finite/visibility validation masks.
    if (
        not isinstance(X, np.ndarray)
        or X.dtype not in (np.dtype('float32'), np.dtype('float64'))
        or X.ndim != 3
        or X.shape[2] != 3
        or not X.shape[0]
        or not X.shape[1]
        or X.shape[1] > 4096
        or math.prod(X.shape[:2]) > 1_048_576
    ):
        raise ValueError(
            'Observed archive needs bounded XYZ with at most 4096 frames/1048576 slots'
        )
    preliminary = X.nbytes * 4 + math.prod(X.shape[:2]) * 4 + X.shape[0] * 8 + (8 << 20)
    if budget - preliminary < 1 << 20:
        raise MemoryError('Observed native framing leaves insufficient packet workspace')
    X, clock, mask = api._inputs(X, times, valid)
    _identity(track_ids, organ_labels, len(X))
    remaining = budget - (
        X.nbytes * 4
        + mask.nbytes * 4
        + track_ids.nbytes
        + (0 if organ_labels is None else organ_labels.nbytes)
        + (8 << 20)
    )
    if remaining < 1 << 20:
        raise MemoryError('Observed native framing leaves insufficient packet workspace')
    packets = [
        api.encode(
            X[first : first + batch_tracks],
            clock,
            mask[first : first + batch_tracks],
            epsilon,
            method=method,
            threads=1,
            max_work_bytes=remaining,
            verify=True,
            **options,
        )
        for first in range(0, len(X), batch_tracks)
    ]
    native = mesh_archive.native_archive(
        packets, X.shape, X.dtype, batch_tracks, max_work_bytes=budget
    )
    legacy_identity = (
        track_ids.dtype == np.dtype('<u4')
        and organ_labels is not None
        and organ_labels.dtype == np.dtype('<u4')
    )
    identity_arrays = dict(track_ids=track_ids)
    if organ_labels is not None:
        identity_arrays['organ_labels'] = organ_labels
    identity_metadata = (
        dict(schema=1, kind='original-row-and-organ-identity')
        if legacy_identity
        else dict(
            schema=2,
            kind='original-observed-row-identity',
            organ_labels_present=organ_labels is not None,
        )
    )
    identity = container.pack(identity_arrays, identity_metadata, compression='zstd')
    metadata = dict(
        schema=1, kind='observed-native', shape=list(X.shape), dtype=X.dtype.str, full_coverage=True
    )
    if not legacy_identity:
        metadata['identity_schema'] = 2
    blob = container.pack(
        dict(
            trajectories=np.frombuffer(native, dtype=np.uint8),
            identity=np.frombuffer(identity, dtype=np.uint8),
        ),
        metadata,
        compression='none',
    )
    restored = decode_archive(blob, max_work_bytes=budget)
    if (
        restored.times.tobytes() != clock.tobytes()
        or not np.array_equal(restored.valid, mask)
        or restored.track_ids.dtype != track_ids.dtype
        or restored.track_ids.tobytes() != track_ids.tobytes()
        or ((restored.organ_labels is None) != (organ_labels is None))
        or (
            organ_labels is not None
            and (
                restored.organ_labels.dtype != organ_labels.dtype
                or restored.organ_labels.tobytes() != organ_labels.tobytes()
            )
        )
    ):
        raise ValueError('Observed native archive changed original identities/visibility')
    quality = api.audit(X, restored.positions, mask, epsilon)
    if not quality['passed']:
        raise ValueError('Observed native source error exceeds epsilon')
    quality = dict(
        quality,
        audit_passed=True,
        full_coverage=True,
        exact_original_timestamps=True,
        exact_original_identities=True,
        exact_original_visibility=True,
        exact_original_organ_labels=True,
        source_dtype=str(X.dtype),
        hidden_samples_are_nan=True,
    )
    return blob, dict(
        complete_bytes=len(blob),
        full_coverage=True,
        audit_passed=True,
        method=method,
        packets=len(packets),
        audit=quality,
        trajectory_stream_bytes=len(native),
        identity_sidepacket_bytes=len(identity),
        outer_framing_bytes=len(blob) - len(native) - len(identity),
    )
