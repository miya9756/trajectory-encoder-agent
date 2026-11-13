"""Self-contained, checksummed binary array packets; all header bytes count.

``frame`` and ``parse`` read a packet header without importing NumPy, so the
decoder router can inspect an archive before any numerical module is loaded.
"""

from __future__ import annotations

import json
import math
import struct
import zlib

MAGIC = b'TRCODEC1'
PREFIX = struct.Struct('<8sII')
MAX_HEADER = 1 << 20


def pack(arrays, metadata, compression='zstd', level=3):
    import numpy as np

    descriptors, parts, offset = [], [], 0
    for name, array in sorted(arrays.items()):
        a = np.asarray(array)
        if not isinstance(name, str) or a.dtype.kind not in 'biuf' or a.dtype.hasobject:
            raise ValueError('Packet arrays must have string names and plain numerical dtypes')
        dtype = a.dtype.newbyteorder('<')
        a = np.ascontiguousarray(a, dtype=dtype)
        raw = a.tobytes(order='C')
        descriptors.append(
            dict(name=name, dtype=dtype.str, shape=list(a.shape), offset=offset, bytes=len(raw))
        )
        parts.append(raw)
        offset += len(raw)
    payload = b''.join(parts)
    if compression == 'zstd':
        import zstandard

        payload = zstandard.ZstdCompressor(level=level).compress(payload)
    elif compression != 'none':
        raise ValueError('Unknown payload compression: ' + compression)
    header = json.dumps(
        dict(
            version=1,
            arrays=descriptors,
            metadata=metadata,
            compression=compression,
            raw_bytes=offset,
        ),
        separators=(',', ':'),
        sort_keys=True,
        allow_nan=False,
    ).encode('utf-8')
    if len(header) > MAX_HEADER:
        raise ValueError('Packet metadata exceeds 1 MiB')
    checksum = zlib.crc32(payload, zlib.crc32(header))
    return PREFIX.pack(MAGIC, len(header), checksum) + header + payload


def frame(blob, *, max_header=MAX_HEADER, check=True):
    """Split one packet into ``(header_bytes, payload_view)`` without parsing it.

    Checks the prefix, magic, header extent and, unless ``check`` is false, the
    CRC over header and payload. Nothing is decompressed or JSON-decoded, so a
    caller can charge the header to its workspace before parsing. This is the
    only place the packet prefix is read.
    """
    try:
        view = memoryview(blob).cast('B')
    except (TypeError, ValueError) as error:
        raise ValueError('Expected a complete in-memory packet') from error
    if len(view) < PREFIX.size:
        raise ValueError('Truncated trajectory packet')
    magic, size, checksum = PREFIX.unpack_from(view)
    if magic != MAGIC or not 2 <= size <= max_header or PREFIX.size + size > len(view):
        raise ValueError('Invalid trajectory packet header')
    header_bytes = bytes(view[PREFIX.size : PREFIX.size + size])
    payload = view[PREFIX.size + size :]
    if check and zlib.crc32(payload, zlib.crc32(header_bytes)) != checksum:
        raise ValueError('Trajectory packet checksum mismatch')
    return header_bytes, payload


def parse(header_bytes, *, pairs_hook=None):
    """Decode and check the JSON framing of a header returned by ``frame``."""
    try:
        header = json.loads(header_bytes, object_pairs_hook=pairs_hook)
    except (ValueError, RecursionError) as error:
        raise ValueError('Malformed trajectory packet header') from error
    if (
        not isinstance(header, dict)
        or type(header.get('version')) is not int
        or header['version'] != 1
        or header.get('compression') not in ('none', 'zstd')
        or type(header.get('raw_bytes')) is not int
        or header['raw_bytes'] < 0
        or not isinstance(header.get('metadata'), dict)
        or not isinstance(header.get('arrays'), list)
    ):
        raise ValueError('Malformed trajectory packet framing')
    return header


def describe(header, *, max_arrays=None, max_rank=None, strict=False):
    """Validate the array table of a parsed header before any payload is touched.

    Returns ``{name: (shape, dtype, bytes)}``. ``strict`` also requires the exact
    descriptor key set and a name of 1..128 characters.
    """
    import numpy as np

    rows, raw = header['arrays'], header['raw_bytes']
    if max_arrays is not None and not 1 <= len(rows) <= max_arrays:
        raise ValueError('Packet array count is outside the supported range')
    descriptors, offset = {}, 0
    for row in rows:
        if not isinstance(row, dict) or (
            strict and set(row) != {'name', 'shape', 'dtype', 'offset', 'bytes'}
        ):
            raise ValueError('Malformed array descriptor')
        name, shape, value = row.get('name'), row.get('shape'), row.get('dtype')
        if (
            not isinstance(name, str)
            or name in descriptors
            or (strict and not 1 <= len(name) <= 128)
            or not isinstance(value, str)
            or not isinstance(shape, list)
            or (max_rank is not None and len(shape) > max_rank)
            or any(type(n) is not int or n < 0 for n in shape)
        ):
            raise ValueError('Malformed array identity')
        try:
            dtype = np.dtype(value)
        except (ValueError, TypeError) as error:
            raise ValueError('Invalid array dtype') from error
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
            raise ValueError('Array offsets or lengths are inconsistent')
        descriptors[name] = (tuple(shape), dtype, length)
        offset += length
    if offset != raw:
        raise ValueError('Packet contains undescribed bytes')
    return descriptors


def _info(blob, header_bytes, payload, header):
    return dict(
        bytes=len(blob),
        header_bytes=PREFIX.size + len(header_bytes),
        payload_bytes=len(payload),
        uncompressed_payload_bytes=header['raw_bytes'],
        metadata=header['metadata'],
    )


def layout(blob, *, max_arrays=None, max_rank=None, max_header=MAX_HEADER, strict=False):
    """Inspect a packet before decompression: ``(info, descriptors, header)``.

    ``info`` is what ``packet_info`` returns; ``descriptors`` come from
    ``describe``; ``header`` is the parsed framing.
    """
    header_bytes, payload = frame(blob, max_header=max_header)
    header = parse(header_bytes)
    descriptors = describe(header, max_arrays=max_arrays, max_rank=max_rank, strict=strict)
    return _info(blob, header_bytes, payload, header), descriptors, header


def unpack(blob, max_bytes=8 << 30):
    import numpy as np

    header_bytes, payload = frame(blob)
    header = parse(header_bytes)
    raw_bytes = header['raw_bytes']
    if raw_bytes > max_bytes:
        raise ValueError('Unsupported packet or decompression size limit exceeded')
    if header['compression'] == 'zstd':
        import zstandard

        parameters = zstandard.get_frame_parameters(payload)
        if parameters.content_size != raw_bytes:
            raise ValueError('Zstd content size differs from declared payload size')
        if parameters.window_size > max_bytes:
            raise ValueError('Zstd window exceeds memory budget')
        payload = zstandard.ZstdDecompressor().decompress(
            payload, max_output_size=max(1, raw_bytes)
        )
    elif header['compression'] != 'none':
        raise ValueError('Unknown packet payload codec')
    if len(payload) != raw_bytes:
        raise ValueError('Packet payload size mismatch')
    arrays, offset = {}, 0
    for name, (shape, dtype, size) in describe(header).items():
        arrays[name] = np.frombuffer(
            payload, dtype=dtype, count=math.prod(shape), offset=offset
        ).reshape(shape)
        offset += size
    return arrays, header['metadata']


def packet_info(blob):
    """Sizes and metadata of a packet from its header alone (no CRC, no payload use)."""
    header_bytes, payload = frame(blob, check=False)
    return _info(blob, header_bytes, payload, parse(header_bytes))
