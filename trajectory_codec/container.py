"""Self-contained, checksummed binary array packets; all header bytes count."""

from __future__ import annotations

import json
import math
import struct
import zlib

import numpy as np

MAGIC = b'TRCODEC1'
PREFIX = struct.Struct('<8sII')
MAX_HEADER = 1 << 20


def pack(arrays, metadata, compression='zstd', level=3):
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


def unpack(blob, max_bytes=8 << 30):
    if len(blob) < PREFIX.size:
        raise ValueError('Truncated trajectory packet')
    magic, size, checksum = PREFIX.unpack_from(blob)
    if magic != MAGIC or size > MAX_HEADER or PREFIX.size + size > len(blob):
        raise ValueError('Invalid trajectory packet header')
    header_bytes = blob[PREFIX.size : PREFIX.size + size]
    header = json.loads(header_bytes)
    raw_bytes = header['raw_bytes']
    if type(raw_bytes) is not int or not 0 <= raw_bytes <= max_bytes or header.get('version') != 1:
        raise ValueError('Unsupported packet or decompression size limit exceeded')
    payload = blob[PREFIX.size + size :]
    if zlib.crc32(payload, zlib.crc32(header_bytes)) != checksum:
        raise ValueError('Trajectory packet checksum mismatch')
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
    for item in header['arrays']:
        name, shape, dtype = item['name'], item['shape'], np.dtype(item['dtype'])
        if (
            not isinstance(name, str)
            or name in arrays
            or dtype.kind not in 'biuf'
            or dtype.hasobject
            or any(type(n) is not int or n < 0 for n in shape)
        ):
            raise ValueError('Invalid array descriptor')
        size = math.prod(shape) * dtype.itemsize
        if item['offset'] != offset or item['bytes'] != size or offset + size > raw_bytes:
            raise ValueError('Array offsets or lengths are inconsistent')
        arrays[name] = np.frombuffer(
            payload, dtype=dtype, count=math.prod(shape), offset=offset
        ).reshape(shape)
        offset += size
    if offset != raw_bytes:
        raise ValueError('Packet contains undescribed bytes')
    return arrays, header['metadata']


def packet_info(blob):
    if len(blob) < PREFIX.size:
        raise ValueError('Truncated trajectory packet')
    magic, size, _ = PREFIX.unpack_from(blob)
    if magic != MAGIC or size > MAX_HEADER or PREFIX.size + size > len(blob):
        raise ValueError('Invalid packet')
    header = json.loads(blob[PREFIX.size : PREFIX.size + size])
    return dict(
        bytes=len(blob),
        header_bytes=PREFIX.size + size,
        payload_bytes=len(blob) - PREFIX.size - size,
        uncompressed_payload_bytes=header['raw_bytes'],
        metadata=header['metadata'],
    )
