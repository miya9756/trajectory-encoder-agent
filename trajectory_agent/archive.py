"""One bounded, source-free entry point for supported in-memory archives.

Native packets keep their existing records, including optional coverage fields.
Optional author formats require caller-supplied pinned executables; archive data
cannot choose Python imports or executable paths. File streams, indexed mesh
sequences and browser playback bundles retain their separate entry points.

The wall budget is cumulative through framing and optional author dispatch.
Native libraries cannot be preempted safely in-process: library callers install
their process CPU/address-space limits, as the CLI/benchmark workers do.
"""
from __future__ import annotations

import importlib
import json
import math
from collections.abc import Mapping
import os
import struct
import time
import zlib

DEFAULT_WORK_BYTES = 256 << 20
MAX_ARCHIVE_BYTES = 64 << 20
_PREFIX = struct.Struct('<8sII')
_FAMILIES = ('mdz', 'hrtc', 'pfpl', 'sperr', 'mixpiece')
_AUTHOR_KINDS = {
    'mdz-mesh-reference': ('benchmarks.mdz_reference', 'mdz'),
    'mdz-ordered-mesh-reference': ('benchmarks.mdz_ordered', 'mdz'),
    'mdz-shared-model-reference': ('benchmarks.mdz_models', 'mdz'),
    'mdz-ordered-shared-model-reference': ('benchmarks.mdz_ordered_models', 'mdz'),
    'hrtc-mesh-reference': ('benchmarks.hrtc_reference', 'hrtc'),
    'pfpl-mesh-reference': ('benchmarks.pfpl_reference', 'pfpl'),
    'sperr-mesh-reference': ('benchmarks.sperr_reference', 'sperr'),
    'sperr-shared-model-reference': ('benchmarks.sperr_models', 'sperr'),
    'mixpiece-mesh-reference': ('benchmarks.mixpiece_reference', 'mixpiece'),
}


def _header(blob, available_work):
    if not isinstance(blob, bytes) or not _PREFIX.size <= len(blob) <= MAX_ARCHIVE_BYTES:
        raise ValueError('Expected a bounded complete in-memory archive')
    magic, size, checksum = _PREFIX.unpack_from(blob)
    if magic != b'TRCODEC1' or size > 1 << 20 or _PREFIX.size+size > len(blob):
        raise ValueError('Unsupported archive: file streams, .mseq and browser bundles use separate decoders')
    # JSON containers cost more than their serialized text. Reserve a bounded
    # conservative parsing allowance before creating any header objects.
    if size*32 + (64 << 10) > available_work:
        raise MemoryError('Archive metadata parsing exceeds remaining workspace')
    header_bytes = blob[_PREFIX.size:_PREFIX.size+size]
    payload = memoryview(blob)[_PREFIX.size+size:]
    if zlib.crc32(payload, zlib.crc32(header_bytes)) != checksum:
        raise ValueError('Archive checksum mismatch')
    try:
        header = json.loads(header_bytes)
    except (ValueError, RecursionError) as error:
        raise ValueError('Malformed archive metadata') from error
    if (not isinstance(header, dict) or header.get('version') != 1
            or header.get('compression') not in ('none', 'zstd')
            or type(header.get('raw_bytes')) is not int or header['raw_bytes'] < 0
            or not isinstance(header.get('metadata'), dict)):
        raise ValueError('Malformed supported archive framing')
    meta = header['metadata']
    if type(meta.get('schema')) is not int or meta['schema'] != 1:
        raise ValueError('Unsupported archive schema')
    return meta, size, header['raw_bytes']


def decode_archive(blob, *, decoder_binaries=None, max_work_bytes=DEFAULT_WORK_BYTES,
                   wall_seconds=88, threads=1):
    """Decode a whitelisted bounded archive without original arrays or refitting.

    ``decoder_binaries`` maps optional author family names to installed paths.
    Existing adapter validators check their archived hashes/dependencies. The
    function returns the original decoder's typed record and does not invent
    IDs, visibility, topology or claims of an original-source error re-audit.
    """
    if type(max_work_bytes) is not int or not 1 << 20 <= max_work_bytes <= DEFAULT_WORK_BYTES:
        raise ValueError('Archive workspace must be from 1 to 256 MiB')
    if type(threads) is not int or threads != 1:
        raise ValueError('Common archive decoding uses exactly one numerical thread')
    if isinstance(wall_seconds, bool) or not isinstance(wall_seconds, (int, float)) or not math.isfinite(wall_seconds) or wall_seconds <= 0:
        raise ValueError('wall_seconds must be finite and positive')
    if decoder_binaries is None:
        decoder_binaries = {}
    if (not isinstance(decoder_binaries, Mapping)
            or any(k not in _FAMILIES or not isinstance(v, (str, os.PathLike))
                   for k, v in decoder_binaries.items())):
        raise ValueError('decoder_binaries must map known author families to explicit installed paths')
    deadline = time.monotonic()+wall_seconds
    reserve = len(blob) if isinstance(blob, bytes) else 0
    if isinstance(blob, bytes) and blob.startswith(b'TRCENV01'):
        envelope = importlib.import_module('trajectory_codec.archive_envelope')
        wrapped = envelope.unpack(blob, max_work_bytes=max_work_bytes)
        blob, reserve = wrapped.inner, wrapped.workspace_bytes
        if envelope.is_envelope(blob):
            raise ValueError('Nested archive envelopes are unsupported')
    meta, header_size, raw_bytes = _header(blob, max_work_bytes-reserve)
    # The caller's archive/envelope buffers stay alive during inner decoding.
    # Reserve them and bounded JSON/header copies before allocating outputs.
    remaining = max_work_bytes-reserve-header_size*32-(64 << 10)
    if remaining < 1 << 20 or raw_bytes > remaining:
        raise MemoryError('Archive framing leaves insufficient inner decoder workspace')
    wall = deadline-time.monotonic()
    if wall <= 0:
        raise TimeoutError('Whole archive decode wall budget exhausted')
    kind = meta.get('kind')
    if kind is None:
        if not isinstance(meta.get('method'), str):
            raise ValueError('Native packet metadata must name its method')
        # api.decode owns its existing fixed backend whitelist and validators.
        module = importlib.import_module('trajectory_codec.api')
        record = module.decode(blob, max_work_bytes=remaining, threads=1)
    elif kind in ('fixed-topology-mesh', 'fixed-topology-mesh-graph'):
        module = importlib.import_module('trajectory_codec.mesh_archive')
        record = module.unpack_mesh(blob, max_work_bytes=remaining, threads=1)
    elif kind == 'observed-native':
        module = importlib.import_module('trajectory_codec.observed_archive')
        record = module.decode_archive(blob, max_work_bytes=remaining, threads=1)
    elif kind in ('grouped-temporal-field', 'grouped-temporal-mesh'):
        module = importlib.import_module('trajectory_codec.shared_temporal')
        decoder = module.decode_mesh if kind == 'grouped-temporal-mesh' else module.decode
        record = decoder(blob, max_work_bytes=remaining, threads=1)
    else:
        if kind == 'observed-author-reference':
            family = meta.get('method')
            if family not in _FAMILIES:
                raise ValueError('Unsupported observed author method')
            target = 'benchmarks.observed_reference'
        elif isinstance(kind, str) and kind in _AUTHOR_KINDS:
            target, family = _AUTHOR_KINDS[kind]
        else:
            raise ValueError('Unsupported archive decoder kind')
        if family not in decoder_binaries:
            raise ValueError('This optional archive requires decoder_binaries['+repr(family)+']')
        module = importlib.import_module(target)
        wall = deadline-time.monotonic()
        if wall <= 0:
            raise TimeoutError('Whole archive decode wall budget exhausted')
        record = module.decode_archive(blob, binary=decoder_binaries[family],
            max_work_bytes=remaining, wall_seconds=wall)
    if time.monotonic() > deadline:
        raise TimeoutError('Whole archive decode wall budget exhausted')
    return record
