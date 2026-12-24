"""One bounded, source-free entry point for supported in-memory archives.

Native packets keep their existing records, including optional coverage fields.
Optional author formats require caller-supplied pinned executables; archive data
cannot choose Python imports or executable paths. A container of archives (a
tiled field or tiled mesh) goes to its registered decoder, which decodes every
tile through this function again. File streams, indexed mesh sequences and
the scene files (.4evs, .tgs) are read by ``trajectory_agent.decode``.

The wall budget is cumulative through framing and optional author dispatch.
Native libraries cannot be preempted safely in-process: library callers install
their process CPU/address-space limits, as the CLI/benchmark workers do.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
import os
import struct
import time

from trajectory_common.archive_registry import (
    AUTHOR_DECODER_KINDS,
    AUTHOR_FAMILIES,
    decoder_route,
)
from trajectory_common.budget import DEFAULT_WORK_BYTES, work_bytes


MAX_ARCHIVE_BYTES = 64 << 20
_PREFIX = struct.Struct('<8sII')
_FAMILIES = AUTHOR_FAMILIES
# Retain these private aliases for existing callers/tests while one registry
# owns the actual decoder targets and scopes.
_AUTHOR_KINDS = AUTHOR_DECODER_KINDS


def _header(blob, available_work):
    if not isinstance(blob, bytes) or not _PREFIX.size <= len(blob) <= MAX_ARCHIVE_BYTES:
        raise ValueError('Expected a bounded complete in-memory archive')
    from trajectory_codec import container

    try:
        header_bytes, _ = container.frame(blob, check=False)
    except ValueError as error:
        raise ValueError(
            'Unsupported archive: file streams and .mseq use separate decoders'
        ) from error
    size = len(header_bytes)
    # JSON containers cost more than their serialized text. Reserve a bounded
    # conservative parsing allowance before creating any header objects.
    if size * 32 + (64 << 10) > available_work:
        raise MemoryError('Archive metadata parsing exceeds remaining workspace')
    container.frame(blob)
    header = container.parse(header_bytes)
    meta = header['metadata']
    if type(meta.get('schema')) is not int or meta['schema'] != 1:
        raise ValueError('Unsupported archive schema')
    return meta, size, header['raw_bytes']


def _container_route(blob, available_work):
    """The registry route of a container of archives (a tiled field or mesh), or None.

    Anything else, including a malformed header, returns None and is left to
    the ordinary path, which reports it.
    """
    from trajectory_codec import container

    if not blob.startswith(container.MAGIC):
        return None
    try:
        header_bytes, _ = container.frame(blob, check=False)
        if len(header_bytes) * 32 + (64 << 10) > available_work:
            return None
        route = decoder_route(container.parse(header_bytes)['metadata'])
    except ValueError:
        return None
    return route if route.container else None


def _decode_container(route, blob, decoder_binaries, work, deadline):
    """Decode a tiled container; its tiles share the workspace and the deadline."""
    if work // 2 < 1 << 20:
        raise MemoryError('Archive framing leaves insufficient tile workspace')
    decoder = getattr(importlib.import_module(route.module), route.entrypoint)
    record = decoder(
        blob,
        decoder_binaries=decoder_binaries,
        max_work_bytes=work,
        tile_work_bytes=min(DEFAULT_WORK_BYTES, work // 2),
        deadline=deadline,
    )
    if time.monotonic() > deadline:
        raise TimeoutError('Whole archive decode wall budget exhausted')
    return record


def decode_archive(
    blob, *, decoder_binaries=None, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=88, threads=1
):
    """Decode a whitelisted bounded archive without original arrays or refitting.

    ``decoder_binaries`` maps optional author family names to installed paths.
    Existing adapter validators check their archived hashes/dependencies. The
    function returns the original decoder's typed record and does not invent
    IDs, visibility, topology or claims of an original-source error re-audit.
    """
    work_bytes(max_work_bytes)
    if type(threads) is not int or threads != 1:
        raise ValueError('Common archive decoding uses exactly one numerical thread')
    if (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not math.isfinite(wall_seconds)
        or wall_seconds <= 0
    ):
        raise ValueError('wall_seconds must be finite and positive')
    if decoder_binaries is None:
        decoder_binaries = {}
    if not isinstance(decoder_binaries, Mapping) or any(
        k not in _FAMILIES or not isinstance(v, (str, os.PathLike))
        for k, v in decoder_binaries.items()
    ):
        raise ValueError(
            'decoder_binaries must map known author families to explicit installed paths'
        )
    deadline = time.monotonic() + wall_seconds
    reserve = len(blob) if isinstance(blob, bytes) else 0
    if isinstance(blob, bytes) and blob.startswith(b'TRCENV01'):
        envelope = importlib.import_module('trajectory_codec.archive_envelope')
        wrapped = envelope.unpack(blob, max_work_bytes=max_work_bytes)
        blob, reserve = wrapped.inner, wrapped.workspace_bytes
        if envelope.is_envelope(blob):
            raise ValueError('Nested archive envelopes are unsupported')
    if isinstance(blob, bytes):
        route = _container_route(blob, max_work_bytes - reserve)
        if route is not None:
            # The container's decoder charges its own copies of ``blob``.
            work = max_work_bytes - reserve + len(blob)
            return _decode_container(route, blob, decoder_binaries, work, deadline)
    meta, header_size, raw_bytes = _header(blob, max_work_bytes - reserve)
    # The caller's archive/envelope buffers stay alive during inner decoding.
    # Reserve them and bounded JSON/header copies before allocating outputs.
    remaining = max_work_bytes - reserve - header_size * 32 - (64 << 10)
    if remaining < 1 << 20 or raw_bytes > remaining:
        raise MemoryError('Archive framing leaves insufficient inner decoder workspace')
    # One archive's decoder admits at most the default workspace; only a
    # container of archives (above) is given more, for its dense field.
    remaining = min(remaining, DEFAULT_WORK_BYTES)
    wall = deadline - time.monotonic()
    if wall <= 0:
        raise TimeoutError('Whole archive decode wall budget exhausted')
    route = decoder_route(meta)
    if route.family is not None and route.family not in decoder_binaries:
        raise ValueError(
            'This optional archive requires decoder_binaries[' + repr(route.family) + ']'
        )
    module = importlib.import_module(route.module)
    decoder = getattr(module, route.entrypoint)
    if route.family is None:
        options = dict(max_work_bytes=remaining, threads=1)
        if meta.get('kind') == 'mesh-topology-dtype-envelope-v1':
            options['wall_seconds'] = deadline - time.monotonic()
        record = decoder(blob, **options)
    else:
        wall = deadline - time.monotonic()
        if wall <= 0:
            raise TimeoutError('Whole archive decode wall budget exhausted')
        record = decoder(
            blob, binary=decoder_binaries[route.family], max_work_bytes=remaining, wall_seconds=wall
        )
    if time.monotonic() > deadline:
        raise TimeoutError('Whole archive decode wall budget exhausted')
    return record
