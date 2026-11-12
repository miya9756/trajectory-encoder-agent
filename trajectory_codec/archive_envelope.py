"""Optional bounded, lossless framing around one complete accepted archive.

This module owns no numerical codec registry. It accepts one checksummed
TRCODEC1 record up to 64 MiB and preserves every inner byte. Native streams and
indexed mesh sequences require their existing streaming interfaces. Compaction
is explicit postprocessing; it does not change an inner selector's objective or
make its uncompressed-byte pruning bounds valid in the compact-byte domain.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
import zlib

MAGIC = b'TRCENV01'
VERSION = 1
# magic, version, flags, raw length, frame length, raw SHA-256, frame CRC,
# header CRC. The last CRC covers the preceding fixed-width header bytes.
PREFIX = struct.Struct('<8sHHQQ32sII')
INNER_PREFIX = struct.Struct('<8sII')
MAX_INNER_BYTES = 64 << 20
MAX_HEADER_BYTES = 1 << 20
MAX_WINDOW_BYTES = 1 << 20
DEFAULT_WORK_BYTES = 256 << 20
_CONTEXT_RESERVE = 1 << 20


@dataclass(frozen=True)
class EnvelopeRecord:
    inner: bytes
    metadata: dict
    workspace_bytes: int


def _budget(value):
    if type(value) is not int or not 1 << 20 <= value <= 8 << 30:
        raise ValueError('Envelope max_work_bytes must be an integer from 1 MiB to 8 GiB')
    return value


def _view(blob):
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError('Archive envelope input must be bytes-like')
    try:
        view = memoryview(blob).cast('B')
    except (TypeError, ValueError) as error:
        raise ValueError('Archive envelope requires contiguous bytes') from error
    return view


def is_envelope(blob):
    """Recognize only this fixed magic; this performs no imports or decoding."""
    view = _view(blob)
    return len(view) >= len(MAGIC) and bytes(view[: len(MAGIC)]) == MAGIC


def _check_inner(view):
    """Check opaque record framing; its normal decoder owns semantic validity."""
    if is_envelope(view):
        raise ValueError('Recursive compact archive envelopes are not supported')
    if not INNER_PREFIX.size <= len(view) <= MAX_INNER_BYTES:
        raise ValueError('Compact envelopes support bounded complete archives up to 64 MiB')
    magic, size, checksum = INNER_PREFIX.unpack_from(view)
    if magic != b'TRCODEC1':
        raise ValueError(
            'Compact envelopes require one complete TRCODEC1 archive; streams and mesh sequences are excluded'
        )
    if not 2 <= size <= MAX_HEADER_BYTES or INNER_PREFIX.size + size > len(view):
        raise ValueError('Invalid inner archive header length')
    first = INNER_PREFIX.size
    if zlib.crc32(view[first + size :], zlib.crc32(view[first : first + size])) != checksum:
        raise ValueError('Inner archive CRC differs')


def _zstd():
    try:
        import zstandard
    except ImportError as error:
        raise ImportError('Compact archive envelopes require the zstandard package') from error
    return zstandard


def _decode_workspace(archive_bytes, raw_bytes, window_bytes):
    # Charge caller-held compressed bytes, a conservative compressed copy,
    # retained/raw reconstruction copies, actual frame window and decoder
    # context. The dispatcher subtracts this receipt before inner decoding.
    return 2 * archive_bytes + 2 * raw_bytes + window_bytes + _CONTEXT_RESERVE


def compact(blob, *, max_work_bytes=DEFAULT_WORK_BYTES):
    """Wrap one complete record explicitly; even incompressible data is wrapped.

    The caller supplies an already accepted archive. This lossless transform
    neither audits original positions nor chooses a new numerical representation.
    Applications can compare the complete wrapped and unwrapped sizes separately.
    """
    budget = _budget(max_work_bytes)
    view = _view(blob)
    if len(view) > MAX_INNER_BYTES:
        raise MemoryError('Inner archive exceeds the compact envelope size cap')
    if 2 * len(view) + _CONTEXT_RESERVE > budget:
        raise MemoryError('Inner archive framing exceeds envelope workspace')
    _check_inner(view)
    zstd = _zstd()
    parameters = zstd.ZstdCompressionParameters.from_level(
        3,
        source_size=len(view),
        window_log=20,
        threads=0,
        write_checksum=1,
        write_content_size=1,
        write_dict_id=0,
    )
    # Conservative output capacity exceeds Zstd's source-size compression bound.
    bound = len(view) + len(view) // 128 + 1024 + PREFIX.size
    own = (
        2 * len(view)
        + 3 * bound
        + parameters.estimated_compression_context_size()
        + MAX_WINDOW_BYTES
        + _CONTEXT_RESERVE
    )
    if own > budget:
        raise MemoryError(
            'Compaction copies, output and compression context exceed envelope workspace'
        )
    frame = zstd.ZstdCompressor(compression_params=parameters).compress(view)
    p = zstd.get_frame_parameters(frame)
    if (
        p.content_size != len(view)
        or p.window_size > MAX_WINDOW_BYTES
        or p.dict_id != 0
        or not p.has_checksum
        or len(frame) + PREFIX.size > bound
    ):
        raise ValueError('Compressor returned a noncanonical compact frame')
    raw_sha = hashlib.sha256(view).digest()
    header = PREFIX.pack(MAGIC, VERSION, 0, len(view), len(frame), raw_sha, zlib.crc32(frame), 0)
    header = header[:-4] + struct.pack('<I', zlib.crc32(header[:-4]))
    return header + frame


def unpack(blob, *, max_work_bytes=DEFAULT_WORK_BYTES):
    """Strictly unwrap one frame, returning exact inner bytes and work receipt.

    This does not dispatch or import an inner decoder. The returned workspace
    charge remains reserved while a caller retains the envelope and inner bytes.
    Geometry decoding receives ``max_work_bytes - workspace_bytes``.
    """
    budget = _budget(max_work_bytes)
    view = _view(blob)
    if len(view) < PREFIX.size:
        raise ValueError('Truncated compact archive envelope')
    magic, version, flags, raw_size, frame_size, raw_sha, frame_crc, header_crc = (
        PREFIX.unpack_from(view)
    )
    if magic != MAGIC or version != VERSION or flags != 0:
        raise ValueError('Unsupported compact archive envelope magic, version or flags')
    if zlib.crc32(view[: PREFIX.size - 4]) != header_crc:
        raise ValueError('Compact archive envelope header CRC differs')
    if not INNER_PREFIX.size <= raw_size <= MAX_INNER_BYTES:
        raise MemoryError('Compact archive raw length exceeds its bounded archive scope')
    maximum_frame = MAX_INNER_BYTES + MAX_INNER_BYTES // 128 + 1024
    if not 1 <= frame_size <= maximum_frame or len(view) != PREFIX.size + frame_size:
        raise ValueError(
            'Compact archive frame length differs; truncation and trailing bytes are forbidden'
        )
    if 2 * len(view) + 2 * raw_size + _CONTEXT_RESERVE > budget:
        raise MemoryError(
            'Compact archive declared copies exceed envelope workspace before decompression'
        )
    frame = view[PREFIX.size :]
    if zlib.crc32(frame) != frame_crc:
        raise ValueError('Compact archive compressed frame CRC differs')
    zstd = _zstd()
    try:
        p = zstd.get_frame_parameters(frame)
    except zstd.ZstdError as error:
        raise ValueError('Malformed compact archive Zstd frame header') from error
    if p.content_size != raw_size:
        raise ValueError('Compact archive frame content size differs from its exact raw length')
    if p.window_size > MAX_WINDOW_BYTES:
        raise MemoryError('Compact archive frame window exceeds 1 MiB')
    if p.dict_id != 0 or not p.has_checksum:
        raise ValueError(
            'Compact archive frame requires an independent dictionary-free checksummed frame'
        )
    workspace = _decode_workspace(len(view), raw_size, p.window_size)
    if workspace > budget:
        raise MemoryError(
            'Compact archive copies, frame window and decoder context exceed envelope workspace'
        )
    try:
        inner = zstd.ZstdDecompressor().decompress(
            frame, max_output_size=raw_size, read_across_frames=False, allow_extra_data=False
        )
    except zstd.ZstdError as error:
        raise ValueError(
            'Compact archive frame is invalid, truncated or has trailing/concatenated data'
        ) from error
    if len(inner) != raw_size or hashlib.sha256(inner).digest() != raw_sha:
        raise ValueError('Compact archive exact inner length or SHA-256 differs')
    _check_inner(memoryview(inner))
    metadata = dict(
        format='compact-archive-envelope',
        version=VERSION,
        compression='zstd',
        inner_bytes=raw_size,
        frame_bytes=frame_size,
        complete_bytes=len(view),
        inner_sha256=raw_sha.hex(),
        window_bytes=p.window_size,
        checksummed=True,
        scope='one complete TRCODEC1 record; inner observation acceptance remains the decoder/caller responsibility',
    )
    return EnvelopeRecord(inner=inner, metadata=metadata, workspace_bytes=workspace)


def unwrap(blob, *, max_work_bytes=DEFAULT_WORK_BYTES):
    """Strict byte-only convenience; dispatchers should retain ``unpack``'s receipt."""
    return unpack(blob, max_work_bytes=max_work_bytes).inner
