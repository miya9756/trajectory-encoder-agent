"""The ``.4evs`` streamable archive of a 4EVER (FEVER4D) scene, version 1.

``prepare`` reads a ``.4ever`` file once for a whole selection: its fields, the
SH palette (fitted on the source order, so shared by every candidate) and the
lifespan blocks. ``encode`` writes one candidate, which differs only in the
order of the primitives inside each block. ``decode_archive`` reads any
version-1 file into a ``PrimitiveSet``, validating the index before it touches
a payload; ``to_4ever`` writes the ``.4ever`` file the viewer opens.

Binary layout: ``4EVS`` and four zero bytes, u32 version (1), u32 index length,
the index (UTF-8 JSON), then the data the index points to (offsets count from
the end of the index): the ``.4ever`` header up to and including the weight
texel count, the palette as int8 codes (entries x coefficients), both raw
deflate, and the lossless WebP images of every block.

The bytes are those of ``viewer/compress_4ever.py`` in the 4EVER repository
(the same file plays in the 4EVER viewer through its ``stream.js``), given the
same Pillow/libwebp and zlib. Every field except the SH residual is kept
bit-exactly, unless the caller gives a position bound: then each spatial mean
may move within it (``bounded_positions``), and the file is still version 1
and plays unchanged. The primitive order is not kept, which needs the caller's
permission.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import struct
import time
import zlib

from trajectory_codec.primitives.fever4d import (
    FIELD_BYTES,
    FIELD_NAMES,
    MAGIC,
    MAX_PRIMITIVES,
    UNPACK_ROWS,
    file_bytes,
    sh_coefficients,
    sh_levels,
)
from trajectory_codec.primitives.planes import BASE_IMAGES, grid_size, sh_image_names

STREAM_MAGIC = b'4EVS\0\0\0\0'
STREAM_VERSION = 1
KIND = 'primitive-stream-4evs-v1'
SH_MODES = ('palette', 'raw')
PREFIX = struct.Struct('<8s2I')
MAX_ARCHIVE_BYTES = 1 << 30
MAX_INDEX_BYTES = 16 << 20
MAX_HEADER_BYTES = 16 << 20
MAX_BLOCKS = 1 << 16
# libwebp's own buffers while coding one lossless image, per pixel (generous).
WEBP_BYTES_PER_PIXEL = 48
# The interpreter, numpy and Pillow, and memory the allocator keeps after a free.
# Freed buffers may stay resident, so ``workspace`` adds the shared stage to the
# later ones. On macOS four 4EVER scenes of one to three million primitives
# peaked at 1,011 to 1,615 MiB resident against estimates of 1,289 to 2,716 MiB.
RUNTIME_BYTES = 128 << 20


def _check(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError('Primitive stream deadline exhausted')


def deflate(data):
    z = zlib.compressobj(9, zlib.DEFLATED, -15)
    return z.compress(data) + z.flush()


def inflate(data, size_limit):
    z = zlib.decompressobj(-15)
    out = z.decompress(data, size_limit + 1)
    if len(out) > size_limit or not z.eof or z.unconsumed_tail or z.unused_data:
        raise ValueError('A deflated part of the archive is malformed or too large')
    return out


@dataclass
class Prepared:
    """One source scene, parsed once per selection; candidates only read it."""

    h: dict
    fields: dict
    sh_mode: str
    palette: object
    labels: object
    blocks: list
    frames: int
    n_segments: int
    segment_frames: int
    source_bytes: int
    # With a position bound, ``fields['pos']`` holds the moved centres the
    # archive stores and ``source_pos`` the source ones the audit checks against.
    position_bound: tuple | None = None
    source_pos: object = None

    @property
    def scope(self):
        return 'primitives'

    @property
    def count(self):
        return self.h['n']


def workspace(n, levels, *, sh, palette_size, source_bytes, position_bound=False):
    """Conservative bytes a selection holds, by stage; ``total`` is what it must be granted.

    The shared stage (palette, bounded centres) runs once before the
    candidates, and the memory it frees may stay resident, so it is added to
    the larger of encoding and decoding rather than compared with them.
    """
    from trajectory_codec.primitives import bounded_positions, sh_palette

    coefficients = sh_coefficients(levels)
    row = FIELD_BYTES + coefficients
    width, height = grid_size(n)
    pixels = width * height
    archive = file_bytes(n, levels, 0) + (64 << 10)
    held = source_bytes + n * (row + 8 + 8) + palette_size * coefficients
    if position_bound:
        held += n * 6  # the source centres, kept for the audit
    shared = dict(
        palette=sh_palette.workspace_bytes(n, coefficients, palette_size)
        if sh == 'palette' and levels
        else 0,
        positions=min(n, bounded_positions.ROWS) * bounded_positions.BYTES_PER_ROW
        if position_bound
        else 0,
    )
    later = dict(
        # one block's fields, keys and order, its image and libwebp's buffers
        encode=n * (row + 8 * 8) + pixels * (3 * 2 + WEBP_BYTES_PER_PIXEL) + archive,
        # a fresh decode (the record and one block's image), the .4ever bytes it
        # packs to (twice while they are copied out), the pairing checks and the
        # audit's slice of rows: unpacked bits, float64 errors and visible spans
        decode=archive
        + n * (row + 8 * 3)
        + pixels * 3 * 4
        + 2 * file_bytes(n, levels, MAX_HEADER_BYTES)
        + n * 8 * 4
        + UNPACK_ROWS * (coefficients * 72 + 512),
    )
    total = RUNTIME_BYTES + held + sum(shared.values()) + max(later.values()) + archive + n * 8
    return dict(
        held=held,
        stages=dict(shared, **later),
        incumbent=archive,
        runtime=RUNTIME_BYTES,
        total=total,
    )


def prepare(
    source,
    *,
    sh='palette',
    palette_size=65536,
    kmeans_iters=5,
    segment_frames=30,
    position_bound=None,
    position_bound_unit='scene',
    deadline=None,
    progress=None,
):
    """Parse a ``.4ever`` file and run the stages every candidate shares.

    ``position_bound`` (with ``position_bound_unit``) lets each spatial mean
    move within it; None keeps every field bit-exact.
    """
    from trajectory_codec.primitives import bounded_positions, fever4d, sh_palette
    from trajectory_codec.primitives.lifespan_blocks import segment_blocks

    import numpy as np

    if sh not in SH_MODES:
        raise ValueError('sh must be palette or raw')
    if position_bound is not None:
        position_bound = bounded_positions.check(position_bound, position_bound_unit)
    h, splat, motion, sh_words = fever4d.parse(source)
    fields = fever4d.unpack_fields(splat, motion, sh_words, h['levels'])
    _check(deadline)
    source_pos = None
    if position_bound is not None:
        source_pos = fields['pos']
        fields['pos'] = bounded_positions.snap(
            source_pos, fields['scale'], *position_bound, deadline=deadline
        )
        _check(deadline)
    palette = None
    if sh == 'palette' and h['levels']:
        palette, labels = sh_palette.fit(
            fields['sh'],
            h['levels'],
            h['sh_scales'],
            palette_size,
            kmeans_iters,
            deadline=deadline,
            progress=progress,
        )
    else:
        sh = 'raw'
        labels = np.zeros(h['n'], np.int64)
    _check(deadline)
    blocks, frames, n_segments = segment_blocks(fields, h, segment_frames)
    return Prepared(
        h,
        fields,
        sh,
        palette,
        labels,
        blocks,
        frames,
        n_segments,
        segment_frames,
        len(source),
        position_bound,
        source_pos,
    )


def encode(prepared, *, order='morton', deadline=None):
    """``(archive bytes, metrics)`` of one candidate; ``metrics['permutation']`` maps rows to source rows.

    The result is unverified: the caller decodes and audits it.
    """
    import numpy as np

    from trajectory_codec.primitives import fever4d
    from trajectory_codec.primitives.ordering import block_order
    from trajectory_codec.primitives.planes import block_channels, encode_image, z_order_grid

    h, f = prepared.h, prepared.fields
    data, index_blocks, permutation = [], [], []
    image_bytes = {}
    order_stats = dict(plas_tiles=0, morton_energy=0.0, plas_energy=0.0)
    offset = 0

    def put(blob):
        nonlocal offset
        data.append(blob)
        offset += len(blob)
        return {'offset': offset - len(blob), 'length': len(blob)}

    header = put(deflate(h['header']))
    sh_info = {'mode': prepared.sh_mode, 'levels': len(h['levels'])}
    if prepared.palette is not None:
        palette = prepared.palette
        sh_info.update(
            palette_size=int(len(palette)),
            coefficients=int(palette.shape[1]),
            palette=put(deflate(palette.tobytes())),
        )
    raw = prepared.sh_mode == 'raw'
    for first, last, idx in prepared.blocks:
        _check(deadline)
        sub = fever4d.select(f, idx)
        rows, stats = block_order(sub, order, deadline=deadline)
        for key, value in stats.items():
            order_stats[key] += value
        sub = fever4d.select(sub, rows)
        permutation.append(idx[rows])
        width, height, gx, gy = z_order_grid(len(idx))
        images = []
        for name, planes in block_channels(sub, prepared.labels[idx][rows], raw).items():
            _check(deadline)
            ref = put(encode_image(planes, width, height, gx, gy))
            image_bytes[name] = image_bytes.get(name, 0) + ref['length']
            images.append({'name': name} | ref)
        index_blocks.append(
            {
                'first_segment': first,
                'last_segment': last,
                'count': int(len(idx)),
                'width': width,
                'height': height,
                'images': images,
            }
        )
    index = {
        'format': '4evs',
        'version': STREAM_VERSION,
        'primitives': int(h['n']),
        'frames': prepared.frames,
        'fps': h['fps'],
        'segment_frames': prepared.segment_frames,
        'segments': prepared.n_segments,
        'sh': sh_info,
        'header': header,
        'blocks': index_blocks,
    }
    index_bytes = json.dumps(index, separators=(',', ':')).encode()
    blob = b''.join(
        [STREAM_MAGIC, struct.pack('<2I', STREAM_VERSION, len(index_bytes)), index_bytes] + data
    )
    metrics = dict(
        permutation=np.concatenate(permutation),
        blocks=len(index_blocks),
        index_bytes=len(index_bytes) + PREFIX.size,
        part_bytes=dict(
            header=header['length'],
            palette=sh_info['palette']['length'] if 'palette' in sh_info else 0,
            **image_bytes,
        ),
    )
    if order_stats['plas_tiles']:
        metrics['order'] = order_stats
    return blob, metrics


def _integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('Invalid .4evs index: ' + label)
    return value


def _range(ref, size, label):
    if not isinstance(ref, dict) or set(ref) - {'name'} != {'offset', 'length'}:
        raise ValueError('Invalid .4evs index: ' + label)
    offset = _integer(ref['offset'], 0, size, label)
    length = _integer(ref['length'], 0, size - offset, label)
    return offset, length


def read_index(blob):
    """``(index, data offset)`` of a version-1 archive, its structure validated."""
    if not isinstance(blob, (bytes, bytearray, memoryview)) or not (
        PREFIX.size <= len(blob) <= MAX_ARCHIVE_BYTES
    ):
        raise ValueError('Expected a bounded complete .4evs archive')
    magic, version, length = PREFIX.unpack_from(blob)
    if magic != STREAM_MAGIC:
        raise ValueError('Not a .4evs archive')
    if version != STREAM_VERSION:
        raise ValueError('Unsupported .4evs version %d' % version)
    if not 2 <= length <= min(MAX_INDEX_BYTES, len(blob) - PREFIX.size):
        raise ValueError('Invalid .4evs index length')
    try:
        index = json.loads(bytes(blob[PREFIX.size : PREFIX.size + length]))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError('The .4evs index is not JSON') from error
    keys = (
        'format',
        'version',
        'primitives',
        'frames',
        'fps',
        'segment_frames',
        'segments',
        'sh',
        'header',
        'blocks',
    )
    if not isinstance(index, dict) or tuple(index) != keys or index['format'] != '4evs':
        raise ValueError('Invalid .4evs index')
    if index['version'] != STREAM_VERSION:
        raise ValueError('The .4evs index and prefix disagree on the version')
    size = len(blob) - PREFIX.size - length
    n = _integer(index['primitives'], 1, MAX_PRIMITIVES, 'primitives')
    _integer(index['frames'], 1, 1 << 26, 'frames')
    _integer(index['segment_frames'], 1, 1 << 16, 'segment_frames')
    segments = _integer(index['segments'], 1, 1 << 10, 'segments')
    if isinstance(index['fps'], bool) or not isinstance(index['fps'], (int, float)):
        raise ValueError('Invalid .4evs index: fps')
    _range(index['header'], size, 'header')
    sh = index['sh']
    if not isinstance(sh, dict) or sh.get('mode') not in SH_MODES:
        raise ValueError('Invalid .4evs index: sh')
    _integer(sh.get('levels'), 0, 3, 'sh levels')
    expected = {'mode', 'levels'} | (
        {'palette_size', 'coefficients', 'palette'} if sh['mode'] == 'palette' else set()
    )
    if set(sh) != expected:
        raise ValueError('Invalid .4evs index: sh')
    if sh['mode'] == 'palette':
        _integer(sh['palette_size'], 1, 1 << 16, 'palette size')
        _integer(sh['coefficients'], 1, 1 << 8, 'coefficients')
        _range(sh['palette'], size, 'palette')
    blocks = index['blocks']
    if not isinstance(blocks, list) or not 1 <= len(blocks) <= MAX_BLOCKS:
        raise ValueError('Invalid .4evs index: blocks')
    total = 0
    for block in blocks:
        if not isinstance(block, dict) or tuple(block) != (
            'first_segment',
            'last_segment',
            'count',
            'width',
            'height',
            'images',
        ):
            raise ValueError('Invalid .4evs index: block')
        first = _integer(block['first_segment'], 0, segments - 1, 'first segment')
        _integer(block['last_segment'], first, segments - 1, 'last segment')
        count = _integer(block['count'], 1, n, 'block count')
        if (block['width'], block['height']) != grid_size(count):
            raise ValueError('Invalid .4evs index: block grid')
        images = block['images']
        if not isinstance(images, list) or not images:
            raise ValueError('Invalid .4evs index: images')
        for image in images:
            _range(image, size, 'image')
            if not isinstance(image.get('name'), str):
                raise ValueError('Invalid .4evs index: image name')
        total += count
    if total != n:
        raise ValueError('The .4evs blocks do not hold every primitive once')
    return index, PREFIX.size + length


def decode_workspace(index, levels):
    n = index['primitives']
    row = FIELD_BYTES + sh_coefficients(levels)
    largest = max(block['width'] * block['height'] for block in index['blocks'])
    return n * (row + 8 * 3) + largest * 3 * 4 + (1 << 20)


def decode_archive(blob, *, max_work_bytes=1 << 30, threads=1, deadline=None):
    """A ``PrimitiveSet`` from a complete version-1 archive, rows in archive order."""
    import numpy as np

    from trajectory_codec.primitive_set import PrimitiveSet
    from trajectory_codec.primitives.planes import decode_image, fields_from_channels, z_order_grid
    from trajectory_codec.primitives.sh_palette import expand

    if type(threads) is not int or threads != 1:
        raise ValueError('Primitive stream decoding uses exactly one numerical thread')
    index, start = read_index(blob)
    data = memoryview(blob)[start:]

    def part(ref):
        return bytes(data[ref['offset'] : ref['offset'] + ref['length']])

    header = inflate(part(index['header']), MAX_HEADER_BYTES)
    if len(header) < 72 or header[:8] != MAGIC:
        raise ValueError('The .4evs header is not a .4ever header')
    levels = sh_levels(struct.unpack_from('<I', header, 40)[0])
    sh = index['sh']
    if sh['levels'] != len(levels):
        raise ValueError('The .4evs index and header disagree on the SH levels')
    raw = sh['mode'] == 'raw'
    names = set(BASE_IMAGES) | (set(sh_image_names(levels)) if raw else set())
    need = decode_workspace(index, levels)
    if need > max_work_bytes:
        raise MemoryError('Decoding this .4evs archive needs %d MiB of workspace' % (need >> 20))
    palette = None
    if not raw:
        coefficients = sh_coefficients(levels)
        if sh['coefficients'] != coefficients:
            raise ValueError('The .4evs palette does not match the SH levels')
        size = sh['palette_size'] * coefficients
        palette = np.frombuffer(inflate(part(sh['palette']), size), np.int8)
        if len(palette) != size:
            raise ValueError('The .4evs palette is truncated')
        palette = palette.reshape(sh['palette_size'], coefficients)
    parts = []
    for block in index['blocks']:
        _check(deadline)
        if {image['name'] for image in block['images']} != names or len(block['images']) != len(
            names
        ):
            raise ValueError('A .4evs block does not hold the images its SH mode needs')
        _, _, gx, gy = z_order_grid(block['count'])
        ch = {
            image['name']: decode_image(part(image), block['width'], block['height'], gx, gy)
            for image in block['images']
        }
        parts.append(fields_from_channels(ch, levels, raw))
    attributes = {k: np.concatenate([p[0][k] for p in parts]) for k in FIELD_NAMES}
    if raw:
        codes = [np.concatenate([p[0]['sh'][li] for p in parts]) for li in range(len(levels))]
    else:
        labels = np.concatenate([p[1] for p in parts])
        if labels.max() >= len(palette):
            raise ValueError('A .4evs palette label is out of range')
        codes = expand(palette, labels, levels)
    metadata = dict(
        kind=KIND,
        frames=index['frames'],
        fps=index['fps'],
        segment_frames=index['segment_frames'],
        segments=index['segments'],
        sh_mode=sh['mode'],
        palette_size=sh.get('palette_size'),
        blocks=[[b['first_segment'], b['last_segment'], b['count']] for b in index['blocks']],
        primitive_order='not the source order: the writer had permission to reorder',
    )
    return PrimitiveSet(header, attributes, tuple(codes), metadata)


def to_4ever(record):
    """The ``.4ever`` file of a decoded primitive set, which the 4EVER viewer opens."""
    from trajectory_codec.primitives.fever4d import pack_fields

    levels = sh_levels(struct.unpack_from('<I', record.header, 40)[0])
    return pack_fields(dict(record.attributes, sh=list(record.sh)), record.header, levels)
