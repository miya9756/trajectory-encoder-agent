"""The ``.tgs`` file, version 1: a prefix, a JSON index, then parts.

Binary layout: the magic ``TGSQ0001``, u32 version (1), u32 index length, the
index (UTF-8 JSON), then every part the index lists, back to back in the order
the index lists them. Offsets count from the end of the index. Every part has a
name, an offset, a length and the SHA-256 of its bytes, so a reader can fetch
one part with an HTTP range request and check it on its own.

The parts are TEA packets (``trajectory_codec.container``): the reference
attributes, the static rows, the stored-to-original row order and, for every
time block and moving field, a packet of the TEA tile archives that code it.
The fields are ``position`` and ``rotvec`` and, when ``epsilon`` names them,
``scale``: the linear scale a renderer squares, signed, for a scene whose
Gaussians change size, and ``dc``: the SH DC coefficients (r, g, b), for a
scene whose base colour changes. A file with a scale field stores no scale in
its attributes, a file with a dc field no SH DC; its static rows keep their
frame-0 values. A file with a dc field holds its SH rest coefficients (degree
1 to 3) still: the attributes store one value per row, which the encoder takes
from the caller, as the time mean of the rest coefficients.
A viewer fetches the reference first and then the blocks in time order; it
never needs the row order, which only restores the original identities.

No numerical package is imported at module level.
"""

from __future__ import annotations

import hashlib
import json
import struct

MAGIC = b'TGSQ0001'
VERSION = 1
KIND = 'gaussian-sequence-tgs-v1'
PREFIX = struct.Struct('<8s2I')
MAX_FILE_BYTES = 4 << 30
MAX_INDEX_BYTES = 16 << 20
MAX_PARTS = 1 << 16
MAX_ROWS = 1 << 24
MAX_FRAMES = 1 << 16
MAX_BLOCKS = 4096
FIELDS = ('position', 'rotvec')
OPTIONAL_FIELDS = ('scale', 'dc')
INDEX_KEYS = (
    'format',
    'version',
    'kind',
    'rows',
    'static_rows',
    'frames',
    'times',
    'fps',
    'sh_degree',
    'epsilon',
    'static_rule',
    'bounds',
    'camera',
    'reference',
    'blocks',
    'parts',
)
_RULE_CLAUSES = dict(
    position='its position within epsilon.position / 2',
    rotvec='its rotation vector within epsilon.rotvec / 2',
    scale='its scale within epsilon.scale / 2',
    dc='its SH DC within epsilon.dc / 2',
)


def fields(index):
    """The block fields of a file: position and rotvec, then scale and dc when it has them."""
    return FIELDS + tuple(name for name in OPTIONAL_FIELDS if name in index['epsilon'])


def static_rule(names):
    """The static rule a file of these fields states, word for word."""
    clauses = [_RULE_CLAUSES[name] for name in FIELDS + OPTIONAL_FIELDS if name in names]
    return (
        'a row is static when every frame keeps '
        + ', '.join(clauses[:-1])
        + ' and '
        + clauses[-1]
        + ' of frame 0, and the frame-0 state coded at half the bound stays within the whole '
        'bound at every frame'
    )


STATIC_RULE = static_rule(FIELDS)
STATIC_RULE_SCALE = static_rule(FIELDS + ('scale',))


def _canonical(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False).encode('utf-8')


def pack(index, parts):
    """The file bytes of ``index`` (without ``parts``) and the named ``parts``.

    ``parts`` is a list of ``(name, bytes)``; their order is the file order.
    """
    names = [name for name, _ in parts]
    if len(set(names)) != len(names) or not 1 <= len(names) <= MAX_PARTS:
        raise ValueError('Part names must be unique and at most %d' % MAX_PARTS)
    table, offset = [], 0
    for name, data in parts:
        if not isinstance(name, str) or not 1 <= len(name) <= 128 or not data:
            raise ValueError('Every part needs a short name and at least one byte')
        table.append(
            dict(
                name=name,
                offset=offset,
                length=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
        offset += len(data)
    body = dict(index, parts=table)
    if tuple(body) != INDEX_KEYS:
        body = {key: body[key] for key in INDEX_KEYS}
    text = _canonical(body)
    if len(text) > MAX_INDEX_BYTES:
        raise ValueError('The .tgs index exceeds %d bytes' % MAX_INDEX_BYTES)
    out = b''.join([PREFIX.pack(MAGIC, VERSION, len(text)), text] + [d for _, d in parts])
    if len(out) > MAX_FILE_BYTES:
        raise ValueError('The .tgs file exceeds its cap')
    return out


def _integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('Invalid .tgs index: ' + label)
    return value


def _number(value, label, positive=True):
    import math

    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Invalid .tgs index: ' + label)
    if positive and value <= 0:
        raise ValueError('Invalid .tgs index: ' + label)
    return float(value)


def read_prefix(head):
    """``(index length, data offset)`` from the first 16 bytes of a file."""
    if len(head) < PREFIX.size:
        raise ValueError('Truncated .tgs prefix')
    magic, version, length = PREFIX.unpack_from(head)
    if magic != MAGIC:
        raise ValueError('Not a .tgs file')
    if version != VERSION:
        raise ValueError('Unsupported .tgs version %d' % version)
    if not 2 <= length <= MAX_INDEX_BYTES:
        raise ValueError('Invalid .tgs index length')
    return length, PREFIX.size + length


def parse_index(text, data_bytes):
    """Validate the structure of an index; ``data_bytes`` is the size after it."""
    try:
        index = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError('The .tgs index is not JSON') from error
    if not isinstance(index, dict) or tuple(index) != INDEX_KEYS:
        raise ValueError('Invalid .tgs index keys')
    if (index['format'], index['version'], index['kind']) != ('tgs', VERSION, KIND):
        raise ValueError('Invalid .tgs index identity')
    n = _integer(index['rows'], 1, MAX_ROWS, 'rows')
    _integer(index['static_rows'], 0, n, 'static rows')
    frames = _integer(index['frames'], 1, MAX_FRAMES, 'frames')
    times = index['times']
    if not isinstance(times, list) or len(times) != frames:
        raise ValueError('Invalid .tgs index: times')
    for value in times:
        _number(value, 'times', positive=False)
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('Invalid .tgs index: times must ascend')
    _number(index['fps'], 'fps')
    _integer(index['sh_degree'], 0, 3, 'sh degree')
    epsilon = index['epsilon']
    if not isinstance(epsilon, dict) or set(epsilon) - set(OPTIONAL_FIELDS) != set(FIELDS):
        raise ValueError('Invalid .tgs index: epsilon')
    names = fields(index)
    for name in names:
        _number(epsilon[name], 'epsilon')
    if index['static_rule'] != static_rule(names):
        raise ValueError('Invalid .tgs index: static rule')
    bounds = index['bounds']
    if (
        not isinstance(bounds, dict)
        or set(bounds) != {'min', 'max'}
        or any(not isinstance(v, list) or len(v) != 3 for v in bounds.values())
    ):
        raise ValueError('Invalid .tgs index: bounds')
    for value in bounds['min'] + bounds['max']:
        _number(value, 'bounds', positive=False)
    if index['camera'] is not None and not isinstance(index['camera'], dict):
        raise ValueError('Invalid .tgs index: camera')
    table = index['parts']
    if not isinstance(table, list) or not 1 <= len(table) <= MAX_PARTS:
        raise ValueError('Invalid .tgs index: parts')
    parts, offset = {}, 0
    for row in table:
        if not isinstance(row, dict) or tuple(row) != ('name', 'offset', 'length', 'sha256'):
            raise ValueError('Invalid .tgs index: part')
        name = row['name']
        if not isinstance(name, str) or not 1 <= len(name) <= 128 or name in parts:
            raise ValueError('Invalid .tgs index: part name')
        if row['offset'] != offset:
            raise ValueError('Invalid .tgs index: parts must follow each other')
        length = _integer(row['length'], 1, data_bytes, 'part length')
        sha = row['sha256']
        if not isinstance(sha, str) or len(sha) != 64 or sha.strip('0123456789abcdef'):
            raise ValueError('Invalid .tgs index: part checksum')
        parts[name] = row
        offset += length
    if offset != data_bytes:
        raise ValueError('The .tgs parts do not cover the file exactly')
    reference = index['reference']
    if not isinstance(reference, dict) or set(reference) - {'attributes', 'static', 'order'}:
        raise ValueError('Invalid .tgs index: reference')
    if 'attributes' not in reference or 'order' not in reference:
        raise ValueError('Invalid .tgs index: reference parts')
    if ('static' in reference) != (index['static_rows'] > 0):
        raise ValueError('Invalid .tgs index: the static part and the static rows disagree')
    for name in reference.values():
        if name not in parts:
            raise ValueError('Invalid .tgs index: unknown reference part')
    blocks = index['blocks']
    moving = n - index['static_rows']
    if not isinstance(blocks, list) or len(blocks) > MAX_BLOCKS or (moving > 0) != bool(blocks):
        raise ValueError('Invalid .tgs index: blocks')
    at = 0
    for block in blocks:
        if not isinstance(block, dict) or tuple(block) != ('start', 'stop') + names:
            raise ValueError('Invalid .tgs index: block')
        if block['start'] != at:
            raise ValueError('Invalid .tgs index: blocks must cover the frames in order')
        at = _integer(block['stop'], at + 1, frames, 'block stop')
        for name in names:
            if block[name] not in parts:
                raise ValueError('Invalid .tgs index: unknown block part')
    if blocks and at != frames:
        raise ValueError('Invalid .tgs index: blocks must cover every frame')
    used = list(reference.values()) + [b[name] for b in blocks for name in names]
    if sorted(used) != sorted(parts):
        raise ValueError('Invalid .tgs index: every part must be used exactly once')
    return index


def read_index(blob):
    """``(index, data offset)`` of a complete file, its structure validated."""
    if not isinstance(blob, (bytes, bytearray, memoryview)) or not (
        PREFIX.size < len(blob) <= MAX_FILE_BYTES
    ):
        raise ValueError('Expected a bounded complete .tgs file')
    length, start = read_prefix(bytes(blob[: PREFIX.size]))
    if start > len(blob):
        raise ValueError('Truncated .tgs index')
    index = parse_index(bytes(blob[PREFIX.size : start]), len(blob) - start)
    return index, start


def part(blob, index, start, name):
    """The bytes of one named part, its checksum verified."""
    row = next((r for r in index['parts'] if r['name'] == name), None)
    if row is None:
        raise ValueError('No .tgs part named ' + str(name))
    data = bytes(blob[start + row['offset'] : start + row['offset'] + row['length']])
    if len(data) != row['length'] or hashlib.sha256(data).hexdigest() != row['sha256']:
        raise ValueError('The .tgs part %s fails its checksum' % name)
    return data
