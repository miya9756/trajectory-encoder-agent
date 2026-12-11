"""The ``.4ever`` scene file of dynamic 4D ellipsoids (FEVER4D) with SH appearance.

``parse`` reads the header and the texture payloads, ``unpack_fields`` turns the
texture words into the integer codes the viewer decodes, ``pack_fields`` writes
them back into a complete file. ``visible_spans`` is the time span over which
the viewer draws each primitive.

The layout follows the 4EVER viewer (Hahlbohm et al., Apache-2.0); this module
was written for the compressed-stream contribution to it and is kept
byte-compatible with ``viewer/compress_4ever.py`` there. Only dynamic
ellipsoids with the SH appearance model are accepted; every other file is
refused with a message.
"""

from __future__ import annotations

import struct

MAGIC = b'4EVER\0\0\0'
TEX_WIDTH = 2048
APPEARANCE_MODELS = ('neural', 'sh', 'sv', 'nasg', 'nasgabor', 'sb')
# The packed SH layout of the viewer: (degree, bits per code, u32 words per primitive).
SH_LEVELS = ((1, 7, 2), (2, 8, 4), (3, 6, 4))
LN_SCALE_MIN = -12.0
LN_SCALE_MAX = 9.0
MAX_PRIMITIVES = 1 << 24
MAX_TEST_VIEWS = 1 << 16
SH_MASK_OFFSET = 40
FIELD_NAMES = ('rgba', 'pos', 'lq', 'scale', 'rq', 'tscale', 'tmean')
# Bytes of one primitive in the unpacked integer codes, without SH.
FIELD_BYTES = 4 + 6 + 3 + 3 + 3 + 1 + 2
# Rows unpacked at once by unpack_fields, and audited at once.
UNPACK_ROWS = 1 << 15


def sh_levels(sh_mask):
    """The packed SH levels a header's mask switches on."""
    return [level for level in SH_LEVELS if sh_mask & (1 << level[0])]


def sh_coefficients(levels):
    """SH codes per primitive over ``levels`` (three colours, 2d + 1 functions each)."""
    return sum(3 * (2 * degree + 1) for degree, _, _ in levels)


def texture_height(n):
    return max(1, (n + TEX_WIDTH - 1) // TEX_WIDTH)


def parse(buf):
    """``(h, splat, motion, sh_words)`` of a dynamic SH ellipsoid file; ValueError otherwise.

    ``h`` holds the header fields this package uses and ``h['header']``, the raw
    header bytes up to and including the weight texel count.
    """
    import numpy as np

    if len(buf) < 8 or bytes(buf[:8]) != MAGIC:
        raise ValueError('Not a .4ever file')
    try:
        version, primitive, temporal = struct.unpack_from('<3I', buf, 8)
        keys = (
            'n',
            'tex_w',
            'tex_h',
            'model_dims',
            'n_freq',
            'sh_mask',
            'color_act',
            'res_act',
            'n_neurons',
            'n_hidden',
            'flags',
            'render_mode',
        )
        h = dict(zip(keys, struct.unpack_from('<12I', buf, 20)))
        flags = h['flags']
        appearance = APPEARANCE_MODELS[((flags >> 3) & 3) | (((flags >> 6) & 1) << 2)]
        if version != 1 or primitive != 1 or temporal != 1 or appearance != 'sh':
            raise ValueError(
                'Only dynamic ellipsoid (FEVER4D) files with the SH appearance model are supported'
            )
        o = 20 + 12 * 4 + 2 * 4  # base scale/offset
        h['sh_scales'] = struct.unpack_from('<3f', buf, o)
        o += 3 * 4 + 2 * 4  # sh scales, near/far
        h['temporal_range'] = struct.unpack_from('<2f', buf, o)
        h['time_range'] = struct.unpack_from('<2f', buf, o + 8)
        h['fps'] = struct.unpack_from('<f', buf, o + 16)[0]
        o += 5 * 4 + 7 * 4  # temporal range, time info, center, up, distance
        n_test = struct.unpack_from('<I', buf, o)[0]
        if n_test > MAX_TEST_VIEWS:
            raise ValueError('The .4ever header lists too many test views')
        o += 4 + n_test * 19 * 4
        if flags & 128:  # PPISP: two response curves, the defaults and one set per test view
            o += (18 + 18 + 9 + 9 * n_test) * 4
        if struct.unpack_from('<I', buf, o)[0]:
            raise ValueError('Unexpected weight texels for the SH appearance model')
    except struct.error as error:
        raise ValueError('Truncated .4ever header') from error
    o += 4
    n = h['n']
    if not 1 <= n <= MAX_PRIMITIVES:
        raise ValueError('The .4ever file must hold 1 to %d primitives' % MAX_PRIMITIVES)
    # Only the layout the viewer writes is accepted, so the header survives a
    # round trip unchanged.
    if h['tex_w'] != TEX_WIDTH or h['tex_h'] != texture_height(n):
        raise ValueError('Unsupported .4ever texture layout')
    h['header'] = bytes(buf[:o])
    h['levels'] = sh_levels(h['sh_mask'])
    texels = h['tex_w'] * h['tex_h']
    payloads = []
    for words in (4, 2) + tuple(level[2] for level in h['levels']):
        size = texels * words * 4
        if o + size > len(buf):
            raise ValueError('Truncated .4ever texture payload')
        payloads.append(np.frombuffer(buf, '<u4', texels * words, o).reshape(texels, words)[:n])
        o += size
    if o != len(buf):
        raise ValueError('%d unexpected trailing bytes in the .4ever file' % (len(buf) - o))
    return h, payloads[0], payloads[1], payloads[2:]


def unpack_fields(splat, motion, sh_words, levels):
    """Texture words -> the integer codes the viewer decodes, per primitive."""
    import numpy as np

    w0, w1, w2, w3 = (splat[:, i] for i in range(4))
    m0, m1 = motion[:, 0], motion[:, 1]
    if np.any(m1 >> 16):
        raise ValueError('The motion texture has bits above the 16-bit temporal mean')
    f = {
        'rgba': np.stack([(w0 >> (8 * i)) & 0xFF for i in range(4)], 1).astype(np.uint8),
        'pos': np.stack([w1 & 0xFFFF, w1 >> 16, w2 & 0xFFFF], 1).astype(np.uint16),
        'lq': np.stack([(w2 >> 16) & 0xFF, (w2 >> 24) & 0xFF, (w3 >> 24) & 0xFF], 1).astype(
            np.uint8
        ),
        'scale': np.stack([(w3 >> (8 * i)) & 0xFF for i in range(3)], 1).astype(np.uint8),
        'rq': np.stack([(m0 >> (8 * i)) & 0xFF for i in range(3)], 1).astype(np.uint8),
        'tscale': (m0 >> 24).astype(np.uint8),
        'tmean': m1.astype(np.uint16),
        'sh': [],
    }
    for (degree, bits, _), w in zip(levels, sh_words):
        count = 3 * (2 * degree + 1)
        codes = np.empty((len(w), count), np.int8)
        # The unpacked bits take about 40 bytes per code: bounded slices of rows.
        for start in range(0, len(w), UNPACK_ROWS):
            part = np.ascontiguousarray(w[start : start + UNPACK_ROWS])
            b = np.unpackbits(part.view(np.uint8).reshape(len(part), -1), axis=1, bitorder='little')
            v = (
                b[:, : count * bits].reshape(len(part), count, bits).astype(np.int32)
                << np.arange(bits)
            ).sum(2)
            codes[start : start + len(part)] = np.where(v >= 1 << (bits - 1), v - (1 << bits), v)
        f['sh'].append(codes)
    return f


def pack_fields(f, header, levels):
    """Integer codes -> a complete .4ever file, its header updated to this primitive count.

    The file is filled in place, ``UNPACK_ROWS`` primitives at a time, so it is
    held twice at most (the buffer and the returned bytes).
    """
    import numpy as np

    n = len(f['rgba'])
    tex_height = texture_height(n)
    texels = TEX_WIDTH * tex_height
    header = bytearray(header)
    struct.pack_into('<I', header, 20, n)
    struct.pack_into('<I', header, 28, tex_height)
    out = bytearray(file_bytes(n, levels, len(header)))
    out[: len(header)] = header
    offset = len(header)
    textures = []
    for words in [4, 2] + [level[2] for level in levels]:
        textures.append(np.frombuffer(out, '<u4', texels * words, offset).reshape(texels, words))
        offset += texels * words * 4
    splat, motion, sh_textures = textures[0], textures[1], textures[2:]
    for start in range(0, n, UNPACK_ROWS):
        rows = slice(start, min(n, start + UNPACK_ROWS))
        c = {k: f[k][rows].astype(np.uint32) for k in FIELD_NAMES}
        splat[rows, 0] = (
            c['rgba'][:, 0] | c['rgba'][:, 1] << 8 | c['rgba'][:, 2] << 16 | c['rgba'][:, 3] << 24
        )
        splat[rows, 1] = c['pos'][:, 0] | c['pos'][:, 1] << 16
        splat[rows, 2] = c['pos'][:, 2] | c['lq'][:, 0] << 16 | c['lq'][:, 1] << 24
        splat[rows, 3] = (
            c['scale'][:, 0] | c['scale'][:, 1] << 8 | c['scale'][:, 2] << 16 | c['lq'][:, 2] << 24
        )
        motion[rows, 0] = (
            c['rq'][:, 0] | c['rq'][:, 1] << 8 | c['rq'][:, 2] << 16 | c['tscale'] << 24
        )
        motion[rows, 1] = c['tmean']
        for (_, bits, words), v, packed in zip(levels, f['sh'], sh_textures):
            part = v[rows]
            u = (part.astype(np.int32) & ((1 << bits) - 1)).astype(np.uint8)
            b = ((u[:, :, None] >> np.arange(bits, dtype=np.uint8)) & 1).reshape(len(part), -1)
            b = np.concatenate([b, np.zeros((len(part), words * 32 - b.shape[1]), np.uint8)], 1)
            packed[rows] = np.packbits(b, axis=1, bitorder='little').view('<u4')
    del textures, splat, motion, sh_textures
    return bytes(out)


def file_bytes(n, levels, header_bytes):
    """Size of the .4ever file that ``pack_fields`` writes for ``n`` primitives."""
    words = 4 + 2 + sum(level[2] for level in levels)
    return header_bytes + TEX_WIDTH * texture_height(n) * words * 4


def decode_quat_oct(code):
    """24-bit folded-octahedral codes [N, 3] -> unit quaternions (x, y, z, w), as splat_decode.glsl."""
    import numpy as np

    pu = code[:, 0] / 255.0 * 2.0 - 1.0
    pv = code[:, 1] / 255.0 * 2.0 - 1.0
    theta = code[:, 2] / 255.0 * np.pi
    axis = np.stack([pu, pv, 1.0 - np.abs(pu) - np.abs(pv)], 1)
    fold = axis[:, 2] < 0.0
    fx = (1.0 - np.abs(axis[fold, 1])) * np.sign(axis[fold, 0])
    fy = (1.0 - np.abs(axis[fold, 0])) * np.sign(axis[fold, 1])
    axis[fold, 0], axis[fold, 1] = fx, fy
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    return np.concatenate([axis * np.sin(theta / 2.0)[:, None], np.cos(theta / 2.0)[:, None]], 1)


def decode_scales(code):
    import numpy as np

    code = code.astype(np.float64)
    return np.where(
        code == 0, 0.0, np.exp(LN_SCALE_MIN + (code - 1) * (LN_SCALE_MAX - LN_SCALE_MIN) / 254.0)
    )


def visible_spans(f, temporal_range):
    """Normalized time span in which each primitive is visible (k = 1 - dt^2 / m44 > 0.01, slice.frag)."""
    import numpy as np

    lq = decode_quat_oct(f['lq'].astype(np.float64))
    rq = decode_quat_oct(f['rq'].astype(np.float64))
    a, b, c, d = lq[:, 3], lq[:, 0], lq[:, 1], lq[:, 2]
    p, q, r, s = rq[:, 3], rq[:, 0], rq[:, 1], rq[:, 2]
    row4 = np.stack(
        [
            a * s + b * r - c * q + d * p,
            a * r - b * s - c * p - d * q,
            -a * q + b * p - c * s - d * r,
            a * p + b * q + c * r - d * s,
        ],
        1,
    )
    scales = np.stack(
        [decode_scales(f['scale'][:, i]) for i in range(3)] + [decode_scales(f['tscale'])], 1
    )
    half = np.sqrt(0.99 * ((row4 * scales) ** 2).sum(1))
    t_mean = f['tmean'] * temporal_range[0] + temporal_range[1]
    return t_mean - half, t_mean + half


def select(f, index):
    """The rows ``index`` of unpacked fields, SH included."""
    return {k: ([v[index] for v in val] if k == 'sh' else val[index]) for k, val in f.items()}
