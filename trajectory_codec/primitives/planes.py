"""Primitive attributes as byte planes of lossless WebP images.

The primitives of a block are placed on a power-of-two Z-order grid, and every
attribute byte becomes one channel of an RGB image (no alpha, so browsers
decode it exactly). The fp16 means are mapped to integers in the order of the
values they encode before they are split into a high and a low byte.

  color    base r, g, b
  misc     opacity, palette label low byte, palette label high byte
  pos_hi   x, y, z: high bytes of the order-preserving fp16 means
  pos_lo   x, y, z: low bytes
  time     temporal mean high byte, low byte, temporal log-scale code
  quat_l   left isoclinic quaternion code (3 bytes)
  quat_r   right isoclinic quaternion code (3 bytes)
  scales   spatial log-scale codes (3 bytes)
  shL_j    exact SH only: the signed SH codes of degree L + 128, three per image
"""

from __future__ import annotations

import io

BASE_IMAGES = ('color', 'misc', 'pos_hi', 'pos_lo', 'time', 'quat_l', 'quat_r', 'scales')
MAX_IMAGE_SIDE = 16383  # the largest side WebP allows


def z_order_grid(n):
    """Z-order placement of n items on a power-of-two grid (width = height or 2 * height)."""
    import numpy as np

    bits = max(2, int(np.ceil(np.log2(max(n, 4)))))
    width_bits, height_bits = (bits + 1) // 2, bits // 2
    i = np.arange(n, dtype=np.uint64)
    x = np.zeros(n, np.uint64)
    y = np.zeros(n, np.uint64)
    for k in range(height_bits):
        x |= ((i >> np.uint64(2 * k)) & np.uint64(1)) << np.uint64(k)
        y |= ((i >> np.uint64(2 * k + 1)) & np.uint64(1)) << np.uint64(k)
    for k in range(height_bits, width_bits):
        x |= ((i >> np.uint64(height_bits + k)) & np.uint64(1)) << np.uint64(k)
    return 1 << width_bits, 1 << height_bits, x.astype(np.int64), y.astype(np.int64)


def grid_size(n):
    """``(width, height)`` of the grid of ``n`` items, without building it."""
    bits = max(2, (max(n, 4) - 1).bit_length())
    return 1 << ((bits + 1) // 2), 1 << (bits // 2)


def half_to_ordered(u):
    """fp16 bit patterns -> integers in the order of the values they encode."""
    import numpy as np

    u = u.astype(np.uint32)
    return np.where(u & 0x8000, 0xFFFF - u, u | 0x8000).astype(np.uint16)


def ordered_to_half(o):
    import numpy as np

    o = o.astype(np.uint32)
    return np.where(o & 0x8000, o & 0x7FFF, 0xFFFF - o).astype(np.uint16)


def sh_image_names(levels):
    """Names of the exact-SH images, three codes per image."""
    names = []
    for li, (degree, _, _) in enumerate(levels):
        count = 3 * (2 * degree + 1)
        names.extend('sh%d_%d' % (li + 1, j) for j in range((count + 2) // 3))
    return names


def block_channels(f, labels, raw_sh):
    """Image name -> three uint8 channels, one value per primitive."""
    import numpy as np

    pos = half_to_ordered(f['pos'])
    ch = {
        'color': [f['rgba'][:, 0], f['rgba'][:, 1], f['rgba'][:, 2]],
        'misc': [f['rgba'][:, 3], (labels & 0xFF).astype(np.uint8), (labels >> 8).astype(np.uint8)],
        'pos_hi': [(pos[:, i] >> 8).astype(np.uint8) for i in range(3)],
        'pos_lo': [(pos[:, i] & 0xFF).astype(np.uint8) for i in range(3)],
        'time': [
            (f['tmean'] >> 8).astype(np.uint8),
            (f['tmean'] & 0xFF).astype(np.uint8),
            f['tscale'],
        ],
        'quat_l': [f['lq'][:, i] for i in range(3)],
        'quat_r': [f['rq'][:, i] for i in range(3)],
        'scales': [f['scale'][:, i] for i in range(3)],
    }
    if raw_sh:
        for li, v in enumerate(f['sh']):
            u = (v.astype(np.int16) + 128).astype(np.uint8)
            u = np.concatenate([u, np.full((len(u), (-u.shape[1]) % 3), 128, np.uint8)], 1)
            for j in range(u.shape[1] // 3):
                ch[f'sh{li + 1}_{j}'] = [u[:, 3 * j + k] for k in range(3)]
    return ch


def fields_from_channels(ch, levels, raw_sh):
    """The inverse of ``block_channels``: ``(fields, labels)``."""
    import numpy as np

    pos = np.stack(
        [(ch['pos_hi'][i].astype(np.uint16) << 8) | ch['pos_lo'][i] for i in range(3)], 1
    )
    f = {
        'rgba': np.stack(ch['color'] + [ch['misc'][0]], 1),
        'pos': ordered_to_half(pos),
        'lq': np.stack(ch['quat_l'], 1),
        'scale': np.stack(ch['scales'], 1),
        'rq': np.stack(ch['quat_r'], 1),
        'tscale': ch['time'][2],
        'tmean': (ch['time'][0].astype(np.uint16) << 8) | ch['time'][1],
        'sh': [],
    }
    labels = (ch['misc'][2].astype(np.int64) << 8) | ch['misc'][1]
    if raw_sh:
        for li, (degree, _, _) in enumerate(levels):
            count = 3 * (2 * degree + 1)
            cols = [c for j in range((count + 2) // 3) for c in ch[f'sh{li + 1}_{j}']][:count]
            f['sh'].append((np.stack(cols, 1).astype(np.int16) - 128).astype(np.int8))
    return f, labels


def encode_image(planes, width, height, gx, gy):
    """Three uint8 planes placed on the grid, as lossless WebP bytes."""
    import numpy as np
    from PIL import Image

    img = np.zeros((height, width, 3), np.uint8)
    img[gy, gx] = np.stack(planes, 1)
    out = io.BytesIO()
    Image.fromarray(img).save(out, 'WEBP', lossless=True, quality=100, method=6)
    return out.getvalue()


def decode_image(blob, width, height, gx, gy):
    """The three channels of the grid cells ``(gx, gy)`` of one lossless WebP image."""
    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(blob), formats=('WEBP',)) as image:
        if image.size != (width, height):
            raise ValueError('A block image does not match its grid')
        px = np.asarray(image.convert('RGB'))[gy, gx]
    return [px[:, c].copy() for c in range(3)]
