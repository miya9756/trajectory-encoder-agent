"""Bytes of the misc image when the palette entries are renumbered.

    python relabel.py ARCHIVE.4evs

Renumbering the palette (and the labels with it) changes no decoded value, so
the result is lossless and stays .4evs version 1. Orders tried:
  current     the k-means order the archive holds
  first-use   entries numbered by their first use in archive order
  user-rank   entries sorted by the mean archive position of the primitives using them
  colour      entries sorted along a 3D Morton curve of their first-degree codes
"""

import sys
import time

import numpy as np

sys.path.insert(0, '.')  # measured with the repository's absolute path; run from its root
from trajectory_codec.primitives import stream_archive  # noqa: E402
from trajectory_codec.primitives.planes import decode_image, encode_image, z_order_grid  # noqa: E402

blob = open(sys.argv[1], 'rb').read()
index, start = stream_archive.read_index(blob)
data = memoryview(blob)[start:]
sh = index['sh']
coefficients = sh['coefficients']
palette = np.frombuffer(
    stream_archive.inflate(bytes(data[sh['palette']['offset'] : sh['palette']['offset'] + sh['palette']['length']]),
                           sh['palette_size'] * coefficients), np.int8).reshape(sh['palette_size'], coefficients)
blocks = []
for block in index['blocks']:
    image = next(i for i in block['images'] if i['name'] == 'misc')
    _, _, gx, gy = z_order_grid(block['count'])
    ch = decode_image(bytes(data[image['offset'] : image['offset'] + image['length']]), block['width'], block['height'], gx, gy)
    blocks.append((block, gx, gy, ch[0], ch[1].astype(np.int64) | ch[2].astype(np.int64) << 8, image['length']))
labels = np.concatenate([b[4] for b in blocks])
K = len(palette)
print('primitives', len(labels), 'palette', K, 'used', len(np.unique(labels)), 'misc now', sum(b[5] for b in blocks))


def misc_bytes(new_of_old):
    total = 0
    for block, gx, gy, opacity, lab, _ in blocks:
        new = new_of_old[lab]
        total += len(encode_image([opacity, (new & 0xFF).astype(np.uint8), (new >> 8).astype(np.uint8)],
                                  block['width'], block['height'], gx, gy))
    return total


def rank_to_map(key):
    order = np.argsort(key, kind='stable')
    m = np.empty(K, np.int64)
    m[order] = np.arange(K)
    return m


pos = np.arange(len(labels), dtype=np.float64)
first = np.full(K, np.inf)
np.minimum.at(first, labels, pos)
count = np.bincount(labels, minlength=K)
mean = np.bincount(labels, weights=pos, minlength=K) / np.maximum(count, 1)
mean[count == 0] = np.inf
dc = palette[:, :3].astype(np.int64) + 128  # first-degree codes: m=0, three channels


def morton3(v):
    out = np.zeros(len(v), np.int64)
    for bit in range(8):
        for axis in range(3):
            out |= ((v[:, axis] >> bit) & 1) << (3 * bit + axis)
    return out


orders = dict(current=np.arange(K), first_use=rank_to_map(first), user_rank=rank_to_map(mean),
              colour=rank_to_map(morton3(dc)))
for name, m in orders.items():
    t = time.time()
    b = misc_bytes(m)
    print('%-10s misc %9d B  (%.0f s)' % (name, b, time.time() - t))
