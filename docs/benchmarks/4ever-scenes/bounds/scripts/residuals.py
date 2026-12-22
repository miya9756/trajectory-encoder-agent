"""Palette residuals of a recorded .4evs archive against its source scene.

    python residuals.py SOURCE.4ever ARCHIVE.4evs OUT.npz

Pairs every archive row with its source row through the encoder's own order
(blocks, then Morton inside each block), checks that every non-SH field
matches, and writes the integer SH residual codes, the per-degree steps and
the block of each row.
"""

import sys
import time

import numpy as np

sys.path.insert(0, '.')  # measured with the repository's absolute path; run from its root

from trajectory_codec.primitives import fever4d, sh_palette, stream_archive  # noqa: E402
from trajectory_codec.primitives.ordering import block_order  # noqa: E402

source = open(sys.argv[1], 'rb').read()
archive = open(sys.argv[2], 'rb').read()
t = time.time()
prepared = stream_archive.prepare(source, sh='raw')
perm, block_of = [], []
for b, (first, last, idx) in enumerate(prepared.blocks):
    sub = fever4d.select(prepared.fields, idx)
    rows, _ = block_order(sub, 'morton')
    perm.append(idx[rows])
    block_of.append(np.full(len(idx), b, np.int32))
perm = np.concatenate(perm)
block_of = np.concatenate(block_of)
print('order', round(time.time() - t, 1), 's')

record = stream_archive.decode_archive(archive, max_work_bytes=4 << 30)
dec = dict(record.attributes, sh=list(record.sh))
print('decoded', round(time.time() - t, 1), 's', type(record).__name__)
src = prepared.fields
for name in fever4d.FIELD_NAMES:
    a, b = np.asarray(dec[name]), np.asarray(src[name])[perm]
    assert np.array_equal(a, b), name
codes_dec = np.concatenate([np.asarray(v, np.int16) for v in dec['sh']], 1)
codes_src = np.concatenate([np.asarray(v, np.int16) for v in src['sh']], 1)[perm]
steps = sh_palette.steps(prepared.h['levels'], prepared.h['sh_scales'])
degrees = [d for d, _, _ in prepared.h['levels']]
bits = [b for _, b, _ in prepared.h['levels']]
np.savez_compressed(
    sys.argv[3],
    residual=(codes_src - codes_dec).astype(np.int16),
    source=codes_src.astype(np.int8),
    steps=np.array(steps),
    degrees=np.array(degrees),
    bits=np.array(bits),
    block=block_of,
)
print('done', round(time.time() - t, 1), 's', codes_src.shape, 'steps', steps)
