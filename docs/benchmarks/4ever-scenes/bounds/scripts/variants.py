"""Write .4ever variants of a scene whose only change is the centres, for rendering.

    python variants.py SOURCE.4ever OUTDIR abs:0.001 rel:0.1 ...

The primitives keep their order and every other value, so a render differs
from the original's only through the moved centres (the stochastic
transparency draws the same samples). Each file gets the .json sidecar the
render queue expects.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, '.')  # measured with the repository's absolute path; run from its root
from trajectory_codec.primitives import fever4d  # noqa: E402
from trajectory_codec.primitives.planes import half_to_ordered, ordered_to_half  # noqa: E402

source = open(sys.argv[1], 'rb').read()
out = sys.argv[2]
h, splat, motion, sh = fever4d.parse(source)
f = fever4d.unpack_fields(splat, motion, sh, h['levels'])
assert fever4d.pack_fields(f, h['header'], h['levels']) == source, 'pack does not reproduce the source'
value = f['pos'].view(np.float16).astype(np.float64)
ordered = half_to_ordered(f['pos']).astype(np.int64)
smallest = np.stack([fever4d.decode_scales(f['scale'][:, i]) for i in range(3)], 1).min(1)

for spec in sys.argv[3:]:
    kind, x = spec.split(':')
    x = float(x)
    limit = (np.full(len(value), x) if kind == 'abs' else x * smallest) / np.sqrt(3)
    o = ordered.copy()
    for j in range(1, 13):
        k = 1 << j
        cand = np.clip((ordered + k // 2) // k * k, 0, 0xFFFF)
        v = ordered_to_half(cand.astype(np.uint16)).view(np.float16).astype(np.float64)
        o = np.where(np.isfinite(v) & (np.abs(v - value) <= limit[:, None]), cand, o)
    g = dict(f)
    g['pos'] = ordered_to_half(o.astype(np.uint16))
    err = np.linalg.norm(g['pos'].view(np.float16).astype(np.float64) - value, axis=1)
    assert np.all(err <= limit * np.sqrt(3) + 1e-12)
    tag = 'geo_%s%s' % (kind, ('%g' % x).replace('.', 'p'))
    path = os.path.join(out, tag + '.4ever')
    open(path, 'wb').write(fever4d.pack_fields(g, h['header'], h['levels']))
    json.dump(
        dict(note='centres moved within the bound, every other value and the order kept', bound=spec,
             max_error=float(err.max()), mean_error=float(err.mean())),
        open(path + '.json', 'w'), indent=1)
    print(tag, path, 'max err %.5f mean %.5f' % (err.max(), err.mean()))
