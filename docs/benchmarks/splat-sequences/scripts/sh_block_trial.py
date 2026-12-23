#!/usr/bin/env python
"""Trial: one time block of an export's SH as .tgs block fields (TEA tiled fields, profile fast), at a colour bound.

Rows: every STRIDE-th row along the Morton curve of frame-0 positions. Groupings of the 48 SH values into 3-D fields:
  rgb      field k = coefficient k, (r, g, b)                    displayed colour error <= 4.2089 x eps
  channel  field dc = coefficient 0, (r, g, b); then per channel the triples (1,2,3) (4,5,6) (7,8,9) (10,11,12) (13,14,15)
                                                                 displayed colour error <= 2.7208 x eps
  channel2 degree 3 dropped: dc (r, g, b); per channel (1,2,3) (4,5,6); coefficient 7 (r, g, b); coefficient 8 (r, g, b)
                                                                 displayed colour error <= 1.8632 x eps (degrees 0-2)
eps = colour bound / factor for every field. Writes the field packets and a JSON summary.

Usage: python sh_block_trial.py EXPORT OUT_DIR --grouping {rgb,channel} --colour 2 [--stride 5] [--start 0 --stop 60]
"""
import argparse, json, os, time
import numpy as np

FACTOR = dict(rgb=4.2089, channel=2.7208, channel2=1.8632)
TRIPLES = [(1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12), (13, 14, 15)]

ap = argparse.ArgumentParser()
ap.add_argument('export'); ap.add_argument('out')
ap.add_argument('--grouping', choices=list(FACTOR), required=True)
ap.add_argument('--colour', type=float, required=True, help='bound on the displayed colour, in 1/255')
ap.add_argument('--stride', type=int, default=5)
ap.add_argument('--start', type=int, default=0); ap.add_argument('--stop', type=int, default=60)
a = ap.parse_args()

from trajectory_agent.splats import _field
from trajectory_codec.splats.rows import morton

pos = np.load(os.path.join(a.export, 'position.npy'), mmap_mode='r')
sh = np.load(os.path.join(a.export, 'sh.npy'), mmap_mode='r')
order = morton(np.asarray(pos[:, 0], np.float64))[::a.stride]
rows = np.sort(order)
block = np.asarray(sh[rows, a.start:a.stop], np.float32)  # [k, T, 16, 3] in row order
block = block[np.argsort(np.argsort(order))] if False else block
inv = {r: i for i, r in enumerate(rows)}
block = block[[inv[r] for r in order]]  # Morton order
eps = a.colour / 255 / FACTOR[a.grouping]
fields = {}
if a.grouping == 'rgb':
    for k in range(16):
        fields['sh%02d' % k] = block[:, :, k, :]
elif a.grouping == 'channel':
    fields['dc'] = block[:, :, 0, :]
    for c, ch in enumerate('rgb'):
        for g in TRIPLES:
            fields['%s%d%d%d' % ((ch,) + g)] = block[:, :, list(g), c]
else:
    fields['dc'] = block[:, :, 0, :]
    for c, ch in enumerate('rgb'):
        for g in TRIPLES[:2]:
            fields['%s%d%d%d' % ((ch,) + g)] = block[:, :, list(g), c]
    fields['sh07'] = block[:, :, 7, :]
    fields['sh08'] = block[:, :, 8, :]
os.makedirs(a.out, exist_ok=True)
summary = dict(export=a.export, grouping=a.grouping, colour_255=a.colour, epsilon=eps, rows=len(order), start=a.start,
               stop=a.stop, fields=[])
total = 0
for name, X in fields.items():
    X = np.ascontiguousarray(X, np.float32)
    t0 = time.monotonic()
    packet, row = _field(X, name, a.start, a.stop, eps, work=2 << 30, wall=3600, progress=None)
    open(os.path.join(a.out, name + '.field'), 'wb').write(packet)
    np.save(os.path.join(a.out, name + '.npy'), X)
    total += len(packet)
    summary['fields'].append(dict(name=name, bytes=len(packet), seconds=round(time.monotonic() - t0, 2),
                                  tiles=row['tiles'], storages=row['storages']))
    print(name, len(packet), round(time.monotonic() - t0, 1), row['storages'], flush=True)
summary['bytes'] = total
summary['bits_per_row_frame'] = total * 8 / len(order) / (a.stop - a.start)
json.dump(summary, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != 'fields'}))
