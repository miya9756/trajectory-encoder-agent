#!/usr/bin/env python
"""Experiment: moving rows grouped by how far they move, then on a Morton curve, instead of a Morton curve alone.

The owner asked (22 December) whether tiles that mix Gaussians moving a pixel with Gaussians moving a hundred pixels
cost bytes. The .tgs stores the row permutation, so any order decodes and plays unchanged; only the tiles' contents
change. A moving row's motion is r = max over fields of (largest distance from frame 0) / bound, the measure the
static rule already computes (rows.motion). Variants:

- motion4: classes r in [0.5, 2), [2, 8), [8, 32), [32, 128), >= 128, each on its own Morton curve;
- motion2: classes r < 4 and r >= 4;
- motionf2: ten classes a factor of 2 apart, r in [0.5, 1), [1, 2), ..., [128, 256), >= 256.

It replaces trajectory_codec.splats.rows.stored_order in this process only and runs the ordinary command line, so the
encode, the fresh decode and the audit are those of the product. The static rows keep their order.

Usage: python experiment_motion_order.py VARIANT -- <trajectory_agent compress arguments>
"""

import json, sys

import numpy as np

from trajectory_codec.splats import rows

VARIANTS = {'motion4': [2.0, 8.0, 32.0, 128.0], 'motion2': [4.0], 'motionf2': [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0]}
variant = sys.argv[1]
edges = VARIANTS[variant]
argv = sys.argv[sys.argv.index('--') + 1:]
epsilon = dict(position=float(argv[argv.index('--epsilon-position') + 1]),
               rotvec=float(argv[argv.index('--epsilon-rotvec') + 1]))
if '--epsilon-scale' in argv:
    epsilon['scale'] = float(argv[argv.index('--epsilon-scale') + 1])
captured = {}
_motion = rows.motion


def motion(sources, *, deadline=None):
    out = _motion(sources, deadline=deadline)
    captured.update(out)
    return out


def stored_order(first_position, static_mask):
    static = np.flatnonzero(static_mask)
    moving = np.flatnonzero(~static_mask)
    ratio = np.max([captured[name][moving] / epsilon[name] for name in captured], axis=0)
    label = np.searchsorted(np.asarray(edges), ratio, side='right')
    groups = [static[rows.morton(first_position[static])]]
    counts = []
    for c in range(len(edges) + 1):
        members = moving[label == c]
        counts.append(int(len(members)))
        groups.append(members[rows.morton(first_position[members])])
    print('trajectory-experiment: ' + json.dumps(dict(variant=variant, edges=edges, class_rows=counts)), file=sys.stderr,
          flush=True)
    return np.concatenate(groups).astype(np.int64)


rows.motion = motion
rows.stored_order = stored_order

from trajectory_agent.main import main  # noqa: E402

raise SystemExit(main(argv))
