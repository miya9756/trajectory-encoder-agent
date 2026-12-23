#!/usr/bin/env python
"""Jobs that encode the nine scenes whose SH change over time as .tgs files with a moving base colour.

cut-lemon1 was stopped at the owner's request after 2 hours (23 December: its HyperNeRF data is considered wrong);
tgs-sh/hyper__sf_resfields/cut-lemon1.tgs.run/stopped.json records it. The other eight make the set.

The owner's choice (23 December): the SH DC moves, a block field within a bound of 2/255 of displayed colour
(epsilon.dc = (2/255) / 0.28209, since the displayed colour is 0.28209 * DC + higher terms + 0.5); the SH degrees 1 to
3 are held at each Gaussian's time mean, in the palette, and their departure is reported, not bounded. Geometry keeps
the half-pixel bounds of bounds_px.v2.json. The sources are the SH re-exports (exports-sh/, make_export_sh_jobs.py);
the six Neu3D scenes their open-back room-box copies (exports-sh-pruned-open/, prune_box.py --open-back), as for the
tri-plane Neu3D scenes. Profile balanced (blocks of 30 and 60 frames) for the scenes of about 300 frames; blocks60
only for torchocolate (695 frames) and cut-lemon1 (1,661), as for hand1. Outputs go to tgs-sh/.

Usage: python make_tgs_sh_jobs.py SNAPSHOT_DIR GROUP > jobs.json      (GROUP: hyper or neu3d)
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path('/media/disk1/experiments/siggraph25-tea')
PY = '/media/disk1/anaconda3/bin/python'
SH_C0 = 0.28209479177387814
EPSILON_DC = (2 / 255) / SH_C0
LONG = ('hyper__sf_resfields/torchocolate', 'hyper__sf_resfields/cut-lemon1')
SCENES = dict(
    hyper=['cut-lemon1', 'slice-banana', 'torchocolate'],
    neu3d=['coffee_martini', 'cook_spinach', 'cut_roasted_beef', 'flame_salmon_1', 'flame_steak', 'sear_steak'],
)
snapshot, group = sys.argv[1], sys.argv[2]
bounds = json.load(open(ROOT / 'bounds_px.v2.json'))['scenes']
jobs = []
for name in SCENES[group]:
    key = group + '__sf_resfields/' + name
    src = ROOT / ('exports-sh-pruned-open' if group == 'neu3d' else 'exports-sh') / (group + '__sf_resfields') / name
    m = json.load(open(src / 'manifest.json'))
    if not m['deformed']['sh'] or not (src / 'sh.npy').exists():
        raise SystemExit('%s: no moving SH' % key)
    e = bounds[key]['epsilon']
    if ('scale' in e) != (src / 'scale.npy').exists():
        raise SystemExit('%s: scale bound and scale field disagree' % key)
    n, f, _ = np.load(src / 'position.npy', mmap_mode='r').shape
    out = ROOT / 'tgs-sh' / (group + '__sf_resfields') / (name + '.tgs')
    long = key in LONG
    cmd = [PY, '-m', 'trajectory_agent', 'compress', '--scope', 'splats', str(src), '--ply',
           m['sources']['point_cloud']['path'], '--allow-reorder', '--epsilon-position', repr(e['position']),
           '--epsilon-rotvec', repr(e['rotvec']), '--epsilon-dc', repr(EPSILON_DC)]
    if 'scale' in e:
        cmd += ['--epsilon-scale', repr(e['scale'])]
    cmd += ['--candidate', 'blocks60'] if long else ['--profile', 'balanced']
    cmd += ['--memory-mib', '24576' if long else '12288', '--work-mib', '3072',
            '--cpu-seconds', '86400' if long else '43200', '--wall-seconds', '86400' if long else '43200', '-o', str(out)]
    jobs.append(dict(id='tgssh/' + key, size=int(n * f), cmd=cmd, cwd=snapshot, memory_max='8G' if long else '5G',
                     log=str(ROOT / 'logs' / ('tgssh__' + group + '__' + name + '.log')),
                     done=[str(out) + '.run/summary.json', str(out) + '.run/failure.json']))
jobs.sort(key=lambda j: -j['size'])
json.dump(jobs, sys.stdout, indent=1)
