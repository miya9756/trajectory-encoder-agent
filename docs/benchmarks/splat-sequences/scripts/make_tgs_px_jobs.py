#!/usr/bin/env python
"""Jobs that encode the 24 scenes without moving SH as .tgs files at the half-pixel bounds of bounds_px.json.

The scenes of make_tgs_jobs.py plus hand1-dense-v2 (whose Gaussians change size, a third block field), largest
first. The Neu3D tri-plane scenes are their pruned copies (prune_box.py). Profile balanced (blocks of 30 and 60
frames) except hand1, the longest run by far, which measures only blocks60, as before. Outputs go to tgs-px/; the
files of the old bound in tgs/ stay as they were measured.

Usage: python make_tgs_px_jobs.py SNAPSHOT_DIR [BOUNDS_JSON GROUP] > jobs.json

With BOUNDS_JSON and GROUP, only that group's scenes, at those bounds (the open-back Neu3D re-encode).
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path('/media/disk1/experiments/siggraph25-tea')
PY = '/media/disk1/anaconda3/bin/python'
LONG = 'hyper__sf_resfields/hand1-dense-v2'
snapshot = sys.argv[1]
only = sys.argv[3] if len(sys.argv) > 3 else None
bounds = json.load(open(sys.argv[2] if len(sys.argv) > 2 else ROOT / 'bounds_px.json'))['scenes']
if only:
    bounds = {k: v for k, v in bounds.items() if k.split('/')[0] == only}
jobs = []
for key, b in sorted(bounds.items()):
    src = Path(b['source'])
    m = json.load(open(src / 'manifest.json'))
    if m['deformed']['sh'] or m['deformed']['opacity']:
        continue
    if m['deformed']['scale'] and key != LONG:
        continue
    e = b['epsilon']
    n, f, _ = np.load(src / 'position.npy', mmap_mode='r').shape
    group, name = key.split('/')
    out = ROOT / 'tgs-px' / group / (name + '.tgs')
    long = key == LONG
    cmd = [PY, '-m', 'trajectory_agent', 'compress', '--scope', 'splats', str(src), '--ply', m['sources']['point_cloud']['path'],
           '--allow-reorder', '--epsilon-position', repr(e['position']), '--epsilon-rotvec', repr(e['rotvec'])]
    if 'scale' in e:
        cmd += ['--epsilon-scale', repr(e['scale'])]
    cmd += ['--candidate', 'blocks60'] if long else ['--profile', 'balanced']
    cmd += ['--memory-mib', '24576' if long else '6144', '--work-mib', '3072',
            '--cpu-seconds', '86400' if long else '43200', '--wall-seconds', '86400' if long else '43200', '-o', str(out)]
    jobs.append(dict(id='tgspx/' + key, size=int(n * f), cmd=cmd, cwd=snapshot, memory_max='6G',
                     log=str(ROOT / 'logs' / ('tgspx__' + group + '__' + name + '.log')),
                     done=[str(out) + '.run/summary.json', str(out) + '.run/failure.json']))
jobs.sort(key=lambda j: -j['size'])
if not only and len(jobs) != 24:
    raise SystemExit('expected 24 scenes, found %d' % len(jobs))
json.dump(jobs, sys.stdout, indent=1)
