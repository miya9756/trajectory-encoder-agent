#!/usr/bin/env python
"""The default staged-mesh archive of one small fixture, as one environment writes it.

Prints one JSON line: Python, NumPy and its linear-algebra library, and for the profiles
``fast`` and ``sparse`` of the staged mesh selector the archive's size, SHA-256, chosen
path and largest error, decoded afresh. Run it from the repository root in each
environment to compare; decoding is integer arithmetic, so equal errors with different
bytes mean the encoder's floating-point fit differed, not the decoder.

    python docs/benchmarks/linear-algebra-bytes/probe.py [--write DIR] [ARCHIVE ...]

With ``--write`` the archive of the profile ``fast`` is also saved in DIR, named by its
SHA-256. Every ARCHIVE named is decoded as well, and the SHA-256 of its decoded positions
reported, so archives written elsewhere can be decoded here.
"""

import hashlib
import json
import os
import platform
import sys

sys.path.insert(0, '.')

import numpy as np

from tests.test_integer_rig import EPSILON, jointed_fixture
from trajectory_agent.staged_mesh import select_staged_mesh
from trajectory_agent.archive import decode_archive


def blas():
    try:
        config = np.show_config(mode='dicts')
        return config['Build Dependencies']['blas']['name']
    except Exception:
        # NumPy before 1.25 lists the libraries it was built with as module attributes.
        names = [n for n in dir(np.__config__) if n.endswith('_info') and getattr(np.__config__, n)]
        found = [n for n in names if 'openblas' in n or 'mkl' in n]
        return ','.join(sorted(found)) or 'unknown'


x, _ = jointed_fixture(600)
x = x.astype(np.float32)
times = np.arange(x.shape[1], dtype=np.float64)
triangles = np.array([[i, i + 1, i + 2] for i in range(0, 590, 3)], np.int64)
out = dict(
    python=platform.python_version(),
    numpy=np.__version__,
    blas=blas(),
    epsilon=EPSILON,
    profiles={},
)
for profile in ('fast', 'sparse'):
    blob, plan = select_staged_mesh(x, times, triangles, EPSILON, profile=profile)
    decoded = decode_archive(blob, threads=1)
    error = float(
        np.linalg.norm(decoded.positions.astype(np.float64) - x.astype(np.float64), axis=-1).max()
    )
    out['profiles'][profile] = dict(
        bytes=len(blob),
        sha256=hashlib.sha256(blob).hexdigest(),
        selected=plan['selected']['label'],
        max_error=error,
    )
args = sys.argv[1:]
if args[:1] == ['--write']:
    blob, _ = select_staged_mesh(x, times, triangles, EPSILON, profile='fast')
    path = os.path.join(args[1], hashlib.sha256(blob).hexdigest()[:16] + '.trc')
    with open(path, 'wb') as f:
        f.write(blob)
    args = args[2:]
out['decoded'] = {}
for path in args:
    with open(path, 'rb') as f:
        positions = decode_archive(f.read(), threads=1).positions
    out['decoded'][os.path.basename(path)] = hashlib.sha256(positions.tobytes()).hexdigest()
print(json.dumps(out, sort_keys=True))
