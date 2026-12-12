"""Current and peak resident memory at fine points of the shared stage (one palette iteration)."""
import json
import os
import resource
import subprocess
import sys
import time
import tracemalloc

T0 = time.monotonic()


def rss():
    out = subprocess.run(['ps', '-o', 'rss=', '-p', str(os.getpid())], capture_output=True, text=True)
    return int(out.stdout) / 1024


def peak():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (r if sys.platform == 'darwin' else r * 1024) / 2**20


def mark(stage):
    cur, top = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    print(json.dumps(dict(stage=stage, rss=round(rss(), 1), peak=round(peak(), 1), traced=round(cur / 2**20, 1),
                          traced_peak=round(top / 2**20, 1), t=round(time.monotonic() - T0, 1))), flush=True)


import numpy as np  # noqa: E402

from trajectory_codec.primitives import fever4d, sh_palette  # noqa: E402

tracemalloc.start()
mark('imports')
source = open(sys.argv[1], 'rb').read()
mark('read')
h, splat, motion, sh_words = fever4d.parse(source)
mark('parsed')
fields = fever4d.unpack_fields(splat, motion, sh_words, h['levels'])
mark('unpacked')
step = sh_palette.steps(h['levels'], h['sh_scales'])
x = np.concatenate([v.astype(np.float32) * step[li] for li, v in enumerate(fields['sh'])], 1)
mark('codes as floats')
k = 65536
chunk = sh_palette.chunk_rows(k)
rng = np.random.default_rng(0)
centers = x[rng.choice(len(x), k, replace=False)].copy()
labels = np.empty(len(x), np.int64)
buffer = np.empty((min(chunk, len(x)), k), np.float32)
mark('buffer')
norms = (centers * centers).sum(1)
for i, s in enumerate(range(0, len(x), chunk)):
    rows = x[s : s + chunk]
    distances = buffer[: len(rows)]
    np.matmul(2.0 * rows, centers.T, out=distances)
    if i == 0:
        mark('first matmul')
    np.subtract(norms[None, :], distances, out=distances)
    labels[s : s + chunk] = distances.argmin(1)
    if i == 0:
        mark('first chunk')
mark('all chunks')
count = np.bincount(labels, minlength=k)
sums = np.stack([np.bincount(labels, weights=x[:, j], minlength=k) for j in range(x.shape[1])], 1)
mark('sums')
