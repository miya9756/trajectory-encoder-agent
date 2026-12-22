"""Peak resident memory after each stage of a primitives selection (one candidate)."""
import json, resource, sys, time

def peak():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == 'darwin' else r * 1024

import tracemalloc
def mark(stage, **extra):
    traced = tracemalloc.get_traced_memory()[1] if tracemalloc.is_tracing() else 0
    if tracemalloc.is_tracing():
        tracemalloc.reset_peak()
    print(json.dumps(dict(stage=stage, peak_mib=round(peak() / 2**20, 1), traced_peak_mib=round(traced / 2**20, 1), t=round(time.monotonic() - T0, 1), **extra)), flush=True)

T0 = time.monotonic()
import numpy as np, PIL.Image, PIL.WebPImagePlugin  # noqa: F401
from trajectory_codec.primitives import audit, stream_archive, fever4d
tracemalloc.start()
mark('imports')
source = open(sys.argv[1], 'rb').read()
mark('read', bytes=len(source))
h = fever4d.parse(source)[0]
need = stream_archive.workspace(h['n'], h['levels'], sh='palette', palette_size=65536, source_bytes=len(source))
print(json.dumps({k: (v if not isinstance(v, dict) else {a: round(b / 2**20, 1) for a, b in v.items()}) if k == 'stages' else round(v / 2**20, 1) for k, v in need.items()}), flush=True)
prepared = stream_archive.prepare(source, palette_size=65536, kmeans_iters=int(sys.argv[2]), segment_frames=30,
                                  progress=lambda s: mark('palette', iteration=s.get('iteration')))
mark('prepared')
blob, metrics = stream_archive.encode(prepared, order='morton')
permutation = metrics.pop('permutation')
mark('encoded', bytes=len(blob))
record = stream_archive.decode_archive(blob, max_work_bytes=8 << 30)
mark('decoded')
measured = audit.audit(prepared, record, permutation)
mark('audited')
record = None
record = stream_archive.decode_archive(blob, max_work_bytes=8 << 30)
measured = audit.audit(prepared, record, permutation)
mark('re-audited')
