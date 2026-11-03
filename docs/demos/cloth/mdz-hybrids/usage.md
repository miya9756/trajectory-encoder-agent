# Experimental MDZ/domain-predictor pipeline

This optional interface composes the pinned MDZ author engine with bounded fixed-topology float32 mesh fields. It preserves every source vertex and frame. The generic streaming trajectory selector and its profiles are separate. Read [attribution](attribution.md) for the published MDZ method, transport adaptation and established predictor ingredients.

`benchmarks.mdz_pipeline.encode_candidate` compares complete, freshly audited archives. Direct MDZ always competes; optional model and ordering profiles should be fixed on calibration data. A previously produced native mesh archive can compete after a new full source audit. The chosen archive is returned verbatim: its existing mode tag supplies decoding information, so there is no additional portfolio wrapper. The decision record lists all trials, failures and complete byte counts. Exact ties retain the earlier candidate. Exhausting the whole deadline raises an error rather than publishing a partial tournament.

The following is a small-mesh library example. Install process limits before importing NumPy; these limits allow one CPU and a 768 MiB process, and cap its one external decoder child at 768 MiB. A separate 512 MiB study controller keeps the measured concurrent address-space total at 2 GiB. The interface also uses a 256 MiB numerical-work setting and a whole-candidate cumulative 90-second CPU allowance. Address-space ceilings include mapped libraries and differ from RSS.

```python
from benchmarks.mdz_hybrid_study import limits
limits(worker=True)

import json
from pathlib import Path
import numpy as np
from benchmarks import mdz_pipeline

# Paths are examples; keep third-party arrays and generated archives outside Git.
X = np.load("/path/to/X.npy", mmap_mode="r", allow_pickle=False)
times = np.load("/path/to/times.npy", allow_pickle=False)
faces = np.load("/path/to/triangles.npy", allow_pickle=False)
cal = json.loads(Path("/path/to/hybrid-study/report.json").read_text())
assert cal["status"] == "complete" and cal["source_unchanged"]
assert cal["selections"]["model"]["status"] == "selected"
assert cal["selections"]["ordering"]["status"] == "selected"

binary = "/path/to/mdz_transport"
blob, decision = mdz_pipeline.encode_candidate(
    X, times, faces, epsilon=0.0005,
    binary=binary,
    model_profile=cal["selections"]["model"]["profile"],
    ordering_profile=cal["selections"]["ordering"]["profile"],
    # native_witness=Path("/path/to/previous-native.mtrc").read_bytes(),
    max_work_bytes=256 << 20, wall_seconds=88,
)
Path("/path/to/new-archive.mtrc").write_bytes(blob)
Path("/path/to/decision.json").write_text(json.dumps(decision, indent=2))
restored = mdz_pipeline.decode_archive(blob, binary=binary)
# restored.positions, restored.times, restored.triangles preserve original IDs.
```

Epsilon is an absolute maximum XYZ Euclidean error in the source coordinate units, not a bounding-box ratio. Choose it for the application. The paper-comparison convention uses a fraction of the initial-frame complete bounding-box diagonal. Every selected archive is audited at every original sample after float32 reconstruction; intermediate-time accuracy and collision preservation are not certified.

The external decoder binary must match the SHA stored in the archive. Build details and licenses are in [reference_drivers](../../../../benchmarks/reference_drivers/README.md). Model curves, exact first-frame seeds, low-rank weights when used, permutations, native MDZ streams, times, topology and mode headers all contribute to the archive cost. A small model is a proposal, not evidence of a smaller complete archive.
