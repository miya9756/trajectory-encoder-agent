# Experimental shared temporal knots

`trajectory_codec.shared_temporal` tests a common temporal partition for each fixed group of at most 32 original XYZ trajectories. Individual tracks retain their own degree-0–3 quantized polynomial controls on each shared span. The existing native least-squares proposals and decoded maximum-Euclidean-error admission are reused. Every original time and trajectory remains represented.

The `additive` policy chooses the cheapest admitted shared path before entropy coding. The `entropy` policy keeps at most eight additive paths per endpoint, serializes the resulting complete group packets with Zstd level 3 and retains the smallest packet. It keeps the additive witness, checks complete field framing too, and records search effort separately from decoder metadata. This is bounded reranking of a finite catalogue, with no global entropy-byte or coefficient-feasibility guarantee.

This is an explicit library experiment, excluded from existing generic and mesh selector profiles. Discover its contract without importing numerical modules:

```sh
python -m trajectory_agent capabilities --describe pilot/shared-temporal-knots
```

## Candidate generation and acceptance

Use float32 or float64 positions shaped `(tracks, frames, 3)` and an exact strictly increasing float64 clock. All observations must be finite and present. Gaps, track removal, changing topology and between-sample error guarantees are outside this prototype.

```python
import numpy as np
from trajectory_codec import api, shared_temporal
from trajectory_agent.archive import decode_archive

candidate, search = shared_temporal.encode(
    X, times, epsilon, policy='entropy', group_size=32,
    max_span=16, quantization_ratio=.5, k_paths=8,
    max_work_bytes=256 << 20, wall_seconds=88,
    max_candidate_evaluations=20_000_000,
    max_sample_evaluations=2_000_000_000,
)
archive = shared_temporal.pack_mesh(candidate, triangles)
record = decode_archive(archive, max_work_bytes=256 << 20)
quality = api.audit(X, record.positions, np.ones(X.shape[:2], bool), epsilon)
assert quality['passed']
assert np.array_equal(record.times, times)
assert np.array_equal(record.triangles, triangles)
```

These low-level helpers produce candidate packets; the caller's fresh decode and source audit establish acceptance. Count the complete `archive`, including group offsets, clocks, masks and faces. The `grouped-temporal-field` and `grouped-temporal-mesh` kinds use explicit version-1 framing and fixed decoder dispatch. Archive contents cannot select Python imports or executable paths.

Install hard process CPU/address-space limits before numerical imports. The library also enforces one thread, finite work/search budgets and a cumulative wall budget. Shape limits (8,192 tracks and 512 frames) do not certify that a shape fits the requested workspace. The decoder requires no original arrays; source-free decoding alone cannot re-audit original-source distortion.

## Controlled comparison

`encode_independent(..., method='greedy-mixed' or 'dp-mixed')` uses the unchanged independent native fitting kernels with the same groups, quantization and outer framing. Minimal decoder metadata is allocator-neutral; provenance and search counters stay outside competing archive bytes. The study fixes absolute integer layouts and Zstd3 across all four temporal arms. These are controlled experimental profiles, distinct from the production native packing portfolios.

The bounded study command is `python -m benchmarks.shared_knots_study --help`. Its frozen input identities, source snapshot, resources and source-free replay evidence govern the reported comparison with direct MDZ and the live shipped four-way MDZ selector. Existing archives, reference numerical cores and default portfolios remain unchanged.
