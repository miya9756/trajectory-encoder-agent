# Use the joint Morton/lattice mode

The [measured report](README.md) evaluates one fixed `morton-lattice` configuration. The joint mode first computes Morton keys from original positions, reorders complete vertex trajectories, then fits and serializes the lattice. MDZ codes corrections against the decoded lattice predictor. One transmitted permutation restores original vertices and faces; clocks and topology occur only once in the nested archive.

Use the [existing bounded portfolio example](../mdz-hybrids/usage.md), adding this keyword:

```python
blob, decision = mdz_pipeline.encode_candidate(
    X, times, faces, epsilon=epsilon,
    binary=binary,
    model_profile="lattice",
    ordering_profile="morton",
    combined_profile="morton-lattice",
    # native_witness=previous_native_archive_bytes,
    max_work_bytes=256 << 20,
    wall_seconds=88,
)
restored = mdz_pipeline.decode_archive(blob, binary=binary)
```

Direct MDZ, lattice-only, Morton-only and the joint composition compete as complete freshly audited archives. An optional native witness also competes after a fresh source audit. The joint mode is opt-in. Current portfolio calls use `model_storage="auto-bitplanes"` for model/combined members, comparing complete lossless model layouts while preserving every predictor value. Use `model_storage="legacy"` for the earlier layout; direct model encoders retain that default. The [component follow-up](../components/README.md) records this separate improvement. No extra portfolio wrapper is necessary because the archive already stores its decoder kind. A smaller archive is selected per field; the joint composition need not win.

Current calls default to `reuse_work=True`. Within one selection request, an exact Morton permutation, reordered inputs and compressed topology can be reused when source-content fingerprints and options match. The cache is at most 32 MiB and is reserved from `max_work_bytes`; internally retained winning packet bytes also reduce the next member's workspace and final audit workspace. A workspace failure while a cache reservation is active evicts the cache and permits one recorded retry under the same remaining deadline and original workspace, still reserving the retained packet. The cache is released before the final winner audit. Caller-owned inputs, including an optional native witness, remain external to numerical workspace; hard process limits cover total memory. No fitted model is shared between different vertex orders.

Each competing complete candidate is freshly decoded and checked against original positions, dtype, clock and topology. Private nested payload builders are explicitly unverified and cannot win. The four-member selector normally performs five source-position audits (four candidates and the final winner) and one normal diagnostic. Standalone MDZ-family calls perform one complete source audit. All these public calls accept `normal_diagnostics=False` to omit descriptive normal statistics while retaining mandatory position acceptance. `reuse_work=False` disables only the request-local cache. The decision records execution counters, cache events and per-attempt costs; its ledger does not retain decoded fields. The [performance-round report](../performance/README.md) measures these execution changes separately from compression gains.

Library callers must install hard process limits before importing numerical libraries, as in the linked example. The measured runner uses one CPU, 512 MiB controller + 768 MiB worker + 768 MiB author child, 90 seconds per trial, 256 MiB numerical workspace, a 3,600-second whole-study deadline and a 768 MiB archive/scratch cap. It preserves all original vertices, all 240 frames and exact times/faces. It does not demonstrate million-trajectory scaling or certify unsampled-time/collision accuracy.

The historical `benchmarks.mdz_combined_study` enforces its measured source identity; reproduce that experiment from its saved source snapshot. The current paired model-storage study uses `python -m benchmarks.component_study --mode models --help`, as documented in [component reproduction](../components/reproduce.md). To regenerate only the saved figures and tables, use `python scripts/build_mdz_combined_report.py --help`; no source arrays or codecs are required.

The author compressor is credited to [Zhao et al., ICDE 2022](https://doi.org/10.1109/ICDE53745.2022.00007). Our contribution here is the composition, complete transport/accounting, finite selection and original-sample audits. Full author metadata and established-method credits are retained in the [attribution guide](../mdz-hybrids/attribution.md) and [BibTeX](../mdz-hybrids/references.bib).
