# Reproduce the exact selector cost comparison

For display-only updates, refresh the shipped-method badge, row highlights and figure legends from the saved summary:

```bash
python scripts/build_selector_cost_report.py --presentation-only \
  --output-dir docs/demos/selector-cost
```

This mode preserves `summary.json`, compact numeric metadata and every evidence archive byte-for-byte. `presentation.json` separately records the numeric-summary identity, original numeric builder and current display builder/artifacts. Run it under the same bounded report-rendering limits below.

This round keeps the complete, already-seen evaluation fields and policies from the cloth and DeformingThings4D reports. It changes implementation work only. Every new archive is retained separately; previous reports, archives and measurements are immutable.

[Method and byte-bound proof](method.md)

Primary scope contains six evaluation cloth fields and six DT4D fields, each at `epsilon/D0 = 0.0001, 0.0005, 0.001`. This is 36 pairs or 72 arm-cases. The three development cloth fields listed in the old protocol are excluded from measurement. The sequence scope contains the six DT4D fields at the same three bounds with whole-field and at-most-64-frame policies: another 36 pairs or 72 arm-cases. Every original vertex/frame, exact canonical clock and lossless original static topology stays covered. One complete first-frame D0 fixes each absolute error ceiling for every block.

Each pair runs an old frozen-source worker and a current-source worker. The arm order alternates old/new, new/old. Primary corpus order reverses on odd field indices, balancing arm order three/three separately for each corpus and error ceiling. In sequence scope the whole/B64 policy order also alternates per field/bound, balancing arm order three/three separately for each block policy and error ceiling. Workers remain separate processes; old numerical modules never enter the current coordinator. Historical packets and raw decoder results provide an independent third equality witness; historical latency is not the paired timing control.

Extract the exact 79 Python members of the DT4D primary `measured-source.zip` to an external, otherwise empty old-source directory. Verify every member against that primary protocol's source inventory. The driver repeats those checks and rejects an extra Python coordinator inside the old numerical packages. The new benchmark coordinator belongs only to the current source snapshot.

```bash
python -m benchmarks.selector_cost_study \
  --scope primary \
  --old-source-dir /path/to/exact-old-source \
  --cloth-reference /path/to/performance-round/primary \
  --dt4d-reference /path/to/mesh-sequence-round/primary \
  --methods /path/to/unified-benchmark/methods.json \
  --output-dir /path/to/new/selector-cost-primary

python -m benchmarks.selector_cost_study \
  --scope sequence \
  --old-source-dir /path/to/exact-old-source \
  --dt4d-reference /path/to/mesh-sequence-round/primary \
  --sequence-reference /path/to/mesh-sequence-round/sequence-study \
  --methods /path/to/unified-benchmark/methods.json \
  --output-dir /path/to/new/selector-cost-sequence
```

The source/configuration/inputs are frozen before the first case. Old and new arms use their respective complete source maps and identical pinned author binaries, method definitions, candidate order, byte ties and error ceilings. Each scope has a separate 2,700-second/1 GiB budget. Execution is serial with one CPU/thread, 256 MiB numerical workspace, 768 MiB worker and author address-space caps, a declared 1,920 MiB combined ceiling, 90-second CPU/wall phase caps and the existing shared heavy-job lock. Import/setup/warmup and full worker CPU/RSS/wall remain separately visible. Address-space caps are not simultaneous RSS observations.

The unchanged workers perform three complete accepted encodes. Primary timing includes the public in-memory encoder and common fresh decode/original-source audit. Sequence timing includes the real file workflow and common complete file decode/original-source audit. Source loading and file-identity preflight precede the primary encoder timer. Decoder workers perform one untimed complete decode and three timed complete decodes before source arrays load. Sequence workers release the complete reconstructed field before five fixed warmed frame queries, then perform the preserved extra untimed full audit reconstruction. These are different primary/file timing boundaries; compare within a scope.

All three encoding packet hashes, complete packet bytes, full source-free decoded hashes, source error/coverage and winning label or per-block choice counts must match old, new and historical witnesses. Indexed frame hashes must also match in sequence scope. This establishes no quality/storage change on the finite measured grid. Dominated or reused losing work may change its metrics ledger; the full winning packet remains the equality target. Any failures, missing observations or mismatches remain visible and prevent an exactness claim.

```bash
python scripts/build_selector_cost_report.py \
  --primary-study /path/to/selector-cost-primary \
  --sequence-study /path/to/selector-cost-sequence \
  --output-dir docs/demos/selector-cost
```

The report reads metadata, raw supervised phase records and measured source snapshots only. Keep the original `source-freeze.json`, `baseline.json` and `old-source-manifest.json` beside the two paired-study directories. The renderer binds their source/base/configuration identities to both measured scopes and preserves them in `evidence/provenance.zip`. It checks each paired ledger against the independently loaded arm/historical witnesses. Pooled latency sums six per-field medians; observed min/max envelopes from three repetitions are descriptive, not confidence intervals. Original inputs, native packets and author binaries stay external. Portable evidence includes source snapshots, compressed reports/protocols, current raw phase/configuration metadata and the exact historical report plus selected raw equality witnesses. It never substitutes a losing branch's latency for the complete selector's cost.
