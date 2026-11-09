---
name: choose-trajectory-encoder
description: Choose and apply a dense-trajectory encoder through compatible capability discovery, bounded measured pilots, streaming compression and retained-source audits. Includes explicitly authorized coverage budgets.
---

# Choose a trajectory encoder

Use the repository's inspect/select/compress workflow. Read [shared contracts](../../../docs/cookbook/report.md#data-contract), then discover the compatible scope without loading numerical implementations:

```bash
python -m trajectory_agent capabilities --scope trajectory
python -m trajectory_agent capabilities --describe trajectory/balanced
```

Establish shape, dtype, coordinate units, timestamps, visibility, maximum position error and resource budget. Capability cards describe compatibility and dependencies; they do not certify runtime availability or a successful fit. Read the [selection guide](../../../docs/cookbook/report.md#selection) for workflow details and the [mesh guide](../../../docs/cookbook/report.md#recipes) only for fully visible fixed-topology meshes. Generic and mesh profile names have distinct scopes.

For complete bounded XYZ fields with births, retirement or gaps and optional author codecs, discover `--scope observed-field` and follow the [observed-field recipe](../../../docs/cookbook/report.md#observed-field). Its finite portfolio compares complete visibility-preserving archives, including optional MDZ spatial variants and HRTC, with exact IDs/optional labels. Missing/incompatible author candidates are explicit skips. Generic native streaming and whole-field selection retain distinct limits.

Long fixed-topology sequences have a separate `mesh-sequence` scope and [indexed block workflow](../../../docs/cookbook/report.md#mesh-sequences). Use bounded temporal windows without mapping the full NPY. Keep one absolute epsilon for the complete sequence, nonoverlapping original-frame ownership and every vertex. Count the complete index/global metadata/independent payload bytes. Original-position audits occur before publication; seeking without source arrays cannot certify distortion again.

Run a deterministic finite pilot at the requested epsilon. Keep the same original IDs, clocks and masks for all candidates. Match pilot packet width to final batch width where budgets permit; inspect the saved mismatch warning. Descriptive rigidity and smoothness propose candidates rather than replacing measured trials.

Compare passing complete packet sums, decoded errors, coverage, actual search executions, cache hits, failures and cost. Nested Auto searches can reuse exact successful witnesses within a bounded request. Fresh outer audits and final full-field audits still apply. If detailed search evidence is truncated, retain its explicit completeness flag and counters.

Default to strict coverage. A nonzero drop budget requires explicit permission, limits nonempty tracks per batch, and requires separate track/sample coverage. Removed positions remain NaN with original visibility and retained IDs preserved. A subset must beat the complete strict witness including its wrapper; unused drop budget is acceptable.

Use fresh run/output paths and preserve decisions, summaries and failure evidence. `compress` performs its own selection and audits every final retained original observation. Record budget failures; do not load the whole field or silently raise limits to rescue a candidate. Failed bytes are null and unknown resource measurements stay unknown.

Record source, decoder, configuration and input identity. The library fingerprints its sampled pilot; the file CLI streams whole input hashes. Historical reports are codec evidence, not a new selector evaluation. Load relevant summaries first and raw evidence only when checking a specific claim or failure. No hosted model or API is required inside the compression loop.
