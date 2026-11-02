---
name: choose-trajectory-encoder
description: Choose and apply a dense-trajectory encoder through bounded measured pilots, streaming compression and retained-source audits. Use for trajectory fields handled by this project, including explicit coverage budgets.
---

# Choose a trajectory encoder

Use this repository's inspect/select/compress workflow. It measures real encoders; it does not require an external LLM or API. Read [the selection guide](../../../docs/encoder-selection.md) for candidate profiles, evidence semantics and limits before interpreting a run.

Establish the input's `(tracks, frames, 2 or 3)` shape, source coordinate units, timestamps, visibility, requested maximum position error and resource limits. Use `inspect` for a bounded summary. Descriptive rigidity or smoothness is a proposal signal, not a substitute for an encoder trial.

Run a deterministic pilot with the user's epsilon and a finite profile. `balanced` is the default; choose `quick` for a smaller search budget or `thorough` when extra search is justified. Inspect the saved candidate methods/options, complete packet byte sums, fresh audits, times, coverage and failures. Compare the same pilot IDs and masks, and select only a passing result. Do not hide timing or coverage inside a claim of universally better compression.

Pilot tile width changes header amortization and shared-model opportunities. CLI defaults request 256 tracks in 128-track pilot tiles, matching 128-track final batches where the 65,536-sample ceiling permits; direct library defaults are smaller. Set `--tile-tracks` near `--batch-tracks` within tile/resource bounds and inspect the saved packet-size mismatch warning. For a close decision, consider a separate bounded pilot; keep both evidence directories. Do not interpret a tolerance audit as proof of whole-field byte savings.

Default to strict coverage. Enable a nonzero `drop_fraction` only when the user has explicitly allowed track removal. It limits nonempty tracks per batch, not visible samples. Report track and sample coverage separately and preserve the original visibility/retained-ID evidence. Removed coordinates remain NaN. A subset must beat the complete strict packet including its wrapper; unused drop budget is acceptable.

Use a fresh run directory; the CLI rejects nonempty ones. `compress` performs its own bounded selection and streams the chosen method/options across the full field. Require fresh audits of every final packet, collectively covering every retained original sample after source-dtype reconstruction, before archive publication. A pilot pass alone is insufficient. Keep the available decision, evidence, summary, failure and coverage artifacts with the result.

Respect explicit CPU, process-memory, workspace, pilot-sample, candidate and wall limits. Record a budget failure; do not silently enlarge the limits or load the whole field to rescue a candidate. Reduce a profile or batch only within the user's constraints. If no candidate passes, or the full-field audit fails, report an incomplete run with its evidence.

For reproducibility distinguish the library's sampled fingerprint from the file CLI's streamed whole-file hashes. Record the actual candidate list and source identity. The bundled 12-clip report is historical codec evidence, not a new selector evaluation or a claim of optimality on the current field. A measured pilot winner remains a recommendation outside its sampled region.
