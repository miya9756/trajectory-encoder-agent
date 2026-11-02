# Benchmarks and storage evidence

These pages index saved measurements. Historical codec comparisons and pilot extrapolations have different scopes; neither is a fresh benchmark of the current pilot selector.

## GrowFields: measured complete bake

The [GrowFields study](../demos/growfields/README.md) measures eight native candidates and six browser-exportable candidates on the same 2,981-track, 97-time bake. The selected browser trajectory bundle is **177,001 bytes**, **21.31× smaller** than 3,771,741 bytes of dense playback records, under a 0.5 source-unit error budget and full coverage. Native-only storage has a different winning candidate. The study page explains accounting, provenance and the original-sample error bound.

## Grouped codec comparison: historical 12-clip holdout

The [grouped technical report](../trajectory-grouped-improvement-report.html) re-evaluates the previous frozen 12-clip holdout at matched 128-track batches and dataset-specific error budgets. On that recorded collection, strict grouped Auto used **8.74% fewer bytes** than previous Auto and **5.39× the encoding time**. The whole job used one CPU, a hard 2 GiB address-space limit and approximately **232 MiB peak RSS**.

These are historical codec-comparison measurements, not newly unseen data or a benchmark of the extracted project's selector. The report includes negative cases and complete packet accounting. A whole-job memory peak does not establish a per-codec memory ranking.

[Heldout evidence](../trajectory-grouped-benchmark/heldout.json) · [Calibration](../trajectory-grouped-benchmark/calibration.json) · [Synthetic cases](../trajectory-grouped-benchmark/synthetic.json) · [Frozen tests](../trajectory-grouped-benchmark/tests.json)

## Available local corpus: pilot storage extrapolation

The [storage report](../trajectory-storage-report.html) inventories **15,569 unique fields**, **24.63 million track rows** and **1.024 billion dense positions**. Coordinate arrays occupy **15.84 GB**. Audited, source-dtype-preserving pilots estimate **0.923 GB** of native archives including stream framing, at 0.5 pixels for Kubric and 0.01 metres for the 3D datasets, without track removal.

The observed pilot-ratio envelope is **0.543–1.298 GB**. This is an extrapolation, not a completed corpus encode or a confidence interval. The inventory includes additional ADT numeric fields under `tmp`, excludes matching aliases, and covers only the source roots recorded in the report. Images, depth maps, display previews and external filename manifests are outside the estimate.

[Raw inventory](../trajectory-storage-inventory.json). Inspect the bounded reproduction interface with:

```bash
python -m benchmarks.trajectory_storage --help
```

## Earlier evidence

[Temporal benchmark artifacts](../trajectory-benchmark/) · [Spatiotemporal protocol](../spatiotemporal-benchmark/protocol.md) · [Spatiotemporal evidence](../spatiotemporal-benchmark/)

Raw reports, filenames and evidence hashes remain unchanged. For report rebuilding rather than new experiments, see [development](../development/README.md).

[Documentation index](../README.md)
