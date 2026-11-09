# Five-point rate-distortion curves across three datasets

The curves cover every predeclared method at every ceiling on the complete original GrowFields bake, six cloth fields and six DeformingThings4D fields. They use actual decoded observation RMS and complete bytes, including clocks, visibility, labels, permutations, models and topology where applicable. These are development-known inputs.

![Measured RD across GrowFields, cloth and DeformingThings4D.](figures/rd-overview.png)

[Interactive standalone report](report.html) · [All measured aggregate points](rd-table.md) · [CSV points](rd-points.csv) · [Selector case decisions](selector-choices.csv) · [Machine-readable summary](summary.json)

Individual vector figures: [GrowFields plain](figures/growfields-plain.svg) · [GrowFields compact](figures/growfields-compact.svg) · [Cloth](figures/cloth-plain.svg) · [DeformingThings4D](figures/dt4d-plain.svg).

## Which pipeline is chosen most often?

| Scope | Most frequent recorded pipeline | Choices | Share |
| --- | --- | --- | --- |
| Cloth | Morton + lattice + MDZ | 12/30 | 40.0% |
| DeformingThings4D | Morton + MDZ | 20/30 | 66.7% |
| Pooled mesh cases | Morton + MDZ | 28/60 | 46.7% |

The pooled most frequent branch is **Morton + MDZ**, selected in **28/60** original mesh-field × ceiling cases. This is a plurality, not a universal best method. Repeated encodes are not additional votes. Dataset-specific choices matter: the aggregate does not replace either dataset's own result.

![Pipeline choice counts.](figures/selection-frequency.png)

![The most frequent recorded pipeline and decoder path.](figures/most-frequent-pipeline.png)

The shipped selector performs bounded searches of direct MDZ, lattice + MDZ, Morton + MDZ and Morton + lattice + MDZ. It freshly decodes and source-audits every potential winner before selecting the smallest accepted complete packet; exact byte bounds can stop already dominated private work. The diagram shows the branch returned after that search, not a classifier preselecting a codec before encoding. Its archive is the selected existing member packet; no selector wrapper is added. Morton ordering uses initial/first-visible XYZ and preserves every row through an exact permutation. The lattice branch serializes and decodes the fitted model before forming float32 corrections. MDZ's predictor, quantization and entropy coding belong to the unchanged pinned author core. The recorded branch is read from `selected_label` and checked against the accepted candidate ledger and stable tie rule, not guessed from separately timed component sizes.

These branches do not imply temporal sparsification or our discrete knot allocator. The [separate temporal-allocation evidence](../knot-allocation/README.md) and [negative LP follow-up](../minimax-proposals/README.md) retain their own scopes.

## The complete finite RD grid

- Meshes: `epsilon / D0 = 0.0001, 0.0002, 0.0005, 0.00075, 0.001`; twelve methods and six complete fields per dataset.
- GrowFields: absolute `epsilon = 0.125, 0.25, 0.5, 1, 2` source units; thirteen methods on the complete original bake.
- The main curves use plain complete archives. A separate GrowFields compact-envelope view applies the same lossless envelope to every accepted inner archive at every ceiling.

The campaign adds **353 new field × method × ceiling encode cases**: 144 cloth, 144 DeformingThings4D and 65 GrowFields. Together with 432 preserved mesh anchor cases, the finite grid has **785 plain records plus 65 compact transports**, yielding **250 aggregate RD points**. These are outer cases, not a count of nested numerical subtrials; compacting an accepted inner packet is not a new fit.

The x-axis is visible-sample-weighted `100 sqrt(sum n_i (RMS_i / D0_i)^2 / sum n_i)`. The y-axis is `8 sum complete_bytes_i / sum observed_XYZ_positions_i`. This is bits per observed **XYZ vector**, not per scalar. Absolute GrowFields RMS is also in the table. Mesh topology and GrowFields masks/labels count in their respective bytes; corpus byte totals are not pooled.

Every method retains all original observations, source dtype, exact clock and original identities. Source-dtype maximum Euclidean error is checked at every original observed time. Actual RMS differs across methods despite equal maximum-error ceilings. Curves preserve all accepted measured points, including dominated points and nonmonotone/self-crossing segments. Lines are straight visual guides in ceiling order; they are not fitted intermediate results or a continuous optimal RD frontier. A missing field prevents the aggregate point from receiving bytes, and the curve breaks at that ceiling. True-zero GrowFields lossless points remain at x=0; no artificial log-axis offset is used.

## GrowFields minima are not shipped-selector decisions

| Transport | Absolute epsilon | Measured catalogue minimum | Complete B | RMS units |
| --- | --- | --- | --- | --- |
| plain | 0.125 | Native temporal (greedy) | 214,116 | 0.066165 |
| plain | 0.25 | Native temporal (greedy) | 181,534 | 0.135304 |
| plain | 0.5 | HRTC | 141,180 | 0.249409 |
| plain | 1 | HRTC | 106,877 | 0.49007 |
| plain | 2 | HRTC | 81,310 | 0.953403 |
| compact | 0.125 | Native grouped motion | 185,849 | 0.066165 |
| compact | 0.25 | Native grouped motion | 157,607 | 0.135304 |
| compact | 0.5 | Native grouped motion | 129,747 | 0.266751 |
| compact | 1 | HRTC | 101,657 | 0.49007 |
| compact | 2 | HRTC | 77,130 | 0.953403 |

These are post-hoc minima across the measured thirteen-method catalogue at each ceiling, not a deployed thirteen-way selector and not votes in the mesh choice count. Tied byte counts use the fixed report catalogue order recorded in `summary.json`, rather than rotated execution order. Plain and compact minima are separate objectives. Compact decoding must recover the exact original inner bytes and bitwise-identical decoded fields, followed by a fresh original-source audit. Wrapper-only time is not whole encoding time. The shipped GrowFields browser bundle has its own format and is not relabeled as this native/author transport.

At the overlapping GrowFields half-unit ceiling, all 8 native packets reproduce the preserved archive hashes and error audits exactly. Authored codec packet sizes may vary between accepted independent encodes; the fresh five-point GrowFields cohort supplies all plotted GrowFields points. Its half-unit MDZ packet is not claimed to reproduce the historical MDZ byte count. The complete anchor comparison remains in `summary.json`.

## Cohorts, resources and reproduction

The three original mesh ceilings reuse the preserved matched-study first packet witnesses (three independently accepted encodes per case). The two added mesh ceilings and all five GrowFields ceilings are fresh one-encode RD measurements with three source-free timed decodes. The builder verifies source snapshots and unchanged applicable numerical modules, original input identities, method profiles and pinned author identities before combining geometry/bytes into a curve. Timing samples from the old three-encode cohort and new one-encode cohort are labeled separately in tables and hover details; their medians are not pooled into a new timing claim.

All original identities, masks, labels, clocks and topology remain in scope. New numerical work runs serially with one CPU and one numerical-library thread under per-process memory, workspace, phase, disk and study deadlines. Failed/partial cases are retained with null winning bytes. The original matched reports and accepted archives are unchanged; this report has its own input and source fingerprints.

The builder is metadata-only and runs no encoders or source-array loads. Extract the bundled new metadata into a fresh directory, then rebuild from the included source/runtime receipts:

```sh
python -m zipfile -e \
  docs/benchmarks/rd-three/evidence/new-source-metadata.zip \
  /path/to/rd-metadata
python scripts/build_rd_three_report.py \
  --baseline-metadata docs/benchmarks/rd-three/evidence/baseline-source-metadata.zip \
  --studies-dir /path/to/rd-metadata \
  --parity-proof docs/benchmarks/rd-three/evidence/source-parity.json \
  --output-dir /path/to/new-rd-report
```

Use a fresh output directory for independent regeneration. [Input provenance](source-manifest.json) records every report, protocol, snapshot and parity-proof hash. The [standalone HTML](report.html) contains the normalized point data and needs no network service, external JavaScript library or original trajectory file.

To repeat numerical measurements instead, retain the complete original arrays, prepared matched-study folders and pinned author executables/configuration, and run each corpus serially into a fresh study directory:

```sh
for corpus in growfields cloth dt4d; do
  python -m benchmarks.rd_sweep \
    --corpus "$corpus" \
    --reference-study "/path/to/original-matched/$corpus" \
    --methods /path/to/pinned-methods.json \
    --parity-receipt /path/to/source-parity.json \
    --runtime-parity-receipt /path/to/runtime-parity.json \
    --output-dir "/path/to/new-studies/$corpus"
done
```

The harness fixes the five-bound GrowFields grid and two added mesh bounds, one encode and three timed source-free decodes per case, with its approved CPU/RAM/disk/deadline limits. Reusing the historical mesh anchors requires the recorded numerical-source and runtime parity; changed numerical code/runtime needs a new explicit evidence cohort. [Validation scripts and receipts](../../development/validation/rd-three/README.md) retain the independent reviews. Encoded packet hashes and original paths are in the evidence; local packet witnesses stay in the study folders and are not copied into Git.

## References and interpretation

The five reference codecs retain their original attribution: MDZ, HRTC, SPERR, Mix-Piece and PFPL. The [MDZ composition attribution](../../demos/cloth/mdz-hybrids/attribution.md) distinguishes the unchanged authored numerical core from our Morton/lattice wrappers; the [matched benchmark contract](../matched-three-dataset/README.md) explains complete storage and original-observation guarantees. This report measures practical encoder choices on the declared finite grid; it does not claim universal SOTA or attribute temporal-knot savings to an MDZ-selected mesh branch.
