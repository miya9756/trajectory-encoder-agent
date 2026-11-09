# Benchmarks and storage evidence

These pages index saved measurements. The unified cloth study measures an explicit four-way mesh selector. Historical codec comparisons and pilot extrapolations retain their own scopes and do not establish performance of the generic streaming pilot selector.

## Three-dataset scorecard

The [fresh matched table](matched-three-dataset/README.md) covers GrowFields, cloth and DeformingThings4D with current-source complete bytes, verified encoding, isolated decoding and actual distortion. Five pinned author cores are measured on all three input scopes. Mesh rows retain all three original error ceilings; GrowFields retains its absolute 0.5-unit ceiling, births and labels. The [temporal contribution audit](../research/temporal-contribution-audit.md) separates component ablations and related work from codec rankings. The [previous scorecard](cross-dataset/README.md) retains its historical timing cohorts and evidence gaps as originally recorded. [Reference coverage and surface-RD scope](cross-dataset/reference-coverage.md) keeps modern surface-RD methods separate from original-trajectory guarantees.

## Knot allocation: controlled small-window comparison

The separate [knot-allocation study](knot-allocation/README.md) compares seven same-grammar native policies with two pinned SPOP/SplineOP author profiles on the historical six cloth windows (8 tracks × 64 frames). It reports complete bytes, actual error, parameter counts and source-free timing, with a mathematical report explaining distinct objectives and scoped DP optimality. These small development-known windows do not replace the complete-field scorecard.

The [matched minimax-proposal follow-up](minimax-proposals/README.md) measures ordinary LS DP, LP scan and guided LP on those identical windows and bounds. All 54 cases pass; LP scan saves only 10/5/3 complete bytes across the three ceilings, while guided saves none at substantially greater encoding cost. Ordinary DP remains recommended for these small windows; the bounded refinement recipe is explicit and excluded from default portfolios.

## Five-point rate-distortion and pipeline choices

The [three-dataset RD report](rd-three/README.md) covers a complete five-tolerance grid for every common method: twelve mesh policies on six complete fields per corpus and thirteen GrowFields candidates on the complete bake. Curves use actual observation-weighted RMS and complete bits per observed XYZ position. Recorded shipped mesh choices are counted once per field/bound; GrowFields catalogue minima and its optional same-envelope comparison remain separate. The report preserves the historical three mesh anchors and their timing cohort, adding two matched mesh tolerances and five fresh GrowFields points.

## Shared knots on subject-disjoint fields

The [shared temporal-knot experiment](shared-temporal-knots/README.md) compares independent greedy/DP, shared additive DP, bounded packet-byte reranking, direct MDZ and the live shipped MDZ selector on four previously unused DT4D subjects. Each field retains every original frame, vertex and face at three matched hard-error ceilings. The four temporal controls share quantization, original-row groups and outer framing; actual errors and complete encoding/decoding costs accompany archive sizes. The [method note](../research/shared-temporal-knots.md) scopes the finite additive guarantee and entropy heuristic. These experimental policies remain outside existing default portfolios.

## GrowFields: measured complete bake

The [GrowFields study](../demos/growfields/README.md) measures eight native candidates and six browser-exportable candidates on the same 2,981-track, 97-time bake. The selected browser trajectory bundle is **177,001 bytes**, **21.31× smaller** than 3,771,741 bytes of dense playback records, under a 0.5 source-unit error budget and full coverage. Native-only storage has a different winning candidate. The study page explains accounting, provenance and the original-sample error bound.

## Cloth: author-core baselines and predictor compositions

The fixed-topology cloth experiments retain all original vertices and all 240 frames on three calibration clips and six disjoint evaluation clips. The follow-ups reuse those six already-seen evaluation cases. They compare complete geometry archives at maximum Euclidean errors equal to 0.01%, 0.05% and 0.1% of each clip's initial-frame bounding-box diagonal; no metre or millimetre calibration is assumed.

| Saved study | What it measures |
| --- | --- |
| [Unified size, error and speed](../demos/cloth/unified/README.md) | Twelve methods, three bounds and three repetitions on the same six clips; complete verified encoder latency, isolated decoding and a live four-way selector |
| [Performance follow-up](../demos/cloth/performance/README.md) | Same 216 cases after execution improvements, plus an 18-case cache-off ablation; exact packet/decoded comparisons and unchanged reference controls |
| [Native cloth workflow](../demos/cloth/results/README.md) | Eleven proposed native policies; ten eligible after calibration |
| [MDZ, HRTC and HPEZ](../demos/cloth/trajectory-baselines/README.md) | Pinned author algorithms, self-contained transport and complete-byte comparisons |
| [Shared predictors and vertex ordering](../demos/cloth/mdz-hybrids/README.md) | Four predictor profiles and two ordering profiles, chosen only on calibration; preserves the initial memory failures |
| [Joint Morton + lattice experiment](../demos/cloth/morton-lattice/README.md) | One fixed composition, expanded portfolio, actual-RMS RD points and temporal control-count analysis |
| [Further author codecs and discrete allocation](../demos/cloth/round2/README.md) | PFPL, SPERR, Mix-Piece; same-grammar uniform/greedy/DP fitting; bounded selector replay and bbsolver budget evidence |

In the original unified measurement, the middle 0.05% bound gives **3,347,677 bytes (19.02× raw compression)** for the measured selector, versus **4,399,695 bytes** for direct MDZ. Verified selection/encoding takes **47.72 s**, compared with **7.71 s** for direct MDZ; isolated decoding takes **0.66 s** and **0.49 s**, respectively. These are sums of six per-clip medians. The report includes the actual RMS errors and observed timing ranges.

The [performance follow-up](../demos/cloth/performance/README.md) reduces the selector's verified encoding time to **21.14 s (2.26× faster)** on those same clips and bounds, with **0.67 s** isolated decoding and identical archive bytes/decoded geometry in all 216 before/after cases. The joint MDZ composition changes from **17.58 s to 8.56 s**; native greedy encoding changes from **28.78 s to 26.85 s**. These local same-host timings use an earlier saved baseline; the report separates unchanged controls, repetition ranges and the shared-work ablation.

The fixed Morton + lattice + MDZ composition stores **3,497,742 bytes**, using **17.58 s** verified encoding and **0.77 s** decoding. Selection saves another **4.29%** of storage over that fixed branch and costs **2.71×** its verified encoding time. The complete study retains 216 cases and both bounded execution segments; no failed codec case was retried.

The historical Morton + lattice report retains its original **3,377,687-byte (18.85×)** portfolio measurement and its comparison with the previous portfolio. Temporal sparsification stores about 79% fewer polynomial control vectors than dense positions in that diagnostic; this does not isolate its effect on final bytes. Equal maximum-error ceilings do not establish matched-RMS dominance. The whole-field temporal candidate uses greedy allocation; discrete-DP evidence remains in the small controlled allocation windows.

These are bounded whole-mesh experiments with an optional external MDZ decoder, separate from the generic streaming selector and its profiles. Native point policies use 128-track packets; the MDZ compositions see whole fields. Source snapshots, exact evidence, all decoder-dependent costs, citations and resource limits are retained in the linked reports. No general codec ranking or million-trajectory scaling is established by these clips.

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
