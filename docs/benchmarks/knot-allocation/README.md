# Knot allocation: native policies and SPOP / SplineOP

This study separates the allocation contribution from the broader encoder selector. Knot allocation is inside the temporal codecs; spatial-only codecs do not need it. Whole-field defaults use greedy temporal allocation. Exact admitted-arc DP is an explicit option and a small-window diagnostic, not the algorithm behind every existing shipped result.

Read the [mathematical report](report.pdf) ([LaTeX source](report.tex)) and the [theoretical comparison](../../research/knot-allocation-comparison.md). The figure below and [full middle-bound table](table.md) are generated from saved evidence.

![Matched allocation results, actual RMS and stored parameter counts.](allocation-results.png)

<!-- results:start -->
All **162/162** policy cases pass original-sample hard-error and coverage audits. At the middle ceiling (`epsilon = 0.0005 × D0`), mixed DP uses **10,301 B**, versus **10,651 B** for mixed greedy (**3.29% fewer**) and **12,155 B** for mixed uniform (**15.25% fewer**). Across all three ceilings, the DP-versus-greedy byte saving is 2.93-3.29%. Each number sums six complete small-window packets.

| Policy | Pass | Complete B | Pieces | XYZ vectors | Verified E (s) | Decode D (s) | RMS / D0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform linear | 6/6 | 15,544 | 1,582 | 1,375 | 0.031 | 0.0041 | 0.000118 |
| Greedy linear | 6/6 | 12,558 | 764 | 810 | 0.012 | 0.0040 | 0.000212 |
| DP linear | 6/6 | 12,570 | 762 | 806 | 0.016 | 0.0038 | 0.000215 |
| Uniform mixed | 6/6 | 12,155 | 488 | 820 | 0.036 | 0.0037 | 0.000158 |
| Greedy mixed | 6/6 | 10,651 | 205 | 579 | 0.014 | 0.0037 | 0.000211 |
| DP mixed | 6/6 | 10,301 | 227 | 510 | 0.046 | 0.0036 | 0.000225 |
| DP count-first | 6/6 | 10,378 | 205 | 534 | 0.043 | 0.0037 | 0.000219 |
| SplineOP observed | 6/6 | 20,726 | 1,414 | 1,510 | 6.149 | 0.0176 | 7.71e-05 |
| SplineOP jitter5 | 6/6 | 20,994 | 1,341 | 1,437 | 10.669 | 0.0167 | 9.53e-05 |

At this ceiling DP uses **227 pieces / 510 control vectors**, versus greedy's **205 / 579**. More pieces can still mean fewer bytes when degrees differ. DP linear is slightly larger after entropy coding than greedy linear, despite a no-larger additive objective.

SplineOP attains lower actual RMS here; its larger packets are not evidence of inferior same-family knot allocation. Its C1 quadratic model, float64 parameters and finite penalized-SSE catalogue differ from ours. Timings describe the present adapters (see below). E sums six verified searches; D sums six three-replay medians. RMS / D0 is the root-mean-square of six normalized per-window RMS values.

The complete study took **109.62 s** and recorded **325.04 MiB** peak individual-process RSS. All 1,728 author track/beta fits and 216 global-beta operating points are retained; 63 global-beta points fail the requested hard ceiling and cannot win the table.
<!-- results:end -->

These are six **development-known cloth windows**, each with eight original hash-selected trajectories and 64 consecutive original frames. The windows and three error ceilings are reused unchanged from the [earlier pilot](../../demos/cloth/round2/README.md). Every original float32 position remains in reconstruction and audit scope, with exact float64 timestamps, original uint32 track IDs and full observation coverage. This is not a whole-field storage result or a new holdout evaluation. Complete packets include all model data and decoding information.

The native uniform/greedy/DP policies share one unchanged quantized proposal grammar. This is the clean allocation ablation. The SplineOP comparison additionally changes continuity, fitting objective and coefficient storage: it uses C1 quadratic splines, penalized half-open SSE and float64 parameters, while native pieces are C0, degree 0-3 and quantized. Equal maximum-error ceilings do not mean matched RMS. Neither curve family is universally preferable, and piece counts alone do not measure bytes.

![Analytical allocation benefit and an admitted-proposal limitation.](allocation-examples.png)

## Authored comparator and correctness checks

Primary sources are [SPOP, EUSIPCO 2025](https://eurasip.org/Proceedings/Eusipco/Eusipco2025/pdfs/0002687.pdf) and the [SplineOP author repository](https://github.com/nicolascecchi/SplineOP). The paper derives a functional-state DP and a practical approximation. The inspected implementation supports joint XYZ states, including a penalized extension. We use that genuine joint extension, not independent scalar fits or a new implementation advertised as author code.

Before any real-data fitting, latest author commit `197b5fbe` failed 116/144 direct half-open segment-SSE probes because of prefix-sum indexing. Untouched earlier commit `45f91dec5b2b98e16b2c2974a45fac7365d7a0e6` passes all 144; it is the ranked pin. The latest-source diagnostic is **not** evidence that the SPOP algorithm fails. No numerical-core patch is used. [Probe/build evidence](evidence/author-integrity.json.gz) and the [transport/build guide](../../../benchmarks/author_drivers/splineop/README.md) preserve the distinction.

Two predeclared profiles use one observed state or five perturbed states, seed 1, speed-estimation window lengths `(3,8,16,32,64)` and six `beta / epsilon²` values `(0,.01,.1,1,10,100)`. Each profile makes 48 joint-XYZ author solves per case. Fits are hard-error filtered after source-dtype reconstruction. The wrapper compares the per-track additive-record mixture and six global-beta packets; this is a finite catalogue, not an entropy-global or constrained-count optimum. All tested beta paths, including hard-error-ineligible ones, remain in [the complete evidence](evidence/report.json.gz).

## Timing and bounded execution

Verified encoding times include the public search, packet formation and a fresh common decode/source audit. There is one encoding measurement per policy/case. Separate source-free decoder workers run one warmup plus three timed replays for every accepted packet; originals are loaded only after all timers end. Packet and reconstructed-output hashes must match encoding witnesses before a row can pass.

The native synthetic JIT warmup is excluded from per-policy latency but charged to group resources. The author adapter has no excluded synthetic warmup and launches a new process for each track/beta, repeating candidate construction. Its measured latency describes this adapter's complete bounded search, not intrinsic author-algorithm speed. `author_solve_seconds`, child-process time and group resources remain separate diagnostics. Seven native policies share a group; two author profiles share another; group CPU/RSS must not be assigned to one policy.

One CPU and one numerical-library thread are used. Limits: 64 MiB declared work, 768 MiB address space for each worker and serial author child, 384 MiB controller, 90 CPU/wall seconds per group, 900 seconds for the study and 1 GiB study disk. Conservative concurrent address-space ceiling is 1,920 MiB. Failed or abnormal groups cannot contribute winning bytes; partial progress is retained as diagnostics. Actual resources are in the evidence, rather than inferred from declared caps.

## Reproduce without refitting

The [builder](../../../scripts/build_knot_comparison_report.py) reads bounded JSON metadata, validates the complete study contract and recomputes tables and scientific figures. It loads no trajectory arrays and invokes no encoders:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/build_knot_comparison_report.py \
  --report docs/benchmarks/knot-allocation/evidence/report.json.gz \
  --output-dir docs/benchmarks/knot-allocation
cd docs/benchmarks/knot-allocation
pdflatex -interaction=nonstopmode -halt-on-error report.tex
```

For new measurements, build the pinned external author source using the linked guide, create a manifest matching the preserved receipt schema, and run from an isolated measurement copy:

```sh
python -m benchmarks.knot_comparison \
  --pilot-recipe docs/demos/cloth/round2/protocol/knot-pilot.json \
  --author-manifest /path/to/author-manifest.json --output-dir /fresh/study
```

The harness validates original prepared-file and selected-array hashes, author sources/binary, the measured transport, the fixed profile catalogue and its own source snapshot. Original datasets, external builds and accepted packets stay outside Git; [measured-source.zip](evidence/measured-source.zip), protocol, full results and build/probe receipts are preserved. Existing reports and archives are unchanged.

The useful next research direction is a better **hard-error coefficient proposal/oracle**: the included example proves that least-squares rejection can miss a feasible quantized quadratic. A separate [bounded coordinate-minimax LP pilot](../../../trajectory_codec/temporal_lp.py) already augments LS proposals; it quantizes and independently audits them, but does not certify complete Euclidean coefficient feasibility. This round deliberately keeps that fitting change outside the unchanged-grammar allocation ablation. Advancing beyond the pilot while keeping a bounded, explicit state graph is more substantive than describing the existing shortest-path recurrence as new. See the theory note for established free-knot and minimum-link prior art and the precise scope of our present guarantee.
