# Unified size, encoding and decoding benchmark

![Measured rate–distortion, verified encoding, isolated decoding, selection cost and memory](figures/unified.png)

This study measures complete archives and the time to produce an independently accepted result. It then decodes each stored archive in a separate process. Every original float32 vertex and all 240 frames are retained, with exact float64 clocks and lossless static connectivity.

The report contains **216/216 passing method/clip/bound jobs**, each with **3 timed encoding and decoding repetitions**. The clips are the same already-seen development corpus. Historical calibration choices are frozen; these measurements establish neither unseen-data performance nor a general codec ranking.

[Self-contained HTML](report.html) · [machine-readable summary](summary.json) · [raw frozen evidence](evidence/manifest.json) · [reproduction and timing contract](reproduce.md)

Measured host: **Intel(R) Core(TM) i9-14900K**; Python 3.11.5. Numerical work uses one CPU and one library thread, serial jobs, a 256 MiB declared workspace, 768 MiB worker address-space cap and 768 MiB author-child cap. The complete dependency versions, inherited affinity and process/deadline/disk ceilings are frozen in the protocol.

This record combines **2 separately bounded execution segments** with **2642.4 seconds** of summed coordinator elapsed time. It is not a single 45-minute run. A separately recorded metadata-only continuation executes pending cases/phases using the same frozen numerical source, methods, data, bounds and per-phase caps. Original segment reports remain unchanged; completed failed cases are not retried.

The per-method process tables cover their retained case phases. The separate execution_costs record in summary.json accounts for all segment attempts, including unmerged/orphan phases and unknown resource totals. Missing measurements are not assigned zero cost.

## Middle maximum-error budget

`epsilon = 0.0005 × D0`, where `D0` is the complete initial-frame mesh bounding-box diagonal. All methods use original world units. Scalar references receive a conservative per-coordinate allowance; the final source-dtype Euclidean position audit determines acceptance. The same error ceiling permits different actual RMS errors, which are reported separately.

| Method | Complete MB | Raw/archive | RMS / D0 (%) | max / ε | Verified encode s | Decode s | Pass / clips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HRTC | 5.637 | 11.29× | 0.02066 | 0.921 | 7.741 [7.707, 7.820] | 0.811 [0.806, 0.826] | 6/6 |
| MDZ | 4.400 | 14.47× | 0.02860 | 0.997 | 7.713 [7.651, 7.788] | 0.492 [0.475, 0.512] | 6/6 |
| Morton + lattice + MDZ | 3.498 | 18.20× | 0.02849 | 0.996 | 17.582 [17.394, 18.362] | 0.768 [0.765, 0.770] | 6/6 |
| Lattice + MDZ | 3.750 | 16.98× | 0.02849 | 0.995 | 12.182 [12.085, 12.961] | 0.699 [0.676, 0.737] | 6/6 |
| Morton + MDZ | 3.714 | 17.14× | 0.02863 | 0.997 | 12.365 [12.319, 12.483] | 0.541 [0.535, 0.550] | 6/6 |
| Mix-Piece | 8.766 | 7.26× | 0.02743 | 1.000 | 34.758 [34.368, 35.266] | 8.561 [8.299, 8.739] | 6/6 |
| Native temporal, legacy packing | 5.420 | 11.75× | 0.02265 | 1.000 | 28.782 [28.755, 30.678] | 0.692 [0.690, 0.706] | 6/6 |
| Native temporal, bit planes | 4.401 | 14.47× | 0.02265 | 1.000 | 30.213 [30.118, 32.061] | 1.208 [1.204, 1.220] | 6/6 |
| PFPL | 6.325 | 10.07× | 0.02880 | 0.996 | 5.041 [4.990, 5.180] | 0.333 [0.327, 0.363] | 6/6 |
| Measured four-way MDZ selector | 3.348 | 19.02× | 0.02852 | 0.996 | 47.718 [47.592, 48.613] | 0.660 [0.654, 0.715] | 6/6 |
| SPERR | 7.061 | 9.02× | 0.01532 | 0.965 | 8.868 [8.806, 8.924] | 1.466 [1.452, 1.505] | 6/6 |
| Morton + lattice + SPERR | 6.276 | 10.15× | 0.01531 | 0.979 | 14.481 [14.384, 15.232] | 1.573 [1.565, 1.590] | 6/6 |

Times are **sums of the six per-clip medians**. Brackets sum the per-clip minima and maxima. They describe local timing variation and are not confidence intervals. A dash means a complete comparison is unavailable; failed and missing jobs receive no winning storage or throughput value.

Storage and measured distortion use the **first encoding repetition** of every case, retained before later repetitions. This avoids choosing the smallest of repeated outputs. Packet-size/hash variation is recorded in summary.json; valid nondeterministic packets are not classified as codec failures.

At the middle error ceiling, the **live selector saves 23.91% versus direct MDZ**, using **6.19× verified encoding time**. Its isolated decode is **0.660 s**, compared with **0.492 s** for direct MDZ. Relative to the fixed Morton–lattice–MDZ composition, selection saves another **4.29%** while requiring **2.71×** verified encoding time; isolated decoding changes from **0.768 s to 0.660 s**. These are same-ceiling storage/latency comparisons; actual RMS is shown in the table.

## How to read the timings

**Verified encoding** encloses the complete public encoder call and a common fresh decode/source audit. It includes representation fitting, quantization, packing, internal candidate search, mandatory nested verification, and the common acceptance check. No winner-only timer substitutes for selector latency. Existing internal validations remain charged because they are part of the APIs being measured.

Every encoder worker invokes the same tiny native-codec warmup in a dedicated helper process before timing. This is artificial benchmark preconditioning, not a production requirement for the author codecs. The timing comparison therefore describes warmed accepted-output throughput; it does not measure first-use application latency.

**Isolated decoding** uses a different worker from encoding. It loads the stored packet and decoder dependencies, performs one declared untimed complete decode, and measures three complete decodes. It does not load the original source arrays before the timed phase. Subsequent source validation is outside the decoder timer. File input, interpreter/library imports and the declared warmup are excluded from these steady-state phase times and remain visible in process costs. This is not random-access playback latency or a cold-start measurement.

These are **desktop CPU native-archive measurements**. Optional MDZ/HRTC/PFPL/SPERR/Mix-Piece decoders require their pinned external executables or runtime dependencies. Installed decoder software is outside per-archive storage, with its identity preserved in the evidence. Browser-portable transport, download bytes, WebGL frame rate and stored-spline playback are separate measurements; full-array CPU decoding does not establish browser playback performance.

| Method | Encode M vertex-frames/s | Decode M vertex-frames/s | Peak individual RSS MiB |
| --- | ---: | ---: | ---: |
| HRTC | 0.680 | 6.487 | 191.1 |
| MDZ | 0.682 | 10.696 | 191.1 |
| Morton + lattice + MDZ | 0.299 | 6.856 | 288.0 |
| Lattice + MDZ | 0.432 | 7.532 | 273.0 |
| Morton + MDZ | 0.426 | 9.729 | 192.2 |
| Mix-Piece | 0.151 | 0.615 | 191.1 |
| Native temporal, legacy packing | 0.183 | 7.609 | 300.6 |
| Native temporal, bit planes | 0.174 | 4.358 | 298.1 |
| PFPL | 1.044 | 15.807 | 191.1 |
| Measured four-way MDZ selector | 0.110 | 7.970 | 281.5 |
| SPERR | 0.593 | 3.590 | 191.1 |
| Morton + lattice + SPERR | 0.363 | 3.346 | 275.4 |

RSS is the largest observed individual-process peak across encoder/decoder workers. It is not the simultaneous sum of coordinator, worker and author subprocess memory; the frozen protocol records those separate hard ceilings. Encoder-phase peaks also include the artificial warmup helper, so these are complete benchmark-phase peaks, not isolated codec-RAM rankings. Throughput counts original vertex–frame XYZ vectors, not scalar coordinates.

| Method | Worker CPU s, all repetitions | Worker process wall s | Encode import/setup s | Common encode warmup s | Decode import/setup s | Decoder warmup s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HRTC | 29.306 | 32.452 | 0.248 | 3.104 | 0.249 | 0.855 |
| MDZ | 28.089 | 30.965 | 0.246 | 3.106 | 0.247 | 0.503 |
| Morton + lattice + MDZ | 59.559 | 63.625 | 0.286 | 3.104 | 0.287 | 1.572 |
| Lattice + MDZ | 44.517 | 47.213 | 0.271 | 3.151 | 0.273 | 1.450 |
| Morton + MDZ | 41.810 | 45.166 | 0.254 | 3.107 | 0.258 | 0.576 |
| Mix-Piece | 135.874 | 144.420 | 0.247 | 3.106 | 0.248 | 8.567 |
| Native temporal, legacy packing | 98.286 | 99.789 | 0.259 | 3.107 | 0.263 | 2.565 |
| Native temporal, bit planes | 104.470 | 105.896 | 0.259 | 3.105 | 0.261 | 3.050 |
| PFPL | 21.023 | 22.576 | 0.247 | 3.105 | 0.249 | 0.351 |
| Measured four-way MDZ selector | 144.956 | 153.439 | 0.252 | 3.105 | 0.253 | 1.219 |
| SPERR | 32.416 | 38.352 | 0.248 | 3.157 | 0.247 | 1.493 |
| Morton + lattice + SPERR | 51.067 | 57.565 | 0.273 | 3.101 | 0.272 | 2.369 |

Worker CPU and process-wall totals charge both phases, every timed repetition and the untimed work. The import/setup entries begin after the worker has entered its preflight, so they do not account for every interpreter-startup instruction. Common warmup and decoder warmup are measured separately; these setup values must not be added to one median and labeled cold application latency.

## Selection and the finite catalogue

The measured four-way selector actually runs direct MDZ, lattice + MDZ, Morton + MDZ and their joint composition under one complete call. All attempts, failures and audits are charged. It retains the smallest passing packet with no extra portfolio wrapper. Optional author dependencies are required. This explicit mesh experiment is separate from the generic streaming trajectory profiles.

| Quantity at the middle bound | Value |
| --- | ---: |
| Measured selector archive MB | 3.348 |
| Per-case four-branch storage envelope MB | 3.348 |
| Best single fixed branch pooled MB | 3.498 |

All timed selector repetitions at this bound record **72 internal candidate attempts** across the six clips. First-repetition selected labels and every candidate count remain in summary.json.

The envelope is a descriptive lower envelope of separately measured packets. It has no independent encoding-time advantage: discovering it requires paying for the attempted branches. The best fixed branch above is selected retrospectively on these evaluation clips, so it is a descriptive comparator, not a deployment policy learned on fresh data.

## What occupies the joint archive?

This table sums **all six first retained packets** of fixed Morton + lattice + MDZ. The packed model uses `metrics.inner_metrics.model_bytes`; correction streams use `metrics.inner_metrics.author_stream_bytes`. The remainder is complete archive bytes minus those two components. These are serialized storage counts, not raw coefficients or timing attribution.

| Maximum error / D0 | Complete MB | Packed model MB (%) | MDZ correction streams MB (%) | Remaining MB (%) |
| --- | ---: | ---: | ---: | ---: |
| 0.01% | 5.909 | 0.353 (5.98%) | 5.237 (88.64%) | 0.318 (5.39%) |
| 0.05% | 3.498 | 0.353 (10.10%) | 2.826 (80.80%) | 0.318 (9.10%) |
| 0.10% | 2.751 | 0.353 (12.84%) | 2.079 (75.59%) | 0.318 (11.57%) |

At the middle bound, **353,159 B (10.10%)** stores the model, **2,826,304 B (80.80%)** stores authored MDZ corrections, and **318,279 B (9.10%)** remains for topology, clocks, permutation, headers and nested framing. This pooled result must not be replaced by the share from a single clip.

Shrinking only the model while holding every correction and other byte fixed has a **10.10% storage-reduction ceiling**, even in the impossible limiting case of a free model. Joint model/correction changes can alter the much larger correction payload. That supports investigating joint allocation, but this accounting does not show that a new joint optimizer is effective or novel.

## All three budgets

### Maximum error / D0 = 0.01%

| Method | Complete MB | Raw/archive | RMS / D0 (%) | max / ε | Verified encode s | Decode s | Pass / clips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HRTC | 9.351 | 6.81× | 0.00396 | 0.932 | 9.031 [8.977, 9.128] | 0.956 [0.953, 0.968] | 6/6 |
| MDZ | 7.597 | 8.38× | 0.00571 | 0.996 | 7.892 [7.862, 7.985] | 0.496 [0.495, 0.501] | 6/6 |
| Morton + lattice + MDZ | 5.909 | 10.78× | 0.00570 | 0.995 | 18.070 [17.960, 18.843] | 0.829 [0.824, 0.837] | 6/6 |
| Lattice + MDZ | 6.473 | 9.84× | 0.00570 | 0.996 | 12.456 [12.368, 13.202] | 0.711 [0.706, 0.749] | 6/6 |
| Morton + MDZ | 6.350 | 10.03× | 0.00573 | 0.995 | 12.704 [12.627, 12.801] | 0.544 [0.538, 0.547] | 6/6 |
| Mix-Piece | 14.271 | 4.46× | 0.00590 | 1.000 | 41.830 [41.257, 42.267] | 9.685 [9.445, 9.921] | 6/6 |
| Native temporal, legacy packing | 8.918 | 7.14× | 0.00445 | 1.000 | 41.059 [40.866, 45.111] | 0.995 [0.993, 1.009] | 6/6 |
| Native temporal, bit planes | 7.126 | 8.94× | 0.00445 | 1.000 | 42.474 [42.407, 44.431] | 1.427 [1.423, 1.491] | 6/6 |
| PFPL | 9.386 | 6.78× | 0.00578 | 0.997 | 5.288 [5.212, 5.514] | 0.364 [0.354, 0.381] | 6/6 |
| Measured four-way MDZ selector | 5.680 | 11.21× | 0.00570 | 0.996 | 49.234 [49.056, 49.954] | 0.794 [0.772, 0.803] | 6/6 |
| SPERR | 9.788 | 6.51× | 0.00330 | 0.965 | 9.505 [9.460, 9.684] | 1.506 [1.504, 1.627] | 6/6 |
| Morton + lattice + SPERR | 8.918 | 7.14× | 0.00329 | 0.973 | 15.721 [15.655, 16.527] | 1.717 [1.710, 1.722] | 6/6 |

### Maximum error / D0 = 0.05%

| Method | Complete MB | Raw/archive | RMS / D0 (%) | max / ε | Verified encode s | Decode s | Pass / clips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HRTC | 5.637 | 11.29× | 0.02066 | 0.921 | 7.741 [7.707, 7.820] | 0.811 [0.806, 0.826] | 6/6 |
| MDZ | 4.400 | 14.47× | 0.02860 | 0.997 | 7.713 [7.651, 7.788] | 0.492 [0.475, 0.512] | 6/6 |
| Morton + lattice + MDZ | 3.498 | 18.20× | 0.02849 | 0.996 | 17.582 [17.394, 18.362] | 0.768 [0.765, 0.770] | 6/6 |
| Lattice + MDZ | 3.750 | 16.98× | 0.02849 | 0.995 | 12.182 [12.085, 12.961] | 0.699 [0.676, 0.737] | 6/6 |
| Morton + MDZ | 3.714 | 17.14× | 0.02863 | 0.997 | 12.365 [12.319, 12.483] | 0.541 [0.535, 0.550] | 6/6 |
| Mix-Piece | 8.766 | 7.26× | 0.02743 | 1.000 | 34.758 [34.368, 35.266] | 8.561 [8.299, 8.739] | 6/6 |
| Native temporal, legacy packing | 5.420 | 11.75× | 0.02265 | 1.000 | 28.782 [28.755, 30.678] | 0.692 [0.690, 0.706] | 6/6 |
| Native temporal, bit planes | 4.401 | 14.47× | 0.02265 | 1.000 | 30.213 [30.118, 32.061] | 1.208 [1.204, 1.220] | 6/6 |
| PFPL | 6.325 | 10.07× | 0.02880 | 0.996 | 5.041 [4.990, 5.180] | 0.333 [0.327, 0.363] | 6/6 |
| Measured four-way MDZ selector | 3.348 | 19.02× | 0.02852 | 0.996 | 47.718 [47.592, 48.613] | 0.660 [0.654, 0.715] | 6/6 |
| SPERR | 7.061 | 9.02× | 0.01532 | 0.965 | 8.868 [8.806, 8.924] | 1.466 [1.452, 1.505] | 6/6 |
| Morton + lattice + SPERR | 6.276 | 10.15× | 0.01531 | 0.979 | 14.481 [14.384, 15.232] | 1.573 [1.565, 1.590] | 6/6 |

### Maximum error / D0 = 0.10%

| Method | Complete MB | Raw/archive | RMS / D0 (%) | max / ε | Verified encode s | Decode s | Pass / clips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HRTC | 4.350 | 14.64× | 0.04163 | 0.939 | 6.747 [6.716, 6.838] | 0.588 [0.549, 0.604] | 6/6 |
| MDZ | 3.357 | 18.97× | 0.05712 | 0.998 | 7.685 [7.637, 7.769] | 0.475 [0.470, 0.479] | 6/6 |
| Morton + lattice + MDZ | 2.751 | 23.15× | 0.05695 | 0.996 | 17.431 [17.302, 18.287] | 0.754 [0.735, 0.791] | 6/6 |
| Lattice + MDZ | 2.870 | 22.19× | 0.05695 | 0.995 | 12.065 [11.983, 12.850] | 0.664 [0.660, 0.674] | 6/6 |
| Morton + MDZ | 2.843 | 22.40× | 0.05715 | 0.996 | 12.310 [12.272, 12.419] | 0.523 [0.519, 0.531] | 6/6 |
| Mix-Piece | 6.684 | 9.53× | 0.05370 | 1.000 | 32.171 [31.897, 32.564] | 8.173 [8.133, 8.204] | 6/6 |
| Native temporal, legacy packing | 4.253 | 14.97× | 0.04472 | 1.000 | 24.141 [24.080, 26.110] | 0.671 [0.665, 0.685] | 6/6 |
| Native temporal, bit planes | 3.485 | 18.27× | 0.04472 | 1.000 | 25.394 [25.301, 27.258] | 1.120 [1.115, 1.134] | 6/6 |
| PFPL | 5.267 | 12.09× | 0.05790 | 0.996 | 5.003 [4.964, 5.083] | 0.321 [0.305, 0.346] | 6/6 |
| Measured four-way MDZ selector | 2.612 | 24.38× | 0.05701 | 0.995 | 47.335 [47.238, 48.323] | 0.638 [0.635, 0.685] | 6/6 |
| SPERR | 6.029 | 10.56× | 0.02938 | 0.953 | 8.147 [8.073, 8.273] | 1.268 [1.258, 1.310] | 6/6 |
| Morton + lattice + SPERR | 5.279 | 12.06× | 0.02962 | 0.951 | 14.334 [14.059, 15.056] | 1.595 [1.548, 1.603] | 6/6 |

## What this establishes

Complete-byte savings, measured error, accepted-output latency and isolated decoding are independent axes. A component can help storage while increasing work. A selector should expose that tradeoff rather than present the smallest packet as the fastest codec. The Pareto sets in summary.json are descriptive frontiers among these measured points, with no equal-distortion interpolation or uncertainty claim.

The current whole-field native temporal branch uses greedy allocation. Its performance does not establish a whole-field benefit from discrete DP. The separate [controlled allocation study](../round2/README.md) and [bounded packet reranker](../components/README.md) retain their eight-track, 64-frame scope. Additive shortest-path optimality applies to the admitted finite quantized candidate graph; it does not imply minimum final entropy-coded bytes or a continuously optimal spline.

The engineering contribution is a bounded implementation with explicit observation/storage semantics, source-free decoding, independent acceptance audits, reproducible measurements and composable predictors. Author algorithms remain attributed to their original publications; AI-assisted development is provenance, not evidence of numerical novelty.

## Where another improvement round should focus

A useful next round should target measured overhead or a representation limitation. Faster packed-control decoding is a separate task from better temporal allocation. Predictor fitting and serialized model cost are separate from the correction codec. Selection overhead is a separate task from winning packet size. The comparisons in summary.json report these changes independently instead of attributing every gain to the portfolio as a whole.

One specific speed follow-up is to scan candidate endpoints in descending order in the native greedy allocator and stop at the first feasible endpoint. The current ascending scan keeps the farthest feasible endpoint. With the same degree ordering and independent arc fit, the reversed scan makes the same choice without assuming feasibility is monotone. By induction it should preserve every endpoint, degree and stored control. Its queries are a subset of the current scan, while static resource upper bounds can remain unchanged. This is a source-level equivalence argument, not a measured speedup or a new DP algorithm. The next isolated test should compare exact packet bytes and three repeated timings on the same six clips and three bounds after this frozen study.

The other direct tests are: cache/reuse shared work across selector branches while preserving exact candidate contracts; separate mandatory position/identity acceptance from optional descriptive normal diagnostics; audit the native temporal encoder/decoder bottlenecks; and run a full-field, same-grammar allocation ablation before increasing DP search. A possible research direction is jointly allocating temporal representation and spatial predictor/correction budgets, but these measurements do not establish novelty or effectiveness of that unimplemented direction.

A matching future knot-allocation baseline is the [2025 SPOP paper](https://eurasip.org/Proceedings/Eusipco/Eusipco2025/pdfs/0002687.pdf) and the authors’ [SplineOP implementation](https://github.com/nicolascecchi/splineop). It studies fixed-segment-count, L2 fitting with C1 quadratic pieces and a dynamic program over discretized knot values/initial velocity. Its objective and representation differ from our maximum Euclidean error, quantized mixed-degree byte objective, so a shared-constraint comparison needs an explicit adapter. It is not an added engine or measured result in this frozen benchmark.

## Observed runtime interaction

Before the final source snapshot was frozen, a harness smoke test initialized native parallel warmup and then invoked author subprocesses in the same Python worker. It produced valid producer results but hung during C-level interpreter shutdown until the fixed supervisor deadline. Faulthandler had no Python frame at that point. The supplementary diagnostic also hit the address-space cap while creating an extra diagnostic thread, which limits causal interpretation. The observed Numba threading layer was TBB with one configured thread; the exact underlying library cause is not established. Those outcomes are retained as harness diagnostics, not counted as authored numerical-accuracy failures or substituted into this study.

Moving common warmup into a dedicated bounded helper resolved the observed smoke failure. Passing cases in this report also require normal supervisor exits. The live benchmark uses no native witness. The optional `native_witness` path in the MDZ portfolio decodes native data before author calls and could exercise a different mixed-runtime path; this four-way benchmark does not certify that optional five-way path or arbitrary in-process mixtures. Future mixtures should use clean bounded worker isolation and normal-exit checks. This is an observed integration limitation, not a universal TBB diagnosis or a claim that every production path is broken. [Preserved runtime diagnostics](../../../development/validation/unified/runtime-diagnostics.zip).

## Limits and next evidence

- Three local repetitions measure short-run variation, not hardware or dataset generalization.
- Every clip has informed development. A frozen live policy needs genuinely fresh fields to establish generalization.
- These bounded complete meshes do not establish million-track field throughput or random-access playback latency.
- Source-frame position bounds do not guarantee derivative accuracy, intermediate-time fidelity, contact or topology quality.
- A full-field temporal allocation ablation must keep prediction, quantization, layout, packet width and the admitted curve grammar fixed.

## Attribution

Authored references are MDZ ([Zhao et al., ICDE 2022](https://doi.org/10.1109/ICDE53745.2022.00007)), HRTC ([Huwald, Richter, Ibrahim and Dittrich, Journal of Computational Chemistry 2016](https://doi.org/10.1002/jcc.24405)), PFPL ([Fallin et al., IPDPS 2025](https://doi.org/10.1109/IPDPS64566.2025.00083)), SPERR ([Li et al., IPDPS 2023](https://doi.org/10.1109/IPDPS54959.2023.00104)) and Mix-Piece ([Kitsios et al., VLDB Journal 2024](https://doi.org/10.1007/s00778-024-00862-z)). The [reference adapter documentation](../../../../benchmarks/reference_drivers/README.md) and [round-two protocol](../round2/protocol.md) retain source pins, driver scope and notices. First-party lattice prediction, permutations, packing and transport remain distinct from those numerical engines.
