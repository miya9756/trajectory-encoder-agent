# Author codecs and discrete allocation: measured results

This study asks two different questions: which encoder stores complete dense cloth trajectories most compactly, and whether global knot allocation helps when the representation is held fixed. All results use the existing three calibration and six evaluation clips. These clips have already informed development; this is an incremental comparison, not an unseen-data claim.

![Complete-field storage, measured distortion, allocation and selector cost](figures/round2.png)

At the middle tolerance (`epsilon/D0 = 0.05%`), the previous five-family portfolio stores **3.378 MB** and the enlarged experimental finite oracle stores **3.378 MB** (no byte change). The enlarged oracle uses saved winners from the old portfolio plus the newly measured engines; it is not a newly integrated production selector.

The existing five-family portfolio retains the winner in **18/18** clip/tolerance cases after adding PFPL, SPERR and Mix-Piece. This supports its competitiveness on this corpus; it is not a universal codec ranking.

The smallest new standalone family at this tolerance is **PFPL**, at **6.325 MB**, with measured normalized RMS error **0.02880% of D0**. This is 43.77% more bytes than direct authored MDZ. The rate–distortion panel uses actual measured error, so a storage improvement is not presented as dominance at equal distortion.

At all three sampled PFPL points, the previous portfolio uses fewer bytes and also has lower measured RMS. SPERR's tightest point remains nondominated in this sampled set: **0.00330398% RMS / D0**, below every measured portfolio point. These are comparisons between actual sampled points; no equal-RMS interpolation is assumed.

Within the new three-family catalogue, the calibrated two-attempt policy stores **5.809 MB**, within **1.66%** of its finite oracle, while charging **12.53 versus 38.76 CPU seconds** at the middle tolerance. These are replayed full-trial costs, not a wall-clock speedup inferred from reused measurements.

## Complete-field storage

Every archive includes all 240 original float32 frames, every original vertex, exact float64 times, one lossless static topology and all required stream/settings/model/framing bytes. The six-clip raw denominator is **63,673,848 bytes** (63.674 decimal MB). Tolerance uses the complete initial-mesh bounding-box diagonal `D0`; world-coordinate units are unchanged. Scalar codecs receive at most `epsilon/sqrt(3)`, a conservative cube inside the native Euclidean error ball.

| Method | 0.01%: MB | 0.05%: MB | 0.10%: MB | 0.05%: raw/archive |
| --- | --- | --- | --- | --- |
| Direct authored MDZ | 7.597 | 4.400 | 3.357 | 14.47× |
| Expanded five-family portfolio | 5.726 | 3.378 | 2.639 | 18.85× |
| PFPL | 9.386 | 6.325 | 5.267 | 10.07× |
| SPERR | 9.788 | 7.061 | 6.029 | 9.02× |
| Mix-Piece | — | 8.766 | 6.684 | 7.26× |
| Enlarged finite oracle (experimental) | 5.726 | 3.378 | 2.639 | 18.85× |

A dash means a complete six-clip result is unavailable, not zero storage. One profile per new family was selected only on the three calibration clips at 0.05%, then frozen for every evaluation tolerance: `mixpiece/flat-nt`, `pfpl/abs-serial`, `sperr/planes-tn`.

The following errors and costs are at 0.05%; [summary.json](summary.json) contains all three tolerances. RMS normalization is `100 sqrt(sum_i N_i T_i (RMS_i/D0_i)^2 / sum_i N_i T_i)`. Max/epsilon is the largest measured ratio across the six clips. CPU and process wall time charge complete attempted trials, including fresh decode, audit and failures.

| Method | RMS / D0 (%) | max / epsilon | CPU seconds | Wall seconds | Pass / attempted; failures |
| --- | --- | --- | --- | --- | --- |
| Direct authored MDZ | 0.02860 | — | not available | — | historical / oracle summary |
| Expanded five-family portfolio | 0.02852 | — | not available | — | historical / oracle summary |
| PFPL | 0.02880 | 0.9961 | 5.26 | 5.77 | 6/6; 0 |
| SPERR | 0.01532 | 0.9647 | 7.27 | 8.45 | 6/6; 0 |
| Mix-Piece | 0.02743 | 0.9996 | 26.23 | 27.88 | 6/6; 0 |
| Enlarged finite oracle (experimental) | 0.02852 | 0.9959 | not available | — | historical / oracle summary |

Historical MDZ costs and max/epsilon are not present in the supplied previous summary. Enlarged-oracle search cost cannot be reconstructed from winner-only records; neither is fabricated here. The new engines use genuine pinned author algorithms. PFPL uses our safe one-invocation I/O driver around unchanged author cores; SPERR uses its official CLI; Mix-Piece uses its authored PLA/grouping/quantization with bounded I/O infrastructure. See [protocol and citations](protocol.md).

### Runtime-only Mix-Piece follow-up

A separate predeclared follow-up limits glibc arenas with `MALLOC_ARENA_MAX=1`, retaining the same authored JARs, numerical adapter, Java heap and resource ceilings. Its new launcher/provenance and calibration are recorded separately. This investigates virtual-address allocation under the existing cap; it does not increase the budget or change the codec. Original failures, original selector replay and enlarged-oracle candidates above remain unchanged.

The selected follow-up profile is `flat-nt`.

| Tolerance | Original MB | Follow-up MB | RMS / D0 (%) | max / epsilon | Pass / attempted | CPU (s) | Wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.01% | — | 14.271 | 0.00590 | 0.9999 | 6/6 | 31.45 | 33.00 |
| 0.05% | 8.766 | 8.766 | 0.02743 | 0.9996 | 6/6 | 25.44 | 26.93 |
| 0.10% | 6.684 | 6.684 | 0.05370 | 0.9996 | 6/6 | 23.65 | 25.23 |

[Complete runtime-follow-up evidence and hashes](evidence/mixpiece-runtime-study.json.gz) retain every attempted calibration/evaluation trial. These values are not substituted into the original policy costs.

## Calibrated selector replay

This finite policy ranks only the new codec families by pooled calibration bytes. Fixed tries the first eligible family; bounded tries the first two; the new-family finite oracle tries all eligible families. Each retains the smallest passing complete archive. This replay charges every attempt and failure; it does not claim LLM decisions or wall-clock savings from evidence reuse. It is separate from the enlarged old-plus-new oracle above.

| Tolerance | Policy | MB | Attempts / failed | Wall (s) | CPU (s) | CPU-unknown attempts |
| --- | --- | --- | --- | --- | --- | --- |
| 0.01% | Fixed, one attempt | 9.386 | 6 / 0 | 5.92 | 5.39 | 0 |
| 0.01% | Bounded, two attempts | 8.645 | 12 / 0 | 15.03 | 13.22 | 0 |
| 0.01% | New-family finite oracle | 8.626 | 18 / 1 | 42.05 | 38.84 | 0 |
| 0.05% | Fixed, one attempt | 6.325 | 6 / 0 | 5.77 | 5.26 | 0 |
| 0.05% | Bounded, two attempts | 5.809 | 12 / 0 | 14.21 | 12.53 | 0 |
| 0.05% | New-family finite oracle | 5.714 | 18 / 0 | 42.09 | 38.76 | 0 |
| 0.10% | Fixed, one attempt | 5.267 | 6 / 0 | 5.81 | 5.24 | 0 |
| 0.10% | Bounded, two attempts | 4.883 | 12 / 0 | 13.80 | 12.24 | 0 |
| 0.10% | New-family finite oracle | 4.757 | 18 / 0 | 39.47 | 36.45 | 0 |

A killed worker can have unknown CPU use. In that case the total CPU cell stays unavailable; known CPU is retained separately in the machine-readable summary. Calibration cost is an offline selection cost and is not silently amortized into these evaluation replay totals.

## Allocation with the representation fixed

Each evaluation diagnostic has eight hash-selected original tracks and one contiguous 64-frame window, for **3,072 original XYZ vectors** across the six clips. The complete raw packet identity totals 40,128 bytes. This is a small allocation experiment, not a complete-field compression ratio. All seven native methods share quantization ratio 0.5, origin, integer width, canonical endpoints, fitted/admitted polynomial candidates, absolute storage, exact clocks/IDs and Zstd3 framing. The shared candidate family contains every interval. Uniform searches every fixed integer step per track; greedy restricts its traversal; DP searches the finite interval graph.

| Native profile | Pre-entropy B | Arc-objective B | Complete B | Segments | Control vectors | RMS / D0 (%) | Wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| uniform-linear | 28,538 | 23,834 | 15,544 | 1,582 | 1,375 | 0.01177 | 3.107 |
| greedy-linear | 17,668 | 12,964 | 12,558 | 764 | 810 | 0.02117 | 3.107 |
| dp-linear | 17,610 | 12,906 | 12,570 | 762 | 806 | 0.02150 | 3.104 |
| uniform-mixed | 16,408 | 11,704 | 12,155 | 488 | 820 | 0.01579 | 3.115 |
| greedy-mixed | 12,101 | 7,397 | 10,651 | 205 | 579 | 0.02106 | 3.106 |
| dp-mixed | 11,383 | 6,679 | 10,301 | 227 | 510 | 0.02250 | 3.157 |
| dp-count | 11,561 | 6,857 | 10,378 | 205 | 534 | 0.02191 | 3.208 |

Values in this table sum the six evaluation windows at 0.05%. A varying span costs `5 + degree × 3 × integer_bytes`; initial controls and run offsets, clocks and original uint32 IDs are also counted in pre-entropy and complete bytes. Control vectors include polynomial handles and shared run seeds; they are not counts of original position knots. Linear permits degrees 0–1; mixed permits degrees 0–3. Byte DP minimizes the additive pre-entropy objective; count DP minimizes segment count and then bytes. Neither optimizes the Zstd bitstream.

Across **18/18** complete evaluation cases, the expected byte-DP and count-DP inequalities all hold within the shared grammar.
 There are **11** recorded optimizer/comparator reversals after Zstd across the five declared comparisons per case; these are retained rather than treating pre-entropy optimality as compressed-byte optimality.

Including calibration, **42/42** sample/bound/grammar groups satisfy `byte DP pre-entropy <= min(uniform, greedy)`, and count DP has no more segments than the other profiles in **21/21** complete seven-profile groups. Recorded violations: **0**.

### What is globally optimized?

Fewest spans, fewest control vectors, additive bytes and final Zstd bytes are different objectives. Control count is reported but is not a separate optimization objective among these seven profiles. Native byte DP is global over the finite interval catalogue with fixed least-squares, quantized candidate controls. It is not continuous spline optimization or a global optimizer of the entropy-coded packet. The complete-cloth temporal candidate uses greedy-mixed allocation; the earlier 18.85× five-family portfolio result is therefore not evidence of a whole-field DP gain. The controlled pilot above tests allocation separately.

A future, unimplemented extension is to retain a bounded set of low-additive-cost paths and rerank their actual complete packets after common entropy coding. [Mix-Piece](https://doi.org/10.1007/s00778-024-00862-z) groups compatible linear segments, illustrating why interactions between records can matter. Such a bounded reranker would still need its own rate–distortion and search-cost study; it would not establish entropy-global optimality.

A concrete parameter-versus-span example: **garment_anim_all__sim_00023**, tolerance 0.01%. More spans can use fewer polynomial control vectors and fewer pre-entropy bytes.

| Allocator | Segments | Control vectors | Pre-entropy B | Complete B |
| --- | --- | --- | --- | --- |
| greedy-mixed | 22 | 64 | 1,566 | 1,562 |
| dp-mixed | 25 | 57 | 1,497 | 1,522 |
| dp-count | 22 | 60 | 1,518 | 1,525 |

Byte DP optimizes the span/control tradeoff; count DP optimizes span count. Complete Zstd packet size remains a separate measurement.

Relative to count DP, byte DP changes span records by **+15 bytes** and controls by **-36 bytes**, for **-21 pre-entropy bytes** overall.

A post-Zstd counterexample at 0.05% is **garment_anim_all__sim_00023**: greedy-linear stores **1,288 complete bytes**, while byte-DP-linear stores **1,291**. Pre-entropy optimality does not imply the smallest final packet.

## Authored bbsolver comparison

The following table retains the **original frozen experiment**; corrected envelope validation is separate below. bbsolver uses its own hold/linear/temporal-Bezier interpolation and key objective. Its complete packet includes authored key JSON, timing/handle information, original IDs/clock and our Zstd framing. Its grammar and representation differ from the native allocation experiment, so byte differences cannot isolate knot allocation.

| Tolerance | Pass / attempted | Complete B | Keys / segments | Uncompressed key JSON B | Wall (s) | CPU-unknown attempts |
| --- | --- | --- | --- | --- | --- | --- |
| 0.01% | 0/6 | — | — | — | 431.13 | 6 |
| 0.05% | 1/6 | — | — | — | 431.12 | 5 |
| 0.10% | 1/6 | — | — | — | 431.12 | 5 |

19 of the 21 bbsolver calibration-plus-evaluation trials did not produce an accepted complete archive under the frozen budget. Failed trials have no compression ratio. Limits are not measured CPU/RSS values; unsuccessful runs do not establish how bbsolver performs with a larger budget.

Accepted original bbsolver cases are also shown individually below. These are partial diagnostic cases, not complete six-clip ratios; key vectors and separate ease/tangent scalars use the author grammar.

| Clip | Tolerance | Keys | Ease / tangent scalars | Raw key JSON B | Complete B | max / epsilon | Wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| garment_anim_all__sim_00022 | 0.05% | 8 | 32 / 0 | 8,507 | 2,094 | 0.53493 | 0.22 |
| garment_anim_all__sim_00022 | 0.10% | 8 | 32 / 0 | 8,507 | 2,093 | 0.26746 | 0.22 |

**1 original rejection(s) came from our endpoint envelope**, not an authored accuracy failure. The author evaluator permits constant clamping before/after stored keys while preserving the full clock. Separate corrected validation follows.

### Supplemental envelope validation

The original results above are unchanged. A later validation corrects a first-party endpoint-envelope restriction: the author evaluator legally clamps outside its stored key range while the full original clock remains in the packet. This is an adapter issue, not evidence of an authored accuracy failure. Corrected cases use separately frozen adapter/replay sources and are reported here without silently replacing original statuses or costs.

| Original trial | Original result | Corrected result | Keys / spans | Raw key JSON B | Complete B | max / epsilon | Additional wall (s) | Additional CPU (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 055-bbsolver-garment_anim_all__sim_00022-0.0001-dp-hold-linear-bezier | failed | pass | 14 / 6 | 14,516 | 2,686 | 0.63462 | 0.27 | 0.21 |

[Supplemental source/binary hashes and original-f32 audits](evidence/validation-supplement.json.gz) accompany these results. No corrected result is inserted into the original aggregates or used to retune profiles.

After this separately recorded validation, the 21 authored cases have **3 accepted reconstructions** and **18 resource-limit failures**. The original rows and their charged costs remain unchanged.

## Per-clip enlarged-oracle winners

This table is the middle-tolerance storage oracle over previous five-family winners and the newly measured family profiles. It is a descriptive finite-catalogue lower envelope, with every winning archive already audited. All 18 tolerance/clip winners and archive hashes are in summary.json.

| Clip | Winning candidate | Complete bytes | Previous portfolio bytes |
| --- | --- | --- | --- |
| garment_anim_all__sim_00023 | combined/morton-lattice | 622,413 | 622,413 |
| garment_anim_all__sim_00022 | combined/morton-lattice | 425,187 | 425,187 |
| grasp_all_case1__sim_00437 | ordering/morton | 1,036,643 | 1,036,643 |
| grasp_all_case1__sim_00855 | ordering/morton | 528,333 | 528,333 |
| collision_all_static_1k__sim_00759 | model/lattice | 231,084 | 231,084 |
| collision_all_static_1k__sim_00204 | model/lattice | 534,027 | 534,027 |

## Evidence and reproduction

* [Frozen protocol, bounds, author pins and references](protocol.md)
* [Reproduction commands and external build requirements](reproduce.md)
* [Saved whole-field codec study](evidence/codec-study.json.gz) and [knot study](evidence/knot-study.json.gz)
* [Evidence layout and hash interpretation](evidence/README.md)
* [Machine-readable summary](summary.json), [vector figure](figures/round2.svg), and [previous five-family report](../morton-lattice/README.md)

This report builder reads saved JSON only. It does not load source trajectories, decode arrays or run encoders. Input hashes below refer to exact decompressed JSON bytes. Every failure is retained in summary.json and the original evidence.

| Input | SHA256 of uncompressed JSON |
| --- | --- |
| codec_study | `d28a60d00f094181ac423e164ea9901ecc0ab2d2f9f45841b06d1df985c23370` |
| knot_study | `36216c2670a4663b31c998c64380fd8f0892d6c81bfe3c9add428f3b73f43b5c` |
| previous_summary | `70e534c6c42554b9b41034a29f7e7388bcd9fcf469c274f43166a494118ee213` |
| validation_supplement | `1226635e184c1f24c14ad0d866a2f11da855ec091735e670c8190382df05c648` |
| mixpiece_runtime_study | `66876177714e0525a725388ced39a0cbdb2675fb0f0b98bd3b79ec6a4f82d2fa` |

The MDZ residual/position engine is authored by Kai Zhao, Sheng Di, Danny Perez, Xin Liang, Zizhong Chen and Franck Cappello, **MDZ: An Efficient Error-bounded Lossy Compressor for Molecular Dynamics**, ICDE 2022 ([DOI](https://doi.org/10.1109/ICDE53745.2022.00007)). The previous portfolio adds first-party field predictors/permutations around this engine; [detailed attribution](../mdz-hybrids/attribution.md) distinguishes those contributions.
