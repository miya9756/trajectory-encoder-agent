# Temporal sparsification: contribution audit and controlled ablations

This is a research framing audit, dated 2026-11-05. The shipped numerical core
was inspected at base commit `e0bec15`; fresh matched transports and the new
factorial diagnostic have their own source freezes in their reports. It
separates established measurements from hypotheses. The matched three-dataset codec benchmark
answers which complete encoder wins under the observation contract; the
measured screen and remaining ablations below ask why a particular component helps.

## A defensible research question

The subsequent [shared temporal-knot experiment](../benchmarks/shared-temporal-knots/README.md) tests common partitions and bounded packet-byte reranking on four subject-disjoint full DT4D fields. It uses a new frozen source/input cohort and matched independent controls; the historical measurements below retain their original scopes. [Algorithm, attribution and limits](shared-temporal-knots.md).

Can quantization-aware, bounded temporal allocation improve **complete stored
bytes**, at useful encoding and decoding cost, when composed with spatial
prediction and storage layouts for dense trajectory fields?

The project already provides a practical framework for asking this question:
compatible codecs, explicit identities and visibility, finite resource budgets,
whole-packet accounting, decoder-referenced residuals, and fresh source audits.
Temporal allocation is a promising algorithmic focus inside that framework. It
is not yet established as the cause of the framework's best mesh results.

A defensible current contribution is a **practical bounded implementation** of
quantization-aware mixed-degree allocation, with a precisely scoped finite-DAG
guarantee and complete-archive validation, plus a modular measured framework.
Fixed-point quantization, sparse temporal models, and DP segmentation themselves
are prior ideas. The new implementation and its evidence should be credited
without turning that evidence into a claim of inventing those ideas.

Calling the runtime “agentic” describes its inspect/plan/measure/select workflow.
The shipped selector is deterministic software; it does not require an LLM.
Neither LLM authorship nor a larger codec catalogue establishes algorithmic
novelty. State the measured finite-policy behavior and search cost directly.

## What the temporal algorithm actually optimizes

For one uninterrupted visible run, candidate vertices are original sample times.
Canonical endpoint positions are quantized once. On an interval `(a,b)`, the
compiled kernel proposes constant, linear, quadratic, and cubic Bézier pieces,
in that order. Interior handles come from endpoint-constrained least squares,
followed by quantization. The first degree whose **decoded** coordinates pass
the maximum Euclidean source-sample error test is admitted.

This is one deterministic proposal per degree, not a feasibility oracle over
all polynomial coefficients. A feasible polynomial can exist even when its
least-squares proposal fails admission. Quantized endpoints are fixed, rather
than optimized jointly with the partition.

A degree-`d` span adds an int32 end index, a uint8 degree, and `d` quantized
`D`-vectors; its start endpoint is shared with the previous span. With `w`
bytes per integer coordinate, the additive arc cost is

```text
c(a,b) = 5 + d(a,b) D w
C[0] = 0
C[b] = min over admitted (a,b) of C[a] + c(a,b).
```

The run seed and fixed run metadata do not depend on this path. Thus the byte
DP is exact for this additive cost over the admitted DAG. `dp-count` instead
minimizes span count first and additive bytes second. Span count, original
sample knots, and stored polynomial control vectors are different quantities.

Runs with at most 64 samples consider every interval. Longer runs use a bounded
family: short intervals up to `max_span`, geometrically doubled longer lengths,
and intervals ending at the run's last sample. The guarantee is global within
that finite family, not over every possible long-run partition. Shared
canonical endpoints give position continuity within a visible run; there is no
general tangent-continuity guarantee and no bridging of visibility gaps.

`temporal_paths` retains exact K-best **additive** paths for bounded runs. The
experimental reranker compares complete packets using bounded coordinate
replacement and retains its seed witnesses. Entropy coding couples records, so
this reranking has no global compressed-byte guarantee. Its catalogue also
does not enumerate alternative handle fits or every polynomial degree on an
already admitted arc.

The observation guarantee concerns original timestamps after the source-dtype
cast. Smooth fractional playback is useful, but neither between-sample error
nor velocity/acceleration preservation follows from this guarantee. See the
[shared contracts](../contracts.md), [temporal backend](../../trajectory_codec/temporal.py),
[compiled kernels](../../trajectory_codec/_temporal_kernels.py), and
[K-best catalogue](../../trajectory_codec/temporal_paths.py).

## Related work that limits the novelty claim

| Primary source | Relevant established idea | Consequence for our claim |
| --- | --- | --- |
| Cox, *Curve Fitting with Piecewise Polynomials*, 1971, [DOI](https://doi.org/10.1093/imamat/8.1.36) | Free-knot piecewise-polynomial fitting and dynamic programming; the abstract's global result concerns discontinuous approximants. | DP and choosing the number/location of polynomial pieces are not new by themselves. This is not the same continuity or error problem as our implementation. |
| Imai and Iri, *Computational-geometric methods for polygonal approximations of a curve*, 1986, [DOI](https://doi.org/10.1016/S0734-189X(86)80027-5), and [1988 formulation chapter](https://doi.org/10.1016/B978-0-444-70467-2.50011-4) | Optimal polygonal approximation with restricted vertices and error/complexity objectives. | Error-constrained discrete path allocation belongs to a long-established family. Different distance/time constraints must still be distinguished. |
| Huwald, Richter and Dittrich, HRTC, 2016, [author paper](https://arxiv.org/html/1601.02687), [journal DOI](https://doi.org/10.1002/jcc.24405) | Quantized piecewise-linear molecular trajectories and a split approximation/quantization error budget. | Temporal sparsification and sharing error between fitting and quantization are already explicit trajectory-compression techniques. Our vector-valued mixed-degree grammar and acceptance procedure need separate evaluation. |
| Kitsios et al., Mix-Piece, 2024, [publisher](https://doi.org/10.1007/s00778-024-00862-z), [author implementation](https://github.com/xkitsios/Mix-Piece_Sim-Piece) | Multiple candidate linear segments and joint storage of similar segments. Fewer segments alone need not produce fewer bytes. | Attribute this motivation clearly. Our K-best packet reranking is a different first-party heuristic, not an implementation of Mix-Piece's grouping algorithm. |
| Cecchi et al., SPOP, EUSIPCO 2025, [conference paper](https://eurasip.org/Proceedings/Eusipco/Eusipco2025/pdfs/0002687.pdf), [author code](https://github.com/nicolascecchi/splineop); SplineOP journal extension, [DOI](https://doi.org/10.1016/j.sigpro.2026.110801) | DP knot selection for quadratic splines with derivative continuity; SPOP studies fixed segment count and squared-error reconstruction with discretized state. The journal extension describes an L0-penalized formulation. | This is a particularly close recent algorithmic comparison. Our hard decoded maximum-L2 constraint, quantized mixed-degree records and packet-byte objective differ; these differences do not imply that we invented DP spline allocation. The journal issue is dated January 2027; publisher/author records identify the extension online in 2026. |
| Zhao et al., MDZ, ICDE 2022, [DOI](https://doi.org/10.1109/ICDE53745.2022.00007), [author-hosted paper](https://mst.elsevierpure.com/files/41386936/MDZ_%20An%20Efficient%20Error-Bounded%20Lossy%20Compressor%20for%20Molecular%20Dy.pdf) | Adaptive bounded compression for both time-based and snapshot-based molecular data. | A unified temporal/spatial framework and adaptive method choice are also established directions. Credit the unchanged MDZ core in our compositions. |
| Wu, Zheng and Sun, PILOT-C, PVLDB 19(4), 2025, [published paper](https://www.vldb.org/pvldb/vol19/p536-wu.pdf), [DOI](https://doi.org/10.14778/3785297.3785298), [author artifact](https://github.com/wukefei1/PILOT-C) | Velocity-domain DCT, quantized frequency coefficients, and stored point corrections after reconstruction checks; axiswise multidimensional trajectories. | A close recent comparator for error-bounded smooth 3D trajectories. Do not claim frequency-domain sparsity, post-decode correction, or high-dimensional trajectory compression as new general ideas. |

This is a targeted audit, not an exhaustive novelty search. A paper claiming a
new optimization method would require a fuller literature review and a precise
theorem or new mechanism beyond these existing ideas.

## Which related methods to compare or integrate next

| Method | Fair next comparison | Bounded integration opportunity | Attribution and acceptance boundary |
| --- | --- | --- | --- |
| PILOT-C | Highest priority new complete-codec comparator: same original XYZ observations, clocks and maximum-L2 epsilon. Its author code is publicly available; it has not been run here. | Optional pinned author adapter first; then separately test its velocity-domain transform and correction stage against the existing position-DCT branch. Keep a small fixed profile grid, bounded blocks and unchanged authored numerical routines. | The published paper supersedes its stale arXiv v1, whose artifact/venue fields were placeholders. The author runner has dataset-specific paths and clock settings: replace I/O through an explicit adapter, count exact original clocks/IDs/masks and all native bytes, freshly decode in a clean context and audit. |
| SPOP / SplineOP | Small original-track windows; rate versus actual reconstruction error, plus maximum-source-error eligibility. Compare mixed-degree DP and greedy as well as smooth quadratic fitting. | First build an optional author-output adapter for knots/values/initial derivative, with a finite segment-count or penalty grid and complete parameter storage. Start with the existing 8-track/64-frame pilot scope. | It optimizes a different statistical objective; an SSE solution does not automatically meet our maximum-L2 contract. Quantize/serialize, freshly decode, and reject violations. Do not attribute its derivative-continuous state recursion to this project. |
| HRTC | Already integrated as an authored reference; now match visibility, complete coverage and source-unit error through the observed-data transport. | Reuse its bounded streaming linear candidate as a low-cost option or additional witness, not as a claim that our Bézier allocation originated temporal sparsification. | Keep its authored support-vector/quantization logic intact. Coordinatewise bounds require vector-error conversion and a final audit. |
| Mix-Piece | Already integrated; compare complete bytes and actual error, including wrappers and all segment-group information. | Study segment dictionaries or grouping inside the native grammar only after an isolated packet-byte ablation. A shared dictionary must count and must have a bounded search/storage budget. | The multiple-candidate and similar-segment grouping ideas are prior art. Our current rank replacement is not its algorithm. |
| MDZ | Already integrated; retain direct and composed controls and charge selector attempts. | A temporal-coarse-model plus MDZ correction experiment is reasonable: residuals must reference the serialized decoded coarse model and retain all observations. | MDZ already exploits temporal prediction; adding a model can duplicate this work. Winning with unchanged MDZ does not demonstrate new temporal allocation. |
| PFPL / SPERR / HPEZ | Authored array compressors are important alternatives even though their native representations are not splines. Keep actual RMS and maximum error separate. | Reversible packing and alternate residual engines are modular opportunities; try one separately attributed component at a time. | Credit PFPL-inspired bit transposition, authored SPERR transforms/correction machinery and HPEZ interpolation/tuning. They are not evidence of a new knot-allocation theorem. See the [existing reference protocol](../demos/cloth/round2/protocol.md). |
| SQUISH-E | A published synchronous-time line-simplification comparator: Muckell et al., GeoInformatica 2014, [DOI](https://doi.org/10.1007/s10707-013-0184-0), [author manuscript](https://www.utrc2.org/sites/default/files/pubs/GPS-Traces-Jouranl-Article.pdf). | Bounded priority-queue sample selection offers a different fast knot witness. Store the retained times/positions and reconstruct at original times before comparing complete bytes. | A public [empirical-study repository](https://github.com/uestc-db/traj-compression) lists SQUISH-E implementations, but this audit has not established that they are the original authors' code or validated their 3D/serialization behavior. Label any independent extension explicitly. |
| BQS / FBQS | Useful low-memory geometric references: Liu et al., ICDE 2015, [author paper](https://arxiv.org/abs/1412.0321), and the [BQS-family extension](https://arxiv.org/abs/1605.02337). | Their bounding geometry may inspire cheap candidate rejection or an online witness. The empirical-study repository above also lists BQS/FBQS, with the same provenance qualification. | Their perpendicular spatial-error criterion does not give our same-time position bound. A point on the correct line can have the wrong position at a timestamp. Do not present an unchanged PED implementation as a matched SED/XYZ-error baseline. |

The first new complete-codec comparator should be PILOT-C. SPOP/SplineOP is the
closest immediate author-code comparison for the spline-allocation story; its
MIT author repository is available, while its SSE/continuity objective differs.
The first new composition experiment should keep one temporal model and one correction engine fixed;
another large unconstrained portfolio would make attribution harder. Keep every
candidate optional until its input/decoder contract and resource limits are
explicit. No integration or publication claim is established by this table.

For synchronized line simplification, also consult Lin et al.,
[CISED-S/CISED-W author paper](https://arxiv.org/html/1801.05360): its cone
intersection targets synchronous Euclidean distance, a closer observation
criterion than PED, although the planar geometry is not automatically a 3D
implementation. An original-author code release was not verified in this audit.
Prioritize a genuine authored reference or clearly labeled independent
implementation over treating an unverified repository as authoritative.

## Evidence currently available

| Component or hypothesis | Existing evidence | Supported interpretation and limit |
| --- | --- | --- |
| Temporal representation reduces stored vectors | Six complete cloth fields at the middle bound: 1,104,381 stored polynomial control vectors for 5,262,480 dense positions, or 20.99%. | A 79.01% vector-count reduction is real. Interior handles are included; this is not a count of retained original samples or a 79% byte saving. |
| Byte DP improves allocation within a fixed grammar | Cloth pilot windows, middle bound: DP 10,301 B; greedy mixed 10,651 B. | 3.29% fewer complete pilot bytes than greedy, on these declared small windows. It is not a full-field or cross-dataset result. |
| Packet reranking adds something beyond additive DP | Same pilots: 10,206 B, 95 B below DP; 79 B of that saving is beyond the best existing seed witness. | 0.92% below DP. Attribute the new-path contribution separately from merely keeping a better seed. No entropy-global optimality. |
| Storage layouts improve the temporal branch | Paired complete cloth archives: 5.420 MB to 4.401 MB at the middle bound, with identical geometry. | The 18.80% saving is a reversible packing improvement, inspired in part by PFPL. It is not evidence that better knot allocation caused the saving. |
| Whole-archive framing changes storage and rankings | The separate 13-witness GrowFields follow-up wraps every accepted archive losslessly; grouped-motion becomes 129,747 B and HRTC 137,297 B. | A practical framing improvement, with no change to curves or controls. HRTC retains lower RMS; this is not a new temporal-allocation result or whole-encoder timing study. |
| Temporal and spatial components can be composed | Native affine/anchor/control-field codecs form residuals against decoded predictors; grouped sparse storage reorders whole integer records. The completed screen below measures temporal representation versus control packing. | Packing can help or hurt at fixed geometry. Its measured effect is not an isolated spatial-predictor result; candidate names alone do not isolate causes. |
| The strongest mesh selector results prove temporal DP | Current full-field mesh portfolio primarily selects direct/Morton/lattice MDZ compositions. Its shared lattice model stores dense per-frame coefficients. | **Not supported.** Native whole-field temporal profiles use greedy fitting. Do not relabel MDZ portfolio wins or spatial lattice coefficients as temporal DP results. |
| One paper narrative works equally well for all data | GrowFields has visibility gaps and one reduced trained bake; cloth and DT4D have fully visible fixed-topology fields. | Report each observation scope separately. All current sources are development-known; none becomes unseen through a new harness. |

The original measurements and their qualifications remain in the
[component report](../demos/cloth/components/README.md),
[allocation study](../demos/cloth/round2/README.md), and
[temporal header inspection](../demos/cloth/morton-lattice/README.md).

The allocation study also preserves negative examples. Across the six middle-
bound windows, linear byte-DP uses 12,906 additive arc bytes versus greedy's
12,964, yet its complete packets total **12,570 B versus 12,558 B** for greedy.
For `garment_anim_all__sim_00023` at that bound, greedy-linear is 1,288 complete
bytes and DP-linear is 1,291. The study records 11 post-Zstd reversals across
five declared optimizer/comparator comparisons per evaluation case. These are
comparison reversals, not 11 independent clips. Conversely, all expected
pre-entropy DP inequalities hold in the admitted grammar. This is why a useful
allocation theorem and a useful final-byte improvement are separate claims.

### The MDZ lattice predictor is spatial, with dense temporal coefficients

The shared model in [motion_model.py](../../trajectory_codec/motion_model.py)
fits coefficient arrays shaped `(K, frames, 3)` in float64. For a lattice with
three active spatial axes, `K=8`; degenerate spatial axes can reduce that count.
The predictor has the form

```text
P_i(t_j) = seed_i + sum_k spatial_weight(i,k) * coefficient(k,j).
```

Those coefficients are stored at **every original frame**, then packed
losslessly with Zstd and optional reversible word layouts. This path does not
call the temporal free-knot DP. Its lattice corners are spatial controls, not
selected temporal knots. An MDZ correction stream supplies the remaining
positions under the final source error contract. The native `control-field`
codec is a separate representation that can use temporal basis curves; sharing
a fitting helper does not make its architecture identical to the dense shared
model used by the MDZ composition.

The fresh six-field DT4D comparison at `epsilon/D0=0.0005` makes the attribution
concrete: the four-way MDZ portfolio stores 2,360,344 B versus 2,539,104 B for
direct MDZ, selecting direct MDZ on three fields and Morton+MDZ on three. Its
verified encoding cost is 17.732 s versus 6.928 s, and isolated decoding is
0.640 s versus 0.629 s, summing per-field medians from three repetitions. This
is a storage/search-cost tradeoff for the pipeline; it is not evidence of a
temporal DP gain or an equal-RMS comparison. The [matched
report](../benchmarks/matched-three-dataset/README.md) retains the full corpus
and error scope.

### Unwrapped matched GrowFields comparison

The fresh 13-method comparison retains all 236,045 original observed positions,
2,981 track identities, 97 timestamps, visibility and organ labels at epsilon
0.5 source units. All 13 candidates pass. These are complete native archives,
not browser exports. The following rows are from protocol
`9d5409a6acfc2ba381d34ba6d13618293fe112796a0da0ec02b81b93934ad523`;
the [fresh matched benchmark](../benchmarks/matched-three-dataset/README.md) and
its [source metadata archive](../benchmarks/matched-three-dataset/evidence/source-metadata.zip)
retain the dataset, protocol and per-attempt results.

| Encoder | Complete bytes | Actual RMS | Maximum error | Verified encode median (s) | Isolated decode median (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Authored HRTC | 141,180 | 0.249409 | 0.446905 | 0.489993 | 0.118322 |
| Authored MDZ | 147,453 | 0.287332 | 0.496242 | 1.125292 | 0.214414 |
| Native greedy mixed temporal | 152,992 | 0.266751 | 0.499988 | 0.653100 | 0.090008 |

Bytes and error describe the first accepted archive, following the frozen
unified benchmark contract; timing columns are medians of three repetitions.
MDZ is not byte-stable in this pass: its three accepted sizes are 147,453,
147,453 and 148,781 B. HRTC and native temporal are stable. The raw records retain
this variation; it is not silently replaced by a minimum-size timing result.

In this unwrapped cohort, HRTC is the smallest of the 13 tested complete
encoders. The native temporal
archive is **8.37% larger than HRTC**, and HRTC also has lower measured RMS on
this bake. Native temporal decoding is faster. MDZ uses fewer bytes than native
temporal but has higher measured RMS, so that pair is a tradeoff. These results
support temporal coherence as a useful signal; they do **not** establish that
our temporal representation is new or currently the strongest codec. HRTC's
quantized linear model is a concrete candidate to learn from or integrate with
clear attribution. This comparison concerns shipped greedy profiles, not the
small-window byte-DP experiment, and one reduced bake is not the entire
GrowFields release.

### Measured lossless framing follow-up

A separate product-source protocol applied the same
[lossless compact envelope](../guides/archive-decoding.md#compact-an-already-accepted-archive)
to **all 13 first accepted GrowFields archive witnesses** above. It did not
refit trajectories or rerun their numerical encoders. Original and compact
archives were decoded through the common decoder, with one full warmup and
three timed decodes per mode, alternating mode order. Source arrays were
loaded only after both modes' decoder timers, then both reconstructions were
freshly audited against every original observation.

Selected rows illustrate the gains and a negative case; the full 13-row
comparison remains in the [matched report](../benchmarks/matched-three-dataset/README.md).
All bytes below are complete archives, including the envelope where applied.

| Fixed encoder witness | Original bytes | Compacted bytes | Actual RMS, source units | Wrapper-only median (ms) | Compact whole-decoder median (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native grouped-motion | 171,071 | 129,747 | 0.266751 | 0.810 | 0.094149 |
| Native greedy mixed temporal | 152,992 | 131,236 | 0.266751 | 0.758 | 0.091236 |
| Authored HRTC | 141,180 | 137,297 | 0.249409 | 1.241 | 0.118362 |
| Authored PFPL | 253,968 | 186,056 | 0.288448 | 2.431 | 0.212979 |
| Authored Mix-Piece | 237,675 | 237,762 | 0.301133 | 0.602 | 1.873296 |

Grouped-motion is the smallest of these 13 compacted fixed witnesses: **5.50%
fewer bytes than equally compacted HRTC**, with a higher actual RMS
(`0.266751` versus `0.249409`). It also decodes faster in this pass. This is a
tradeoff at a common maximum-error ceiling, not RD dominance at equal error or
a universal SOTA result. HRTC's original unwrapped win remains visible above;
the archive format, not a different trajectory fit, changes the ordering.

The native grouped-motion and greedy temporal witnesses have bitwise-identical
decoded fields. Their ordering nevertheless reverses: greedy is smaller before
compaction, while grouped-motion is smaller after it. Thus choosing the smallest
inner packet and wrapping it need not select the smallest final compact
archive. Existing inner-byte pruning has not become a bound on compact size.

The same component helps another author's codec: PFPL saves 26.74% of complete
bytes without changing its decoded values. Mix-Piece instead grows by **87 B**;
the wrapper is an explicit transform, not an assumed win. These changes concern
lossless framing and storage redundancy. They are not credited to new knots,
coefficient fitting, temporal DP, or modifications of the authored numerical
algorithms.

All **13/13** cases pass exact inner-byte recovery, paired bitwise decoded-field
checks and fresh original-source audits, with identities, labels, clocks and
visibility retained. Protocol
`3e229e4081e2828bc9932b0291d5b67e0348ffc78e3b3341c1e354b7c62f886c`
and its separate product-source snapshot are stored in the [evidence
archive](../benchmarks/matched-three-dataset/evidence/source-metadata.zip).
The follow-up completed in 36.90 seconds. Wrapper times above measure only
postprocessing accepted bytes; they are **not complete encoding times** and
must not replace or be silently combined with the earlier verified-encoder
medians. The common whole-decoder timings are from this new paired pass, not a
reuse of old decoder timings. This framing study, the unwrapped all-method
benchmark, and the factorial mechanism screen below are distinct cohorts.

## Measured temporal/packing screen and remaining ablations

The first screen below is complete. Its case list, source/input fingerprints,
ordering and limits were frozen before execution, separately from the matched
all-method timing study. The allocation and predictor extensions in parts 2
and 3 remain **unexecuted proposals**; they are not included in its results.

### 1. Measured temporal representation × control packing

The screen used the lexicographically first already-seen evaluation field in
each mesh corpus and the only existing complete GrowFields bake. It retained
every original row, frame and observed sample of these fields, including their
clocks, mesh connectivity or GrowFields labels/visibility as applicable.

| Corpus and original field | Tracks × frames | Original observed positions | Epsilon in source units |
| --- | ---: | ---: | ---: |
| Cloth: `collision_all_static_1k__sim_00204` | 3,600 × 240 | 864,000 | 0.0007071067812 |
| DT4D: `AJ_Snatch` | 4,194 × 164 | 687,816 | 0.0008378936602 |
| GrowFields: `growfields-local-bake` | 2,981 × 97 | 236,045 | 0.5 |

The mesh tolerances equal `0.0005 D0`. This is one deterministic complete field
per corpus, not a representative corpus average or an unseen-data test.

The [frozen diagnostic](../../benchmarks/temporal_factorial.py) ran four cells
per case, for 12 complete encodes:

| Cell | Temporal records | Spatial record order |
| --- | --- | --- |
| T0 S0 | Mandatory adjacent-sample linear spans; all canonical quantized positions stored | Original track order |
| T1 S0 | Existing greedy mixed-degree allocation | Original track order |
| T0 S1 | The same T0 integer records | Fixed source-motion permutation plus spatial-delta-shuffle |
| T1 S1 | The same T1 integer records | The identical source-motion permutation plus spatial-delta-shuffle |

This first 2×2 tests **spatial control packing**, not a spatial field predictor.
The S1 transform includes both within-run temporal differences and differences
between ordered run seeds, so its entire gain must not be called purely spatial.
Source-motion ordering uses `complexity=None`: it does not group by fitted
control count. Reordering never refits or changes the integer values. The
inverse permutations count in storage. All four cells use the same per-packet
quantization ratio (0.5), origin, endpoint integers, integer width, masks, clock,
128-track packet membership and Zstd level 3. S0 uses
absolute-shuffle; S1 uses spatial-delta-shuffle. Both use the same grouped-polynomial
packet schema, including identity permutations in S0, to hold that framing fixed.
T0 is not replaced with delta, MDZ, a different packing search or a whole-field
codec: those would change more than temporal sparsification. Singleton runs
store their seed. T0 does not erase stationary spans.

T0 deliberately pays one end-index and degree record per adjacent span. It is a
matched fixed-grammar counterfactual, **not the strongest dense encoder**.
Quantized dense deltas or an authored predictor can store those positions more
efficiently. T0 also generally uses less of the permitted distortion budget
than fitted spans. Consequently the observed T1/T0 byte saving establishes
an effect within this grammar at a common error ceiling, not superiority to
MDZ, another optimal dense encoding, or an equal-actual-error RD point. Use the
fresh complete-codec three-dataset comparison for practical encoder claims.

Every complete packet, identity/mask/clock/permutation wrapper and archive index
is included. Decoding used only the archive, followed by an audit of all
original observations. The 12 measured complete sizes are:

| Corpus | T0 S0 bytes | T0 S1 bytes | T1 S0 bytes | T1 S1 bytes |
| --- | ---: | ---: | ---: | ---: |
| Cloth | 2,526,639 | 1,786,021 | 803,116 | 866,338 |
| DT4D | 2,742,182 | 2,029,219 | 1,469,356 | 1,389,321 |
| GrowFields | 771,128 | 394,037 | 182,681 | 167,197 |

S0 and S1 reconstruct bitwise-identical positions for each T value, so their
control counts and geometric errors are shared:

| Corpus | Temporal mode | Stored control vectors | Segments | Actual RMS, source units | Maximum / epsilon |
| --- | --- | ---: | ---: | ---: | ---: |
| Cloth | T0 | 864,000 | 860,400 | 0.000100742 | 0.249188 |
| Cloth | T1 greedy mixed | 154,925 | 53,805 | 0.000348669 | 0.999995 |
| DT4D | T0 | 687,816 | 683,622 | 0.000120897 | 0.248583 |
| DT4D | T1 greedy mixed | 294,576 | 99,301 | 0.000422418 | 0.999999 |
| GrowFields | T0 | 236,045 | 233,064 | 0.0721348 | 0.246505 |
| GrowFields | T1 greedy mixed | 27,823 | 9,306 | 0.261883 | 0.999996 |

Control vectors include run seeds and interior Bézier handles; they are not
counts of retained original sample knots. T1 stores 17.93%, 42.83% and 11.79%
of the observed dense vector counts for these cloth, DT4D and GrowFields
cases, respectively. It also uses substantially more of the error budget:
T0's measured maximum is about one quarter of epsilon, while T1 approaches the
full ceiling. These are matched maximum-error-ceiling comparisons, not
equal-actual-error RD points.

With S0 fixed, temporal representation reduces complete bytes by 68.21% on
cloth, 46.42% on DT4D and 76.31% on GrowFields. With S1 fixed, the reductions
are 51.49%, 31.53% and 57.57%. This demonstrates a temporal-representation
effect inside the fixed grammar, subject to the weak-dense-control and actual
distortion qualifications above. It does not establish a win over HRTC/MDZ or
a corpus-level compression ratio.

The packing interaction is conditional. Adding S1 to T1 makes the cloth
archive **7.87% larger**, from 803,116 to 866,338 B. It makes the DT4D and
GrowFields archives 5.45% and 8.48% smaller. All three gains/losses occur at
identical decoded geometry within their T1 pair. A selector should therefore
measure whether this compound control packing helps rather than assume that
temporal sparsity and spatial packing always reinforce one another.

All **12/12** cells pass. All six S0/S1 pairs have equal decoded SHA-256 values,
and all three four-cell groups preserve the same per-packet q, origin and
integer width. Source and evidence fingerprints remained unchanged. Protocol
`6fe251311c5567e6cdbf3328ff1477acba48bf076e271ab35f1ab91b9b4fb6ff`
and its raw rows are retained with the [matched benchmark
evidence](../benchmarks/matched-three-dataset/evidence/source-metadata.zip).
The full screen completed in 45.90 seconds; the largest reported individual
process RSS was 403.39 MiB. It is a single diagnostic run, not an encoding or
decoding speed comparison.

Do not merge this table with the main GrowFields temporal result of 152,992 B.
That shipped profile uses quantization ratio **1.0**, automatic native packing
and the observed-field wrapper; this controlled screen fixes ratio **0.5**,
the stated two layouts and its own common factorial framing. The different
numbers are separate scoped experiments. In particular, this screen uses
**greedy** allocation; it does not measure a full-field DP benefit.

### 2. Allocation policy, with fitting and serialization held fixed

Use the existing [knot-allocation harness](../../benchmarks/knot_allocation.py)
on one deterministic 64-frame window and eight original tracks per screen case.
Run uniform, greedy and DP, each in linear and mixed-degree modes, at the three
mesh tolerances and proposed GrowFields source-unit epsilons `(0.1, 0.5, 1.0)`:
**54 bounded candidate encodes** in total. Only epsilon 0.5 has the matched
GrowFields result above; the two other GrowFields bounds belong to this future
proposal. The uniform
method already searches every integer width; keep that stronger baseline.
The middle window and lowest original eligible IDs are fixed from identities,
not chosen after observing compression. The current harness needs full
visibility: for GrowFields, explicitly declare the fully visible eligible
track/window subset and its source IDs; do not call it a whole-field result.
If eight such tracks do not exist, record ineligibility rather than fill gaps.

Hold quantization, candidate fits, decoded admission, all intervals, metadata,
layout, packing and sample context identical, as the existing harness does.
Report pre-entropy arc bytes **and** complete packet bytes, degree histogram,
control count, actual error, encode/decode time and memory. DP should never lose
the additive objective to a feasible same-grammar uniform/greedy witness; it can
lose after entropy coding. Separate the effect of degree choice from allocation
by comparing DP versus greedy within each degree mode first.

Small exact checks can enumerate all paths for synthetic runs of at most 12
samples and compare their additive costs to DP. These are implementation
correctness checks, not real-data compression evidence. Keep K-best reranking,
LP handle proposals, and packing searches out of this first policy comparison.

### 3. Prediction interaction, only after the first two are interpretable

Repeat the first 2×2 with spatial-off predictor zero and spatial-on one frozen
affine or lattice predictor. Serialize and decode the predictor once, then reuse
the exact same decoded predictor for T0 and T1. Store its coefficient curves
losslessly at all times in both cells: a hidden temporally sparse basis would
make “temporal off” false. GrowFields needs a visibility-aware fit; auxiliary
predictor values never create observations. Hold the same residual admission
margin, quantization, layout, packet scope and final source audit across cells.
Count all seed/model/normalization bytes. This second experiment tests temporal
sparsification beyond shared motion prediction, rather than beyond reordering.

### Bounds and expansion rule

Serialize heavy work under the existing lock. Use one CPU and one numerical
thread, at most 256 MiB numerical workspace for complete-field streaming and
64 MiB for allocation pilots. Keep the existing 768 MiB worker address-space
cap and 384 MiB coordinator cap; no author child is needed for these native
ablations. Each complete screen cell's encode, fresh decode and source audit
share a 90-second CPU/wall ceiling. The completed full-field screen had a
600-second study wall limit and 1 GiB disk cap. The separate allocation proposal has a 1,800-second wall limit and
768 MiB disk cap. Supervisors must terminate worker process groups at their deadlines;
unknown final CPU/RSS measurements remain unknown. Save input/source/config
hashes and every attempt, including cap failures. Do not increase a cap to
obtain a favorable result.

An expansion of this factorial component screen to all six cloth and six DT4D
fields and additional bounds needs a separately frozen plan; the complete-codec
benchmark already covers those mesh fields and three mesh bounds. Report
paired per-field outcomes before aggregate sizes, including losses, and retain
the distinction between a selector win, a temporal-representation win and a
DP-allocation win. If temporal sparsification only helps the smooth/growing
regime, that is an informative conditional result. A practical framework can
remain valuable when its strongest branch is an existing compressor.
