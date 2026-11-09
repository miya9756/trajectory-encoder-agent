# Shared temporal knots and complete-packet reranking

This experiment asks whether coherent trajectories benefit from common temporal boundaries, and whether selecting a path using its actual entropy-coded packet helps beyond an additive-byte DP. The experiment separates those questions from improvements to spatial ordering, model fitting or the MDZ numerical core.

## A shared finite graph

Take a fixed group of `G <= 32` original XYZ rows and their original float64 sample clock. All rows must be present at all sample times. Candidate vertices are the original frame indices. For `T <= 64`, every interval is considered. Longer runs use the existing native family: intervals of at most `max_span=16` steps, geometrically doubled lengths and every interval ending at the last frame.

Every row uses the same quantization origin within its group and `q = epsilon / (2 sqrt(3))`. Endpoints are quantized once. On each interval `(a,b)`, the unchanged native proposal kernel tries constant, linear, quadratic and cubic endpoint-constrained least-squares pieces, quantizes their controls and checks decoded maximum Euclidean error after the source-dtype cast. A constant piece requires equal canonical endpoints. An interval is a shared edge only if every row admits a piece. Row `i` keeps its lowest admitted degree `d_i(a,b)`.

The graph is directed and acyclic. It contains deterministic quantized proposals, rather than every mathematically feasible polynomial. Position continuity follows from shared canonical endpoints; general tangent continuity and between-sample fidelity are not certified.

## The additive objective and K-best paths

An independent span stores its int32 end index, one degree byte and `d_i` XYZ integer control vectors beyond the shared start endpoint. With integer-coordinate width `w`, its variable record cost is

```text
c_i(a,b) = 5 + 3 w d_i(a,b).
```

A shared span stores one end index, `G` degree bytes and the per-row controls:

```text
c_group(a,b) = 4 + G + 3 w sum_i d_i(a,b).
```

Each row's seed and the group clock are fixed for any path. Therefore an ordinary shortest-path recurrence exactly minimizes the additive shared record cost over the admitted graph. Keeping at most `K=8` best prefixes per endpoint yields the K best additive paths in that graph. A discarded worse prefix cannot improve an additive path using the same suffix. Stable ties use span count, predecessor and predecessor rank.

This guarantee concerns the finite admitted graph and the specified additive cost. It does not optimize endpoints jointly, enumerate alternative handle fits or degrees, or certify coefficient infeasibility after an LS proposal fails.

## What “entropy-aware” means here

For each of the at most eight complete paths, regenerate its admitted controls and serialize a complete group packet using the same minimal decoder metadata and Zstd level 3. Compare the actual byte lengths. Retain the additive rank-zero packet and prefer it on byte ties. Allocator names, timing and search diagnostics remain in external evidence, so a shorter label cannot win the storage comparison.

The field stores original-row groups in their original order, with exact lengths/offsets. The encoder retains the complete additive field witness and checks final framing too. The mesh wrapper stores the same lossless topology across all four temporal arms. All decoder side information counts.

Entropy coding couples records: the least additive-byte path need not give the smallest compressed packet. Evaluating complete packets addresses that discrepancy for a bounded catalogue; it supplies no global entropy-byte optimum. Sharing may also hurt because a difficult trajectory forces a breakpoint on the rest of its group. Fewer distinct boundary indices need not mean fewer control vectors or final bytes.

## Controls and practical acceptance

The independent greedy and independent DP arms use the unchanged native proposal/fitting kernels, the same original-row groups of 32, `max_span=16`, quantization ratio `.5`, absolute integer layouts, Zstd3 and common outer group/mesh framing. Their decoder metadata is allocator-neutral. The shared-additive and shared-entropy arms use the same shared format. Thus entropy versus additive isolates reranking within that representation; shared versus independent additionally changes the partition constraint and necessary record layout.

Direct authored MDZ and the live four-way shipped MDZ selector provide practical full-field controls using their current formats and coding contexts. Their complete model/permutation/seed/clock/topology costs and selection work remain charged. These are fresh measurements on the same new inputs. Equal maximum-error ceilings allow different actual RMS, which is reported separately.

Every accepted packet must be freshly decoded and audited against every original source observation. Decoder workers perform one source-free warmup and three timed source-free decodes before loading original arrays. Encoder timing includes search, packet formation, decoding and source acceptance. A declared synthetic warmup precedes verified timing and remains charged to total process/study resources. Partial or failed cases cannot supply winning aggregate bytes.

## What this experiment found

All 72 cases pass. Complete-packet reranking saves only **0.064–0.160%** versus shared additive allocation. Compared with independent DP, shared reranking is **0.68% and 0.84% larger** at the two tighter ceilings and **0.19% smaller** at the loosest ceiling. It uses **3.65–3.81 times** the shipped selector's bytes at the same hard ceilings, missing the predeclared practical target at all three bounds. The [full measured report](../benchmarks/shared-temporal-knots/README.md) retains exact sizes, actual RMS, timings and every field.

Shared decoding is faster through these current implementations: at the middle ceiling, four-field decode time is 0.111 s versus 0.349 s for independent DP and 0.376 s for the shipped selector. MDZ includes external process launch and temporary I/O; the native shared and independent layouts/decoder loops differ. These are observed adapter/format costs, without an intrinsic MDZ-kernel or isolated shared-knot speed claim. Encoding has one measurement per field, and decoding has three timed replays after a warmup.

Actual RMS also differs. Sharing often leaves more fitting accuracy than required and stores more control vectors than independent DP. The experiment therefore does not demonstrate matched-RMS dominance or exhaust coherence-aware groupings and representations with per-track exceptions. It evaluates the frozen original-row groups of 32. Existing shipped defaults remain appropriate for storage on these fields; the shared prototype stays opt-in for further controlled experiments.

## Frozen holdout and limits

The input recipe selects four DT4D humanoid subjects absent from retained project/workspace structured experiment records, excluding all previously used subject prefixes and raw/prepared source hashes. Within the first four eligible unseen subjects, the shortest complete animation is selected using headers only, with a lexical tie rule. All original vertices, frames and faces remain. This is a subject-disjoint holdout within one corpus, not evidence over all trajectory domains or unrecorded external activity. The source format has no physical timestamps: exact canonical float64 frame indices are preserved.

The finite plan is four complete fields × three existing `epsilon/D0` ceilings `(0.0001,0.0005,0.001)` × six methods: 72 cases. It is fixed before compression, with one encode and three isolated timed decodes per case. No completed case is retried or tuned from its outcome. The predeclared practical target is at least 5% fewer aggregate complete bytes than the shipped selector, with at most twice its verified encoding time, full coverage and unchanged error/resource requirements. This is an engineering target, not a statistical significance threshold.

Numerical work is serial on one CPU/thread. Declared work is 256 MiB, each worker and optional serial author child has a 768 MiB address-space cap, the controller has a 384 MiB soft cap, phases have 120 CPU/wall seconds and the study has 3,600 wall seconds and 2 GiB disk including a 272 MiB reserve. The new library additionally limits each request to 88 wall seconds. Initial admission/search ceilings are fixed from source shapes before any compression: 20 million fitting calls and two billion conservative fitting/error sample visits, including selected-path regeneration. Process limits cover JIT/native allocations beyond declared array work. Exhaustion remains a visible failed case.

## Attribution and relationship to prior work

- Cox, *Curve Fitting with Piecewise Polynomials* (1971), [DOI](https://doi.org/10.1093/imamat/8.1.36), establishes the longstanding free-knot/DP setting. A shortest-path allocation recurrence alone is not a new research claim.
- Cecchi et al., [SPOP, EUSIPCO 2025](https://eurasip.org/Proceedings/Eusipco/Eusipco2025/pdfs/0002687.pdf), studies DP for continuous quadratic splines with derivative constraints. Its objective/state and continuity differ from this quantized hard-error admitted-arc grammar. The [matched allocation study](../benchmarks/knot-allocation/README.md) preserves the actual author-code comparison.
- Kitsios et al., [Sim-Piece, PVLDB 2023](https://www.vldb.org/pvldb/vol16/p1910-liakos.pdf) and [Mix-Piece, VLDB Journal 2024](https://www2.aueb.gr/users/kotidis/Publications/mixpiece.pdf), establish the importance of jointly storing related segments and measuring storage beyond segment counts. Their parameter-sharing algorithms are not implemented or renamed here; shared temporal boundary indices are a different grouping constraint.
- Zhao et al., *MDZ: An Efficient Error-Bounded Lossy Compressor for Molecular Dynamics*, ICDE 2022, [published record](https://scholarsmine.mst.edu/comsci_facwork/1253/), supplies the unchanged authored reference core. Our [MDZ attribution](../demos/cloth/mdz-hybrids/attribution.md) distinguishes authored prediction/quantization/coding from first-party wrappers and finite selection.

The implementation reuses the project's existing quantized native proposals and extends its bounded K-best packet-reranking idea to shared partitions. It is an experiment about the interaction of representation and storage, with no claim of inventing DP, temporal sparsification, shared segmentation or entropy coding.
