# Shared temporal knots on unseen complete fields

**72/72 cases pass**; study status: `complete`. Four subject-disjoint complete DT4D fields contain **1,168,635 original XYZ observations**. All original vertices, frames, row identities, source dtype, canonical frame-index clocks and faces remain in scope.

This fixed original-row grouping misses the predeclared practical target at all three ceilings. Packet reranking saves 0.064–0.160% versus shared additive allocation, while the resulting archives use 3.65–3.81× the shipped selector’s bytes at the same hard ceilings. The codec remains experimental.

![Actual distortion, complete rate and verified encoder/decoder cost.](figures/rd-performance.png)

[Standalone report](report.html) · [Aggregate CSV](aggregate.csv) · [Every field/case](cases.csv) · [Paired comparisons](comparisons.csv) · [Normalized evidence](summary.json)

## Complete storage and speed at the common hard ceilings

Each row sums all four complete fields at one maximum-error ceiling. RMS is observation-weighted after source-dtype decoding. E sums one verified encode per field; D sums three-replay source-free decode medians. A failed or missing field makes that aggregate ineligible; partial bytes and timings are not credited. These are current end-to-end adapter/format timings, not intrinsic MDZ kernel speeds or isolated shared-knot effects: MDZ decoding includes authored process launch and temporary I/O, while the native formats/layouts and decoder loops differ.

| Method | ε / D0 | Pass | Complete B | bits / XYZ | RMS / D0 (%) | Verified E (s) | Isolated D (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Independent greedy | 0.01% | 4/4 | 8,023,863 | 54.928 | 0.003161 | 5.517 | 0.3627 |
| Independent greedy | 0.05% | 4/4 | 5,177,561 | 35.443 | 0.023198 | 4.395 | 0.3513 |
| Independent greedy | 0.1% | 4/4 | 4,025,863 | 27.559 | 0.048771 | 3.687 | 0.3380 |
| Independent byte DP | 0.01% | 4/4 | 7,826,529 | 53.577 | 0.003699 | 14.715 | 0.3644 |
| Independent byte DP | 0.05% | 4/4 | 4,959,299 | 33.949 | 0.025234 | 14.422 | 0.3488 |
| Independent byte DP | 0.1% | 4/4 | 3,858,772 | 26.416 | 0.052805 | 14.073 | 0.3367 |
| Shared additive DP | 0.01% | 4/4 | 7,884,559 | 53.974 | 0.002745 | 3.587 | 0.1291 |
| Shared additive DP | 0.05% | 4/4 | 5,008,111 | 34.283 | 0.020601 | 4.323 | 0.1120 |
| Shared additive DP | 0.1% | 4/4 | 3,857,560 | 26.407 | 0.043608 | 4.753 | 0.0967 |
| Shared packet reranking | 0.01% | 4/4 | 7,879,514 | 53.940 | 0.002745 | 6.025 | 0.1325 |
| Shared packet reranking | 0.05% | 4/4 | 5,000,852 | 34.234 | 0.020621 | 6.052 | 0.1106 |
| Shared packet reranking | 0.1% | 4/4 | 3,851,383 | 26.365 | 0.043502 | 6.272 | 0.0982 |
| MDZ author core | 0.01% | 4/4 | 2,262,449 | 15.488 | 0.005770 | 3.630 | 0.4053 |
| MDZ author core | 0.05% | 4/4 | 1,379,575 | 9.444 | 0.028866 | 3.603 | 0.3697 |
| MDZ author core | 0.1% | 4/4 | 1,075,901 | 7.365 | 0.057728 | 3.583 | 0.4139 |
| ★ Shipped MDZ selector | 0.01% | 4/4 | 2,158,893 | 14.779 | 0.005772 | 10.308 | 0.3936 |
| ★ Shipped MDZ selector | 0.05% | 4/4 | 1,312,045 | 8.982 | 0.028859 | 10.016 | 0.3761 |
| ★ Shipped MDZ selector | 0.1% | 4/4 | 1,038,941 | 7.112 | 0.057721 | 9.910 | 0.4046 |

## Does it meet the predeclared practical target?

The target is at least **5% fewer complete bytes** than the live shipped selector, at **at most 2× verified encoding time**, at the same hard ceiling and full coverage. This is an engineering gate, not a statistical-significance test. It is met at **0/3 ceilings**; 0 are unknown because a required complete comparison is absent.

| ε / D0 | Shared entropy vs selector: byte saving | Encoding ratio | Gate met |
| --- | --- | --- | --- |
| 0.01% | -264.98% | 0.58× | no |
| 0.05% | -281.15% | 0.60× | no |
| 0.1% | -270.70% | 0.63× | no |

## What sharing and entropy reranking contribute

![Controlled temporal storage, packet-reranking gains and stored controls.](figures/allocation-ablation.png)

The four temporal arms share groups of 32 original rows, the existing admitted interval family with `max_span=16`, `q = epsilon / (2 sqrt(3))`, quantized endpoint-constrained LS proposals, absolute integer records, Zstd3 and the same field/topology framing. Independent greedy/DP use unchanged native fitting kernels and allocator-neutral decoder headers. Shared intervals additionally constrain all rows to common boundaries and change necessary breakpoint-record storage. Consequently shared-versus-independent differences are representation-plus-allocation results, rather than a pure boundary-count effect.

Entropy versus shared-additive is the clean reranking ablation: up to eight additive paths compete using actual complete group packet bytes. Exact rank-zero packet and additive field SHA witnesses bind the separately measured additive arm. The complete additive field remains eligible; final framing also has a fallback. Allocator names and search diagnostics are outside stored decoder metadata. This is a finite packet-reranking heuristic with no global entropy-byte guarantee.

| ε / D0 | Entropy byte saving vs additive | Groups using nonzero rank | Additive XYZ controls | Entropy XYZ controls |
| --- | --- | --- | --- | --- |
| 0.01% | 0.064% | 280/355 | 1,016,314 | 1,016,300 |
| 0.05% | 0.145% | 260/355 | 733,246 | 733,336 |
| 0.1% | 0.160% | 247/355 | 596,001 | 596,157 |

Stored-control counts include each row seed and every interior/end control. They are not retained original-sample counts. Equal maximum-error ceilings allow different attained RMS. Complete original-time Euclidean error is certified; general tangent accuracy, derivative continuity and between-sample accuracy are outside this experiment.

## Fields, provenance and bounded execution

| Original subject/animation | Vertices | Frames | Observed XYZ | D0 (source units) |
| --- | --- | --- | --- | --- |
| bigvegas_JazzDancing | 3,711 | 71 | 263,481 | 2.9226263 |
| mremireh_BreakdanceReady | 2,534 | 64 | 162,176 | 2.5153552 |
| peasantgirl_ZombieBiting | 2,654 | 209 | 554,686 | 2.3600652 |
| peasantman_CrouchToStand | 2,414 | 78 | 188,292 | 2.0268011 |

Unseen means absent from retained structured experiments in this project/workspace, with conservative subject exclusion; not proof of never being inspected in an unrecorded external activity.

Selection used original-source identity and headers before coordinate decoding/compression: first four eligible unseen subjects, then the shortest complete animation per subject with lexical ties. This is one subject-disjoint corpus holdout, with no claim about unrecorded external use or other trajectory domains.

Numerical work is serial on one CPU/thread, with 256 MiB declared work, 768 MiB worker and optional serial authored-child address-space caps, a 384 MiB soft controller cap, 120-second phase CPU/wall caps, an 88-second library request cap, 60-second synthetic warmup cap, 3,600-second study wall budget and 2 GiB study disk cap including a 272 MiB reserve. The shared search caps are 20 million fitting calls and two billion conservative sample visits, including path regeneration. Recorded maximum individual-process RSS is **373.39 MiB**; this is not a summed process-tree peak. Failed cases and resource exhaustion remain visible. No completed scientific case is retried or tuned from its outcome.

The standalone HTML embeds its figures/data and needs no server, numerical arrays or decoder. The report builder loads metadata only, verifies the frozen source ZIP and raw worker/request/replay bindings, then recomputes every point. [Input/output hashes](source-manifest.json) and [portable original metadata/source bundle](evidence/study-metadata.zip) preserve the exact evidence. Packet binaries remain in their original local study directories and are identified by their saved hashes.

To rebuild without refitting, extract the metadata bundle to a fresh directory:

```sh
python -m zipfile -e docs/benchmarks/shared-temporal-knots/evidence/study-metadata.zip /path/to/shared-metadata
python scripts/build_shared_knots_report.py --study-dir /path/to/shared-metadata --output-dir /path/to/new-report
```

[Mathematical method and primary references](../../research/shared-temporal-knots.md) · [Experimental library/decoder guide](../../guides/shared-temporal-knots.md) · [Independent validation](../../development/validation/shared-knots/README.md)

MDZ prediction/quantization/coding remains the pinned authored algorithm; Morton/lattice wrappers and the finite selector retain their existing attribution. DP segmentation, temporal sparsification and joint segment-storage ideas have prior work. The method note cites Cox, SPOP/SplineOP, Sim-Piece/Mix-Piece and MDZ. This experiment adds evidence about shared partitions and bounded packet reranking; it does not establish universal SOTA or promote the new codec into default portfolios.
