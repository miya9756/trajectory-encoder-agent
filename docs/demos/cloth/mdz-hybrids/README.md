# MDZ compositions: measured gains and complementarity

At ε/D = 0.05%, the calibrated portfolio stores 3,466,271 complete bytes (18.37× raw compression), 33.11% less than the native workflow. Adding direct MDZ to that native workflow saves 15.10% storage. Adding the two calibrated wrapper families beyond that portfolio saves 21.22% more. These measured gains separate MDZ integration from complementarity between our wrappers. At this budget the portfolio chooses ordering/morton for 3/6 clips and model/lattice for 3/6 clips.

![Measured rate–distortion points](rd-curve.png)

## Prior resource study

The preserved V1 study has status complete: 24/36 passing trials and 12 failures. Its 512 MiB worker cap made the fitted-model family ineligible on calibration. V2 rebalances the same 2 GiB combined address-space ceiling to 512 MiB parent + 768 MiB worker + 768 MiB author child; the finite profiles and algorithms stay fixed, with calibration repeated before any fitted-model evaluation. The prior ordering results also reuse these already-seen six cases. V1 is retained as a resource failure record, not replaced with invented model results.

## Reusable API integration

The reusable portfolio API also passed a fresh dispatch/source audit on one calibration clip (garment_anim_all__sim_00054, 403,916 bytes, selected model). This is an integration check only; it adds no evaluation or RD point. See the copied pipeline-smoke.json evidence and [usage.md](usage.md).

## Scope

The same six already-seen cloth clips retain all 240 frames, every original float32 XYZ, vertex ID, float64 time and static triangle. ε is measured against the initial-frame bounding-box diagonal D. Complete archive bytes include all predictor models, seeds, permutations, MDZ streams/settings, clock, topology and headers. Native point policies use 128-track packets; mesh-graph and MDZ see whole fields. This remains an experimental bounded mesh pipeline, not a demonstrated million-trajectory deployment.

## Portfolio interpretation

Each portfolio takes the smallest passing complete archive per clip from its declared fixed families. Exact byte ties follow the reusable API priority: native witness, direct MDZ, fitted model, then ordering. Files already identify their decoder kind, so this selection adds no decoder side information and no new wrapper bytes. Portfolios recombine saved archives; candidate encoding time is not free, and these tables make no speedup claim. Compare native + direct MDZ with the expanded portfolio to isolate new complementarity; a gain from adding MDZ alone is not a new MDZ improvement.

## Calibration

The two ordering profiles and four fitted-model profiles were fixed before calibration. One profile per family is chosen only by summed passing complete bytes on exactly three calibration clips, then frozen for all evaluation tolerances. All calibration rows and trial failures remain below; no evaluation-selected profiles or unseen-data generalization are claimed.

## Rate–distortion definition

RD x = 100 × sqrt(Σᵢ nᵢ (RMSᵢ/Dᵢ)² / Σᵢ nᵢ); y = 8 × Σ complete bytes / Σ nᵢ, where nᵢ counts vertex-time samples. The three points per method reuse saved fixed-max-error trials, not a new RD optimization sweep or matched-RMS search. Connecting lines guide the eye. Errors are source-world units; normal p95 is per clip over jointly nondegenerate face-time samples. No unsampled-time, collision or normal-preservation guarantee is implied.

## Resource bounds

Observed 54/54 passing trials in 121.3 seconds study wall time; maximum reported individual-process peak RSS 270.3 MiB, not summed concurrent RSS. Trials use one CPU, 90-second CPU and 90-second wall caps, a 3,600-second study cap and 768 MiB study disk cap. Concurrent address-space caps total 2 GiB: 512 MiB parent + 768 MiB worker + 768 MiB author child. Frozen source, binary and evidence checks passed.

## MDZ attribution

MDZ: Kai Zhao, Sheng Di, Danny Perez, Xin Liang, Zizhong Chen, and Franck Cappello. MDZ: An Efficient Error-bounded Lossy Compressor for Molecular Dynamics. ICDE 2022, pp. 27–40. DOI: [10.1109/ICDE53745.2022.00007](https://doi.org/10.1109/ICDE53745.2022.00007). Our wrappers compose fitted predictors or a vertex permutation with the unchanged authored MDZ core and our transport; they are not original MDZ contributions or its official archive format. MT means Multilevel Time-Based compression. Source pin: [db2eca3ea8ae526ee1328649a1caf1a691b45873](https://github.com/szcompressor/SZ3/tree/db2eca3ea8ae526ee1328649a1caf1a691b45873/tools/mdz). See [attribution.md](attribution.md), [references.bib](references.bib), and [pipeline usage](usage.md).

## Where storage gains arise

| ε / D | Add direct MDZ to native | Add wrappers beyond native + MDZ | Combined vs direct MDZ |
| --- | --- | --- | --- |
| 0.01% | 8.54% | 22.50% | 22.57% |
| 0.05% | 15.10% | 21.22% | 21.22% |
| 0.1% | 16.90% | 19.95% | 19.95% |

## Three error budgets

| ε / D | Method / portfolio | Complete bytes | Raw / archive | Passing clips |
| --- | --- | --- | --- | --- |
| 0.01% | Native 10-policy | 8,299,240 | 7.67× | 6/6 |
| 0.05% | Native 10-policy | 5,182,375 | 12.29× | 6/6 |
| 0.1% | Native 10-policy | 4,039,260 | 15.76× | 6/6 |
| 0.01% | Direct authored MDZ | 7,597,490 | 8.38× | 6/6 |
| 0.05% | Direct authored MDZ | 4,399,695 | 14.47× | 6/6 |
| 0.1% | Direct authored MDZ | 3,356,656 | 18.97× | 6/6 |
| 0.01% | Ordered MDZ | 6,350,354 | 10.03× | 6/6 |
| 0.05% | Ordered MDZ | 3,714,353 | 17.14× | 6/6 |
| 0.1% | Ordered MDZ | 2,842,908 | 22.40× | 6/6 |
| 0.01% | Model + MDZ | 6,520,504 | 9.77× | 6/6 |
| 0.05% | Model + MDZ | 3,797,497 | 16.77× | 6/6 |
| 0.1% | Model + MDZ | 2,917,809 | 21.82× | 6/6 |
| 0.01% | Native + MDZ | 7,590,730 | 8.39× | 6/6 |
| 0.05% | Native + MDZ | 4,399,695 | 14.47× | 6/6 |
| 0.1% | Native + MDZ | 3,356,656 | 18.97× | 6/6 |
| 0.01% | All four families | 5,882,470 | 10.82× | 6/6 |
| 0.05% | All four families | 3,466,271 | 18.37× | 6/6 |
| 0.1% | All four families | 2,687,126 | 23.70× | 6/6 |

## Calibration profile selection

| Family | Profile | Passes | Three-clip complete bytes | Eligibility |
| --- | --- | --- | --- | --- |
| model | translation | 3/3 | 2,128,769 | eligible |
| model | affine | 3/3 | 1,929,125 | eligible |
| model | lattice | 3/3 | 1,918,750 | selected |
| model | lowrank4 | 3/3 | 2,320,133 | eligible |
| ordering | morton | 3/3 | 1,856,749 | selected |
| ordering | motion | 3/3 | 2,425,699 | eligible |

## Every calibration trial

| Clip | Family | Profile | Status | Complete bytes |
| --- | --- | --- | --- | --- |
| garment_anim_all__sim_00054 | model | translation | pass | 462,745 |
| garment_anim_all__sim_00054 | model | affine | pass | 399,407 |
| garment_anim_all__sim_00054 | model | lattice | pass | 403,916 |
| garment_anim_all__sim_00054 | model | lowrank4 | pass | 518,013 |
| grasp_all_case1__sim_00575 | model | translation | pass | 1,302,308 |
| grasp_all_case1__sim_00575 | model | affine | pass | 1,148,584 |
| grasp_all_case1__sim_00575 | model | lattice | pass | 1,131,425 |
| grasp_all_case1__sim_00575 | model | lowrank4 | pass | 1,264,464 |
| collision_all_static_1k__sim_00265 | model | translation | pass | 363,716 |
| collision_all_static_1k__sim_00265 | model | affine | pass | 381,134 |
| collision_all_static_1k__sim_00265 | model | lattice | pass | 383,409 |
| collision_all_static_1k__sim_00265 | model | lowrank4 | pass | 537,656 |
| garment_anim_all__sim_00054 | ordering | morton | pass | 441,602 |
| garment_anim_all__sim_00054 | ordering | motion | pass | 478,882 |
| grasp_all_case1__sim_00575 | ordering | morton | pass | 950,708 |
| grasp_all_case1__sim_00575 | ordering | motion | pass | 1,477,006 |
| collision_all_static_1k__sim_00265 | ordering | morton | pass | 464,439 |
| collision_all_static_1k__sim_00265 | ordering | motion | pass | 469,811 |

## Per clip at 0.05%

| Clip | Method → selected archive | Complete bytes | Max L2 | RMS | Normal p95 |
| --- | --- | --- | --- | --- | --- |
| garment_anim_all__sim_00023 | Native 10-policy → native/mesh-graph | 1,029,450 | 0.000501048 | 0.000291937 | 3.043° |
| garment_anim_all__sim_00023 | Direct authored MDZ → direct-MDZ | 792,143 | 0.000528188 | 0.00030699 | 3.212° |
| garment_anim_all__sim_00023 | Ordered MDZ → ordering/morton | 647,473 | 0.000529255 | 0.0003072 | 3.212° |
| garment_anim_all__sim_00023 | Model + MDZ → model/lattice | 729,179 | 0.000529653 | 0.000306766 | 3.206° |
| garment_anim_all__sim_00023 | Native + MDZ → direct-MDZ | 792,143 | 0.000528188 | 0.00030699 | 3.212° |
| garment_anim_all__sim_00023 | All four families → ordering/morton | 647,473 | 0.000529255 | 0.0003072 | 3.212° |
| garment_anim_all__sim_00022 | Native 10-policy → native/mesh-graph | 644,247 | 0.000443636 | 0.000256529 | 2.026° |
| garment_anim_all__sim_00022 | Direct authored MDZ → direct-MDZ | 544,951 | 0.000468065 | 0.000270697 | 2.135° |
| garment_anim_all__sim_00022 | Ordered MDZ → ordering/morton | 506,088 | 0.000468476 | 0.000271769 | 2.159° |
| garment_anim_all__sim_00022 | Model + MDZ → model/lattice | 488,711 | 0.000466982 | 0.000271027 | 2.156° |
| garment_anim_all__sim_00022 | Native + MDZ → direct-MDZ | 544,951 | 0.000468065 | 0.000270697 | 2.135° |
| garment_anim_all__sim_00022 | All four families → model/lattice | 488,711 | 0.000466982 | 0.000271027 | 2.156° |
| grasp_all_case1__sim_00437 | Native 10-policy → native/temporal | 1,634,353 | 0.000540022 | 0.000281787 | 2.181° |
| grasp_all_case1__sim_00437 | Direct authored MDZ → direct-MDZ | 1,517,954 | 0.000535827 | 0.000311268 | 2.882° |
| grasp_all_case1__sim_00437 | Ordered MDZ → ordering/morton | 1,036,643 | 0.00053588 | 0.000311746 | 2.882° |
| grasp_all_case1__sim_00437 | Model + MDZ → model/lattice | 1,242,997 | 0.000536502 | 0.000310682 | 2.877° |
| grasp_all_case1__sim_00437 | Native + MDZ → direct-MDZ | 1,517,954 | 0.000535827 | 0.000311268 | 2.882° |
| grasp_all_case1__sim_00437 | All four families → ordering/morton | 1,036,643 | 0.00053588 | 0.000311746 | 2.882° |
| grasp_all_case1__sim_00855 | Native 10-policy → native/temporal | 766,374 | 0.000525897 | 0.000239809 | 1.977° |
| grasp_all_case1__sim_00855 | Direct authored MDZ → direct-MDZ | 576,670 | 0.000522974 | 0.000303317 | 3.043° |
| grasp_all_case1__sim_00855 | Ordered MDZ → ordering/morton | 528,333 | 0.000523763 | 0.000303385 | 3.049° |
| grasp_all_case1__sim_00855 | Model + MDZ → model/lattice | 571,499 | 0.000523214 | 0.00030268 | 3.045° |
| grasp_all_case1__sim_00855 | Native + MDZ → direct-MDZ | 576,670 | 0.000522974 | 0.000303317 | 3.043° |
| grasp_all_case1__sim_00855 | All four families → ordering/morton | 528,333 | 0.000523763 | 0.000303385 | 3.049° |
| collision_all_static_1k__sim_00759 | Native 10-policy → native/temporal | 371,850 | 0.000707102 | 0.000271435 | 2.057° |
| collision_all_static_1k__sim_00759 | Direct authored MDZ → direct-MDZ | 251,173 | 0.000701746 | 0.000397482 | 2.716° |
| collision_all_static_1k__sim_00759 | Ordered MDZ → ordering/morton | 265,650 | 0.000701746 | 0.000397482 | 2.716° |
| collision_all_static_1k__sim_00759 | Model + MDZ → model/lattice | 231,084 | 0.000703913 | 0.00039439 | 2.737° |
| collision_all_static_1k__sim_00759 | Native + MDZ → direct-MDZ | 251,173 | 0.000701746 | 0.000397482 | 2.716° |
| collision_all_static_1k__sim_00759 | All four families → model/lattice | 231,084 | 0.000703913 | 0.00039439 | 2.737° |
| collision_all_static_1k__sim_00204 | Native 10-policy → native/temporal | 736,101 | 0.000707105 | 0.000358275 | 2.709° |
| collision_all_static_1k__sim_00204 | Direct authored MDZ → direct-MDZ | 716,804 | 0.000702751 | 0.000398215 | 2.711° |
| collision_all_static_1k__sim_00204 | Ordered MDZ → ordering/morton | 730,166 | 0.000702751 | 0.000398215 | 2.711° |
| collision_all_static_1k__sim_00204 | Model + MDZ → model/lattice | 534,027 | 0.000702257 | 0.000392956 | 2.704° |
| collision_all_static_1k__sim_00204 | Native + MDZ → direct-MDZ | 716,804 | 0.000702751 | 0.000398215 | 2.711° |
| collision_all_static_1k__sim_00204 | All four families → model/lattice | 534,027 | 0.000702257 | 0.000392956 | 2.704° |

## Prior resource-study failures

| Trial | Status | Error type | Reason |
| --- | --- | --- | --- |
| 000-model-garment_anim_all__sim_00054-0.0005-translation | budget_failure | MemoryError | Unable to allocate 19.2 MiB for an array with shape (3, 240, 3495) and data type float64 |
| 001-model-garment_anim_all__sim_00054-0.0005-affine | budget_failure | MemoryError | Unable to allocate 19.2 MiB for an array with shape (3, 240, 3495) and data type float64 |
| 002-model-garment_anim_all__sim_00054-0.0005-lattice | budget_failure | MemoryError | Unable to allocate 19.2 MiB for an array with shape (838800, 3) and data type float64 |
| 003-model-garment_anim_all__sim_00054-0.0005-lowrank4 | budget_failure | MemoryError | Unable to allocate 19.2 MiB for an array with shape (838800, 3) and data type float64 |
| 004-model-grasp_all_case1__sim_00575-0.0005-translation | budget_failure | MemoryError | Unable to allocate 22.0 MiB for an array with shape (3, 240, 4000) and data type float64 |
| 005-model-grasp_all_case1__sim_00575-0.0005-affine | budget_failure | MemoryError | Unable to allocate 22.0 MiB for an array with shape (3, 240, 4000) and data type float64 |
| 006-model-grasp_all_case1__sim_00575-0.0005-lattice | budget_failure | MemoryError | Unable to allocate 11.0 MiB for an array with shape (960000, 3) and data type float32 |
| 007-model-grasp_all_case1__sim_00575-0.0005-lowrank4 | budget_failure | MemoryError | Unable to allocate 11.0 MiB for an array with shape (960000, 3) and data type float32 |
| 008-model-collision_all_static_1k__sim_00265-0.0005-translation | budget_failure | MemoryError | Unable to allocate 19.8 MiB for an array with shape (3, 240, 3600) and data type float64 |
| 009-model-collision_all_static_1k__sim_00265-0.0005-affine | budget_failure | MemoryError | Unable to allocate 19.8 MiB for an array with shape (3, 240, 3600) and data type float64 |
| 010-model-collision_all_static_1k__sim_00265-0.0005-lattice | budget_failure | MemoryError | Unable to allocate 19.8 MiB for an array with shape (864000, 3) and data type float64 |
| 011-model-collision_all_static_1k__sim_00265-0.0005-lowrank4 | budget_failure | MemoryError | Unable to allocate 19.8 MiB for an array with shape (864000, 3) and data type float64 |

No V2 trial failures were recorded.

[native-evaluation.json](evidence/native-evaluation.json) · [mdz-hrtc-reference.json](evidence/mdz-hrtc-reference.json) · [hybrid-study.json](evidence/hybrid-study.json) · [prior-study-v1.json](evidence/prior-study-v1.json) · [prior-measured-source.zip](evidence/prior-measured-source.zip) · [measured-source.zip](evidence/measured-source.zip) · [archive-validation.json](evidence/archive-validation.json) · [pipeline-smoke.json](evidence/pipeline-smoke.json)

Regenerate with scripts/build_mdz_hybrid_report.py --help; copied evidence paths are accepted directly.
