# Morton + lattice + MDZ: measured composition

At ε/D = 0.05%, fixed Morton + lattice + MDZ uses 3,553,396 complete bytes (17.92× raw compression), 4.33% fewer bytes than Morton + MDZ and 6.43% fewer bytes than lattice + MDZ. It uses 2.51% more bytes than the previous portfolio. Adding this fixed family to the previous four-family portfolio gives 3,377,687 bytes (18.85×), 2.56% fewer bytes than the previous portfolio. At this bound the expanded portfolio selects the new composition for 2/6 clips. The fixed-method result and this additional selection gain are reported separately.

![Actual decoded rate–distortion points](rd-curve.png)

## Temporal sparsification in context

Temporal sparsification remains a strong native component. At the middle bound it stores 5,419,546 bytes, 26.35% less than delta and 21.20% less than delta2, and supplies 4/6 native-workflow winners. Its actual weighted RMS/D is 0.022648%, versus 0.028598% for direct MDZ. Direct MDZ's smaller archive at the same maximum-error ceiling does not establish RD dominance over temporal sparsification. Native point policies use 128-track packets; these MDZ methods use whole-field context and all 240 frames. Context and packet sizes differ, so these results do not isolate an intrinsic advantage of either temporal sparsity or prediction. Saved archive headers additionally quantify stored polynomial controls below; these include interior polynomial controls, so they must not be labeled original position knots. The shared compressed payload does not isolate per-component compressed costs. The saved headers count 1,104,381 stored control vectors for 5,262,480 dense position vectors (20.99%, a 79.01% vector-count reduction). Packet headers total 189,175 bytes (3.49% of the complete archive); the jointly compressed payload is 5,017,031 bytes. These measurements support substantial temporal sparsification; header bytes alone do not explain the storage difference from MDZ. See the exact [header-only inspection](evidence/temporal-header-stats.json), performed without source positions, payload decompression or trajectory decoding.

## Scope

All results reuse the same six already-seen cloth clips, every original float32 XYZ sample, all 240 frames, original vertex identities, exact float64 timestamps and static triangles. D is each clip's initial-frame bounding-box diagonal. Complete bytes include seeds, models, permutations, author streams/settings, clock, topology and headers. This is an incremental cloth development experiment, not unseen-data generalization or a demonstrated million-trajectory deployment.

## Fixed profile and calibration

The new combined family has one predeclared profile, morton-lattice: a spatial Morton permutation plus the existing fitted lattice predictor and authored MDZ residual engine. It was fixed before these new calibration/evaluation trials; no evaluation profile search is performed. Three calibration clips test eligibility, followed by six clips at three bounds. The earlier lattice and Morton families retain the profiles chosen on their earlier calibration. A lattice field predictor is distinct from MDZ's scalar coordinate levels; all of MDZ's authored adaptive prediction, quantization and entropy coding remain credited to MDZ.

## Actual portfolio API integration

The reusable API compared all five families on calibration clip garment_anim_all__sim_00054, selected combined at 374,698 bytes, and passed a fresh dispatch/source audit. This is one integration check, not a new evaluation point or a measured whole-evaluation encoding-time claim.

## Portfolio interpretation

The previous portfolio selects among native, direct MDZ, lattice + MDZ and Morton + MDZ complete archives. The expanded portfolio adds the new fixed composition. Each choice retains the smallest passing complete archive verbatim; ties retain that stated family order. Existing archive kind tags identify decoders, so no additional portfolio wrapper or uncounted per-clip routing stream is needed. These are recombinations of saved audited candidates, not new encoding trials or a free search-time gain. Candidate encoding costs are additional, and no speedup claim is made.

## Measured rate–distortion

RD x = 100 × sqrt(Σᵢ nᵢ (RMSᵢ / Dᵢ)² / Σᵢ nᵢ); y = 8 × Σ complete bytes / Σ nᵢ, where nᵢ is the number of vertex-time samples. The plotted values use actual decoded RMS, not requested tolerances. Three saved maximum-error bounds do not constitute a matched-RMS sweep; connecting lines only guide the eye. Errors are in source-world units, without an assumed physical scale. Per-clip normal p95 measures jointly nondegenerate corresponding face-time samples. No intermediate-time, normal-preservation, collision or self-intersection guarantee is implied.

## Resource bounds

New study: 21/21 passing attempted trials in 66.8 seconds. One CPU, 90-second CPU and 90-second wall caps per trial; 3,600-second study deadline, 768 MiB disk cap, 256 MiB numerical work setting. Concurrent address-space caps total 2 GiB: 512 MiB controller + 768 MiB worker + 768 MiB author child. Largest reported individual-process peak RSS: 281.7 MiB; concurrent RSS was not summed. Frozen source, binary and referenced evidence checks passed. Historical methods ran in separate timing passes; no controlled speed comparison is claimed.

## MDZ attribution

Kai Zhao, Sheng Di, Danny Perez, Xin Liang, Zizhong Chen, and Franck Cappello. MDZ: An Efficient Error-bounded Lossy Compressor for Molecular Dynamics. ICDE 2022, pp. 27–40. DOI: [10.1109/ICDE53745.2022.00007](https://doi.org/10.1109/ICDE53745.2022.00007). The MDZ numerical engine is unchanged; the self-contained transport and domain-predictor/permutation compositions are our adaptations, not the unmodified MDZ CLI, its official archive format, or new MDZ contributions. MT means Multilevel Time-Based compression. See [attribution.md](attribution.md), [references.bib](references.bib), [pipeline usage](usage.md), and the [previous detailed attribution](../mdz-hybrids/attribution.md).

## Fixed composition versus adding a portfolio family

| ε / D | Fixed vs direct MDZ | Fixed vs Morton | Fixed vs lattice | Fixed vs old portfolio | Expanded vs old portfolio |
| --- | --- | --- | --- | --- | --- |
| 0.01% | 21.50% | 6.08% | 8.53% | -1.39% | 2.66% |
| 0.05% | 19.24% | 4.33% | 6.43% | -2.51% | 2.56% |
| 0.1% | 16.40% | 1.29% | 3.83% | -4.43% | 1.80% |

## All three error budgets

| ε / D | Method / portfolio | Complete bytes | Raw / archive | Weighted RMS/D | Passing clips |
| --- | --- | --- | --- | --- | --- |
| 0.01% | Native 10-policy workflow | 8,299,240 | 7.67× | 0.005050% | 6/6 |
| 0.01% | Native temporal sparsification | 8,918,259 | 7.14× | 0.004449% | 6/6 |
| 0.01% | Direct authored MDZ | 7,597,490 | 8.38× | 0.005711% | 6/6 |
| 0.01% | Morton + MDZ | 6,350,354 | 10.03× | 0.005734% | 6/6 |
| 0.01% | Lattice + MDZ | 6,520,504 | 9.77× | 0.005697% | 6/6 |
| 0.01% | Previous four-family portfolio | 5,882,470 | 10.82× | 0.005702% | 6/6 |
| 0.01% | Morton + lattice + MDZ | 5,964,185 | 10.68× | 0.005696% | 6/6 |
| 0.01% | Expanded five-family portfolio | 5,725,953 | 11.12× | 0.005701% | 6/6 |
| 0.05% | Native 10-policy workflow | 5,182,375 | 12.29× | 0.024787% | 6/6 |
| 0.05% | Native temporal sparsification | 5,419,546 | 11.75× | 0.022648% | 6/6 |
| 0.05% | Direct authored MDZ | 4,399,695 | 14.47× | 0.028598% | 6/6 |
| 0.05% | Morton + MDZ | 3,714,353 | 17.14× | 0.028630% | 6/6 |
| 0.05% | Lattice + MDZ | 3,797,497 | 16.77× | 0.028485% | 6/6 |
| 0.05% | Previous four-family portfolio | 3,466,271 | 18.37× | 0.028522% | 6/6 |
| 0.05% | Morton + lattice + MDZ | 3,553,396 | 17.92× | 0.028487% | 6/6 |
| 0.05% | Expanded five-family portfolio | 3,377,687 | 18.85× | 0.028516% | 6/6 |
| 0.1% | Native 10-policy workflow | 4,039,260 | 15.76× | 0.047764% | 6/6 |
| 0.1% | Native temporal sparsification | 4,253,360 | 14.97× | 0.044721% | 6/6 |
| 0.1% | Direct authored MDZ | 3,356,656 | 18.97× | 0.057125% | 6/6 |
| 0.1% | Morton + MDZ | 2,842,908 | 22.40× | 0.057155% | 6/6 |
| 0.1% | Lattice + MDZ | 2,917,809 | 21.82× | 0.056946% | 6/6 |
| 0.1% | Previous four-family portfolio | 2,687,126 | 23.70× | 0.057033% | 6/6 |
| 0.1% | Morton + lattice + MDZ | 2,806,180 | 22.69× | 0.056948% | 6/6 |
| 0.1% | Expanded five-family portfolio | 2,638,813 | 24.13× | 0.057033% | 6/6 |

## Stored temporal polynomial controls from saved headers

| ε / D | Dense position vectors | Stored control vectors | Controls / dense | Segments | Raw fallback / packets |
| --- | --- | --- | --- | --- | --- |
| 0.01% | 5,262,480 | 1,722,967 | 32.741% | 589,087 | 0/176 |
| 0.05% | 5,262,480 | 1,104,381 | 20.986% | 383,185 | 0/176 |
| 0.1% | 5,262,480 | 863,954 | 16.417% | 302,803 | 0/176 |

## Every new calibration trial

| Clip | Profile | Status | Complete bytes |
| --- | --- | --- | --- |
| garment_anim_all__sim_00054 | morton-lattice | pass | 374,698 |
| grasp_all_case1__sim_00575 | morton-lattice | pass | 1,009,130 |
| collision_all_static_1k__sim_00265 | morton-lattice | pass | 415,417 |

## Per clip at 0.05%

| Clip | Method → selected archive | Complete bytes | Max L2 | RMS | Normal p95 |
| --- | --- | --- | --- | --- | --- |
| garment_anim_all__sim_00023 | Native 10-policy workflow → native/mesh-graph | 1,029,450 | 0.000501048 | 0.000291937 | 3.043° |
| garment_anim_all__sim_00023 | Native temporal sparsification → native/temporal | 1,034,676 | 0.000532614 | 0.000238945 | 2.242° |
| garment_anim_all__sim_00023 | Direct authored MDZ → direct-MDZ | 792,143 | 0.000528188 | 0.00030699 | 3.212° |
| garment_anim_all__sim_00023 | Morton + MDZ → ordering/morton | 647,473 | 0.000529255 | 0.0003072 | 3.212° |
| garment_anim_all__sim_00023 | Lattice + MDZ → model/lattice | 729,179 | 0.000529653 | 0.000306766 | 3.206° |
| garment_anim_all__sim_00023 | Previous four-family portfolio → ordering/morton | 647,473 | 0.000529255 | 0.0003072 | 3.212° |
| garment_anim_all__sim_00023 | Morton + lattice + MDZ → combined/morton-lattice | 622,413 | 0.000530301 | 0.000306766 | 3.206° |
| garment_anim_all__sim_00023 | Expanded five-family portfolio → combined/morton-lattice | 622,413 | 0.000530301 | 0.000306766 | 3.206° |
| garment_anim_all__sim_00022 | Native 10-policy workflow → native/mesh-graph | 644,247 | 0.000443636 | 0.000256529 | 2.026° |
| garment_anim_all__sim_00022 | Native temporal sparsification → native/temporal | 876,192 | 0.000469698 | 0.000174162 | 1.337° |
| garment_anim_all__sim_00022 | Direct authored MDZ → direct-MDZ | 544,951 | 0.000468065 | 0.000270697 | 2.135° |
| garment_anim_all__sim_00022 | Morton + MDZ → ordering/morton | 506,088 | 0.000468476 | 0.000271769 | 2.159° |
| garment_anim_all__sim_00022 | Lattice + MDZ → model/lattice | 488,711 | 0.000466982 | 0.000271027 | 2.156° |
| garment_anim_all__sim_00022 | Previous four-family portfolio → model/lattice | 488,711 | 0.000466982 | 0.000271027 | 2.156° |
| garment_anim_all__sim_00022 | Morton + lattice + MDZ → combined/morton-lattice | 425,187 | 0.000467266 | 0.000271036 | 2.156° |
| garment_anim_all__sim_00022 | Expanded five-family portfolio → combined/morton-lattice | 425,187 | 0.000467266 | 0.000271036 | 2.156° |
| grasp_all_case1__sim_00437 | Native 10-policy workflow → native/temporal | 1,634,353 | 0.000540022 | 0.000281787 | 2.181° |
| grasp_all_case1__sim_00437 | Native temporal sparsification → native/temporal | 1,634,353 | 0.000540022 | 0.000281787 | 2.181° |
| grasp_all_case1__sim_00437 | Direct authored MDZ → direct-MDZ | 1,517,954 | 0.000535827 | 0.000311268 | 2.882° |
| grasp_all_case1__sim_00437 | Morton + MDZ → ordering/morton | 1,036,643 | 0.00053588 | 0.000311746 | 2.882° |
| grasp_all_case1__sim_00437 | Lattice + MDZ → model/lattice | 1,242,997 | 0.000536502 | 0.000310682 | 2.877° |
| grasp_all_case1__sim_00437 | Previous four-family portfolio → ordering/morton | 1,036,643 | 0.00053588 | 0.000311746 | 2.882° |
| grasp_all_case1__sim_00437 | Morton + lattice + MDZ → combined/morton-lattice | 1,107,836 | 0.000534129 | 0.000310711 | 2.880° |
| grasp_all_case1__sim_00437 | Expanded five-family portfolio → ordering/morton | 1,036,643 | 0.00053588 | 0.000311746 | 2.882° |
| grasp_all_case1__sim_00855 | Native 10-policy workflow → native/temporal | 766,374 | 0.000525897 | 0.000239809 | 1.977° |
| grasp_all_case1__sim_00855 | Native temporal sparsification → native/temporal | 766,374 | 0.000525897 | 0.000239809 | 1.977° |
| grasp_all_case1__sim_00855 | Direct authored MDZ → direct-MDZ | 576,670 | 0.000522974 | 0.000303317 | 3.043° |
| grasp_all_case1__sim_00855 | Morton + MDZ → ordering/morton | 528,333 | 0.000523763 | 0.000303385 | 3.049° |
| grasp_all_case1__sim_00855 | Lattice + MDZ → model/lattice | 571,499 | 0.000523214 | 0.00030268 | 3.045° |
| grasp_all_case1__sim_00855 | Previous four-family portfolio → ordering/morton | 528,333 | 0.000523763 | 0.000303385 | 3.049° |
| grasp_all_case1__sim_00855 | Morton + lattice + MDZ → combined/morton-lattice | 550,398 | 0.000522053 | 0.000302685 | 3.045° |
| grasp_all_case1__sim_00855 | Expanded five-family portfolio → ordering/morton | 528,333 | 0.000523763 | 0.000303385 | 3.049° |
| collision_all_static_1k__sim_00759 | Native 10-policy workflow → native/temporal | 371,850 | 0.000707102 | 0.000271435 | 2.057° |
| collision_all_static_1k__sim_00759 | Native temporal sparsification → native/temporal | 371,850 | 0.000707102 | 0.000271435 | 2.057° |
| collision_all_static_1k__sim_00759 | Direct authored MDZ → direct-MDZ | 251,173 | 0.000701746 | 0.000397482 | 2.716° |
| collision_all_static_1k__sim_00759 | Morton + MDZ → ordering/morton | 265,650 | 0.000701746 | 0.000397482 | 2.716° |
| collision_all_static_1k__sim_00759 | Lattice + MDZ → model/lattice | 231,084 | 0.000703913 | 0.00039439 | 2.737° |
| collision_all_static_1k__sim_00759 | Previous four-family portfolio → model/lattice | 231,084 | 0.000703913 | 0.00039439 | 2.737° |
| collision_all_static_1k__sim_00759 | Morton + lattice + MDZ → combined/morton-lattice | 264,909 | 0.000703298 | 0.000394681 | 2.733° |
| collision_all_static_1k__sim_00759 | Expanded five-family portfolio → model/lattice | 231,084 | 0.000703913 | 0.00039439 | 2.737° |
| collision_all_static_1k__sim_00204 | Native 10-policy workflow → native/temporal | 736,101 | 0.000707105 | 0.000358275 | 2.709° |
| collision_all_static_1k__sim_00204 | Native temporal sparsification → native/temporal | 736,101 | 0.000707105 | 0.000358275 | 2.709° |
| collision_all_static_1k__sim_00204 | Direct authored MDZ → direct-MDZ | 716,804 | 0.000702751 | 0.000398215 | 2.711° |
| collision_all_static_1k__sim_00204 | Morton + MDZ → ordering/morton | 730,166 | 0.000702751 | 0.000398215 | 2.711° |
| collision_all_static_1k__sim_00204 | Lattice + MDZ → model/lattice | 534,027 | 0.000702257 | 0.000392956 | 2.704° |
| collision_all_static_1k__sim_00204 | Previous four-family portfolio → model/lattice | 534,027 | 0.000702257 | 0.000392956 | 2.704° |
| collision_all_static_1k__sim_00204 | Morton + lattice + MDZ → combined/morton-lattice | 582,653 | 0.000700767 | 0.000392784 | 2.700° |
| collision_all_static_1k__sim_00204 | Expanded five-family portfolio → model/lattice | 534,027 | 0.000702257 | 0.000392956 | 2.704° |

## Expanded portfolio choices

| ε / D | Clip | Selected complete archive | Complete bytes |
| --- | --- | --- | --- |
| 0.01% | garment_anim_all__sim_00023 | combined/morton-lattice | 1,022,097 |
| 0.05% | garment_anim_all__sim_00023 | combined/morton-lattice | 622,413 |
| 0.1% | garment_anim_all__sim_00023 | ordering/morton | 483,268 |
| 0.01% | garment_anim_all__sim_00022 | combined/morton-lattice | 672,773 |
| 0.05% | garment_anim_all__sim_00022 | combined/morton-lattice | 425,187 |
| 0.1% | garment_anim_all__sim_00022 | combined/morton-lattice | 346,524 |
| 0.01% | grasp_all_case1__sim_00437 | ordering/morton | 1,757,863 |
| 0.05% | grasp_all_case1__sim_00437 | ordering/morton | 1,036,643 |
| 0.1% | grasp_all_case1__sim_00437 | ordering/morton | 790,645 |
| 0.01% | grasp_all_case1__sim_00855 | combined/morton-lattice | 929,677 |
| 0.05% | grasp_all_case1__sim_00855 | ordering/morton | 528,333 |
| 0.1% | grasp_all_case1__sim_00855 | ordering/morton | 403,530 |
| 0.01% | collision_all_static_1k__sim_00759 | model/lattice | 427,259 |
| 0.05% | collision_all_static_1k__sim_00759 | model/lattice | 231,084 |
| 0.1% | collision_all_static_1k__sim_00759 | model/lattice | 179,982 |
| 0.01% | collision_all_static_1k__sim_00204 | model/lattice | 916,284 |
| 0.05% | collision_all_static_1k__sim_00204 | model/lattice | 534,027 |
| 0.1% | collision_all_static_1k__sim_00204 | model/lattice | 434,864 |

No failures were recorded in the supplied completed reference, V2 hybrid or combined studies.

[native-evaluation.json](evidence/native-evaluation.json) · [mdz-hrtc-reference.json](evidence/mdz-hrtc-reference.json) · [hybrid-study-v2.json](evidence/hybrid-study-v2.json) · [combined-study.json](evidence/combined-study.json) · [measured-source.zip](evidence/measured-source.zip) · [archive-validation.json](evidence/archive-validation.json) · [temporal-header-stats.json](evidence/temporal-header-stats.json) · [pipeline-smoke.json](evidence/pipeline-smoke.json)

Rebuild with `python scripts/build_mdz_combined_report.py --help`; copied evidence is accepted directly. Percentage savings below zero mean more bytes.
