# Cloth trajectory compression: MDZ and HRTC references

MDZ is the strongest measured storage baseline here: 4,399,695 complete bytes at the middle budget, 15.1% less than our workflow, winning 6/6 clips. This is a narrow cloth result, not a general codec ranking.

![Storage comparison](comparison.png)

Six already-seen ClothTransformer cloth clips, each with 240 frames and every original float32 XYZ retained; float64 timestamps, vertex IDs and static triangle connectivity are exact. The tolerance is a fraction of the initial-frame bounding-box diagonal. Raw storage means XYZ + timestamps + one uint32 triangle array; textures, velocities and other attributes are outside this geometry comparison.

## Measured rate–distortion points

![Rate–distortion curve](rd-curve.png)

The x coordinate is 100 × sqrt(Σᵢ nᵢ (RMSᵢ / Dᵢ)² / Σᵢ nᵢ), where nᵢ counts vertex-time samples and Dᵢ is the initial-frame bounding-box diagonal. The y coordinate is 8 × total complete bytes / total vertex-time samples, including exact faces, timestamps and wrappers. These are the same three saved fixed-bound points per method, with no new encoding, RD optimization sweep or RMS-matched search; connecting lines guide the eye.

## Middle budget: 0.05%

| Policy / method | Complete bytes | Raw / archive | Coverage / eligibility |
| --- | --- | --- | --- |
| lossless (raw-zstd) | 44,164,849 | 1.44× | 6/6 pass |
| delta (delta) | 7,358,909 | 8.65× | 6/6 pass |
| delta2 (delta2) | 6,877,303 | 9.26× | 6/6 pass |
| temporal (greedy-mixed) | 5,419,546 | 11.75× | 6/6 pass |
| grouped-motion (grouped-sparse) | 5,666,611 | 11.24× | 6/6 pass |
| affine (affine-field) | 6,752,788 | 9.43× | 6/6 pass |
| basis (spatial-basis) | 6,312,797 | 10.09× | 6/6 pass |
| control (control-field) | 6,884,831 | 9.25× | 6/6 pass |
| rigid (rigid-groups) | — | — | Ineligible: calibration budget failure; evaluation not run |
| pca (pca) | 10,694,096 | 5.95× | 6/6 pass |
| mesh-graph (mesh-graph) | 5,927,318 | 10.74× | 6/6 pass |
| Our 10-policy workflow | 5,182,375 | 12.29× | 6/6 pass |
| HPEZ / QoZ 2.0 | 6,496,107 | 9.80× | 6/6 pass |
| MDZ + transport | 4,399,695 | 14.47× | 6/6 pass |
| HRTC + I/O driver | 5,637,407 | 11.29× | 6/6 pass |

## Three error budgets

| Budget / initial diagonal | Method | Complete bytes | Raw / archive | Coverage |
| --- | --- | --- | --- | --- |
| 0.01% | Our 10-policy workflow | 8,299,240 | 7.67× | 6/6 pass |
| 0.01% | HPEZ / QoZ 2.0 | 10,196,265 | 6.24× | 6/6 pass |
| 0.01% | MDZ + transport | 7,597,490 | 8.38× | 6/6 pass |
| 0.01% | HRTC + I/O driver | 9,351,050 | 6.81× | 6/6 pass |
| 0.05% | Our 10-policy workflow | 5,182,375 | 12.29× | 6/6 pass |
| 0.05% | HPEZ / QoZ 2.0 | 6,496,107 | 9.80× | 6/6 pass |
| 0.05% | MDZ + transport | 4,399,695 | 14.47× | 6/6 pass |
| 0.05% | HRTC + I/O driver | 5,637,407 | 11.29× | 6/6 pass |
| 0.1% | Our 10-policy workflow | 4,039,260 | 15.76× | 6/6 pass |
| 0.1% | HPEZ / QoZ 2.0 | 5,240,755 | 12.15× | 6/6 pass |
| 0.1% | MDZ + transport | 3,356,656 | 18.97× | 6/6 pass |
| 0.1% | HRTC + I/O driver | 4,350,437 | 14.64× | 6/6 pass |

## Per clip at 0.05%

| Clip | Method | Complete bytes | ε | Max L2 | RMS | Normal p95 |
| --- | --- | --- | --- | --- | --- | --- |
| garment_anim_all__sim_00023 | Our 10-policy workflow (mesh-graph) | 1,029,450 | 0.000532616 | 0.000501048 | 0.000291937 | 3.043° |
| garment_anim_all__sim_00023 | HPEZ / QoZ 2.0 | 1,238,841 | 0.000532616 | 0.000529719 | 0.000286591 | 2.995° |
| garment_anim_all__sim_00023 | MDZ + transport | 792,143 | 0.000532616 | 0.000528188 | 0.00030699 | 3.212° |
| garment_anim_all__sim_00023 | HRTC + I/O driver | 975,994 | 0.000532616 | 0.000489109 | 0.000219528 | 1.921° |
| garment_anim_all__sim_00022 | Our 10-policy workflow (mesh-graph) | 644,247 | 0.000469698 | 0.000443636 | 0.000256529 | 2.026° |
| garment_anim_all__sim_00022 | HPEZ / QoZ 2.0 | 1,011,267 | 0.000469698 | 0.000466714 | 0.000259665 | 2.056° |
| garment_anim_all__sim_00022 | MDZ + transport | 544,951 | 0.000469698 | 0.000468065 | 0.000270697 | 2.135° |
| garment_anim_all__sim_00022 | HRTC + I/O driver | 787,017 | 0.000469698 | 0.000412075 | 0.000157401 | 1.248° |
| grasp_all_case1__sim_00437 | Our 10-policy workflow (temporal) | 1,634,353 | 0.000540023 | 0.000540022 | 0.000281787 | 2.181° |
| grasp_all_case1__sim_00437 | HPEZ / QoZ 2.0 | 2,029,811 | 0.000540023 | 0.000537674 | 0.000299491 | 2.744° |
| grasp_all_case1__sim_00437 | MDZ + transport | 1,517,954 | 0.000540023 | 0.000535827 | 0.000311268 | 2.882° |
| grasp_all_case1__sim_00437 | HRTC + I/O driver | 1,850,899 | 0.000540023 | 0.000497311 | 0.000246818 | 1.775° |
| grasp_all_case1__sim_00855 | Our 10-policy workflow (temporal) | 766,374 | 0.000525897 | 0.000525897 | 0.000239809 | 1.977° |
| grasp_all_case1__sim_00855 | HPEZ / QoZ 2.0 | 1,194,794 | 0.000525897 | 0.000523086 | 0.000279804 | 2.814° |
| grasp_all_case1__sim_00855 | MDZ + transport | 576,670 | 0.000525897 | 0.000522974 | 0.000303317 | 3.043° |
| grasp_all_case1__sim_00855 | HRTC + I/O driver | 773,817 | 0.000525897 | 0.00047843 | 0.000217813 | 1.745° |
| collision_all_static_1k__sim_00759 | Our 10-policy workflow (temporal) | 371,850 | 0.000707107 | 0.000707102 | 0.000271435 | 2.057° |
| collision_all_static_1k__sim_00759 | HPEZ / QoZ 2.0 | 414,491 | 0.000707107 | 0.000702682 | 0.000360368 | 2.486° |
| collision_all_static_1k__sim_00759 | MDZ + transport | 251,173 | 0.000707107 | 0.000701746 | 0.000397482 | 2.716° |
| collision_all_static_1k__sim_00759 | HRTC + I/O driver | 387,200 | 0.000707107 | 0.000627622 | 0.000266157 | 1.744° |
| collision_all_static_1k__sim_00204 | Our 10-policy workflow (temporal) | 736,101 | 0.000707107 | 0.000707105 | 0.000358275 | 2.709° |
| collision_all_static_1k__sim_00204 | HPEZ / QoZ 2.0 | 606,903 | 0.000707107 | 0.000703183 | 0.000363012 | 2.491° |
| collision_all_static_1k__sim_00204 | MDZ + transport | 716,804 | 0.000707107 | 0.000702751 | 0.000398215 | 2.711° |
| collision_all_static_1k__sim_00204 | HRTC + I/O driver | 862,480 | 0.000707107 | 0.000634751 | 0.000328366 | 1.885° |

## Interpretation

Position errors and ε are in the source world units; no physical millimetre scale is assumed. Normals are corresponding face-normal angles at sampled times; the listed p95 is per clip over jointly nondegenerate face-time samples. Position bounds do not guarantee preserved normals, collision freedom, or unsampled-time error. These points share max-error ceilings rather than matched RMS distortion; HRTC has lower middle-budget RMS and normal p95 than MDZ on all six clips. Missing or failed methods have no invented byte values. Rigid groups was excluded after a calibration budget failure.

## Fairness and method identity

Every counted archive includes all predictor seeds, models, permutations (when used), settings, native streams, clock, topology and container headers. MDZ uses the unchanged author core with our self-contained transport; HRTC uses the unchanged author numerical core with our binary I/O driver. These are not unmodified upstream CLIs or the exact papers' archive formats. HPEZ uses the pinned author QoZ 2.0 full -q4 configuration. Each external scalar bound is ε/√3 rounded conservatively toward zero, a cube inside the allowed XYZ Euclidean ball; fresh decoding and a full float32 XYZ audit must satisfy max L2 ≤ ε. MDZ's two profiles and HRTC's four profiles were frozen before measurement and selected only by summed complete bytes on three calibration clips: MDZ adp-full, HRTC qp25; HPEZ chose planes-nt from three layouts. Native point-policy codecs use 128-track packets; mesh-graph, MDZ and HPEZ receive whole-field context (HRTC receives each full trajectory). The native workflow evaluates ten eligible policies per clip and retains the smallest passing archive. Search effort differs; the six evaluation cases were already seen in earlier work. Source and binary freeze checks passed.

## Resource bounds

Observed: 54/54 trials passed in 76.3 seconds study wall time; maximum individual-process peak RSS was 169.6 MiB, not an aggregate concurrent peak. New trials used one CPU, 90 seconds CPU/wall per trial, a 3,600-second study wall cap and 768 MiB study disk cap. Concurrent address-space caps total 2 GiB: 512 MiB parent + 512 MiB worker + one 1 GiB author child. These are address-space caps, not a claim about summed peak RSS. Builds and heavy trials shared a serialization lock. Earlier native/HPEZ timing passes differ; no comparative speedup is claimed.

## Provenance

Sources: [ClothTransformer data](https://huggingface.co/datasets/YuCrazing/ClothTransformer-dataset/tree/46fed64ce734db67c004c46ed38703e5f6419f24), [MDZ official source](https://github.com/szcompressor/SZ3/tree/db2eca3ea8ae526ee1328649a1caf1a691b45873/tools/mdz), [HRTC official source](https://github.com/biosystemanalysis/hrtc/tree/2281eb34dca09f067ea77b1906cfac15d7b8955c), [HPEZ official source](https://github.com/szcompressor/QoZ/tree/a506cb0b1599f810c6f56e75edfdc418f9fd226f). Exact pins and build/driver hashes are preserved in evidence JSON.

Evidence: [native](evidence/native-evaluation.json), [HPEZ](evidence/hpez-study.json), [MDZ/HRTC study](evidence/trajectory-baselines-study.json), [MDZ author/build](evidence/mdz-author.json), [HRTC author/build](evidence/hrtc-author.json). Reproduce with `scripts/build_trajectory_baseline_report.py --help`.

Frozen measured code: [verified source ZIP](evidence/measured-source.zip). [Independent 54-archive validation](evidence/archive-validation.json).

Portable rebuild: pass --mdz-author and --hrtc-author with the copied evidence JSON paths; optional --measured-source and --archive-validation verify and retain the source/audit bundle.
