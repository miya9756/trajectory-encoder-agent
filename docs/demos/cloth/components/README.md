# Borrowed components: same-data measurements

![Storage, allocation and measured rate–distortion](figures/components.png)

Reversible bit-plane packing reduces the native temporal branch by **18.80%** at the middle maximum-error budget, from **5.420 MB to 4.401 MB**. Its spline fit and decoded distortion are unchanged. Across the three error budgets the savings range from **18.07% to 20.10%**; complete attempted-trial CPU increases are reported rather than hidden.

Lossless packing of shared-model coefficients also improves the strong existing MDZ branches. At the middle bound, the storage-only envelope of historical winners plus new audited candidates decreases from **3.378 MB to 3.348 MB** (**0.89%**). This is separate from the larger native-branch gain.

The allocation reranker saves **0.92%** over ordinary byte DP at the middle budget. This is a small improvement on the frozen eight-track windows, not a full-field compression result. Calibration chose **k8**. The SPERR residual experiment separately froze **morton** ordering; its table below retains the measured tradeoff, including losses.

All modes use the same already-seen **3 calibration / 6 evaluation** cloth clips and original coordinate units. Full-field modes retain every vertex and all 240 frames. Allocation uses the frozen 8-track × 64-frame windows, retaining every selected original observation. Exact float64 clocks, original identities and strict coverage apply within each declared scope. The three absolute budgets remain `epsilon = r × D0`, `r ∈ {0.0001, 0.0005, 0.001}`, where `D0` is the complete initial-mesh box diagonal. No evaluation result chooses K or ordering. This is incremental development evidence, not an unseen-data claim.

## Full-field reversible packing

Six clips contain **63,673,848 raw geometry bytes**: all 240 frames, exact clocks and one lossless static topology. Packet width is 128 tracks for both native alternatives. Ordinary `auto` and `auto-bitplanes` use the same greedy-mixed polynomial fit, quantization and source-sample audits; only lossless control layout selection changes.

| Method | Tolerance / D0 | Complete MB | RMS / D0 (%) | max / epsilon | CPU (s) | RSS (MiB) | Pass / attempted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Native temporal + legacy layouts | 0.01% | 8.918 | 0.00445 | 1.000 | 44.29 | 298.5 | 6/6 |
| Native temporal + legacy layouts | 0.05% | 5.420 | 0.02265 | 1.000 | 31.83 | 293.6 | 6/6 |
| Native temporal + legacy layouts | 0.10% | 4.253 | 0.04472 | 1.000 | 27.22 | 292.4 | 6/6 |
| Native temporal + bit planes | 0.01% | 7.126 | 0.00445 | 1.000 | 45.56 | 296.1 | 6/6 |
| Native temporal + bit planes | 0.05% | 4.401 | 0.02265 | 1.000 | 33.40 | 292.5 | 6/6 |
| Native temporal + bit planes | 0.10% | 3.485 | 0.04472 | 1.000 | 28.36 | 291.7 | 6/6 |

At the tightest bound, the new native point is **7.126 MB / 0.004449% RMS**, versus the stored direct-MDZ point **7.597 MB / 0.005711% RMS** on the same six clips. That sampled pooled point improves both storage and measured RMS. Historical direct-MDZ timing is unavailable here; the table's paired native timings are current measurements.

Every old complete packet remains eligible. `auto-bitplanes` appends signed zigzag + bit transposition, with an optional within-run temporal delta. Fixed 4,096-scalar blocks bound scratch space; only the final bit tail is zero-padded and verified. The inverse exactly restores int32/int64 controls, including signed extrema and checked delta overflow. The descriptor is version 2; original descriptors/archives remain supported. Complete metadata, tail and framing bytes count.

This is an independent implementation inspired by the bit-transposition stage in **PFPL**, not a port of its numerical compressor or its full quantization/difference/zero-elimination pipeline. [Fallin et al., IPDPS 2025](https://doi.org/10.1109/IPDPS64566.2025.00083), [pinned source](https://github.com/burtscher/PFPL/tree/36f5aaef42744ed78b4d1525b03a7fb2168b363c).

## Discrete paths followed by actual packet measurement

The original frozen pilot recipe chooses 8 original tracks and one contiguous 64-frame window per clip. Its pooled raw identity denominator is40,128 B, with clocks/track IDs and no topology. All allocator alternatives retain the common quantized degree0–3 grammar, canonical endpoints, least-squares/admission rules, quantization ratio 0.5, absolute controls and common Zstd level 3 framing.

| Method | Tolerance / D0 | Complete B | RMS / D0 (%) | max / epsilon | CPU (s) | RSS (MiB) | Pass / attempted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Additive byte DP | 0.01% | 13863 | 0.00435 | 0.999 | 2.71 | 199.8 | 6/6 |
| Additive byte DP | 0.05% | 10301 | 0.02250 | 0.999 | 2.66 | 200.0 | 6/6 |
| Additive byte DP | 0.10% | 9171 | 0.04197 | 0.999 | 2.66 | 200.1 | 6/6 |
| Greedy mixed | 0.01% | 14281 | 0.00418 | 0.999 | 2.64 | 199.8 | 6/6 |
| Greedy mixed | 0.05% | 10651 | 0.02106 | 0.998 | 2.63 | 200.1 | 6/6 |
| Greedy mixed | 0.10% | 9467 | 0.04047 | 0.998 | 2.63 | 200.0 | 6/6 |
| Bounded path reranking | 0.01% | 13761 | 0.00432 | 0.999 | 3.51 | 201.2 | 6/6 |
| Bounded path reranking | 0.05% | 10206 | 0.02251 | 0.999 | 3.43 | 201.2 | 6/6 |
| Bounded path reranking | 0.10% | 9090 | 0.04140 | 0.999 | 3.45 | 201.4 | 6/6 |

At the middle bound, **79 B** of the **95 B** saved over DP comes from new paths beyond the best of the three existing seed witnesses. The remaining saving comes from retaining the better seed packet in cases where additive DP loses after entropy coding.

For an admitted arc `(a,b)` of degree `d`, the additive cost is `5 + d × dimensions × integer_bytes`. The K-best DAG recurrence retains the K cheapest prefixes at every endpoint. A common suffix adds the same cost regardless of its prefix, so discarding prefixes below rank K cannot remove one of the K best additive paths. Rank 0 matches the ordinary byte-DP witness exactly; this remains a finite quantized catalogue claim.

The reranker first retains unchanged DP, greedy and count-DP packets. It then tries rank replacements one run at a time for at most 2 coordinate passes, comparing complete Zstd packets and independently auditing every unique proposal and the final winner. K is chosen from 1, 4 and 8 on the three calibration windows only. The packet cap is 128; preflight funds `3 + 2 × runs × (K−1)` trials. Budget failures publish no partial winner. All actual counts and duplicate proposals remain in [summary.json](summary.json).

This is **not entropy-global optimization**: compressed bytes couple records, and coordinate search can miss better combinations. K=1 still compares three existing witnesses, so its gain cannot be attributed to new paths. Extra bytes saved beyond the best three seed witnesses are reported separately. The design is first-party; **Mix-Piece** motivates paying attention to interactions between segment records, but its authored segment-grouping algorithm is not implemented here. [Kitsios et al., VLDB Journal 2024](https://doi.org/10.1007/s00778-024-00862-z), [author paper](https://www2.aueb.gr/users/kotidis/Publications/mixpiece.pdf).

## Lattice prediction followed by authored SPERR

The shared-motion numerical code now has neutral ownership in `trajectory_codec.motion_model`; the original MDZ wrapper and new SPERR wrapper use it. Lossless float32 seeds and float64 lattice curves are serialized and decoded before forming float32 corrections. Optional Morton order stores one exact permutation and remaps faces back to original vertices. SPERR uses its unchanged pinned `planes-tn` scalar-plane engine with correction tolerance `0.999 × epsilon` and at most that tolerance/sqrt(3) per coordinate. The final original-float32 Euclidean audit remains authoritative after correction rounding and addition.

| Method | Tolerance / D0 | Complete MB | RMS / D0 (%) | max / epsilon | CPU (s) | RSS (MiB) | Pass / attempted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Direct authored SPERR | 0.01% | 9.788 | 0.00330 | 0.965 | 9.43 | 163.4 | 6/6 |
| Direct authored SPERR | 0.05% | 7.061 | 0.01532 | 0.965 | 8.62 | 160.4 | 6/6 |
| Direct authored SPERR | 0.10% | 6.029 | 0.02938 | 0.953 | 8.26 | 159.4 | 6/6 |
| Lattice + authored SPERR | 0.01% | 8.918 | 0.00329 | 0.973 | 16.03 | 264.2 | 6/6 |
| Lattice + authored SPERR | 0.05% | 6.276 | 0.01531 | 0.979 | 14.98 | 271.2 | 6/6 |
| Lattice + authored SPERR | 0.10% | 5.279 | 0.02962 | 0.951 | 14.56 | 271.1 | 6/6 |

At the middle budget this composition changes storage by **11.12%** relative to direct SPERR (positive means fewer bytes); CPU and actual RMS remain separate measurements. Prediction can duplicate work already handled by a wavelet codec or disturb its useful structure. This branch stays explicit, with its calibration-frozen order, rather than being assumed beneficial on every field.

SPERR supplies its authored wavelet, SPECK and outlier/error-bound machinery; our predictor/permutation/framing are separate contributions. [Li, Lindstrom and Clyne, IPDPS 2023](https://doi.org/10.1109/IPDPS54959.2023.00104), [official source](https://github.com/NCAR/SPERR/tree/9a16ab0ea3af8f4d534634a51d51d65acb9fcb37). The historical model wire tag remains readable; it does not attribute first-party fitting to MDZ.

## Packing the shared model without changing its predictor

The same representation idea also applies to float32 seeds and float64 model curves. These are rearranged as IEEE-754 words, with **no new quantization or fitting**. The encoder fits once, retains its complete legacy model packet, and compares complete byte-shuffled and bit-plane packets. The actual winning layout is recorded; the option name `auto-bitplanes` denotes this finite comparison and does not imply that bit planes always win.

| Method | Tolerance / D0 | Complete MB | RMS / D0 (%) | max / epsilon | CPU (s) | RSS (MiB) | Pass / attempted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lattice + MDZ, legacy model | 0.01% | 6.521 | 0.00570 | 0.996 | 13.70 | 271.4 | 6/6 |
| Lattice + MDZ, legacy model | 0.05% | 3.797 | 0.02849 | 0.995 | 13.46 | 271.1 | 6/6 |
| Lattice + MDZ, legacy model | 0.10% | 2.918 | 0.05695 | 0.995 | 13.36 | 270.9 | 6/6 |
| Lattice + MDZ, packed model | 0.01% | 6.473 | 0.00570 | 0.996 | 13.76 | 272.1 | 6/6 |
| Lattice + MDZ, packed model | 0.05% | 3.750 | 0.02849 | 0.995 | 13.53 | 272.5 | 6/6 |
| Lattice + MDZ, packed model | 0.10% | 2.870 | 0.05695 | 0.995 | 13.45 | 272.3 | 6/6 |
| Morton + lattice + MDZ, legacy model | 0.01% | 5.964 | 0.00570 | 0.995 | 18.85 | 282.2 | 6/6 |
| Morton + lattice + MDZ, legacy model | 0.05% | 3.553 | 0.02849 | 0.996 | 18.60 | 282.4 | 6/6 |
| Morton + lattice + MDZ, legacy model | 0.10% | 2.806 | 0.05695 | 0.996 | 18.40 | 282.6 | 6/6 |
| Morton + lattice + MDZ, packed model | 0.01% | 5.909 | 0.00570 | 0.995 | 18.92 | 283.4 | 6/6 |
| Morton + lattice + MDZ, packed model | 0.05% | 3.498 | 0.02849 | 0.996 | 18.56 | 283.5 | 6/6 |
| Morton + lattice + MDZ, packed model | 0.10% | 2.751 | 0.05695 | 0.996 | 18.49 | 283.6 | 6/6 |

Model schema 2 has a neutral `shared-motion-model` tag and strictly checked layout descriptors. The decoder derives canonical array shapes/dtypes from the profile, bounds buffers before decompressing, restores every float word and checks normalization/finite-value invariants. Legacy schema 1 remains supported. Since the decoded predictor is unchanged, it produces the same correction samples for the authored MDZ engine. Paired archive audits separately verify exact decoded geometry, model float words, predictor values and residual packet bytes.

The two fixed model branches are lattice + MDZ and Morton + lattice + MDZ, each measured with legacy versus packed model storage on every original case. This is a separate **84-trial** follow-up, recorded under its own source snapshot. It transfers lossless packing to the strong existing branches instead of attributing MDZ's numerical algorithm to this project. MDZ remains [Zhao et al., ICDE 2022](https://doi.org/10.1109/ICDE53745.2022.00007); the fitted predictors and model transport are first-party components.

## Pipeline integration

The generic and native-mesh policies now use `auto-bitplanes` for their existing temporal/grouped candidates; the candidate counts remain 3/5/9 and 3/7/11. The MDZ portfolio uses packed model storage for its optional model/combined members. Explicit `storage_layout='auto'` and `model_storage='legacy'` reproduce the paired controls. Shared model packing, reference corrections and allocation retain separate capability contracts; references and pilot-only optimizers are not promoted into incompatible generic streaming profiles.

Python restores native storage layouts before canonical browser export, so static playback uses the same stored spline controls. Cross-runtime tests cover frames, fractional spline evaluation, clocks, identities and visibility gaps for the new layouts.

## Context and limits

The historical five-family portfolio remains a separate stored measurement. The storage-only envelope below adds current full-field candidates to those audited historical winners; it is not a timed production-selector evaluation. Missing historical search costs are not reconstructed.

| Tolerance / D0 | Historical portfolio MB | Enlarged storage envelope MB | New-component wins /6 |
| --- | --- | --- | --- |
| 0.01% | 5.726 | 5.680 | 5/6 |
| 0.05% | 3.378 | 3.348 | 4/6 |
| 0.10% | 2.639 | 2.612 | 4/6 |

One CPU and one numerical thread are used. Each measured trial has a 90 s CPU/wall ceiling. A 384 MiB coordinator plus 768 MiB worker plus 768 MiB optional author child has a conservative 1,920 MiB concurrent address-space ceiling; pilots need no author child. Workspace is 256 MiB for full fields and 64 MiB for allocation. Each mode has a 1,800 s study deadline, 768 MiB disk cap and 272 MiB trial reserve. Measurements use isolated fresh worker processes and a shared heavy-job lock; the on-disk JIT cache was warmed by correctness checks. CPU/wall values charge each complete attempted encode, decode and audit. RSS is the maximum individual-process peak, not a summed concurrent measurement. Unknown resource values stay unknown. Single runs do not provide timing confidence intervals.

Original benchmark files are unchanged. [Compressed raw reports/protocols, frozen source snapshot and hashes](evidence/manifest.json) preserve every trial; native witness archives remain in the external study folders recorded in those reports and can be recomputed. The report builder reads saved JSON only. [Reproduction and usage](reproduce.md) · [Earlier author-codec comparison](../round2/README.md).

For an external agent, start with [the compact decision summary](agent-summary.json); load the full tables or raw trials only when a claim needs checking.
