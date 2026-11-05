# Fresh matched comparison across three datasets

The complete common catalogue is rerun in one recorded baseline source version. The mesh studies each cover twelve policies, six complete fields and three error ceilings (216 cases each). GrowFields covers eight native candidates and five pinned author cores on the complete original bake (13 cases). These are development-known inputs, not a new holdout.

Product development continues independently of these measurement snapshots. The later optional framing experiment uses its own recorded source and the exact same accepted GrowFields inner archives. It is reported separately below.

![Complete size versus verified encoding and isolated decoding time](figures/performance-overview.png)

## What is matched

Every method retains original identities, exact clocks, source dtype and all observed samples; mesh topology and GrowFields visibility/organ labels are retained exactly. Maximum error is Euclidean distance at original visible sample times, after source-dtype reconstruction. Every reported size includes framing and all decoder side information. Equal error ceilings permit different actual RMS errors.

Verified encode time includes the public encoder, internal search/verification and a common fresh decode plus original-source audit. Decode uses a separate process: one untimed decode, then three timed source-free decodes; original arrays are loaded only afterward. Tables sum per-field medians of three repetitions. Input loading, imports, setup/warmup and hash checks are outside those timers and retained separately in the evidence. Wall time is local and sequential; repetition ranges are descriptive, not confidence intervals.

Complete sizes identify the first accepted packet witness for each field; all three independently accepted encoding repetitions and their byte ranges are retained. Valid author outputs need not be bitwise deterministic. The aggregate JSON includes pooled minimum/maximum repetition bytes; these are descriptive ranges, not confidence intervals.

Native methods retain their frozen 128-track packet context; author references retain their whole-field context on meshes. For GrowFields, an explicit transport groups equal contiguous visible intervals, codes only observations, and stores lossless routes, mask, clocks, IDs and organ labels. The author algorithm is unchanged; this wrapper is ours. Small unsupported groups use a common exact fallback. Native and author packets use their own complete containers. This matches semantic scope and error ceilings, not equal search effort or identical coding context.

## GrowFields: complete native/author archives

One locally trained GrowFields model bake: 2,981 tracks × 97 times, 236,045 observed positions. The ceiling is **0.5 source units (~mm)** against the bake, separate from neural reconstruction error against real scans. Dense playback records occupy 3,771,741 bytes; a visible-only raw representation occupies 3,134,397 bytes. Both include the original byte mask, clock and organ labels. Track IDs are implicit original row identities.

| Method | Pass | Complete MB | RMS (source units) | Max / ε | Verified encode s | Isolated decode s |
| --- | --- | --- | --- | --- | --- | --- |
| HRTC | 1/1 | 0.141 | 0.24941 | 0.894 | 0.490 | 0.118 |
| MDZ | 1/1 | 0.147 | 0.28733 | 0.992 | 1.125 | 0.214 |
| Native temporal (greedy) | 1/1 | 0.153 | 0.26675 | 1.000 | 0.653 | 0.090 |
| Native grouped motion | 1/1 | 0.171 | 0.26675 | 1.000 | 0.711 | 0.093 |
| Native grouped PLAS-inspired | 1/1 | 0.173 | 0.26675 | 1.000 | 0.804 | 0.093 |
| Native affine | 1/1 | 0.184 | 0.25129 | 0.950 | 1.353 | 0.056 |
| Native rigid groups | 1/1 | 0.193 | 0.24815 | 0.950 | 10.486 | 0.094 |
| Mix-Piece | 1/1 | 0.238 | 0.30113 | 0.997 | 6.150 | 1.831 |
| SPERR | 1/1 | 0.251 | 0.13848 | 0.908 | 0.850 | 0.262 |
| PFPL | 1/1 | 0.254 | 0.28845 | 0.994 | 0.699 | 0.212 |
| Native delta | 1/1 | 0.286 | 0.27433 | 0.941 | 0.203 | 0.028 |
| Native delta2 | 1/1 | 0.335 | 0.27433 | 0.941 | 0.223 | 0.030 |
| Native lossless | 1/1 | 2.608 | 0.00000 | 0.000 | 0.158 | 0.026 |

This table compares native/author archives. The shipped browser demo remains **177,001 bytes** with its own browser decoder and transport; it is not compared to these native sizes as though the formats were interchangeable. A minimum across the measured candidates is an experimental catalogue result, not a newly deployed 13-way selector.

## Lossless framing follow-up

The [byte breakdown](../growfields-framing.md) identified repeated packet headers as a concrete transport cost. The product now offers one optional versioned compact envelope and a [common decoder/CLI](../../guides/archive-decoding.md). The following post-hoc comparison applies the **same envelope to all thirteen first accepted GrowFields archives**. Unwrapping must recover every inner byte; plain/compact decoded fields must be bitwise equal and pass fresh original-source audits.

| Same accepted inner archive | Plain B | Compact B | Fewer bytes | Wrapper only ms | Plain decode s | Compact decode s |
| --- | --- | --- | --- | --- | --- | --- |
| Native grouped motion | 171,071 | 129,747 | 24.16% | 0.810 | 0.094 | 0.094 |
| Native temporal (greedy) | 152,992 | 131,236 | 14.22% | 0.758 | 0.091 | 0.091 |
| Native grouped PLAS-inspired | 173,405 | 131,880 | 23.95% | 0.847 | 0.094 | 0.094 |
| HRTC | 141,180 | 137,297 | 2.75% | 1.241 | 0.119 | 0.118 |
| MDZ | 147,453 | 146,939 | 0.35% | 0.493 | 0.243 | 0.233 |
| Native rigid groups | 193,350 | 162,166 | 16.13% | 0.804 | 0.096 | 0.095 |
| Native affine | 184,296 | 168,717 | 8.45% | 0.715 | 0.057 | 0.058 |
| PFPL | 253,968 | 186,056 | 26.74% | 2.431 | 0.214 | 0.213 |
| Mix-Piece | 237,675 | 237,762 | -0.04% | 0.602 | 1.875 | 1.873 |
| SPERR | 251,465 | 241,007 | 4.16% | 1.816 | 0.265 | 0.263 |
| Native delta | 286,215 | 275,175 | 3.86% | 0.944 | 0.028 | 0.029 |
| Native delta2 | 334,555 | 323,800 | 3.21% | 1.109 | 0.030 | 0.031 |
| Native lossless | 2,608,484 | 2,606,752 | 0.07% | 5.131 | 0.027 | 0.030 |

Wrapper time measures lossless packaging only. It is **not full encoder time**, and must not be added to an earlier cohort's median to fabricate one. Whole-decoder times use the new common dispatcher, alternating plain/compact order by method; each mode has one untimed and three timed decodes. Original arrays are loaded only after both modes finish their timers. This is a separate source/timing cohort from the baseline catalogue above.

This layer changes framing, not knot allocation, quantization or numerical reconstruction. It is opt-in postprocessing. Existing MDZ pruning and selection remain in their original inner-byte domain; their byte bounds cannot be compared to a compressed-envelope incumbent. Wrapping an inner winner does not establish that it is the best envelope-compressed candidate. The encoder policies and browser bundle are unchanged.

## Cloth

★ marks the shipped four-member MDZ selector. The other first-party rows are its fixed components or native candidate policies.

### Maximum error ε / D0 = 0.0001

| Method | Pass | Complete MB | RMS / D0 (%) | Max / ε | Verified encode s | Isolated decode s |
| --- | --- | --- | --- | --- | --- | --- |
| ★ Shipped MDZ selector | 6/6 | 5.680 | 0.00570 | 0.996 | 23.173 | 0.882 |
| Morton + lattice + MDZ | 6/6 | 5.909 | 0.00570 | 0.995 | 9.679 | 0.954 |
| Morton + MDZ | 6/6 | 6.350 | 0.00573 | 0.995 | 9.085 | 0.797 |
| Lattice + MDZ | 6/6 | 6.473 | 0.00570 | 0.996 | 9.158 | 0.901 |
| Native temporal / bitplanes | 6/6 | 7.126 | 0.00445 | 1.000 | 41.154 | 1.447 |
| MDZ | 6/6 | 7.597 | 0.00571 | 0.996 | 8.691 | 0.700 |
| Native temporal / auto packing | 6/6 | 8.918 | 0.00445 | 1.000 | 39.401 | 1.000 |
| Lattice + SPERR | 6/6 | 8.918 | 0.00329 | 0.973 | 16.977 | 1.933 |
| HRTC | 6/6 | 9.351 | 0.00396 | 0.932 | 9.228 | 0.989 |
| PFPL | 6/6 | 9.386 | 0.00578 | 0.997 | 6.227 | 0.698 |
| SPERR | 6/6 | 9.788 | 0.00330 | 0.965 | 10.644 | 1.987 |
| Mix-Piece | 6/6 | 14.271 | 0.00590 | 1.000 | 42.967 | 9.883 |

### Maximum error ε / D0 = 0.0005

| Method | Pass | Complete MB | RMS / D0 (%) | Max / ε | Verified encode s | Isolated decode s |
| --- | --- | --- | --- | --- | --- | --- |
| ★ Shipped MDZ selector | 6/6 | 3.348 | 0.02852 | 0.996 | 22.538 | 0.845 |
| Morton + lattice + MDZ | 6/6 | 3.498 | 0.02849 | 0.996 | 9.473 | 0.921 |
| Morton + MDZ | 6/6 | 3.714 | 0.02863 | 0.997 | 8.847 | 0.731 |
| Lattice + MDZ | 6/6 | 3.750 | 0.02849 | 0.995 | 8.894 | 0.901 |
| MDZ | 6/6 | 4.400 | 0.02860 | 0.997 | 8.586 | 0.699 |
| Native temporal / bitplanes | 6/6 | 4.401 | 0.02265 | 1.000 | 28.620 | 1.227 |
| Native temporal / auto packing | 6/6 | 5.420 | 0.02265 | 1.000 | 27.735 | 0.703 |
| HRTC | 6/6 | 5.637 | 0.02066 | 0.921 | 8.206 | 0.838 |
| Lattice + SPERR | 6/6 | 6.276 | 0.01531 | 0.979 | 15.470 | 1.665 |
| PFPL | 6/6 | 6.325 | 0.02880 | 0.996 | 6.117 | 0.690 |
| SPERR | 6/6 | 7.061 | 0.01532 | 0.965 | 9.416 | 1.598 |
| Mix-Piece | 6/6 | 8.766 | 0.02743 | 1.000 | 35.775 | 8.868 |

### Maximum error ε / D0 = 0.001

| Method | Pass | Complete MB | RMS / D0 (%) | Max / ε | Verified encode s | Isolated decode s |
| --- | --- | --- | --- | --- | --- | --- |
| ★ Shipped MDZ selector | 6/6 | 2.612 | 0.05701 | 0.995 | 22.817 | 0.842 |
| Morton + lattice + MDZ | 6/6 | 2.751 | 0.05695 | 0.996 | 9.376 | 0.918 |
| Morton + MDZ | 6/6 | 2.843 | 0.05715 | 0.996 | 8.751 | 0.733 |
| Lattice + MDZ | 6/6 | 2.870 | 0.05695 | 0.995 | 8.872 | 0.895 |
| MDZ | 6/6 | 3.357 | 0.05712 | 0.998 | 8.538 | 0.699 |
| Native temporal / bitplanes | 6/6 | 3.485 | 0.04472 | 1.000 | 23.807 | 1.226 |
| Native temporal / auto packing | 6/6 | 4.253 | 0.04472 | 1.000 | 22.368 | 0.675 |
| HRTC | 6/6 | 4.350 | 0.04163 | 0.939 | 7.496 | 0.793 |
| PFPL | 6/6 | 5.267 | 0.05790 | 0.996 | 6.111 | 0.692 |
| Lattice + SPERR | 6/6 | 5.279 | 0.02962 | 0.951 | 15.255 | 1.655 |
| SPERR | 6/6 | 6.029 | 0.02938 | 0.953 | 9.040 | 1.444 |
| Mix-Piece | 6/6 | 6.684 | 0.05370 | 1.000 | 33.174 | 8.511 |

## DeformingThings4D

★ marks the shipped four-member MDZ selector. The other first-party rows are its fixed components or native candidate policies.

### Maximum error ε / D0 = 0.0001

| Method | Pass | Complete MB | RMS / D0 (%) | Max / ε | Verified encode s | Isolated decode s |
| --- | --- | --- | --- | --- | --- | --- |
| ★ Shipped MDZ selector | 6/6 | 3.661 | 0.00565 | 0.996 | 18.130 | 0.661 |
| Morton + MDZ | 6/6 | 3.702 | 0.00565 | 0.995 | 7.083 | 0.668 |
| MDZ | 6/6 | 4.020 | 0.00564 | 0.996 | 6.973 | 0.648 |
| Morton + lattice + MDZ | 6/6 | 4.214 | 0.00573 | 0.996 | 6.863 | 0.809 |
| Lattice + MDZ | 6/6 | 4.585 | 0.00574 | 0.993 | 6.655 | 0.791 |
| Lattice + SPERR | 6/6 | 4.881 | 0.00370 | 0.962 | 9.556 | 1.291 |
| SPERR | 6/6 | 5.370 | 0.00364 | 0.955 | 6.211 | 1.285 |
| Native temporal / bitplanes | 6/6 | 6.076 | 0.00393 | 1.000 | 24.102 | 1.296 |
| Native temporal / auto packing | 6/6 | 6.643 | 0.00393 | 1.000 | 23.618 | 0.999 |
| PFPL | 6/6 | 6.787 | 0.00577 | 0.995 | 3.876 | 0.497 |
| HRTC | 6/6 | 8.281 | 0.00283 | 0.909 | 6.216 | 0.798 |
| Mix-Piece | 6/6 | 12.273 | 0.00564 | 0.999 | 36.595 | 8.634 |

### Maximum error ε / D0 = 0.0005

| Method | Pass | Complete MB | RMS / D0 (%) | Max / ε | Verified encode s | Isolated decode s |
| --- | --- | --- | --- | --- | --- | --- |
| ★ Shipped MDZ selector | 6/6 | 2.360 | 0.02815 | 0.998 | 17.732 | 0.640 |
| Morton + MDZ | 6/6 | 2.413 | 0.02814 | 0.997 | 7.082 | 0.694 |
| MDZ | 6/6 | 2.539 | 0.02815 | 0.998 | 6.928 | 0.629 |
| Morton + lattice + MDZ | 6/6 | 2.694 | 0.02859 | 0.996 | 6.842 | 0.791 |
| Lattice + MDZ | 6/6 | 2.921 | 0.02860 | 0.994 | 6.611 | 0.770 |
| Lattice + SPERR | 6/6 | 3.279 | 0.01679 | 0.915 | 9.233 | 1.203 |
| SPERR | 6/6 | 3.764 | 0.01715 | 0.966 | 5.744 | 1.178 |
| Native temporal / bitplanes | 6/6 | 4.044 | 0.02190 | 1.000 | 18.653 | 1.155 |
| Native temporal / auto packing | 6/6 | 4.570 | 0.02190 | 1.000 | 17.653 | 0.882 |
| PFPL | 6/6 | 4.823 | 0.02886 | 0.999 | 3.729 | 0.490 |
| HRTC | 6/6 | 5.381 | 0.01870 | 0.922 | 5.502 | 0.701 |
| Mix-Piece | 6/6 | 8.606 | 0.02793 | 0.999 | 30.639 | 7.817 |

### Maximum error ε / D0 = 0.001

| Method | Pass | Complete MB | RMS / D0 (%) | Max / ε | Verified encode s | Isolated decode s |
| --- | --- | --- | --- | --- | --- | --- |
| ★ Shipped MDZ selector | 6/6 | 1.928 | 0.05613 | 0.995 | 18.066 | 0.664 |
| Morton + MDZ | 6/6 | 1.945 | 0.05613 | 0.995 | 6.999 | 0.663 |
| MDZ | 6/6 | 2.113 | 0.05599 | 0.995 | 6.858 | 0.642 |
| Morton + lattice + MDZ | 6/6 | 2.210 | 0.05665 | 0.993 | 6.804 | 0.805 |
| Lattice + MDZ | 6/6 | 2.359 | 0.05699 | 0.996 | 6.562 | 0.772 |
| Lattice + SPERR | 6/6 | 2.712 | 0.03170 | 0.973 | 8.724 | 1.064 |
| SPERR | 6/6 | 3.160 | 0.03306 | 0.966 | 5.679 | 1.153 |
| Native temporal / bitplanes | 6/6 | 3.272 | 0.04639 | 1.000 | 15.958 | 1.074 |
| Native temporal / auto packing | 6/6 | 3.719 | 0.04639 | 1.000 | 15.058 | 0.831 |
| PFPL | 6/6 | 4.059 | 0.05770 | 0.997 | 3.740 | 0.493 |
| HRTC | 6/6 | 4.209 | 0.04099 | 0.940 | 5.067 | 0.649 |
| Mix-Piece | 6/6 | 6.783 | 0.05587 | 0.998 | 28.076 | 7.404 |

## Temporal sparsification: contribution evidence

The mesh selector chooses among MDZ compositions; its wins do not measure temporal knot allocation. GrowFields exposes the native temporal candidates under the matched full-field contract. The separate controlled [temporal contribution audit](../../research/temporal-contribution-audit.md) distinguishes whole-field temporal sparsification, spatial control packing and finite-grammar discrete allocation. The previous [same-grammar knot-allocation study](../../demos/cloth/round2/README.md) remains a small-window diagnostic. Dynamic programming is optimal for admitted additive records, not for arbitrary splines or final entropy-coded bytes.

| Full field | T0S0 MB | T1S0 MB | T0S1 MB | T1S1 MB | T saving at S0 | T saving at S1 |
| --- | --- | --- | --- | --- | --- | --- |
| growfields | 0.771 | 0.183 | 0.394 | 0.167 | 76.31% | 57.57% |
| cloth | 2.527 | 0.803 | 1.786 | 0.866 | 68.21% | 51.49% |
| dt4d | 2.742 | 1.469 | 2.029 | 1.389 | 46.42% | 31.53% |

This twelve-cell screen uses the complete lexicographically first existing evaluation field per mesh dataset plus the complete GrowFields bake. T0 retains every quantized endpoint in the polynomial grammar; T1 uses greedy mixed-degree spans. Both have identical quantization, packet membership and Zstd level. S0 uses identity order/shuffled absolute controls; S1 uses fixed source-motion order plus spatial-delta-shuffle, including within-run temporal differencing. Paired S cells must have bitwise-identical decoded geometry. T0 pays per-endpoint index/degree overhead, so these are fixed-grammar mechanism savings, not gains against the strongest dense codec. Actual RMS can differ between T0 and T1. This is a one-field-per-corpus diagnostic, not a new holdout, a DP ablation, or a controlled timing comparison. The full quantization/identity/audit witnesses remain in the metadata.

## Related methods and decoder scope

The measured author cores are MDZ (2022), HRTC (2016), SPERR (2023), Mix-Piece (2024) and PFPL (2025). They remain attributed to their authors; our contribution is the bounded transport, compositions and measured orchestration. See the [reference coverage audit](../cross-dataset/reference-coverage.md) and [temporal prior art and integration plan](../../research/temporal-contribution-audit.md). TVMC and N4MC use a different surface-RD contract and are not assigned fabricated results in the original-ID trajectory table.

“All methods” here means the predeclared twelve-policy common mesh catalogue and thirteen GrowFields candidates. The historical HPEZ/QoZ2 cloth addendum and per-frame Draco DT4D supplement remain in the previous scorecard; their timing is not refreshed or mixed into this cohort. PILOT-C and SPOP/SplineOP are identified as next comparisons in the related-work audit, not presented as measured baselines here.

A common file extension is a container convention, not one numerical decoder. Built-in trajectory packets share `trajectory_codec.api.decode`, which dispatches by stored codec/version metadata. The new `trajectory_agent.archive.decode_archive` and `trajectory-archive` CLI dispatch supported bounded native and registered author archives, including the optional compact envelope. Streamed `.trc`, indexed `.mseq` and browser `.btrj` workflows retain their separate routes. Optional author packets require pinned external dependencies. The precise claim is **a common decoding interface for registered bounded archive formats**, not a universal decoder for every project output.

## Resource and evidence contract

Heavy phases run serially on one CPU with one numerical-library thread. Each phase has a 90-second CPU/wall ceiling, 256 MiB numerical workspace, 768 MiB worker address-space cap and at most one 768 MiB author-child cap; the coordinator has a 384 MiB soft address-space cap. The declared combined 1,920 MiB address-space allowance is not a measured simultaneous RSS. Each main study has its own 2,700-second wall cap and 1 GiB disk cap, with a 272 MiB phase reserve. Failures are visible, have null winning bytes and cannot be selected. No scientific case is retried to repair a benchmark result.

[Machine-readable aggregate](summary.json) · [Frozen source and metadata identities](source-manifest.json) · [Portable measured metadata](evidence/source-metadata.zip). Local original data, executables and compressed packet witnesses remain outside Git; their identities are recorded. [Reproduction and metadata-only table rebuilding](reproduce.md).

[Previous scorecard and historical timing cohorts](../cross-dataset/README.md) · [Benchmark index](../README.md)
