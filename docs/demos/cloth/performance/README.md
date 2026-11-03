# Performance round: fewer fits and less repeated work

![Same-data before/after encoding, decoding and work reuse](figures/performance.png)

At the middle error ceiling, the complete four-way selector's verified encoding time changes from **47.72 s to 21.14 s (2.26×)** across the six clips. It retains the same 3.348 MB pooled archive; 6/6 first-packet and 6/6 complete decoded-array hashes match. These are same-host local observations with an earlier saved baseline.

The current primary run has **216 complete cases**, with a separate **18-case** shared-work ablation. Both retain all original float32 vertices, all 240 frames, exact clocks and lossless static topology. The six clips and three error ceilings are unchanged; these are already-seen development workloads.

[Self-contained HTML](report.html) · [full metadata](summary.json) · [evidence](evidence/manifest.json) · [implementation and proof](implementation.md) · [reproduction](reproduce.md)

## Middle maximum-error ceiling

`epsilon = 0.0005 × D0`, using each complete initial-frame box diagonal in original coordinate units.

| Method | MB before → after | Verified encode s before → after | Speedup | Decode s before → after | Exact packet / decoded cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| HRTC | 5.637 → 5.637 | 7.741 [7.707, 7.820] → 7.711 [7.687, 7.791] | 1.00× | 0.811 → 0.807 | 6 / 6 of 6 |
| MDZ | 4.400 → 4.400 | 7.713 [7.651, 7.788] → 7.676 [7.644, 7.755] | 1.00× | 0.492 → 0.500 | 6 / 6 of 6 |
| Morton + lattice + MDZ | 3.498 → 3.498 | 17.582 [17.394, 18.362] → 8.560 [8.467, 9.358] | 2.05× | 0.768 → 0.780 | 6 / 6 of 6 |
| Lattice + MDZ | 3.750 → 3.750 | 12.182 [12.085, 12.961] → 7.729 [7.694, 8.497] | 1.58× | 0.699 → 0.680 | 6 / 6 of 6 |
| Morton + MDZ | 3.714 → 3.714 | 12.365 [12.319, 12.483] → 8.004 [7.964, 8.110] | 1.54× | 0.541 → 0.524 | 6 / 6 of 6 |
| Mix-Piece | 8.766 → 8.766 | 34.758 [34.368, 35.266] → 34.354 [33.945, 34.939] | 1.01× | 8.561 → 8.470 | 6 / 6 of 6 |
| Native temporal, auto packing | 5.420 → 5.420 | 28.782 [28.755, 30.678] → 26.848 [26.826, 28.937] | 1.07× | 0.692 → 0.690 | 6 / 6 of 6 |
| Native temporal, bit planes | 4.401 → 4.401 | 30.213 [30.118, 32.061] → 28.489 [28.307, 30.258] | 1.06× | 1.208 → 1.204 | 6 / 6 of 6 |
| PFPL | 6.325 → 6.325 | 5.041 [4.990, 5.180] → 4.996 [4.961, 5.041] | 1.01× | 0.333 → 0.324 | 6 / 6 of 6 |
| Measured four-way MDZ selector | 3.348 → 3.348 | 47.718 [47.592, 48.613] → 21.140 [21.023, 21.944] | 2.26× | 0.660 → 0.673 | 6 / 6 of 6 |
| SPERR | 7.061 → 7.061 | 8.868 [8.806, 8.924] → 8.728 [8.646, 8.853] | 1.02× | 1.466 → 1.465 | 6 / 6 of 6 |
| Morton + lattice + SPERR | 6.276 → 6.276 | 14.481 [14.384, 15.232] → 14.435 [14.378, 15.237] | 1.00× | 1.573 → 1.568 | 6 / 6 of 6 |

Every encoder value measures the complete public call followed by the same common fresh decode/source audit. All internal search and mandatory validations remain charged. Decoder measurements use a separate process, one untimed complete decode and three timed decodes before source arrays are loaded. Times sum per-clip medians; brackets sum per-clip minima/maxima and are not confidence intervals.

Across the full primary comparison, **216/216 first archive hashes** and **216/216 complete decoded-array hashes** match the earlier study. The hashes cover decoded XYZ dtype/shape/values, exact clocks and original topology. First packets supply storage and error; later repetitions cannot replace them with smaller outputs.

## Shared-work ablation

The updated selector is repeated with `reuse_work=False`. Its numerical sources, four candidate definitions, normal-diagnostic policy and mandatory original-source position checks are otherwise unchanged. This isolates the request-local order/topology work cache within the new implementation.

| Maximum error / D0 | Verified selector s, reuse off → on | Speedup | MB off → on | Exact packet / decoded cases |
| --- | ---: | ---: | ---: | ---: |
| 0.01% | 21.799 [21.649, 22.575] → 21.665 [21.571, 22.476] | 1.01× | 5.680 → 5.680 | 6 / 6 of 6 |
| 0.05% | 21.214 [21.052, 22.076] → 21.140 [21.023, 21.944] | 1.00× | 3.348 → 3.348 | 6 / 6 of 6 |
| 0.10% | 21.045 [20.959, 21.911] → 20.926 [20.866, 21.859] | 1.01× | 2.612 → 2.612 | 6 / 6 of 6 |

At the middle bound, reuse changes the summed median from 21.214 s to 21.140 s: 0.074 s (0.35%). Most of the observed selector reduction is already present in the updated no-reuse path. The cache removes duplicate preparation work, while its small observed latency difference does not establish a substantial speed gain. The local timing envelopes overlap.


| Work counter at the middle bound | Reuse off | Reuse on |
| --- | ---: | ---: |
| `source_position_audits` | 30 | 30 |
| `normal_diagnostic_audits` | 6 | 6 |
| `order_executions` | 12 | 6 |
| `order_cache_hits` | 0 | 6 |
| `topology_executions` | 24 | 12 |
| `topology_cache_hits` | 0 | 12 |
| `payload_builds` | 48 | 48 |
| `author_encode_streams` | 72 | 72 |
| `cache_reservation_fallbacks` | 0 | 0 |
| Maximum request cache bytes | 0 | 11712854 |

Counters sum the first timed public API call from each clip. The common outer benchmark acceptance audit is additional and is timed in both runs. Audit counters count actual invocations, including failed audits; payload-build and author-stream counters count attempted function entries, not guaranteed child launches after a preflight failure. Cache peak bytes are a per-request peak, not a summed memory measurement.

## What changed

- The native greedy scan visits the same candidate family from the farthest endpoint down and stops at its first feasible candidate. Lowest-degree preference and canonical controls are unchanged. No monotonic-feasibility assumption is used.
- MDZ compositions build internal payloads without repeatedly decoding and auditing intermediate residual surfaces. Every complete public candidate still receives a fresh decode and original-source position/identity audit.
- The selector reuses bounded request-local Morton ordering, permuted inputs and compressed topology. Floating-point model fitting is not reused across different vertex orders.
- Normal diagnostics describe the final selected geometry. They are separate from mandatory source-position acceptance; absent intermediate diagnostics are marked explicitly.

These are implementation and integration improvements. They introduce no new temporal allocation objective or new authored MDZ numerical compressor.

## All error ceilings

### Maximum error / D0 = 0.01%

| Method | MB before → after | Verified encode s before → after | Speedup | Decode s before → after | Exact packet / decoded cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| HRTC | 9.351 → 9.351 | 9.031 [8.977, 9.128] → 8.968 [8.950, 9.037] | 1.01× | 0.956 → 0.955 | 6 / 6 of 6 |
| MDZ | 7.597 → 7.597 | 7.892 [7.862, 7.985] → 7.806 [7.774, 7.914] | 1.01× | 0.496 → 0.496 | 6 / 6 of 6 |
| Morton + lattice + MDZ | 5.909 → 5.909 | 18.070 [17.960, 18.843] → 8.712 [8.629, 9.581] | 2.07× | 0.829 → 0.826 | 6 / 6 of 6 |
| Lattice + MDZ | 6.473 → 6.473 | 12.456 [12.368, 13.202] → 7.924 [7.834, 8.728] | 1.57× | 0.711 → 0.719 | 6 / 6 of 6 |
| Morton + MDZ | 6.350 → 6.350 | 12.704 [12.627, 12.801] → 8.146 [8.111, 8.176] | 1.56× | 0.544 → 0.538 | 6 / 6 of 6 |
| Mix-Piece | 14.271 → 14.271 | 41.830 [41.257, 42.267] → 41.342 [40.875, 42.119] | 1.01× | 9.685 → 9.444 | 6 / 6 of 6 |
| Native temporal, auto packing | 8.918 → 8.918 | 41.059 [40.866, 45.111] → 39.099 [39.040, 43.209] | 1.05× | 0.995 → 0.987 | 6 / 6 of 6 |
| Native temporal, bit planes | 7.126 → 7.126 | 42.474 [42.407, 44.431] → 40.632 [40.596, 42.615] | 1.05× | 1.427 → 1.454 | 6 / 6 of 6 |
| PFPL | 9.386 → 9.386 | 5.288 [5.212, 5.514] → 5.166 [5.117, 5.217] | 1.02× | 0.364 → 0.354 | 6 / 6 of 6 |
| Measured four-way MDZ selector | 5.680 → 5.680 | 49.234 [49.056, 49.954] → 21.665 [21.571, 22.476] | 2.27× | 0.794 → 0.783 | 6 / 6 of 6 |
| SPERR | 9.788 → 9.788 | 9.505 [9.460, 9.684] → 9.477 [9.373, 9.521] | 1.00× | 1.506 → 1.508 | 6 / 6 of 6 |
| Morton + lattice + SPERR | 8.918 → 8.918 | 15.721 [15.655, 16.527] → 15.673 [15.489, 16.423] | 1.00× | 1.717 → 1.712 | 6 / 6 of 6 |

### Maximum error / D0 = 0.05%

| Method | MB before → after | Verified encode s before → after | Speedup | Decode s before → after | Exact packet / decoded cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| HRTC | 5.637 → 5.637 | 7.741 [7.707, 7.820] → 7.711 [7.687, 7.791] | 1.00× | 0.811 → 0.807 | 6 / 6 of 6 |
| MDZ | 4.400 → 4.400 | 7.713 [7.651, 7.788] → 7.676 [7.644, 7.755] | 1.00× | 0.492 → 0.500 | 6 / 6 of 6 |
| Morton + lattice + MDZ | 3.498 → 3.498 | 17.582 [17.394, 18.362] → 8.560 [8.467, 9.358] | 2.05× | 0.768 → 0.780 | 6 / 6 of 6 |
| Lattice + MDZ | 3.750 → 3.750 | 12.182 [12.085, 12.961] → 7.729 [7.694, 8.497] | 1.58× | 0.699 → 0.680 | 6 / 6 of 6 |
| Morton + MDZ | 3.714 → 3.714 | 12.365 [12.319, 12.483] → 8.004 [7.964, 8.110] | 1.54× | 0.541 → 0.524 | 6 / 6 of 6 |
| Mix-Piece | 8.766 → 8.766 | 34.758 [34.368, 35.266] → 34.354 [33.945, 34.939] | 1.01× | 8.561 → 8.470 | 6 / 6 of 6 |
| Native temporal, auto packing | 5.420 → 5.420 | 28.782 [28.755, 30.678] → 26.848 [26.826, 28.937] | 1.07× | 0.692 → 0.690 | 6 / 6 of 6 |
| Native temporal, bit planes | 4.401 → 4.401 | 30.213 [30.118, 32.061] → 28.489 [28.307, 30.258] | 1.06× | 1.208 → 1.204 | 6 / 6 of 6 |
| PFPL | 6.325 → 6.325 | 5.041 [4.990, 5.180] → 4.996 [4.961, 5.041] | 1.01× | 0.333 → 0.324 | 6 / 6 of 6 |
| Measured four-way MDZ selector | 3.348 → 3.348 | 47.718 [47.592, 48.613] → 21.140 [21.023, 21.944] | 2.26× | 0.660 → 0.673 | 6 / 6 of 6 |
| SPERR | 7.061 → 7.061 | 8.868 [8.806, 8.924] → 8.728 [8.646, 8.853] | 1.02× | 1.466 → 1.465 | 6 / 6 of 6 |
| Morton + lattice + SPERR | 6.276 → 6.276 | 14.481 [14.384, 15.232] → 14.435 [14.378, 15.237] | 1.00× | 1.573 → 1.568 | 6 / 6 of 6 |

### Maximum error / D0 = 0.10%

| Method | MB before → after | Verified encode s before → after | Speedup | Decode s before → after | Exact packet / decoded cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| HRTC | 4.350 → 4.350 | 6.747 [6.716, 6.838] → 6.703 [6.576, 6.954] | 1.01× | 0.588 → 0.583 | 6 / 6 of 6 |
| MDZ | 3.357 → 3.357 | 7.685 [7.637, 7.769] → 7.670 [7.629, 7.744] | 1.00× | 0.475 → 0.475 | 6 / 6 of 6 |
| Morton + lattice + MDZ | 2.751 → 2.751 | 17.431 [17.302, 18.287] → 8.445 [8.382, 9.243] | 2.06× | 0.754 → 0.746 | 6 / 6 of 6 |
| Lattice + MDZ | 2.870 → 2.870 | 12.065 [11.983, 12.850] → 7.637 [7.607, 8.483] | 1.58× | 0.664 → 0.640 | 6 / 6 of 6 |
| Morton + MDZ | 2.843 → 2.843 | 12.310 [12.272, 12.419] → 7.956 [7.908, 8.013] | 1.55× | 0.523 → 0.519 | 6 / 6 of 6 |
| Mix-Piece | 6.684 → 6.684 | 32.171 [31.897, 32.564] → 31.926 [31.653, 32.148] | 1.01× | 8.173 → 8.134 | 6 / 6 of 6 |
| Native temporal, auto packing | 4.253 → 4.253 | 24.141 [24.080, 26.110] → 22.154 [22.105, 24.098] | 1.09× | 0.671 → 0.668 | 6 / 6 of 6 |
| Native temporal, bit planes | 3.485 → 3.485 | 25.394 [25.301, 27.258] → 23.458 [23.318, 25.358] | 1.08× | 1.120 → 1.117 | 6 / 6 of 6 |
| PFPL | 5.267 → 5.267 | 5.003 [4.964, 5.083] → 4.929 [4.906, 4.990] | 1.01× | 0.321 → 0.310 | 6 / 6 of 6 |
| Measured four-way MDZ selector | 2.612 → 2.612 | 47.335 [47.238, 48.323] → 20.926 [20.866, 21.859] | 2.26× | 0.638 → 0.657 | 6 / 6 of 6 |
| SPERR | 6.029 → 6.029 | 8.147 [8.073, 8.273] → 8.141 [8.087, 8.183] | 1.00× | 1.268 → 1.264 | 6 / 6 of 6 |
| Morton + lattice + SPERR | 5.279 → 5.279 | 14.334 [14.059, 15.056] → 14.187 [14.040, 14.889] | 1.01× | 1.595 → 1.581 | 6 / 6 of 6 |

## Measurement limits and attribution

The baseline is the saved earlier same-host unified study. The new studies use identical hardware/version, input, profile, timing and resource contracts, but the before/after runs are not contemporaneously paired. The four unchanged adapter controls (HRTC, PFPL, SPERR and Mix-Piece) help describe ambient drift; MDZ's authored engine is unchanged but its Python adapter is refactored. Three repetitions do not establish statistical significance for small timing differences. A cache hit count does not by itself establish a useful speed gain.

Numerical work uses one CPU/thread, 256 MiB workspace, 768 MiB hard worker address space, and a 1920 MiB combined declared address-space budget. Address-space ceilings are not observed simultaneous RSS. The largest recorded individual-process peak across current primary phases is 323.1 MiB. It includes import/setup and the common warmup helper where used, rather than an isolated codec-only peak. Setup/warmup costs remain in phase records; warmed decoding is not browser, cold-start or random-access playback latency.

These results do not establish full-field discrete-DP gains: the whole-field native representation still uses greedy allocation. The earlier [allocation pilots](../round2/README.md) retain their finite-catalogue and short-window scope.

Author numerical engines remain attributed in the [unified study](../unified/README.md#attribution). MDZ prediction, quantization and entropy coding remain the authored engine; first-party predictors, ordering, packing, validation and bounded orchestration are separate components.
