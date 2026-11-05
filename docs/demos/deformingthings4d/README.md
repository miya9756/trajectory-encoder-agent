# Fresh animation meshes and indexed temporal blocks

![Fresh-field rate, distortion, encoding, decoding and indexed-frame access](figures/mesh-sequences.png)

**★ Shipped selector** identifies the four-way MDZ policy family. This page retains its frozen pre-pruning timings; the [current shipped implementation and paired timings](../selector-cost/README.md) preserve the same winning packets.

The primary input/profile recipe was frozen before any source coordinates were decoded: three animal species and three humanoid subjects, **2,532,020 original vertex–frame positions**, every original vertex and every source frame. All twelve prior profiles transfer unchanged from the cloth study. These fields were fresh to this compression evaluation at selection time; they become known development data after this frozen evaluation.

[Self-contained HTML](report.html) · [metadata](summary.json) · [evidence](evidence/manifest.json) · [reproduction](reproduce.md) · [indexed file format and CLI](../../guides/mesh-sequences.md)

## Frozen twelve-method evaluation

The primary contains 216 complete method/clip/bound cases. Its uncompressed complete geometry is 30.988 MB, including 30.384 MB of dense XYZ; the original `.anime` files total 30.984 MB. The complete-geometry denominator includes float32 positions, the exact canonical clock and original uint32 topology.

At `epsilon/D0 = 0.0005`, the frozen four-way selector stores **2.360 MB** (13.13× complete raw geometry/archive; 12.87× dense XYZ/archive); the fixed Morton+lattice+MDZ profile stores 2.694 MB. Verified encoding sums 20.772 s for selection and 6.833 s for that fixed profile. Selection time charges every attempted branch and its acceptance work.

The strongest single fixed primary profile in hindsight here is Morton/MDZ. The live selector uses 2.96× its verified encoding time for 2.20% fewer stored bytes. This is a measured storage/search-cost tradeoff, not free codec discovery.

The post hoc envelope of passing first packets across the twelve primary methods is 2.346 MB at this bound. The four-way selector's storage excess is **14,048 bytes (0.60%)**. This broader envelope describes the measured catalogue; the live selector covers four MDZ branches.

| Frozen method | Complete MB | Raw/archive | RMS / D0 (%) | max / ε | Verified encode s | Full decode s | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HRTC | 5.381 | 5.76× | 0.01870 | 0.922 | 5.488 [5.477, 5.531] | 0.699 [0.687, 0.717] | 6/6 |
| MDZ | 2.539 | 12.20× | 0.02815 | 0.998 | 6.860 [6.828, 6.970] | 0.631 [0.626, 0.701] | 6/6 |
| Morton + lattice + MDZ | 2.694 | 11.50× | 0.02859 | 0.996 | 6.833 [6.796, 7.642] | 0.790 [0.785, 0.810] | 6/6 |
| Lattice + MDZ | 2.921 | 10.61× | 0.02860 | 0.994 | 6.589 [6.553, 7.321] | 0.749 [0.727, 0.754] | 6/6 |
| Morton + MDZ | 2.413 | 12.84× | 0.02814 | 0.997 | 7.027 [6.947, 7.086] | 0.650 [0.646, 0.667] | 6/6 |
| Mix-Piece | 8.606 | 3.60× | 0.02793 | 0.999 | 30.727 [30.283, 31.199] | 7.738 [7.632, 7.933] | 6/6 |
| Native temporal, auto packing | 4.570 | 6.78× | 0.02190 | 1.000 | 17.626 [17.610, 19.555] | 0.877 [0.875, 0.889] | 6/6 |
| Native temporal, bit planes | 4.044 | 7.66× | 0.02190 | 1.000 | 18.606 [18.576, 20.477] | 1.151 [1.149, 1.160] | 6/6 |
| PFPL | 4.823 | 6.43× | 0.02886 | 0.999 | 3.714 [3.655, 3.767] | 0.494 [0.473, 0.551] | 6/6 |
| **★ Shipped selector** | 2.360 | 13.13× | 0.02815 | 0.998 | 20.772 [20.603, 21.449] | 0.653 [0.630, 0.660] | 6/6 |
| SPERR | 3.764 | 8.23× | 0.01715 | 0.966 | 5.743 [5.734, 5.809] | 1.179 [1.173, 1.196] | 6/6 |
| Morton + lattice + SPERR | 3.279 | 9.45× | 0.01679 | 0.915 | 9.183 [9.119, 9.881] | 1.205 [1.202, 1.243] | 6/6 |

These encoder timers enclose the complete public in-memory API, then a common fresh decode/original-source audit. Full decoders run in separate processes: one untimed full decode, three timed decodes, and only then original source loading/auditing. Times sum six per-clip medians; brackets sum the minima/maxima of three local repetitions and are not confidence intervals. The first encoding packet supplies storage and distortion. The selector is a finite measured four-way policy, not an external language-model call.

| ε / D0 | First-packet selections across six fields | Selector MB | Best fixed branch MB | Selector minus four-branch envelope, bytes |
| --- | --- | ---: | ---: | ---: |
| 0.01% | Direct MDZ: 2; Morton + MDZ: 4 | 3.661 | 3.702 | 0 |
| 0.05% | Direct MDZ: 3; Morton + MDZ: 3 | 2.360 | 2.413 | 0 |
| 0.10% | Direct MDZ: 1; Morton + MDZ: 5 | 1.928 | 1.945 | 0 |

The best fixed branch and per-case minimum above are descriptive outcomes of separately measured direct, lattice, Morton and joint MDZ branches. They are not precomputed choices supplied to the live selector, and a hindsight winner is not a newly frozen deployment policy. Counts describe the six first packets; outer candidate rows do not count every numerical subtrial.

Across all 18 first packets, the unchanged policy selected Direct MDZ 6 times and Morton + MDZ 12 times. Neither lattice branch was selected on this finite grid. This records transfer of the frozen policy to new motion; it does not prune or retune its catalogue.

## Scope of the four-way selector

The live selector covers four MDZ branches. Native temporal and the other primary methods can win outside that catalogue. The following **post hoc finite measured envelope** takes the smallest passing first packet for each field/bound among all twelve primary methods. It is a descriptive storage comparison, not an implemented twelve-way selector or a source of free encoding/search time. It does not test the separate generic streaming agent.

| ε / D0 | Selector MB | Best passing measured MB | Selector extra bytes (%) | Passing method-cases | Selector fields passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.01% | 3.661 | 3.655 | 5,906 (0.16%) | 72/72 | 6/6 |
| 0.05% | 2.360 | 2.346 | 14,048 (0.60%) | 72/72 | 6/6 |
| 0.10% | 1.928 | 1.914 | 13,250 (0.69%) | 72/72 | 6/6 |

Storage regret is `selector bytes − best passing measured bytes`, divided by envelope bytes for the percentage. Pooled regret compares the two complete six-field byte sums. Failed candidates are excluded from minima with null bytes and remain listed in per-case metadata; any absent planned case rejects a completed report. The envelope has no assigned encoding time. The separate Draco supplement is outside this twelve-method envelope.

| Field at the middle bound | Selected MDZ branch | Selector bytes | Best passing measured method(s) | Best bytes | Selector extra bytes (%) | Passing methods |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `elephantLN0_act1` | `Morton + MDZ` | 400887 | Morton/MDZ, Selector | 400887 | 0 (0.00%) | 12/12 |
| `foxXAT_Lie` | `Direct MDZ` | 372941 | MDZ, Selector | 372941 | 0 (0.00%) | 12/12 |
| `zebraBM_eat` | `Direct MDZ` | 132219 | HRTC | 118171 | 14,048 (11.89%) | 12/12 |
| `AJ_Snatch` | `Direct MDZ` | 639290 | MDZ, Selector | 639290 | 0 (0.00%) | 12/12 |
| `TY_OneHandClubCombo` | `Morton + MDZ` | 450038 | Morton/MDZ, Selector | 450038 | 0 (0.00%) | 12/12 |
| `arissa_Standing1HMagicAttack03` | `Morton + MDZ` | 364969 | Morton/MDZ, Selector | 364969 | 0 (0.00%) | 12/12 |

## Static-mesh codec supplement

A separate **18-case** supplement runs official Draco 1.5.9 on independent frame meshes. Its topology-only mode rule uses EdgeBreaker when every original vertex is face-referenced, and Sequential when isolated original vertices exist. An explicit uint32 vertex-ID attribute preserves every original row identity. Repeated decoded IDs are allowed only with bitwise-identical XYZ and complete original-ID coverage. The native oriented triangle multiset is checked, preserving winding and duplicate counts; the wrapper returns the exact original face order from its lossless global topology. The native transport is `DRAMSH02`, and its mode is recorded explicitly. Every native frame stream, repeated connectivity, ID attribute and required wrapper byte is charged. For each frame, `R` is the largest float32 coordinate extent (1 for a constant frame). The frozen starting precision is `q0 = clamp(ceil(log2(1 + sqrt(3) R / (2 epsilon))), 1, 30)`; there are at most three total attempts at `q0`, `q0+1`, `q0+2`, capped at 30. The first fresh float32 Euclidean audit pass is accepted; otherwise the complete field fails. The starting rule uses the ideal nearest-cell bound; the native float32 audit decides acceptance. This bounded upward search is not an optimized Draco rate–distortion envelope. Every precision attempt remains inside accepted encoding latency. This is an intra-frame mesh baseline; it does not exploit temporal coherence and is not presented as dynamic-mesh state of the art. [Pinned official Draco source](https://github.com/google/draco/tree/554628821c3448319d7d4ae48db170b8c63e1aaf).

| ε / D0 | Frozen method | Complete MB | Raw/archive | RMS / D0 (%) | max / ε | Verified encode s | Full decode s | Pass |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.01% | Draco, per-frame meshes | 11.856 | 2.61× | 0.00477 | 0.961 | 8.863 [8.828, 8.946] | 1.632 [1.627, 1.695] | 6/6 |
| 0.05% | Draco, per-frame meshes | 9.860 | 3.14× | 0.02097 | 0.948 | 8.881 [8.857, 8.940] | 1.638 [1.627, 1.641] | 6/6 |
| 0.10% | Draco, per-frame meshes | 8.955 | 3.46× | 0.04194 | 0.949 | 8.706 [8.676, 8.760] | 1.636 [1.632, 1.647] | 6/6 |

All three rows use the same original field set and global-D0 error ceilings as the primary. Their actual audited RMS values are reported; equal maximum-error ceilings do not imply equal measured distortion. The twelve-method predeclaration remains unchanged, and the supplement has its own configuration, decoder pin and raw phase evidence.

First-call native frame records at the middle bound: edgebreaker: 592. The isolated-vertex fallback is covered by native fixtures; its presence in the codec does not imply it was exercised by these fresh meshes.

## Real indexed-container comparison

Both policies call the same public `compress_file` implementation: either one complete source-length block or at most 64 frames per block. Both pay source-file hashes, bounded window reads, final publication, complete container metadata and acceptance checks, followed by a common fresh full-file decode/source audit. **These file-wrapper times have a different boundary from the in-memory table above.** Block fitting can change decoded geometry; both reconstructions must independently satisfy the same whole-sequence error ceiling.

| ε / D0 | Block policy | Entire file MB | RMS / D0 (%) | max / ε | Verified file encode s | Full file decode s | Indexed frame ms | Pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.01% | At most 64 frames per block | 4.375 | 0.00564 | 0.996 | 34.754 [34.531, 35.572] | 1.137 [1.114, 1.191] | 98.369 | 6/6 |
| 0.05% | At most 64 frames per block | 2.983 | 0.02810 | 0.998 | 34.295 [34.027, 35.200] | 1.116 [1.107, 1.153] | 97.939 | 6/6 |
| 0.10% | At most 64 frames per block | 2.558 | 0.05612 | 0.994 | 34.446 [34.257, 35.393] | 1.115 [1.106, 1.145] | 97.534 | 6/6 |
| 0.01% | Whole sequence in one block | 3.906 | 0.00565 | 0.996 | 21.934 [21.885, 22.929] | 0.666 [0.663, 0.717] | 110.694 | 6/6 |
| 0.05% | Whole sequence in one block | 2.606 | 0.02815 | 0.998 | 21.814 [21.756, 22.672] | 0.675 [0.654, 0.681] | 109.319 | 6/6 |
| 0.10% | Whole sequence in one block | 2.173 | 0.05613 | 0.995 | 21.745 [21.671, 22.617] | 0.665 [0.659, 0.670] | 111.498 | 6/6 |

At the middle bound, 64-frame blocks change complete file storage by +14.50%, verified file encoding time by +57.22%, and full file decoding time by +65.35%. Mean indexed-frame latency changes from 109.319 ms to 97.939 ms (1.12× faster). On these short 60–164-frame sources, the measured benefit is modest local frame access with bounded block residency; the storage and full-reconstruction costs remain visible.


| First-call block choices at the middle bound | Chosen blocks |
| --- | --- |
| At most 64 frames per block | Direct MDZ: 3; Lattice + MDZ: 2; Morton + MDZ: 7 |
| Whole sequence in one block | Direct MDZ: 3; Morton + MDZ: 3 |

The lattice branch can win individual 64-frame windows even though it did not win a whole-field first packet in the primary grid. The frozen selector is unchanged; these counts describe different admitted source windows.


Indexed-frame times include a fresh reader/index, the selected block read/decode, and extraction of one original frame. Queries are the original first, quarter, middle, three-quarter and last frame of each clip. Each has an untimed warmup and three timed repetitions; the table averages the 30 per-query medians. Every returned frame hash must match the corresponding complete reconstruction. No full reconstruction is retained during seeking. After every timer has finished, one additional untimed full decode is fingerprint-checked and then audited against newly loaded original arrays. That extra decode is recorded and charged to whole worker resources, rather than decoder/frame timers. This is warmed local file access, not cold storage, network or browser latency.

The entire output file is charged, including outer headers/checksums, block index, global clock/topology and all nested payload side information. Every block receives the same epsilon derived from the **complete original first-frame D0**. There is no per-block renormalization, source subsampling or dropped coverage. For a source shorter than 64 frames, both policies contain one block, which remains part of the comparison.

## Input provenance and interpretation

DeformingThings4D contains synthetic rigged animation meshes with persistent original vertex indices; these are not registered real scans. Preparation uses float32 initial coordinates plus each independent float32 displacement from that base, preserving original vertex/face order and winding. The `.anime` format stores no physical clock or frame rate; this study declares exact float64 frame indices `0…T−1` and makes no physical-fps claim.

| Stratum | Complete animation | Frames | Vertices | Triangles |
| --- | --- | ---: | ---: | ---: |
| animals/elephant | `elephantLN0_act1` | 67 | 5105 | 10200 |
| animals/fox | `foxXAT_Lie` | 121 | 4689 | 8694 |
| animals/zebra | `zebraBM_eat` | 60 | 4505 | 8388 |
| humanoids/AJ | `AJ_Snatch` | 164 | 4194 | 8050 |
| humanoids/TY | `TY_OneHandClubCombo` | 110 | 2931 | 5638 |
| humanoids/arissa | `arissa_Standing1HMagicAttack03` | 70 | 4887 | 8970 |

Eligibility uses only headers: 60–240 frames, at most 8,192 vertices, 16,384 triangles and 1,048,576 vertex–frames, plus exact file length. Sorting is case-sensitive Unicode code-point order. Select the first three eligible animal species and human subjects, then the first eligible animation per stratum. The complete header inventory, explicit species mapping, selected source hashes, frozen profiles and preparation source are preserved in the evidence. The original local download session/version is unavailable; the exact local `.anime` SHA-256 identities define this study.

[Dataset and format](https://github.com/rabbityl/DeformingThings4D) · [official renderer](https://github.com/rabbityl/DeformingThings4D/blob/main/code/anime_renderer.py) · [research/education terms](https://docs.google.com/forms/d/e/1FAIpQLSckMLPBO8HB8gJsIXFQHtYVQaTPTdd-rZQzyr9LIIkHA515Sg/viewform). Dataset attribution: Li et al., *4DComplete: Non-Rigid Motion Estimation Beyond the Observable Surface*, ICCV 2021. Raw animation/array/archive data stays outside the repository.

The preserved final source freeze is dated `2026-11-04T09:36:51.055924+00:00` and binds 79 Python source files, the prepared manifest, input/profile recipe and admitted Draco configuration. It records that no real encoder had run on any of these six fields before this freeze. The renderer checks those source/input/configuration identities against the measured studies.

## All primary error ceilings

### epsilon / D0 = 0.01%

| Frozen method | Complete MB | Raw/archive | RMS / D0 (%) | max / ε | Verified encode s | Full decode s | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HRTC | 8.281 | 3.74× | 0.00283 | 0.909 | 6.138 [6.112, 6.188] | 0.806 [0.797, 0.817] | 6/6 |
| MDZ | 4.020 | 7.71× | 0.00564 | 0.996 | 6.882 [6.824, 6.985] | 0.639 [0.635, 0.665] | 6/6 |
| Morton + lattice + MDZ | 4.214 | 7.35× | 0.00573 | 0.996 | 6.842 [6.820, 7.637] | 0.804 [0.795, 0.811] | 6/6 |
| Lattice + MDZ | 4.585 | 6.76× | 0.00574 | 0.993 | 6.616 [6.599, 7.410] | 0.765 [0.763, 0.769] | 6/6 |
| Morton + MDZ | 3.702 | 8.37× | 0.00565 | 0.995 | 7.027 [6.929, 7.115] | 0.665 [0.648, 0.685] | 6/6 |
| Mix-Piece | 12.273 | 2.52× | 0.00564 | 0.999 | 36.337 [35.556, 36.692] | 8.617 [8.283, 8.930] | 6/6 |
| Native temporal, auto packing | 6.643 | 4.67× | 0.00393 | 1.000 | 22.876 [22.852, 26.982] | 0.996 [0.994, 1.009] | 6/6 |
| Native temporal, bit planes | 6.076 | 5.10× | 0.00393 | 1.000 | 24.032 [23.991, 25.933] | 1.288 [1.285, 1.300] | 6/6 |
| PFPL | 6.787 | 4.57× | 0.00577 | 0.995 | 3.699 [3.658, 3.762] | 0.514 [0.480, 0.545] | 6/6 |
| **★ Shipped selector** | 3.661 | 8.46× | 0.00565 | 0.996 | 20.863 [20.695, 21.662] | 0.659 [0.638, 0.678] | 6/6 |
| SPERR | 5.370 | 5.77× | 0.00364 | 0.955 | 5.964 [5.873, 6.067] | 1.280 [1.274, 1.292] | 6/6 |
| Morton + lattice + SPERR | 4.881 | 6.35× | 0.00370 | 0.962 | 9.401 [9.374, 10.147] | 1.290 [1.285, 1.296] | 6/6 |

### epsilon / D0 = 0.05%

| Frozen method | Complete MB | Raw/archive | RMS / D0 (%) | max / ε | Verified encode s | Full decode s | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HRTC | 5.381 | 5.76× | 0.01870 | 0.922 | 5.488 [5.477, 5.531] | 0.699 [0.687, 0.717] | 6/6 |
| MDZ | 2.539 | 12.20× | 0.02815 | 0.998 | 6.860 [6.828, 6.970] | 0.631 [0.626, 0.701] | 6/6 |
| Morton + lattice + MDZ | 2.694 | 11.50× | 0.02859 | 0.996 | 6.833 [6.796, 7.642] | 0.790 [0.785, 0.810] | 6/6 |
| Lattice + MDZ | 2.921 | 10.61× | 0.02860 | 0.994 | 6.589 [6.553, 7.321] | 0.749 [0.727, 0.754] | 6/6 |
| Morton + MDZ | 2.413 | 12.84× | 0.02814 | 0.997 | 7.027 [6.947, 7.086] | 0.650 [0.646, 0.667] | 6/6 |
| Mix-Piece | 8.606 | 3.60× | 0.02793 | 0.999 | 30.727 [30.283, 31.199] | 7.738 [7.632, 7.933] | 6/6 |
| Native temporal, auto packing | 4.570 | 6.78× | 0.02190 | 1.000 | 17.626 [17.610, 19.555] | 0.877 [0.875, 0.889] | 6/6 |
| Native temporal, bit planes | 4.044 | 7.66× | 0.02190 | 1.000 | 18.606 [18.576, 20.477] | 1.151 [1.149, 1.160] | 6/6 |
| PFPL | 4.823 | 6.43× | 0.02886 | 0.999 | 3.714 [3.655, 3.767] | 0.494 [0.473, 0.551] | 6/6 |
| **★ Shipped selector** | 2.360 | 13.13× | 0.02815 | 0.998 | 20.772 [20.603, 21.449] | 0.653 [0.630, 0.660] | 6/6 |
| SPERR | 3.764 | 8.23× | 0.01715 | 0.966 | 5.743 [5.734, 5.809] | 1.179 [1.173, 1.196] | 6/6 |
| Morton + lattice + SPERR | 3.279 | 9.45× | 0.01679 | 0.915 | 9.183 [9.119, 9.881] | 1.205 [1.202, 1.243] | 6/6 |

### epsilon / D0 = 0.10%

| Frozen method | Complete MB | Raw/archive | RMS / D0 (%) | max / ε | Verified encode s | Full decode s | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HRTC | 4.209 | 7.36× | 0.04099 | 0.940 | 5.060 [5.043, 5.114] | 0.651 [0.646, 0.666] | 6/6 |
| MDZ | 2.113 | 14.66× | 0.05599 | 0.995 | 6.827 [6.788, 6.901] | 0.627 [0.622, 0.653] | 6/6 |
| Morton + lattice + MDZ | 2.210 | 14.02× | 0.05665 | 0.993 | 6.820 [6.786, 7.603] | 0.787 [0.781, 0.809] | 6/6 |
| Lattice + MDZ | 2.359 | 13.13× | 0.05699 | 0.996 | 6.574 [6.514, 7.340] | 0.745 [0.736, 0.751] | 6/6 |
| Morton + MDZ | 1.945 | 15.93× | 0.05613 | 0.995 | 6.995 [6.954, 7.072] | 0.661 [0.652, 0.666] | 6/6 |
| Mix-Piece | 6.783 | 4.57× | 0.05587 | 0.998 | 28.397 [28.090, 28.802] | 7.441 [7.270, 7.591] | 6/6 |
| Native temporal, auto packing | 3.719 | 8.33× | 0.04639 | 1.000 | 15.037 [14.975, 16.913] | 0.830 [0.828, 0.840] | 6/6 |
| Native temporal, bit planes | 3.272 | 9.47× | 0.04639 | 1.000 | 15.833 [15.815, 17.735] | 1.074 [1.071, 1.084] | 6/6 |
| PFPL | 4.059 | 7.63× | 0.05770 | 0.997 | 3.708 [3.620, 3.793] | 0.475 [0.453, 0.516] | 6/6 |
| **★ Shipped selector** | 1.928 | 16.08× | 0.05613 | 0.995 | 20.641 [20.431, 21.499] | 0.661 [0.651, 0.680] | 6/6 |
| SPERR | 3.160 | 9.81× | 0.03306 | 0.966 | 5.676 [5.556, 5.776] | 1.151 [1.142, 1.198] | 6/6 |
| Morton + lattice + SPERR | 2.712 | 11.42× | 0.03170 | 0.973 | 8.703 [8.594, 9.390] | 1.094 [1.086, 1.101] | 6/6 |

## Limits and attribution

Each study runs serially with one CPU/thread, 256 MiB numerical workspace, 768 MiB worker/author address-space limits and a 1,920 MiB declared combined ceiling. Phases retain 90-second CPU/wall caps; each study retains a 2,700-second deadline, 1 GiB output cap and 272 MiB phase reserve. Caps are not observed simultaneous RSS. Failures and unknown process costs remain visible and cannot create winning partial sizes.

Six bounded fixed-topology fields do not establish million-track throughput or broad application generalization. Source-frame position bounds do not certify intermediate-time motion, derivatives, collisions or topology quality. Whole-field native temporal profiles still use greedy fitting; this experiment adds no full-field discrete-DP effectiveness claim. No specialist time-varying-topology codec is presented as an identity-preserving matched baseline.

MDZ, HRTC, PFPL, SPERR and Mix-Piece retain their authored numerical cores and pinned dependencies. [Author citations and adapter scope](../cloth/unified/README.md#attribution). The first-party selection, predictors, packing, indexed container, file workflow and validation remain separate integration components.
