# Shipped paths versus measured reference implementations

**Decision: storage evidence is strong on the two mesh corpora; a comprehensive three-dataset SOTA claim is not yet supported.** The missing GrowFields academic comparisons and noncontemporaneous current/baseline timings deserve a focused benchmark round before further algorithm expansion.

This is a metadata-only evidence audit, not a new compression experiment. ★ identifies shipped output in its stated input scope. GrowFields uses a browser-demo trajectory codec; cloth and DT4D use the four-way MDZ mesh selector. There is no common measured selector across all three inputs.

## At a glance

| Dataset | Shipped output | Measured size comparator | Storage result | Evidence gap |
| --- | --- | --- | --- | --- |
| GrowFields | **★ Browser demo**: 177,001 B | grouped-plas browser: 177,464 B | 0.26% fewer; 21.31× dense/browser | No matched academic baseline; one bake |
| Cloth | **★ Shipped**: 3.348 MB | MDZ: 4.400 MB | 23.91% fewer; 19.02× raw/archive | 5 matched author references; current timing rerun incomplete |
| DT4D | **★ Shipped**: 2.360 MB | MDZ: 2.539 MB | 7.04% fewer; 13.13× raw/archive | 5 matched author references; current timing rerun incomplete |

The mesh headline uses the middle ceiling `epsilon/D0 = 0.0005` and the smallest pooled authored-reference archive, MDZ. Equal maximum-error ceilings permit different measured RMS; the tables below retain distortion. GrowFields has a different error budget, visibility pattern, raw-byte denominator and browser transport. No average compression ratio is computed across these scopes.

## Baseline coverage

| Reference | GrowFields | Cloth | DT4D | Comparison contract |
| --- | --- | --- | --- | --- |
| [MDZ](https://github.com/szcompressor/SZ3) | Not measured | Measured | Measured | Original-ID / max-Euclidean adapters |
| [HRTC](https://onlinelibrary.wiley.com/doi/10.1002/jcc.24405) | Not measured | Measured | Measured | Original-ID / max-Euclidean adapters |
| [PFPL](https://github.com/burtscher/PFPL) | Not measured | Measured | Measured | Original-ID / max-Euclidean adapters |
| [SPERR](https://github.com/NCAR/SPERR) | Not measured | Measured | Measured | Original-ID / max-Euclidean adapters |
| [Mix-Piece](https://www2.aueb.gr/users/kotidis/Publications/mixpiece.pdf) | Not measured | Measured | Measured | Original-ID / max-Euclidean adapters |
| [HPEZ / QoZ2](https://doi.org/10.1145/3639259) | Not measured | Historical addendum | Not measured | Separate study; unified timing unavailable |
| [Draco](https://github.com/google/draco) | Not measured | Not measured | Measured | Independent static frames |
| [TVMC (MMSys 2025)](https://github.com/SINRG-Lab/TVMC) | Not measured | Not measured | Not measured | Separate surface-RD contract needed |
| [N4MC (2026)](https://arxiv.org/abs/2602.20312) | Not measured | Not measured | Not measured | Separate surface-RD / GPU contract needed |

“Measured” means the pinned author core with the project's complete transport and original-source audit. It is not an assertion that every current SOTA method or configuration is covered. HRTC is a classic 2016 reference; MDZ, SPERR, Mix-Piece and PFPL span 2022–2025. Draco does not exploit temporal coherence. [Primary references, TVMC naming correction and scope audit](reference-coverage.md).

## Mesh comparison at the middle ceiling

**Timing cohort key:** `C-cloth` and `C-dt4d` are the earlier full-catalogue runs; `P-current` is the latest paired run, with both the frozen control and shipped selector shown; `D-static` is the DT4D per-frame Draco supplement. Compare runtime ratios within a cohort. The current-versus-catalogue storage join is independently supported by exact winning-packet and decoded-array equality. No current selector/baseline timing speedup is inferred from different runs.

| Dataset | Method / tested version | Complete MB | Raw/archive | RMS / D0 (%) | max / ε | Encode s | Decode s | Timing cohort |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cloth | **★ Shipped selector (current)** | 3.348 | 19.02× | 0.02852 | 0.996 | 22.774 | 0.842 | P-current |
| cloth | Frozen control (latest paired run) | 3.348 | 19.02× | 0.02852 | 0.996 | 24.221 | 0.877 | P-current |
| cloth | Four-way selector (frozen catalogue) | 3.348 | 19.02× | 0.02852 | 0.996 | 21.140 | 0.673 | C-cloth |
| cloth | HRTC | 5.637 | 11.29× | 0.02066 | 0.921 | 7.711 | 0.807 | C-cloth |
| cloth | MDZ | 4.400 | 14.47× | 0.02860 | 0.997 | 7.676 | 0.500 | C-cloth |
| cloth | Mix-Piece | 8.766 | 7.26× | 0.02743 | 1.000 | 34.354 | 8.470 | C-cloth |
| cloth | PFPL | 6.325 | 10.07× | 0.02880 | 0.996 | 4.996 | 0.324 | C-cloth |
| cloth | SPERR | 7.061 | 9.02× | 0.01532 | 0.965 | 8.728 | 1.465 | C-cloth |
| dt4d | **★ Shipped selector (current)** | 2.360 | 13.13× | 0.02815 | 0.998 | 17.717 | 0.641 | P-current |
| dt4d | Frozen control (latest paired run) | 2.360 | 13.13× | 0.02815 | 0.998 | 20.674 | 0.657 | P-current |
| dt4d | Four-way selector (frozen catalogue) | 2.360 | 13.13× | 0.02815 | 0.998 | 20.772 | 0.653 | C-dt4d |
| dt4d | HRTC | 5.381 | 5.76× | 0.01870 | 0.922 | 5.488 | 0.699 | C-dt4d |
| dt4d | MDZ | 2.539 | 12.20× | 0.02815 | 0.998 | 6.860 | 0.631 | C-dt4d |
| dt4d | Mix-Piece | 8.606 | 3.60× | 0.02793 | 0.999 | 30.727 | 7.738 | C-dt4d |
| dt4d | PFPL | 4.823 | 6.43× | 0.02886 | 0.999 | 3.714 | 0.494 | C-dt4d |
| dt4d | SPERR | 3.764 | 8.23× | 0.01715 | 0.966 | 5.743 | 1.179 | C-dt4d |
| dt4d | Draco, independent static frames | 9.860 | 3.14× | 0.02097 | 0.948 | 8.881 | 1.638 | D-static |

All first-party component policies also appear in the all-ceilings appendix.

MB means decimal complete-archive MB. Each mesh dataset has six complete fields; times sum six per-field medians, with three encoder and isolated-decoder repetitions. Cloth contains 5,262,480 vertex–frames and 63,673,848 raw geometry bytes; DT4D contains 2,532,020 vertex–frames and 30,988,256 bytes. All original vertices, frames, clocks and topology remain present. Encoder time includes the complete selector/API plus common fresh acceptance. Observed repetition ranges and raw witnesses remain in the source reports.

### Current selector update, matched paired controls

| Dataset | P-current frozen control encode s | ★ Shipped encode s | Less encoding time | Quality/storage check |
| --- | --- | --- | --- | --- |
| cloth | 24.221 | 22.774 | 5.97% | Exact packet and decoded-array equality |
| dt4d | 20.674 | 17.717 | 14.30% | Exact packet and decoded-array equality |

This matched control is the timing baseline for the shipped update. The older full-catalogue selector timings are separate observations, so their absolute wall times must not substitute for the paired control.

### Matched catalogue-era storage/time trade-off

| Dataset | Smallest authored reference | Selector fewer bytes | Selector/reference encode time | Selector/reference decode time | Matched cohort |
| --- | --- | --- | --- | --- | --- |
| cloth | MDZ | 23.91% | 2.75× | 1.35× | C-cloth |
| dt4d | MDZ | 7.04% | 3.03× | 1.03× | C-dt4d |

This trade-off table concerns the earlier selector implementation measured alongside the baselines. The latest exact optimization lowers selector cost with identical output, but its contemporary run did not rerun every baseline. PFPL also provides a faster/larger recorded operating point. The evidence does not establish universal Pareto dominance.

### What selection adds beyond the fixed components

| Dataset | Best fixed project component, post hoc | Component MB | Selector MB | Selector fewer bytes | Selector/component encode time | Matched cohort |
| --- | --- | --- | --- | --- | --- | --- |
| cloth | Morton + lattice + MDZ | 3.498 | 3.348 | 4.29% | 2.47× | C-cloth |
| dt4d | Morton + MDZ | 2.413 | 2.360 | 2.20% | 2.96× | C-dt4d |

The strongest fixed component is chosen retrospectively from this measured grid. It is a descriptive comparator, not a newly frozen deployment policy. This separates the benefit of our compositions from the additional benefit and cost of selection.

## GrowFields: browser and native objectives

One locally trained reduced-model bake has 2,981 tracks, 97 times and 236,045 visible samples out of 289,157 dense slots. The ceiling is 0.5 source units (~mm) relative to the model bake; it does not measure neural-model fit to real scans. All IDs, clocks, birth times, visibility and organ labels remain. Dense records occupy 3,771,741 bytes; a visible-only packed raw alternative occupies 3,134,397 bytes.

| Candidate | Native + labels B | Browser bundle B | Candidate encode s | Native decode s | Max error | RMS error | Cohort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lossless | 2,613,386 | 2,604,837 | 0.031816 | 0.021652 | 0.000000 | 0.000000 | G-demo |
| delta | 291,120 | 241,488 | 0.033658 | 0.025668 | 0.470558 | 0.274333 | G-demo |
| delta2 | 339,460 | 257,626 | 0.035187 | 0.027913 | 0.470558 | 0.274333 | G-demo |
| temporal | 157,897 | 177,566 | 6.831366 | 0.107601 | 0.499988 | 0.266751 | G-demo |
| **★ Shipped browser demo: grouped-motion** | 175,976 | 177,001 | 0.501714 | 0.092795 | 0.499988 | 0.266751 | G-demo |
| grouped-plas | 178,310 | 177,464 | 0.596809 | 0.093382 | 0.499988 | 0.266751 | G-demo |
| affine | 189,201 | — | 1.523255 | 0.056689 | 0.474974 | 0.251295 | G-demo |
| rigid | 198,255 | — | 12.399054 | 0.093273 | 0.474988 | 0.248149 | G-demo |

**G-demo timings are exploratory, single-pass per-candidate API times**: encoding uses `verify=False`, decoding follows immediately in the same source-resident process. The shipped row includes only that winning candidate's cost. They are neither repeated verified selector latency nor isolated native/browser decoding. The 24.264-second whole-study duration includes all eight candidates, export and audits; it is not a matched steady-state selector timer. Browser audit wall time includes startup/I/O/auditing and is not listed as isolated decode time.

Browser bundles and native archives have different winners: grouped-motion wins browser bytes, while temporal coding wins native bytes. The shipped browser bundle is only 463 bytes (0.26%) below its closest tested browser alternative, grouped-plas (177,464 bytes). The separate 26.70% saving is relative to the simpler Delta browser baseline (241,488 bytes). Two candidates have no browser exporter. No external authored codec has been measured on this bake. The mesh selector cannot silently fill hidden samples or discard tracks: visibility/births and missing fixed topology require a separately specified compatible transport.

## Where to put the next effort

1. **Close the GrowFields reference gap.** Specify a visibility-preserving, fully accounted adapter and measure compatible author references on the same bake/error ceiling. Use the native archive objective for CPU author codecs; retain a separate browser-export objective.

2. **Rerun current shipped code and all matched references together.** Use one pinned source/configuration, balanced method order, complete-byte accounting, three verified encoding/isolated-decoding repetitions and the existing CPU/RAM caps. This closes the timing-cohort gap.

3. **Freeze a fresh multi-sequence holdout.** Keep the existing evidence intact and predeclare additional input strata, bounds and resource eligibility before codec scoring. The six-field mesh results and one GrowFields bake do not establish broad generalization or million-track mesh throughput.

4. **Add a separate surface-RD panel if claiming dynamic-mesh SOTA.** TVMC/N4MC can alter surface representation and vertex correspondence, and use surface/image distortion and potentially GPU timing. Their paper bitrates/FPS must not be inserted into this original-ID, CPU table.

Shared topology/clock factoring and adaptive block allocation remain promising engineering work. This audit prioritizes missing comparative evidence before claiming an all-dataset advantage. The tables also do not isolate a full-field benefit from discrete knot allocation.

## All mesh error ceilings

### epsilon / D0 = 0.01%

| Dataset | Method / tested version | Complete MB | Raw/archive | RMS / D0 (%) | max / ε | Encode s | Decode s | Timing cohort |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cloth | **★ Shipped selector (current)** | 5.680 | 11.21× | 0.00570 | 0.996 | 23.330 | 0.884 | P-current |
| cloth | Frozen control (latest paired run) | 5.680 | 11.21× | 0.00570 | 0.996 | 24.684 | 0.884 | P-current |
| cloth | Four-way selector (frozen catalogue) | 5.680 | 11.21× | 0.00570 | 0.996 | 21.665 | 0.783 | C-cloth |
| cloth | HRTC | 9.351 | 6.81× | 0.00396 | 0.932 | 8.968 | 0.955 | C-cloth |
| cloth | MDZ | 7.597 | 8.38× | 0.00571 | 0.996 | 7.806 | 0.496 | C-cloth |
| cloth | Mix-Piece | 14.271 | 4.46× | 0.00590 | 1.000 | 41.342 | 9.444 | C-cloth |
| cloth | PFPL | 9.386 | 6.78× | 0.00578 | 0.997 | 5.166 | 0.354 | C-cloth |
| cloth | SPERR | 9.788 | 6.51× | 0.00330 | 0.965 | 9.477 | 1.508 | C-cloth |
| cloth | Lattice + MDZ | 6.473 | 9.84× | 0.00570 | 0.996 | 7.924 | 0.719 | C-cloth |
| cloth | Morton + MDZ | 6.350 | 10.03× | 0.00573 | 0.995 | 8.146 | 0.538 | C-cloth |
| cloth | Morton + lattice + MDZ | 5.909 | 10.78× | 0.00570 | 0.995 | 8.712 | 0.826 | C-cloth |
| cloth | Morton + lattice + SPERR | 8.918 | 7.14× | 0.00329 | 0.973 | 15.673 | 1.712 | C-cloth |
| cloth | Native temporal, auto packing | 8.918 | 7.14× | 0.00445 | 1.000 | 39.099 | 0.987 | C-cloth |
| cloth | Native temporal, bit planes | 7.126 | 8.94× | 0.00445 | 1.000 | 40.632 | 1.454 | C-cloth |
| dt4d | **★ Shipped selector (current)** | 3.661 | 8.46× | 0.00565 | 0.996 | 18.167 | 0.678 | P-current |
| dt4d | Frozen control (latest paired run) | 3.661 | 8.46× | 0.00565 | 0.996 | 20.855 | 0.679 | P-current |
| dt4d | Four-way selector (frozen catalogue) | 3.661 | 8.46× | 0.00565 | 0.996 | 20.863 | 0.659 | C-dt4d |
| dt4d | HRTC | 8.281 | 3.74× | 0.00283 | 0.909 | 6.138 | 0.806 | C-dt4d |
| dt4d | MDZ | 4.020 | 7.71× | 0.00564 | 0.996 | 6.882 | 0.639 | C-dt4d |
| dt4d | Mix-Piece | 12.273 | 2.52× | 0.00564 | 0.999 | 36.337 | 8.617 | C-dt4d |
| dt4d | PFPL | 6.787 | 4.57× | 0.00577 | 0.995 | 3.699 | 0.514 | C-dt4d |
| dt4d | SPERR | 5.370 | 5.77× | 0.00364 | 0.955 | 5.964 | 1.280 | C-dt4d |
| dt4d | Draco, independent static frames | 11.856 | 2.61× | 0.00477 | 0.961 | 8.863 | 1.632 | D-static |
| dt4d | Lattice + MDZ | 4.585 | 6.76× | 0.00574 | 0.993 | 6.616 | 0.765 | C-dt4d |
| dt4d | Morton + MDZ | 3.702 | 8.37× | 0.00565 | 0.995 | 7.027 | 0.665 | C-dt4d |
| dt4d | Morton + lattice + MDZ | 4.214 | 7.35× | 0.00573 | 0.996 | 6.842 | 0.804 | C-dt4d |
| dt4d | Morton + lattice + SPERR | 4.881 | 6.35× | 0.00370 | 0.962 | 9.401 | 1.290 | C-dt4d |
| dt4d | Native temporal, auto packing | 6.643 | 4.67× | 0.00393 | 1.000 | 22.876 | 0.996 | C-dt4d |
| dt4d | Native temporal, bit planes | 6.076 | 5.10× | 0.00393 | 1.000 | 24.032 | 1.288 | C-dt4d |

### epsilon / D0 = 0.05%

| Dataset | Method / tested version | Complete MB | Raw/archive | RMS / D0 (%) | max / ε | Encode s | Decode s | Timing cohort |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cloth | **★ Shipped selector (current)** | 3.348 | 19.02× | 0.02852 | 0.996 | 22.774 | 0.842 | P-current |
| cloth | Frozen control (latest paired run) | 3.348 | 19.02× | 0.02852 | 0.996 | 24.221 | 0.877 | P-current |
| cloth | Four-way selector (frozen catalogue) | 3.348 | 19.02× | 0.02852 | 0.996 | 21.140 | 0.673 | C-cloth |
| cloth | HRTC | 5.637 | 11.29× | 0.02066 | 0.921 | 7.711 | 0.807 | C-cloth |
| cloth | MDZ | 4.400 | 14.47× | 0.02860 | 0.997 | 7.676 | 0.500 | C-cloth |
| cloth | Mix-Piece | 8.766 | 7.26× | 0.02743 | 1.000 | 34.354 | 8.470 | C-cloth |
| cloth | PFPL | 6.325 | 10.07× | 0.02880 | 0.996 | 4.996 | 0.324 | C-cloth |
| cloth | SPERR | 7.061 | 9.02× | 0.01532 | 0.965 | 8.728 | 1.465 | C-cloth |
| cloth | Lattice + MDZ | 3.750 | 16.98× | 0.02849 | 0.995 | 7.729 | 0.680 | C-cloth |
| cloth | Morton + MDZ | 3.714 | 17.14× | 0.02863 | 0.997 | 8.004 | 0.524 | C-cloth |
| cloth | Morton + lattice + MDZ | 3.498 | 18.20× | 0.02849 | 0.996 | 8.560 | 0.780 | C-cloth |
| cloth | Morton + lattice + SPERR | 6.276 | 10.15× | 0.01531 | 0.979 | 14.435 | 1.568 | C-cloth |
| cloth | Native temporal, auto packing | 5.420 | 11.75× | 0.02265 | 1.000 | 26.848 | 0.690 | C-cloth |
| cloth | Native temporal, bit planes | 4.401 | 14.47× | 0.02265 | 1.000 | 28.489 | 1.204 | C-cloth |
| dt4d | **★ Shipped selector (current)** | 2.360 | 13.13× | 0.02815 | 0.998 | 17.717 | 0.641 | P-current |
| dt4d | Frozen control (latest paired run) | 2.360 | 13.13× | 0.02815 | 0.998 | 20.674 | 0.657 | P-current |
| dt4d | Four-way selector (frozen catalogue) | 2.360 | 13.13× | 0.02815 | 0.998 | 20.772 | 0.653 | C-dt4d |
| dt4d | HRTC | 5.381 | 5.76× | 0.01870 | 0.922 | 5.488 | 0.699 | C-dt4d |
| dt4d | MDZ | 2.539 | 12.20× | 0.02815 | 0.998 | 6.860 | 0.631 | C-dt4d |
| dt4d | Mix-Piece | 8.606 | 3.60× | 0.02793 | 0.999 | 30.727 | 7.738 | C-dt4d |
| dt4d | PFPL | 4.823 | 6.43× | 0.02886 | 0.999 | 3.714 | 0.494 | C-dt4d |
| dt4d | SPERR | 3.764 | 8.23× | 0.01715 | 0.966 | 5.743 | 1.179 | C-dt4d |
| dt4d | Draco, independent static frames | 9.860 | 3.14× | 0.02097 | 0.948 | 8.881 | 1.638 | D-static |
| dt4d | Lattice + MDZ | 2.921 | 10.61× | 0.02860 | 0.994 | 6.589 | 0.749 | C-dt4d |
| dt4d | Morton + MDZ | 2.413 | 12.84× | 0.02814 | 0.997 | 7.027 | 0.650 | C-dt4d |
| dt4d | Morton + lattice + MDZ | 2.694 | 11.50× | 0.02859 | 0.996 | 6.833 | 0.790 | C-dt4d |
| dt4d | Morton + lattice + SPERR | 3.279 | 9.45× | 0.01679 | 0.915 | 9.183 | 1.205 | C-dt4d |
| dt4d | Native temporal, auto packing | 4.570 | 6.78× | 0.02190 | 1.000 | 17.626 | 0.877 | C-dt4d |
| dt4d | Native temporal, bit planes | 4.044 | 7.66× | 0.02190 | 1.000 | 18.606 | 1.151 | C-dt4d |

### epsilon / D0 = 0.10%

| Dataset | Method / tested version | Complete MB | Raw/archive | RMS / D0 (%) | max / ε | Encode s | Decode s | Timing cohort |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cloth | **★ Shipped selector (current)** | 2.612 | 24.38× | 0.05701 | 0.995 | 22.341 | 0.845 | P-current |
| cloth | Frozen control (latest paired run) | 2.612 | 24.38× | 0.05701 | 0.995 | 24.041 | 0.845 | P-current |
| cloth | Four-way selector (frozen catalogue) | 2.612 | 24.38× | 0.05701 | 0.995 | 20.926 | 0.657 | C-cloth |
| cloth | HRTC | 4.350 | 14.64× | 0.04163 | 0.939 | 6.703 | 0.583 | C-cloth |
| cloth | MDZ | 3.357 | 18.97× | 0.05712 | 0.998 | 7.670 | 0.475 | C-cloth |
| cloth | Mix-Piece | 6.684 | 9.53× | 0.05370 | 1.000 | 31.926 | 8.134 | C-cloth |
| cloth | PFPL | 5.267 | 12.09× | 0.05790 | 0.996 | 4.929 | 0.310 | C-cloth |
| cloth | SPERR | 6.029 | 10.56× | 0.02938 | 0.953 | 8.141 | 1.264 | C-cloth |
| cloth | Lattice + MDZ | 2.870 | 22.19× | 0.05695 | 0.995 | 7.637 | 0.640 | C-cloth |
| cloth | Morton + MDZ | 2.843 | 22.40× | 0.05715 | 0.996 | 7.956 | 0.519 | C-cloth |
| cloth | Morton + lattice + MDZ | 2.751 | 23.15× | 0.05695 | 0.996 | 8.445 | 0.746 | C-cloth |
| cloth | Morton + lattice + SPERR | 5.279 | 12.06× | 0.02962 | 0.951 | 14.187 | 1.581 | C-cloth |
| cloth | Native temporal, auto packing | 4.253 | 14.97× | 0.04472 | 1.000 | 22.154 | 0.668 | C-cloth |
| cloth | Native temporal, bit planes | 3.485 | 18.27× | 0.04472 | 1.000 | 23.458 | 1.117 | C-cloth |
| dt4d | **★ Shipped selector (current)** | 1.928 | 16.08× | 0.05613 | 0.995 | 17.998 | 0.650 | P-current |
| dt4d | Frozen control (latest paired run) | 1.928 | 16.08× | 0.05613 | 0.995 | 20.613 | 0.650 | P-current |
| dt4d | Four-way selector (frozen catalogue) | 1.928 | 16.08× | 0.05613 | 0.995 | 20.641 | 0.661 | C-dt4d |
| dt4d | HRTC | 4.209 | 7.36× | 0.04099 | 0.940 | 5.060 | 0.651 | C-dt4d |
| dt4d | MDZ | 2.113 | 14.66× | 0.05599 | 0.995 | 6.827 | 0.627 | C-dt4d |
| dt4d | Mix-Piece | 6.783 | 4.57× | 0.05587 | 0.998 | 28.397 | 7.441 | C-dt4d |
| dt4d | PFPL | 4.059 | 7.63× | 0.05770 | 0.997 | 3.708 | 0.475 | C-dt4d |
| dt4d | SPERR | 3.160 | 9.81× | 0.03306 | 0.966 | 5.676 | 1.151 | C-dt4d |
| dt4d | Draco, independent static frames | 8.955 | 3.46× | 0.04194 | 0.949 | 8.706 | 1.636 | D-static |
| dt4d | Lattice + MDZ | 2.359 | 13.13× | 0.05699 | 0.996 | 6.574 | 0.745 | C-dt4d |
| dt4d | Morton + MDZ | 1.945 | 15.93× | 0.05613 | 0.995 | 6.995 | 0.661 | C-dt4d |
| dt4d | Morton + lattice + MDZ | 2.210 | 14.02× | 0.05665 | 0.993 | 6.820 | 0.787 | C-dt4d |
| dt4d | Morton + lattice + SPERR | 2.712 | 11.42× | 0.03170 | 0.973 | 8.703 | 1.094 | C-dt4d |
| dt4d | Native temporal, auto packing | 3.719 | 8.33× | 0.04639 | 1.000 | 15.037 | 0.830 | C-dt4d |
| dt4d | Native temporal, bit planes | 3.272 | 9.47× | 0.04639 | 1.000 | 15.833 | 1.074 | C-dt4d |

## Historical HPEZ cloth addendum

The earlier HPEZ/QoZ2 study retained all six cloth fields and the same position ceilings. It provides additional measured author-reference coverage, with separate configuration and warmup conditions. Its costs do not follow the later repeated verified-encoding/isolated-decoding contract, so comparable timing is unavailable here.

| epsilon / D0 | HPEZ complete MB | Raw/archive | Passing evaluation cases | Timing cohort |
| --- | --- | --- | --- | --- |
| 0.01% | 10.196 | 6.24× | 6/6 | H-hpez (historical) |
| 0.05% | 6.496 | 9.80× | 6/6 | H-hpez (historical) |
| 0.10% | 5.241 | 12.15× | 6/6 | H-hpez (historical) |

[Original HPEZ protocol, quality and author implementation](../../demos/cloth/academic-baselines/README.md).

## Rebuild and provenance

The source manifest records every original JSON input, SHA-256 and exporter/builder source. The evidence ZIP contains only those metadata files. Extract it into a new input root to reproduce the same table without original arrays or author binaries.

```bash
python scripts/build_cross_dataset_report.py --root /path/to/metadata-root \
  --output-dir /new/cross-dataset-report
```

Within the repository, add `--update-readme` to refresh the marked results region from the same validated rows; omit it for portable replay.

[Machine-readable rows](summary.json) · [Source fingerprints](source-manifest.json) · [Input metadata](evidence/source-metadata.zip) · [Latest paired study](../../demos/selector-cost/README.md) · [GrowFields study](../../demos/growfields/README.md)
