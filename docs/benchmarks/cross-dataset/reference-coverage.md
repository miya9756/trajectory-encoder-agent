# Reference coverage and remaining evidence gaps

The consolidated results compare the shipped implementation with **measured reference implementations**. They do not establish a three-dataset ranking against every current state-of-the-art method. A recent paper, an available repository and a completed matched benchmark are different kinds of evidence. The source checks below were made on 5 November 2026.

## What has actually been compared

Here, “measured” means a completed dataset comparison with the repository's recorded identity, coverage, byte and source-error checks. Development smokes do not establish a full dataset result. This also does not mean that the upstream paper was reproduced on its original datasets or hardware. The numerical author implementations and first-party transports retain their separate attribution.

| Reference | Original scope / publication | GrowFields | Cloth | DeformingThings4D | Interpretation |
| --- | --- | --- | --- | --- | --- |
| [MDZ](https://doi.org/10.1109/ICDE53745.2022.00007) | Error-bounded molecular/particle trajectories; ICDE 2022 | Not measured | Measured | Measured | Relevant trajectory reference; the selector itself uses this authored numerical core. |
| [HRTC](https://onlinelibrary.wiley.com/doi/10.1002/jcc.24405) | Quantized piecewise-linear particle trajectories; J. Computational Chemistry 2016 | Not measured | Measured | Measured | Useful classic reference, rather than a recent method. |
| [SPERR](https://github.com/NCAR/SPERR) | Scientific floating-point arrays with pointwise-error control; IPDPS 2023 | Not measured | Measured | Measured | Relevant numerical-array reference. |
| [PFPL](https://github.com/burtscher/PFPL) | Guaranteed-error floating-point compression on CPUs/GPUs; IPDPS 2025 | Not measured | Measured | Measured | A recent matched numerical baseline; these reports use the bounded CPU path. |
| [Mix-Piece](https://doi.org/10.1007/s00778-024-00862-z) | Grouped linear approximation of time series; VLDB Journal 2024 | Not measured | Measured | Measured | Author numerical core with the documented scalar-series layout and bounded transport. |
| [Draco](https://github.com/google/draco) | Static mesh / point-cloud compression | Not measured | No matched dataset study | Measured per frame | Intra-frame reference; repeated connectivity, original-ID attributes and wrapper bytes are counted. |
| [TVMC, Chen et al.](https://github.com/SINRG-Lab/TVMC) | Volume-tracked reference meshes; ACM MMSys 2025 | Not measured | Full pipeline not completed; component audit only | Not measured | A relevant modern surface-compression comparison still missing a complete matched result. |
| [N4MC](https://arxiv.org/html/2602.20312v1) | Neural time-varying mesh compression; 2026 preprint | Not measured | Not measured | Not measured | Modern surface-RD reference; its learned TSDF representation and GPU evaluation require a separate comparison contract. |

The [GrowFields bake study](../../demos/growfields/README.md) compares native and browser-exportable project candidates. It does not contain these author-codec comparisons. The [cloth unified/performance reports](../../demos/cloth/performance/README.md) and [DT4D report](../../demos/deformingthings4d/README.md) preserve the corresponding completed numerical reference measurements. Current shipped-selector timings come from the separate [paired execution study](../../demos/selector-cost/README.md); older reference timings must retain their original study labels.

There is also an earlier **HPEZ / QoZ2, SIGMOD 2024** cloth comparison in the [academic addendum](../../demos/cloth/academic-baselines/README.md). It is additional historical coverage, with its own configuration and timing conditions; it is not part of the later twelve-method unified table.

## Preserve the TVMC audit's identity

The saved [TVMC audit](../../demos/cloth/academic-baselines/evidence/tvmc.json) concerns **Chen et al., “TVMC: Time-Varying Mesh Compression Using Volume-Tracked Reference Meshes,” MMSys 2025**, DOI [10.1145/3712676.3714440](https://doi.org/10.1145/3712676.3714440), and the SINRG-Lab implementation pinned to `9f4c3f3e2058381ca1609dd2ff4fefb89e387bef`.

That attempt was dependency-blocked under its fixed fetch cap. A reference-center component completed, but no complete codec bitstream, isolated full decode or comparative rate–distortion point was produced. This is not an observed algorithm failure. The audit also records source-dependent ordering in the released evaluator; a future standalone comparison must recover or transmit all necessary mappings. Open cloth is not categorically excluded, and CPU paths exist. The original audit remains intact.

A **different** paper by Huang et al., “TVMC: Time-Varying Mesh Compression via Multi-Stage Anchor Mesh Generation,” is [withdrawn on arXiv](https://arxiv.org/abs/2510.22646), with its current version dated 20 January 2026. Its advertised `H-Huang774/TVMC` repository returned 404 during this check. This withdrawn paper is not the identity of the saved SINRG-Lab audit and should not be listed as an available missing baseline.

## Two comparison contracts

The present trajectory/mesh contract retains original rows, observed timestamps, source dtype, coverage and static connectivity, and checks maximum Euclidean position error at every original observation. The scalar author adapters use their recorded conservative tolerance allocation and a fresh original-source audit. Equal maximum-error ceilings still permit different RMS errors.

TVMC and N4MC address surface reconstruction rather than establishing this original-vertex guarantee. N4MC's paper evaluates geometry-based D2-PSNR and rendered PSNR/SSIM, describes TSDF reconstruction through Marching Cubes, and reports GPU decoding. Its [official implementation](https://github.com/frozzzen3/N4MC) includes auto-decoder and interpolation-transformer training and CUDA requirements. These facts support a separate surface-RD panel; they do not supply a matched original-ID maximum-error result or a one-CPU throughput result.

Do not paste paper Mbps, GPU FPS or rendered-quality scores into the current complete-archive/CPU table. A surface comparison needs a common geometry/image metric, complete model/latent/reference/mapping bytes, explicit training/encoding cost, decoder hardware and an independently reconstructed output. The strict trajectory comparison can remain useful alongside that broader surface benchmark.

## Where additional effort is most useful

1. **Close the GrowFields author-baseline gap.** Build compatible adapters that preserve births/visibility, original IDs and clocks, source units/dtype and every observed position. Count the visibility and routing metadata. Fully observed float32 mesh interfaces cannot silently accept missing trajectories or a lossy cast. Use the same output/accounting scope for both sides; browser bundles and native archives need separate tables.
2. **Measure current all-method timings together.** The latest optimization study supplies contemporaneous old/new selector controls, not a new simultaneous run of every reference codec. For a headline speed ranking, freeze the shipped implementation and reference configurations, counterbalance method order, repeat encoding and isolated decoding, and retain failures under the same CPU/RAM caps.
3. **Add a fresh predeclared multi-sequence holdout.** The present cloth/DT4D fields are now development-known, and GrowFields is one local bake. Freeze identifiers, resource eligibility, error ceilings and methods before scoring new motion; report per-sequence failures and ranges as well as pooled results.
4. **Then add a separate modern surface-RD comparison.** Finish a self-contained live TVMC reference, or evaluate N4MC with explicitly declared GPU/training resources. Compare fixed- and varying-topology cases only where each method's contract permits. Keep this evidence separate from strict original-trajectory compression and avoid claiming an unmeasured winner.

For the practical tool, existing matched results justify continued development. For a claim about SOTA across all three datasets, the main remaining work is broader matched evidence and compatibility coverage, rather than another small execution-only improvement.
