# Cloth mesh study: measured results

[Technical report (PDF)](cloth-mesh-report.pdf) · [HTML report](report.html) · [Editable LaTeX](cloth-mesh-report.tex) · [Derived tables](report-summary.json) · [Algorithm](../algorithm.md)

Six disjoint evaluation clips from the official ClothTransformer dataset, covering garment motion, grasping and collision, retain **all original vertices, 240 frames and fixed triangle faces**. Three separate clips calibrate budget eligibility. The nine source files and split were fixed before scoring. Ten eligible policies × six clips × three tolerances give **180/180 passing evaluation trials**. Rigid groups hit the calibration CPU cap once and were excluded by the frozen rule.

The same-scope raw geometry totals **63.674 MB**: float32 XYZ, float64 timestamps and one uint32 face array. Complete compressed archives include metadata, topology, ordering and model costs. Source NPZ velocities, colliders and unrelated attributes are excluded from both sides.

| Maximum error / initial-frame bbox diagonal | Selected complete archives | Raw / compressed |
| --- | ---: | ---: |
| 0.0001 | 8.299 MB | 7.67× |
| 0.0005 | 5.182 MB | 12.29× |
| 0.001 | 4.039 MB | 15.76× |

At the middle budget, **5.182 MB** is **29.6% fewer bytes than delta**, **4.4% fewer than temporal alone**, and **3.7% fewer than the smallest prior evaluated point codec chosen independently per case**. These are pooled byte totals, not an arithmetic mean of compression ratios. Individual middle-budget ratios range from **7.11× to 28.11×**.

![All candidate ratios at matched position budgets](figures/01-rate-distortion.png)

Temporal coding wins 12 of the 18 clip/tolerance settings; the new mesh-graph reference wins six. The new control lattice wins none on these real clips, although it wins the separate synthetic waving-sheet example (13.32×). It remains an explicit candidate; the generic default profiles are unchanged.

The graph reference uses one bounded whole-field packet; prior native point policies use 128-track packets. Its larger context is part of the comparison, so the storage gain cannot be assigned solely to mesh adjacency. This is a finite full-field selection experiment over bundled candidates, **not a comparison against published specialist mesh codecs** or a claim of state of the art.

Each candidate runs on one CPU with **2 GiB hard address space**, 90 CPU seconds and 120 wall seconds. Calibration plus evaluation took **1,645.9 seconds**; observed child peak RSS was **502.1 MiB in calibration**, **320.8 MiB in evaluation**. Native witnesses total **396.55 MB**, below the shared 768 MiB cap. The complete experiment has a 3,600-second wall cap. Tiny warm-up remains inside process budgets; single-pass timings can include remaining compilation/cache effects.

Position error is checked after decoding and source-dtype casting at every original vertex/time. Connectivity is exact. Corresponding barycentric surface positions inherit the vertex bound at those times. Normals, degeneracies and orientation changes are measured separately; collision/contact and intermediate-time accuracy are not certified. See the report's normal-quality plots before inferring surface quality from a ratio alone.

## Evidence and reproduction

- [Calibration measurements](evidence/calibration.json) and [evaluation measurements](evidence/evaluation.json) are byte-identical records with candidate failures, protocols, source/data hashes and complete native witness hashes. Large native witnesses and third-party arrays remain outside the repository.
- [Frozen measured source](measured-source.zip) contains exactly the 32 files fingerprinted by the experiment. The released tree additionally tightens input preflights, forwards workspace arguments and stages output publication. These changes leave numerical policies and packet format unchanged. [Post-study validation](post-study-validation.json) confirms byte-identical complete archives for four representative real encodes, covering graph, temporal, delta and control-field methods; it does not remeasure performance.
- [Validation](validation.json) records tests, rendering checks and cross-runtime preview checks. [Report fingerprints](report-provenance.json) identify the derived artifacts. The [pinned recipe](../benchmark/) includes source paths, sizes, hashes and attribution. Consult the dataset card and underlying asset terms for source-data use.
- The [workflow guide](../README.md#reproduce-the-cloth-study) gives bounded preparation, calibration, evaluation, export and report commands. The three real browser examples use the first frozen evaluation clip per scenario, not the highest-ratio clip. Each standalone comparison includes all vertices/frames plus the original reference; its HTML bytes are distinct from native compression bytes.

A separate [academic-baseline addendum](../academic-baselines/README.md) compares the author HPEZ implementation and documents the TVMC attempt. These were not part of the original eleven-policy study; its raw evidence remains unchanged.
