# MDZ hybrids: attribution and experimental scope

These experiments combine our trajectory-field wrappers with **MDZ**, rather than replacing its compressor with an independently invented algorithm. They investigate whether a fitted motion predictor or a fixed trajectory permutation can help the existing author implementation. A candidate is successful only after complete-byte measurement and a fresh reconstruction audit. The [measured report](README.md) records the observed gains and failures; attribution alone does not establish a compression gain.

## Published work to cite

Kai Zhao, Sheng Di, Danny Perez, Xin Liang, Zizhong Chen, and Franck Cappello. **MDZ: An Efficient Error-bounded Lossy Compressor for Molecular Dynamics.** In *2022 IEEE 38th International Conference on Data Engineering (ICDE)*, pages 27–40, 2022. DOI: [10.1109/ICDE53745.2022.00007](https://doi.org/10.1109/ICDE53745.2022.00007).

The [institutional final-paper record](https://scholarsmine.mst.edu/comsci_facwork/1253/) and [lead author's publication list](https://ayzk.github.io/publications.html) verify this six-author citation. The software README has an abbreviated author list and a different title; use the published metadata above. Detailed exposition also appears in Chapter 4 of [Kai Zhao's 2022 UC Riverside dissertation](https://escholarship.org/uc/item/3bd194zt). Machine-readable entries are in [references.bib](references.bib).

## What belongs to MDZ

MDZ supplies spatial level-based prediction (VQ), its combination with temporal prediction (VQT), **Multilevel Time-Based compression (MT)**, and adaptive selection (ADP). MT does not mean motion tracking. Quantization, entropy coding and arranging quantization symbols by trajectory are also part of the authored approach, not contributions of these wrappers.

The pinned implementation makes the distinction concrete:

| Component | Behavior in the official source |
| --- | --- |
| VQ / VQT | Predict from coordinate levels; VQT uses reconstructed preceding-frame positions after the first frame of a batch. |
| MT | Predict the first frame of a batch from the original initial snapshot, then use reconstructed preceding-frame positions. The initial predictor must be available to the decoder. |
| LR | The existing Lorenzo-plus-regression path is an adaptive fallback when usable levels are absent. |
| ADP | Probe authored compressors and select a method. The current helper considers VQ/VQT/MT when levels are available, and LR/MT otherwise. |

See the official [MDZ orchestration](https://github.com/szcompressor/SZ3/blob/db2eca3ea8ae526ee1328649a1caf1a691b45873/tools/mdz/include/mdz.hpp), [temporal decomposition](https://github.com/szcompressor/SZ3/blob/db2eca3ea8ae526ee1328649a1caf1a691b45873/include/SZ3/decomposition/TimeSeriesDecomposition.hpp), and [level-based compressor](https://github.com/szcompressor/SZ3/blob/db2eca3ea8ae526ee1328649a1caf1a691b45873/include/SZ3/compressor/specialized/SZExaaltCompressor.hpp). These are statements about the inspected source revision, not a claim that its format is identical to the 2022 paper artifact.

## Implementation and transport identity

The author source is pinned to SZ3 revision [`db2eca3ea8ae526ee1328649a1caf1a691b45873`](https://github.com/szcompressor/SZ3/tree/db2eca3ea8ae526ee1328649a1caf1a691b45873), dated 2026-10-27. The upstream MDZ executable compresses and decompresses in memory; it does not produce the complete archive used here.

Our [external transport driver](../../../../benchmarks/reference_drivers/mdz/transport.cpp) and [Python reference adapter](../../../../benchmarks/mdz_reference.py) retain the author numerical core and serialize its streams, per-batch methods, level settings and any required exact initial-frame seeds. Our geometry container adds exact timestamps, static topology and metadata. Call this **MDZ author core with our self-contained transport**, not the unmodified upstream CLI or an official MDZ archive format. [Build pins and license notices](../../../../benchmarks/reference_drivers/README.md) identify the external dependency and driver.

## What the new wrapper families investigate

- **Fitted-predictor residuals:** whole-field translation, affine motion, a fitted spatial lattice or a fixed rank-four factorization supplies a shared predictor. The encoder forms residuals against the serialized-and-decoded predictor, then passes the dense residual field to MDZ. The lattice is a field predictor, distinct from MDZ's scalar coordinate levels.
- **Trajectory permutations:** Morton or motion-feature keys change the order of complete trajectories before MDZ compression. The archive must store the required mapping and restore original vertex identities. MDZ's clustering code sorts a sample for one-dimensional clustering; that operation and its quantization-symbol layout are distinct from these persistent vertex permutations.

The `lowrank4` wrapper implements a bounded randomized range finder: sketch width at most eight, two fixed power passes, and an SVD of only the projected matrix. It stores all weights and temporal basis curves. This is our implementation and composition with MDZ, not a new randomized matrix-factorization method; see [Halko, Martinsson and Tropp, SIAM Review 2011](https://doi.org/10.1137/090771806) for the established randomized low-rank framework.

Model parameters, permutations, initial seeds, native streams, decoder settings, timestamps, topology and wrapper headers all count toward storage. The final decoded float32 coordinates must satisfy the requested Euclidean error bound at every original time; a smaller prediction residual alone is not evidence of compression gain.

## Limits of the claims

The study reuses three calibration clips and six already-seen evaluation clips from the [existing cloth comparison](../trajectory-baselines/README.md). Settings must be frozen after calibration. Evaluation is incremental development on this corpus, not evidence of unseen-data generalization. Direct MDZ and the native-plus-direct-MDZ portfolio remain necessary comparisons, so adding MDZ and improving a wrapper can be assessed separately.

Selection is a bounded comparison of an explicit finite candidate list, not optimization over every possible codec. We claim no first adaptive compressor, first automatic codec selector, or first agentic compression framework. For broader context, [FAZ (ICS 2023)](https://doi.org/10.1145/3577193.3593721) already describes an auto-tuned modular error-bounded compression framework; its [official Argonne publication record](https://www.alcf.anl.gov/publications/faz-flexible-auto-tuned-modular-error-bounded-compression-framework-scientific-data) and BibTeX entry are provided for attribution, not as a measured baseline in this study.
