# Author codecs and discrete allocation: frozen protocol

This development study has two separate experiments. A whole-field codec comparison tests storage; an eight-track diagnostic tests knot allocation. They use the pinned cloth data and source-dtype Euclidean error contract from the [previous cloth comparison](../morton-lattice/README.md). No newly held-out generalization is claimed: the three calibration and six evaluation clips have already been used during development.

## Whole-field storage

Each codec receives every original float32 XYZ sample, all 240 original times and the original track order. Exact float64 timestamps and lossless static uint32 triangles are included in each complete archive. No spatial or temporal downsampling, coordinate normalization, pre-rounding or removed tracks is allowed. The raw denominator is coordinates + exact timestamps + one static topology, totaling 63,673,848 bytes across six evaluation clips. Visibility is implicit because these sequences have full coverage.

The requested tolerance is `epsilon = r * D0`, where `D0` is the full initial mesh bounding-box diagonal and `r` is 0.0001, 0.0005 or 0.001. Coordinates remain in dataset world units; we do not assume metres. Scalar compressors receive an absolute tolerance no larger than `epsilon/sqrt(3)`, rounded down if their API requires float32. This inscribed scalar cube is conservative relative to the Euclidean ball used by the native vector methods. Every final archive is decoded and audited against all original float32 XYZ vectors, after reconstruction to float32. Maximum and RMS Euclidean errors are measured, not inferred from the requested tolerance.

| Family | Pinned author revision | Frozen profiles | Transport |
| --- | --- | --- | --- |
| [PFPL](https://github.com/burtscher/PFPL) | `36f5aaef42744ed78b4d1525b03a7fb2168b363c` | f32 ABS serial, track-major scalar planes | Unchanged author numerical cores with our bounded one-invocation binary-I/O driver |
| [SPERR](https://github.com/NCAR/SPERR) | `9a16ab0ea3af8f4d534634a51d51d65acb9fcb37` | scalar planes shaped `(N,T)` or `(T,N)` | Unchanged author `sperr2d` CLI |
| [Mix-Piece](https://github.com/xkitsios/Mix-Piece_Sim-Piece) | `f4e875c346d5986660a05d54a9d167a1cdfe023e` | track-major flattened series or individual scalar tracks | Unchanged author PLA/grouping/quantization; bounded Java I/O and exact-size Zstd metadata decompression |

These author codecs use full scalar planes (or complete per-track series), while the historical native workflow uses bounded track packets and MDZ has its own whole-field context. A storage difference therefore includes prediction context and framing as well as the underlying algorithm. Matching the maximum-error ceiling also does not force equal actual RMS; use the measured rate–distortion points alongside the tolerance table.

Each scalar axis has its own native stream. Flattened series use integer sample indices, while the exact original physical clock is retained in the archive. Mix-Piece's flattened profile permits segments across track boundaries; its per-track alternative is measured separately. The same three calibration clips at `r=.0005` choose one layout/profile per family by pooled complete archive bytes. A failed profile cannot win. These choices are saved before evaluation, then reused at all three evaluation tolerances. We count every header, settings block, native payload and required per-archive side information. Shared installed decoder software is excluded for every method, as with the earlier comparison.

A separate pre-evaluation policy ranks the eligible new families by their calibration bytes. The fixed policy tries the first; the bounded policy tries the first two and keeps the smallest passing archive; the finite oracle tries every eligible new family. The analysis replays recorded full-field trials and charges every attempted encode/decode/audit and failure. It does not claim a newly integrated production selector, an external LLM decision, or a wall-clock speedup from reusing measurements. Missing CPU measurements for killed workers stay unknown rather than being reported as zero. This isolates the storage/search-cost tradeoff on a small finite catalogue.

## Allocation diagnostic

The [frozen pilot recipe](protocol/knot-pilot.json) selects eight original tracks and one contiguous 64-frame window per clip using SHA256, before observing codec scores. It retains original IDs and the actual float64 clock. The tolerance still uses the complete original clip's initial diagonal. These 512-vector cases are a diagnostic; their byte ratios are not whole-field compression results.

The native methods share quantization ratio 0.5, origin, quantized endpoints, least-squares control fitting, post-float32 error checks, absolute control layout, packet framing and Zstd level 3. The linear grammar permits degree 0 or 1; the mixed grammar permits degree 0, 1, 2 or 3. The shared candidate family contains every possible interval because each track has at most 64 frames. DP searches this complete feasible graph; uniform and greedy placement restrict the arcs/partitions they visit. Each candidate interval uses the same fitted, quantized controls for every allocator.

* Uniform placement tests every integer fixed step per track, including its shorter final interval, then chooses the cheapest feasible uniform partition.
* Greedy placement follows the existing native heuristic.
* Byte DP finds the shortest path through the complete feasible interval graph, minimizing additive pre-entropy span/control bytes.
* Count DP minimizes segment count, using pre-entropy bytes as a tie-break.

For each span the varying native payload cost is `5 + degree * 3 * qbytes`: a four-byte end index, a one-byte degree and the new three-coordinate controls. Each run also stores its initial control once. Run offsets and exact IDs/clock are counted in the complete packet. The byte DP is optimal within this finite interval/control catalogue and additive objective. It does not optimize post-Zstd size or all possible continuous spline controls. A smaller pre-entropy payload can produce a larger entropy-coded archive, so both are reported.

[bbsolver](https://arxiv.org/abs/2606.09741) is a separate author key-allocation comparison on exactly the same pilot vectors and times. Its frozen profile uses one job, DP placement, non-spatial `ThreeD` properties and author hold/linear/temporal-Bézier interpolation, with no path replacement or smoothing. The author also supports other property/interpolation configurations; this study does not rank or tune them. Scalar tolerance is bounded by `epsilon/sqrt(3)` and all final float32 vectors are checked. Source-free replay calls the author's `ParseKeyBundleJson`/`EvalKeysAt`, including Bézier time inversion. Its complete packet contains the author's complete key JSON and our lossless framing/Zstd transport, so JSON/diagnostic overhead is visible. Key/control counts are meaningful; byte differences cannot be attributed to allocation alone because its interpolation, objective and representation differ from the native grammar. The cited June 2026 work is an arXiv preprint.

## Resource bounds and failure handling

Heavy work is serialized by a shared filesystem lock. Each measured trial is pinned to one CPU; numeric libraries use one thread. The knot study starts with a 512 MiB coordinator allowance. Before running both study coordinators, each coordinator is limited to 384 MiB; the live reduction is recorded separately. The shared lock permits only one worker/author pair: the codec study uses a 512 MiB worker allowance and at most 768 MiB for the author child; the knot study uses 768 MiB for its worker and at most 512 MiB for bbsolver. Both active configurations total at most 2 GiB including both coordinators (384 + 384 + 512 + 768 MiB). Worker hard limits allow the author child to install its stated limit; coordinator soft limits remain active in the frozen code. Each whole trial has a 90-second process-group deadline (at most about 90 CPU seconds on one core), and source workspaces are capped at 256 MiB for whole fields or 64 MiB for the knot pilot. Each study has a 3,600-second wall budget and 768 MiB output budget with a 272 MiB next-trial reserve. A limit hit stays a failed result; it does not trigger an automatic budget increase.

Author builds are separately limited to one compiler job/core, 2 GiB address space, 600 CPU seconds, 900 wall seconds, 64 MiB cumulative downloads and 256 MiB disk per baseline. The Mix-Piece Java heap, class space, code cache and direct memory have explicit lower limits; its JNI library is loaded directly from a hash-pinned file. Build/runtime infrastructure adaptations are recorded separately from numerical source changes. Original author numerical source hashes remain unchanged.

Prepared inputs, measured Python sources, author executables and required decoder dependencies are hashed before and after trials. The saved archive is decoded without source arrays, then its identity, shape, clock, coverage and all original float32 XYZ samples are independently checked. The reports retain unsuccessful trials, errors, complete-byte counts, hashes, timings, CPU measurements and peak individual-process RSS. Individual RSS is not a measured simultaneous process-tree peak; address-space ceilings provide the aggregate bound.

## References

* Alex Fallin, Noushin Azami, Sheng Di, Franck Cappello and Martin Burtscher. **Fast and Effective Lossy Compression on GPUs and CPUs with Guaranteed Error Bounds.** IPDPS 2025. [DOI](https://doi.org/10.1109/IPDPS64566.2025.00083).
* Shaomeng Li, Peter Lindstrom and John Clyne. **Lossy Scientific Data Compression With SPERR.** IPDPS 2023, pp. 1007–1017. [DOI](https://doi.org/10.1109/IPDPS54959.2023.00104).
* Xenophon Kitsios, Panagiotis Liakos, Katia Papakonstantinopoulou and Yannis Kotidis. **Flexible Grouping of Linear Segments for Highly Accurate Lossy Compression of Time Series Data.** The VLDB Journal 33, 1569–1589, 2024. [DOI](https://doi.org/10.1007/s00778-024-00862-z).
* Ilya Gusinski. **bbsolver: A Unified Error-Bounded Spatiotemporal Optimization Solver for Key Timing and Topology-Consistent Vector Paths.** arXiv:2606.09741, June 2026. [Preprint](https://arxiv.org/abs/2606.09741), [source](https://github.com/ivg-design/bbsolver).

Existing MDZ/HRTC/HPEZ measurements and MDZ-derived domain transforms retain their original attribution in the [earlier report](../morton-lattice/README.md).
