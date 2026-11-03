# Fixed-topology mesh compression

A baked cloth or soft-body cache is a dense trajectory field with a useful extra structure: the same triangle mesh connects the same vertex identities at every frame. This workflow compares complete geometry archives for a bounded mesh, preserves every vertex and frame, and renders the reconstructed surface in an offline WebGL2 page.

[Algorithm and diagrams](algorithm.md) · [Measured study and report](results/README.md) · [MDZ, HRTC and HPEZ comparison](trajectory-baselines/README.md) · [MDZ hybrid pipeline and RD gains](mdz-hybrids/README.md) · [Morton + lattice combination](morton-lattice/README.md) · [PFPL, SPERR, Mix-Piece and knot allocation](round2/README.md) · [Earlier HPEZ and TVMC audit](academic-baselines/README.md) · [General trajectory workflow](../../guides/README.md)

[New component follow-up](components/README.md) compares reversible control/model packing, bounded entropy-aware allocation and lattice + SPERR on the same clips. Current temporal/grouped policies use the expanded lossless layout comparison; the original study snapshots remain unchanged.

The [unified benchmark](unified/README.md) measures complete archives, verified encoding latency and isolated decoding under one timing contract. It charges the live four-way selector's complete search cost and retains the storage, actual-error and runtime tradeoffs.

The [performance follow-up](performance/README.md) compares descending greedy scanning, fewer intermediate MDZ validations and bounded request-local reuse on exactly the same fields, profiles and error ceilings. It retains the original unified evidence and adds a separate cache-off ablation. [Implementation and acceptance boundaries](performance/implementation.md).

## Try a synthetic mesh

From an installed checkout, use fresh output paths:

```bash
python scripts/make_mesh_example.py --output-dir mesh-example

python -m trajectory_agent.mesh compress mesh-example/X.npy \
  --triangles mesh-example/triangles.npy --times mesh-example/times.npy \
  --epsilon 0.002 --profile balanced -o mesh-example.mtrc \
  --output-dir mesh-example.run \
  --memory-mib 2048 --work-mib 256 --cpu-seconds 600 --wall-seconds 600

python -m trajectory_codec.mesh_archive decode mesh-example.mtrc \
  -o mesh-restored.npy
```

The example is a deterministic 256-vertex, 450-triangle waving sheet with 60 frames. It requires no third-party data. Decoding writes `mesh-restored.npy`, `mesh-restored.times.npy` and `mesh-restored.triangles.npy`. The installed `trajectory-mesh` command is equivalent to `python -m trajectory_agent.mesh`.

For another cache, provide C-order `float32` or `float64` positions shaped `(vertices, frames, 3)`, integer triangles shaped `(faces, 3)`, and a shared strictly increasing timestamp vector. Triangle indices refer to the original vertex rows. All coordinates must be finite and every vertex must be present at every frame. Omitted timestamps become `0, 1, …`; pass actual timestamps when they carry physical meaning. Changing topology, visibility gaps and texture/attribute compression are outside this mesh interface.

Epsilon is a maximum Euclidean position error in the input coordinate units. Choose it for the application's fidelity requirement; a bounding-box ratio is a benchmark convention, not a universal quality setting.

## What the mesh selector measures

The mesh selector encodes the **same complete small mesh** with each configured policy. It counts the whole archive, freshly decodes it, checks source dtype, timestamps and triangle connectivity, and audits every original vertex position. The smallest passing archive wins; exact byte ties retain the earlier policy. A deadline leaves the comparison incomplete with no winner. Failed candidates remain in the evidence.

| Mesh profile | Policies |
| --- | --- |
| `quick` (3) | Dense delta, temporal sparse, motion-ordered temporal groups |
| `balanced` (7) | Quick plus affine, spatial basis, coarse control field and mesh graph |
| `thorough` (11) | Balanced plus raw-Zstd, second-order delta, rigid groups and PCA |

These are separate from the generic trajectory agent's **3/5/9-policy profiles**, which measure a bounded pilot and then stream the selected codec over a larger field. This mesh interface performs no pilot extrapolation. Its exhaustive comparison is only over the recorded finite policies, not over all possible encoders.

Native trajectory policies use independent batches of 128 vertex trajectories by default. Their mesh wrapper stores connectivity once. The `mesh-graph` reference instead uses one bounded whole-mesh graph packet. Its larger prediction context is part of the comparison; a byte difference cannot be attributed solely to using triangle edges.

Two additional representations are described in the [algorithm guide](algorithm.md):

- `control-field` fits virtual corner-control motion with implicit bilinear/trilinear weights, temporally compresses the controls, and encodes vertex corrections against the serialized-and-decoded predictor. It is a coarse lattice prototype, not a reproduction of mean-value-coordinate cage compression.
- `mesh-graph` quantizes vertex coordinates, applies differences along a deterministic mesh-edge forest and through time, and compresses the integers. A complete raw-Zstd witness competes with the graph representation.

The run directory contains `decision.json`, candidate rows in `evidence.json`, and a final `summary.json` with archive, input and code fingerprints. Handled failures leave `failure.json`. Use a new directory and archive filename for each run. No external language model, training or API key is required.

## Fidelity and resource bounds

Every passing archive satisfies the maximum position tolerance after decoding and casting to the source dtype, at **every original frame**. Connectivity and all vertex identities are retained. With corresponding barycentric coordinates, the same vertex bound also bounds points on each piecewise-linear triangle at those frames.

Position accuracy alone does not guarantee unchanged normals, triangle orientation, collision/contact behavior or motion between samples. The mesh audit reports RMS position error, triangle-barycenter error, normal-angle measurements, flips and degenerate faces separately. It does not check every possible self-intersection.

The mesh CLI defaults to one CPU core, one numerical-library thread, a hard 2 GiB process address-space limit, a 256 MiB work setting and 600-second whole-action CPU/wall limits. It accepts at most 8,192 vertices, 4,096 frames, 1,048,576 vertex–time slots and 16,384 faces. An allocation preflight can reject a mesh below those shape limits. This convenience interface materializes bounded complete reconstructions; use the generic streaming workflow for million-track fields. Direct library callers must install their own hard process limits.

An existing full-visibility native `.trc` stream can also be wrapped with static faces:

```bash
python -m trajectory_codec.mesh_archive pack field.trc \
  --triangles triangles.npy -o field.mtrc
```

Wrapping validates structure and full coverage; it cannot independently measure source error without the original positions.

## Build an offline surface comparison

```bash
python scripts/export_mesh_demo.py \
  --source mesh-example/X.npy --archive mesh-example.mtrc \
  --epsilon 0.002 --output-dir mesh-export --name "Synthetic cloth" \
  --coordinate-unit "world units" --up-axis y

python scripts/build_mesh_demo.py --study-dir mesh-export \
  --output public/mesh --standalone mesh-comparison.html
```

Open `mesh-comparison.html` directly in a WebGL2-capable browser. The page embeds its data and runtime, so it needs no server or remote dependencies. It offers surface, original, overlay and error-heatmap views, orbit/zoom, scrubbing, wireframe and playback at 0.25× to 2× speed. All original vertices and faces are shown.

Smooth decoded playback linearly interpolates decoded frames. This comparison export does not retain native polynomial controls, and interpolation has no intermediate-time error certificate. Original/overlay/error views compare original sample times. The separate [GrowFields player](../growfields/README.md) supports its stored-spline playback format.

The portable `MVIEW001` bundle stores dense float32 original **and** decoded positions, exact float64 times and uint32 triangles, with gzip and an optional reversible byte shuffle. Export measures float32 display conversion separately from the native source-dtype audit. Its bytes, the embedded HTML size and the native compressed archive size are different quantities. The displayed compression ratio uses the native archive, with a same-scope raw denominator of XYZ, timestamps and one triangle array; it excludes textures and unrelated simulation attributes.

The viewer caps a mesh at 8,192 vertices, 4,096 frames, 1,048,576 vertex–time slots and 10,000 faces. Comparison arrays are capped at 32 MiB, a compressed bundle at 16 MiB, and all embedded bundles together at 32 MiB. It draws one selected mesh at up to 30 fps with a two-megapixel framebuffer ceiling and stops animation work while paused. The export helper additionally caps each source/archive input at 32 MiB. Exceeding a cap is an explicit failure; it does not silently remove vertices or frames.

## Reproduce the cloth study

The study uses the official [ClothTransformer dataset](https://huggingface.co/datasets/YuCrazing/ClothTransformer-dataset), pinned to revision `46fed64ce734db67c004c46ed38703e5f6419f24`. Its frozen selection contains three calibration clips and six disjoint evaluation clips across garment animation, grasping and collision. All 240 original frames and all original vertices/faces are retained. The input trajectory array is only transposed from `(frames, vertices, 3)` to `(vertices, frames, 3)`; times are 60 Hz and coordinates remain dataset world units, with Y up. No physical millimetre or metre calibration is assumed.

Store third-party arrays outside the checkout and reports:

```bash
python scripts/prepare_cloth_data.py --data-dir /path/outside/repo/cloth-data
python scripts/prepare_cloth_data.py --data-dir /path/outside/repo/cloth-data \
  --verify-only

python -m benchmarks.cloth_mesh \
  --data-manifest /path/outside/repo/cloth-data/manifest.json \
  --split calibration --output-dir /path/outside/repo/cloth-calibration

python -m benchmarks.cloth_mesh \
  --data-manifest /path/outside/repo/cloth-data/manifest.json \
  --split evaluation --calibration-report /path/outside/repo/cloth-calibration/report.json \
  --output-dir /path/outside/repo/cloth-evaluation

python scripts/build_cloth_report.py \
  --calibration /path/outside/repo/cloth-calibration/report.json \
  --evaluation /path/outside/repo/cloth-evaluation/report.json \
  --output-dir outputs/cloth-study \
  --method-figure docs/demos/cloth/figures/mesh-methods.png
```

If you preserved the measured source tree, optionally append `--measured-source /path/to/measured-source.zip` to the report command. The ZIP must contain exactly the source filenames recorded in both measurement reports, with matching SHA-256 bytes, no duplicate or unsafe paths, at most 4 MiB compressed and 16 MiB uncompressed. The builder verifies and copies it into the report and records its hash. Without this flag, the report retains source fingerprints but includes no source-archive link or claim that the current checkout matches the measured version.

Preparation pins source paths, byte sizes and SHA-256 identities before encoding, verifies the prepared transpose and faces, and caps cumulative charged downloads at 256 MiB. It runs on one core with 2 GiB hard address space, 120 CPU seconds and a 600-second wall deadline. The charge includes the frozen metadata snapshot; each invocation separately records newly received download bytes. `--verify-only` checks an existing preparation without rewriting its original timing or manifest. `--plan-only` prepares and validates the pinned recipe without network access; `--resume` is only for an interrupted preparation with the same plan and cap. Frozen selection and provenance metadata live in [benchmark/](benchmark/); source arrays and native benchmark witnesses do not ship in the repository. Consult the source dataset's license and underlying asset terms when using its content.

Calibration uses epsilon equal to `5e-4` times the **initial-frame** bounding-box diagonal. Evaluation uses `1e-4`, `5e-4` and `1e-3` times that same per-clip scale. Any policy with a calibration budget failure is excluded by the frozen rule before evaluation. Each candidate runs in a fresh one-core process, with 2 GiB hard address space, 90 CPU seconds and 120 wall seconds. Calibration and evaluation share a 3,600-second cumulative wall budget and 768 MiB native-archive disk cap. Tiny warm-up is excluded from reported candidate timings but included in the process budget; remaining specialization/cache effects can still affect single-pass timings.

The original results compare the bundled candidates under this protocol. The [extended author-core comparison](trajectory-baselines/README.md) adds MDZ, HRTC and HPEZ on the same frozen clips and error bounds, with complete archive costs and decoded error audits. It records the transport adapters, calibration profiles and coding-context differences; these measurements do not establish a general codec ranking or state of the art. Preserve negative cases, resource failures and the separate whole-mesh graph scope when interpreting the [original measured report](results/README.md).

To inspect a real result, use the prepared clip's `X.npy` and the chosen passing row's `archive_path` (`native.mtrc`) with `scripts/export_mesh_demo.py`, then build its HTML as above. Supply that row's absolute `epsilon`, not its bounding-box ratio. Keep real comparison exports outside the checkout. The shipped viewer source and synthetic example are sufficient to reproduce the page; the repository does not embed the third-party cloth arrays.

## Reproduce the external references

The [combined table and RD curve](trajectory-baselines/README.md) retain all six evaluation clips at each of the three maximum-error budgets. MDZ and HRTC are optional author-core references with self-contained transport drivers. The [experimental MDZ composition pipeline](mdz-hybrids/usage.md) also compares direct MDZ with calibrated whole-field predictors and vertex ordering, and can retain a freshly audited native archive witness. Its [incremental study](mdz-hybrids/README.md) separates direct-MDZ integration gains from further composition gains. The [Morton + lattice follow-up](morton-lattice/README.md) tests their joint composition on the same clips and error bounds and includes temporal sparsification in the RD comparison. [Driver sources, build pins and license notices](../../../benchmarks/reference_drivers/README.md) explain how to build them outside the checkout. The benchmark runner's `--help` lists the prepared-data, frozen native-record and author-binary inputs; it runs on one core with at most 2 GiB concurrent effective address space and rejects exhausted budgets.

The figures can be regenerated from bundled evidence without downloading arrays or running codecs. Install the optional report dependencies first:

```bash
python -m pip install -e '.[reports]'

python scripts/build_trajectory_baseline_report.py \
  --native docs/demos/cloth/trajectory-baselines/evidence/native-evaluation.json \
  --hpez docs/demos/cloth/trajectory-baselines/evidence/hpez-study.json \
  --study docs/demos/cloth/trajectory-baselines/evidence/trajectory-baselines-study.json \
  --mdz-author docs/demos/cloth/trajectory-baselines/evidence/mdz-author.json \
  --hrtc-author docs/demos/cloth/trajectory-baselines/evidence/hrtc-author.json \
  --measured-source docs/demos/cloth/trajectory-baselines/evidence/measured-source.zip \
  --archive-validation docs/demos/cloth/trajectory-baselines/evidence/archive-validation.json \
  --output outputs/cloth-trajectory-baselines
```
