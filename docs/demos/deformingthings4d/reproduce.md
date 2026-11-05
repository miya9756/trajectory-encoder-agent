# Reproduce the frozen fresh-field evaluation

To refresh only the shipped-selector marker and styling from this report's saved numeric summary:

```bash
python scripts/build_dt4d_report.py --presentation-only \
  --output-dir docs/demos/deformingthings4d
```

The display continues to label its frozen pre-pruning timing version and links to the current implementation's paired timings. Numeric summaries and evidence archives remain byte-identical; a separate `presentation.json` binds the display builder and files to the original numeric summary. Apply the bounded rendering limits below.

The [report](README.md) separates two measurements: the twelve existing in-memory encoders on six fresh animation fields, and the real [indexed file wrapper](../../guides/mesh-sequences.md) using one whole-sequence block versus at most 64 frames per block. Profiles and input identifiers were fixed before decoding source coordinates. The original cloth evidence remains unchanged.

## Data and predeclaration

Use an authorized local [DeformingThings4D installation](https://github.com/rabbityl/DeformingThings4D). Its [terms](https://docs.google.com/forms/d/e/1FAIpQLSckMLPBO8HB8gJsIXFQHtYVQaTPTdd-rZQzyr9LIIkHA515Sg/viewform) permit non-commercial research and educational use. Data access follows the authors' request process; this study used existing local files and downloaded no new dataset. Source `.anime` files, prepared arrays and numerical archives remain external to Git.

The immutable pre-geometry plan has SHA-256 `566937780a061b6c0678780896c7d501fdbb569da6bc2ebcf6424c848e677a5e`. It binds the complete 1,972-file header inventory, source file hashes, six selected identifiers, species mapping, exact sorting rule, twelve method definitions, authored configuration, three error ratios, repetitions and resource limits. Both this plan and the original preparation source are preserved in `evidence/data-provenance.zip`.

The separate `source-freeze.json` witness records final source/profile/configuration identity at `2026-11-04T09:36:51.055924+00:00`, before any real encoder ran on the fresh six fields. It binds all 79 measured Python files, the prepared-manifest and input-plan hashes, the admitted Draco configuration and all 270 planned cases. The renderer checks these values against the actual measured protocols. During original rendering it is resolved beside the prepared-data directory; the portable data-provenance bundle retains a copy inside its metadata directory.

In the final source-freeze witness, `methods_sha256` is the exact `methods.json` configuration-file hash. The input plan's separately named `methods_sha256` hashes the canonical method-definition dictionary. The report checks both identities through their corresponding configuration and frozen-plan fields; the archived originals remain unchanged.

Eligibility is determined only from identifiers and 12-byte headers: 60–240 complete frames, at most 8,192 vertices and 16,384 triangles, at most 1,048,576 vertex–frame positions, and exact source-file length. Sort case-sensitively by Unicode code point, select the first three eligible animal species and humanoid subjects, and then select the first eligible animation in each stratum. The eligible animal prefixes are explicitly mapped to elephant, fox and zebra; the two fox model IDs share one species stratum. Human subject IDs are the substring before the first underscore.

The resulting full sources are `elephantLN0_act1`, `foxXAT_Lie`, `zebraBM_eat`, `AJ_Snatch`, `TY_OneHandClubCombo` and `arissa_Standing1HMagicAttack03`. No source is replaced after seeing motion or codec results. The six fields are fresh at the time of this frozen evaluation; future development on them must describe them as known data.

The [official renderer](https://github.com/rabbityl/DeformingThings4D/blob/main/code/anime_renderer.py) adds each frame's displacement to the first-frame coordinates. Preparation performs that addition in float32, preserves all original vertices/faces/frames, and stores the library's `(vertices, frames, 3)` layout. The format has no timestamps or physical frame rate, so the exact clock is declared as float64 frame indices `0, 1, …, T−1`. No centering, coordinate scaling, retiming or subsampling is applied.

## Prepare once

Run preparation under one CPU, 384 MiB hard address space, 60 CPU seconds, 90 wall seconds and a 256 MiB output-disk cap. Use the shared heavy-job lock to serialize it with any numerical work:

```bash
flock /tmp/trajectory-baseline-one-build.lock python -m benchmarks.dt4d_data \
  --frozen-plan /path/to/frozen-dt4d-plan.json \
  --expected-plan-sha256 566937780a061b6c0678780896c7d501fdbb569da6bc2ebcf6424c848e677a5e \
  --output-dir /new/dt4d-prepared
```

The CLI installs CPU/address-space/wall limits before NumPy imports and enforces the disk cap. The external job launcher owns the shared lock. It refuses nonempty output directories and rejects changed source hashes, dimensions, file lengths, nonfinite positions or out-of-range indices. It records every prepared file hash and the preparation source/version. All observations are validated, and the complete first-frame bounding-box diagonal `D0` is computed once per field.

The original installation paths are part of the preserved recipe. A relocation should preserve the original metadata and source hashes, then create a separately identified local plan; do not modify the archived freeze and present it as the original artifact. Metadata-only report rebuilding requires none of the original array or executable paths.

## Primary twelve-method study

Use the existing pinned [author configuration and reference builds](../cloth/unified/reproduce.md#inputs-and-optional-references). The current plan reuses their exact binary/dependency hashes and previous calibration choices. There is no fresh-data calibration. Common quality remains maximum original-source Euclidean error `epsilon = r × D0`, for `r ∈ {0.0001, 0.0005, 0.001}`.

```bash
python -m benchmarks.dt4d_study \
  --data-manifest /path/to/dt4d-prepared/manifest.json \
  --methods /path/to/pinned-methods.json \
  --reference-study /path/to/completed-prior-profile-study \
  --output-dir /new/dt4d-primary
```

The finite plan is 12 methods × 6 fields × 3 bounds = **216 complete cases**. It reuses the unchanged unified worker/timers and replaces only that child process's cloth-specific prepared-input checker. It does not invent NPZ provenance or require 240-frame source lengths. Imports, dedicated-child native warmup, normal process exit, first-packet storage, all original-source audits and isolated decoder timing keep their prior semantics.

Each case has three verified encodes and three isolated timed full decodes after one untimed full decode. Jobs are serial under the shared lock. Candidate order rotates per field/bound. Numerical source, inputs, profile configuration, authored dependencies and hardware/runtime are fingerprinted before measurements; source/evidence changes stop the run. Keep any failed or incomplete run intact. A failed case supplies no partial winning bytes or pooled latency. Do not enlarge limits, retry completed failures, remove a difficult field, or retune profiles from these outcomes.

Diagnostic flags exist for controlled development inputs, but **do not smoke-test on one of the six fresh fields before the final source freeze**. This study validated the new wrapper on prior cloth development data. Artificial source-format/clock/timing contract tests contain no fresh animation motion. Diagnostic subsets cannot become the final report.

## Whole-file versus 64-frame blocks

After the complete primary, run the separately declared indexed-container study with the same final numerical source:

```bash
python -m benchmarks.dt4d_sequence \
  --data-manifest /path/to/dt4d-prepared/manifest.json \
  --methods /path/to/pinned-methods.json \
  --primary-study /new/dt4d-primary \
  --output-dir /new/dt4d-sequence
```

The plan has **18 field/bound pairs × 2 block policies = 36 complete cases**. Both policies use the actual `trajectory_agent.mesh_sequence.compress_file` API with the same frozen four-way MDZ selector; block length is either complete source `T` or 64. Every block receives the same absolute epsilon from its whole sequence's original `D0`. Distortion and stored packets may differ because block fitting changes the problem; both outputs require independent full-source acceptance.

The verified file-encoding boundary includes the real source-file hashes, window I/O, internal audits, staged publication, complete outer/index/global clock/topology/payload bytes, and a common fresh full-file decode/source audit. It is **different from the primary's in-memory encoding boundary**. Compare whole versus blocked times within this table, rather than treating the two study types as identical API costs.

Decoder workers load no original arrays until all complete-decode and indexed-frame timers finish. Full reconstruction has one untimed decode and three timed decodes. Then only five expected frame hashes remain in memory; the complete reconstruction is released before seeking. Queries are indices `0`, `T//4`, `T//2`, `3*T//4` and `T−1`. Each opens a fresh bounded reader/index, performs one untimed warmup, then records three timed single-frame requests. Every frame must match the complete reconstruction's corresponding fingerprint. The report averages the 30 per-query medians across six fields; it does not report a median of pooled repetitions.

After all seeks, one additional **untimed** full decode is checked against the original full-decode fingerprint. Only then are source arrays loaded for the full error/clock/identity/coverage audit. That additional reconstruction is explicitly recorded and charged to whole-phase CPU/wall/RSS, outside decoder/frame timers. No complete source or decoded field is retained during timed seeking. This measures warmed local file access, rather than cold storage, network delivery or browser playback.

## Optional per-frame mesh supplement

The separate Draco supplement uses the official 1.5.9 source at commit `554628821c3448319d7d4ae48db170b8c63e1aaf`, a bounded source/build gate and a pinned external author binary. The frozen `mesh-id-qbound` profile uses EdgeBreaker when every original vertex is face-referenced, and Sequential only when isolated original vertices exist. This is a deterministic topology-only rule, fixed before fresh-data encoding. The `DRAMSH02` transport records the mode explicitly.

Original uint32 vertex IDs are lossless attributes. Repeated decoded IDs are accepted only with bitwise-identical XYZ and complete original-ID coverage. The native oriented triangle multiset is validated, preserving winding and duplicate counts; the exact original face order is returned from the archived lossless global topology. All native frame streams and their repeated connectivity, ID attributes, exact global clock and original static topology remain charged. This is an intra-frame static-mesh reference, rather than a dynamic-mesh state-of-the-art claim.

For each frame, define `R = max_axis(float32(max) − float32(min))`, using `R = 1` for a constant frame. The frozen starting precision is `q0 = clamp(ceil(log2(1 + sqrt(3) R / (2 epsilon))), 1, 30)`. There are at most **three total** attempts at `q0`, `q0+1` and `q0+2`, capped at 30, accepting the first fresh float32 Euclidean audit pass. Otherwise the complete field fails. The starting rule uses the ideal nearest-cell bound; the native float32 audit decides acceptance. This bounded upward search does not establish an optimized Draco rate–distortion envelope. Every attempted precision is inside accepted encoding latency, and actual RMS is reported.

```bash
python -m benchmarks.draco_study \
  --data-manifest /path/to/dt4d-prepared/manifest.json \
  --methods /path/to/pinned-draco-build-methods.json \
  --reference-study /new/dt4d-primary \
  --output-dir /new/dt4d-draco
```

This adds **18 separate cases**, with the unchanged unified timing/audit/resource contract. It changes neither the primary's 216-case catalogue nor the 36 indexed-container cases. Its configuration uses `build_evidence_sha256` for bounded source-gate, inventory, license, build, adapter-test and driver provenance. No data calibration is performed. The report preserves these under `build-evidence/`, separately from previous calibration evidence. [Driver/build documentation](../../../benchmarks/author_drivers/draco/README.md) records the exact source-fetch/build gates and checks.

## Budgets and retained evidence

All three studies use one CPU/thread, 256 MiB numerical workspace, 768 MiB worker/author address-space ceilings and a declared 1,920 MiB concurrent ceiling. Each phase retains a 90-second CPU/wall cap; each study has its own 2,700-second deadline, 1 GiB output cap and 272 MiB phase reserve. Individual indexed archives have a 64 MiB study cap. Retained full-reconstruction outputs are subtracted from the same workspace before block decoders are called. Caps are not observed simultaneous RSS. Setup/warmup and any failed or interrupted attempts remain in the raw supervised phase records.

Do not edit any numerical or `benchmarks/*.py` source between the primary and indexed study. The measured-source inventory includes both benchmark drivers, core/container/CLI modules and shared infrastructure. Report scripts, tests and documentation are outside that numerical inventory and can be prepared while measurement runs, without competing for CPU.

## Rebuild reports from metadata

After all numerical work has stopped, run the renderer serially under one CPU, 768 MiB address space, 90 CPU seconds and 120 wall seconds:

```bash
python scripts/build_dt4d_report.py \
  --primary-study /new/dt4d-primary \
  --sequence-study /new/dt4d-sequence \
  --prepared-metadata /path/to/dt4d-prepared \
  --output-dir docs/demos/deformingthings4d
```

Pass `--draco-study /new/dt4d-draco` to include its separate 18-case result table, curves and portable build/phase evidence.

The renderer opens no `.anime` or `.npy` files and runs no encoder/decoder/network calls. It uses the existing strict phase validator for complete planned case sets, source/protocol/archive identities, normally exited supervisor records, every original-source audit and all repeated complete-decode fingerprints. Added frame-query and post-seek-audit-decode fields are independently cross-checked against their raw result and supervisor witnesses, including exact query indices, repetitions, timings and fingerprints.

`evidence/primary/` and `evidence/sequence/` preserve compressed reports/protocols, measured source, complete phase metadata and portable author/calibration configuration. `evidence/data-provenance.zip` contains the input/profile freeze, final source-freeze chronology, header inventory, prepared manifest and exact preparation source. No source mesh, prepared array, numerical archive, decoder executable, scratch directory or JIT cache enters the bundle. A ≤12 KiB agent summary links to the detailed evidence.

For a metadata-only rebuild elsewhere, extract each study namespace with the [unified evidence recipe](../cloth/unified/reproduce.md#render-saved-evidence), extract `data-provenance.zip` into a third directory, and pass those three directories to the renderer. Its provenance loader resolves the portable metadata copies and verifies their hashes, without accessing original data paths.
