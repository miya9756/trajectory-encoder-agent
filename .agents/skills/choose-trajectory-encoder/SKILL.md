---
name: choose-trajectory-encoder
description: Choose and apply a dense-trajectory encoder through compatible capability discovery, bounded measured pilots, streaming compression and retained-source audits. Includes explicitly authorized coverage budgets.
---

# Choose a trajectory encoder

Use the repository's inspect/select/compress workflow. The acceptance, evidence and resource rules in [AGENTS.md](../../../AGENTS.md) apply throughout; [ARCHITECTURE.md](../../../ARCHITECTURE.md) shows which selector serves each scope.

## 1. Establish the request

Record shape, dtype, coordinate units, timestamps, visibility, maximum position error and resource budget. Read the [guarantees](../../../README.agent.md#what-is-guaranteed).

## 2. Pick the scope

Profile names are per scope and not interchangeable.

| Data | Scope | Guide |
| --- | --- | --- |
| Point tracks, any size, streamed in batches | `trajectory` | [point fields](../../../README.agent.md#point-fields) |
| Complete bounded XYZ field with births, retirement or gaps; optional author codecs | `observed-field` | [observed fields](../../../README.agent.md#observed-fields) |
| Fully visible fixed-topology mesh | `mesh` | [meshes](../../../README.agent.md#meshes) |
| Long fixed-topology sequence | `mesh-sequence` | [long mesh sequences](../../../README.agent.md#long-mesh-sequences) |
| 4EVER scene of dynamic 4D ellipsoids (`.4ever`) | `primitives` | [4EVER scenes](../../../README.agent.md#4ever-scenes) |
| Dynamic 3D Gaussian scene: per-frame fields and a `.ply` point cloud | `splats` | [splat sequences](../../../README.agent.md#splat-sequences) |

Discover the scope without loading numerical implementations:

```bash
python -m trajectory_agent capabilities --scope trajectory
python -m trajectory_agent capabilities --describe trajectory/balanced
```

Capability cards describe compatibility and dependencies. They do not certify runtime availability or a successful fit.

From Python, `trajectory_agent.compress(source, epsilon=..., ...)` picks the same scope from the same inputs (`scope_of` says which) and returns a `Result`: the complete file in `data`, `winner`, `max_error`, and the selector's own `audit` and `plan`. `trajectory_agent.decode(data)` opens it. See [one call](../../../README.agent.md#python).

Scope notes:

- **Observed field.** The finite portfolio compares complete visibility-preserving archives with exact IDs and optional labels. The default profile, `sparse`, needs no installed program: the native difference and polynomial rows and an exact linear base with sparse corrections, whose rank is computed from the spectrum of each visibility interval. `with-sparse` adds the MDZ and HRTC rows that still win somewhere when their binaries are supplied. `fast` is the one row `basis+sparse`: no selection and a fraction of the time (see the README's results). Missing or incompatible author candidates are explicit skips. Generic native streaming and whole-field selection retain distinct limits.
- **Mesh.** `compress --triangles` measures the two staged pipelines of profile `sparse`, `basis+sparse` and `rig32+basis64+sparse` (float32 positions, no installed program); `--pipelines` names another staged profile (`fast` is the single pipeline `basis+sparse`, a linear base at its computed rank; `sparse-thorough` adds two rows with a rig of 64 bones for a slightly smaller archive at about three times the time) and `--profile` the native mesh codecs, which also accept float64. A mesh above 8,192 vertices goes through `select_tiled_mesh`, which `compress` chooses by itself.
- **Primitives.** There is no `epsilon`: header and geometry are kept bit-exactly, the SH codes exactly (`--sh raw`) or as a palette entry whose error is reported. The primitive order changes, so ask the owner before passing `--allow-reorder`. `fast` writes the bytes of the 4EVER repository's compressor; `thorough` also measures PLAS inside aligned runs of 4096. A scene above about a million primitives needs larger `--work-mib`, `--memory-mib` and `--wall-seconds`; the preflight names the amount instead of starting.
- **Splats.** Positions and rotation vectors are bounded by `--epsilon-position` and `--epsilon-rotvec`, and scales and base colours by `--epsilon-scale` and `--epsilon-dc` when those fields are given; the rest of the appearance is coded once and its error reported, not bounded. Rows are reordered, so ask the owner before passing `--allow-reorder`.
- **Mesh sequence.** Use bounded temporal windows without mapping the full NPY. Keep one absolute epsilon for the complete sequence, nonoverlapping original-frame ownership and every vertex. Count the complete index, global metadata and independent payload bytes. Original-position audits occur before publication; seeking without source arrays cannot certify distortion again.

## 3. Run a pilot

- Run a deterministic finite pilot at the requested epsilon.
- Keep the same original IDs, clocks and masks for all candidates.
- Match pilot packet width to final batch width where budgets permit; inspect the saved mismatch warning.
- Descriptive rigidity and smoothness propose candidates. They do not replace measured trials.

## 4. Compare

Compare passing complete packet sums, decoded errors, coverage, actual search executions, cache hits, failures and cost. Nested Auto searches can reuse exact successful witnesses within a bounded request. Fresh outer audits and final full-field audits still apply. If detailed search evidence is truncated, retain its explicit completeness flag and counters.

## 5. Coverage

Default to strict coverage. A nonzero drop budget requires explicit permission, limits nonempty tracks per batch, and requires separate track/sample coverage. Removed positions remain NaN with original visibility and retained IDs preserved. A subset must beat the complete strict witness including its wrapper; unused drop budget is acceptable.

## 6. Compress and record

- Use fresh run and output paths, and preserve decisions, summaries and failure evidence.
- `compress` performs its own selection and audits every final retained original observation.
- Record budget failures; do not load the whole field or silently raise limits to rescue a candidate. Failed bytes are null and unknown resource measurements stay unknown.
- Record source, decoder, configuration and input identity. The library fingerprints its sampled pilot; the file CLI streams whole input hashes.
- Historical reports are codec evidence, not a new selector evaluation. Load relevant summaries first and raw evidence only when checking a specific claim or failure.
- No hosted model or API is required inside the compression loop.
