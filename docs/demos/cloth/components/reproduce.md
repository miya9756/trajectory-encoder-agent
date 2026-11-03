# Component usage and reproduction

The [report](README.md) separates complete-field rates from the eight-track allocation diagnostic. Use the [capability index](../../../contracts.md) to check input and dependency scope. Hard Linux process limits must be installed before numerical imports; installed library callers own those limits.

## Native streaming and the agent

Generic quick/balanced/thorough and native mesh profiles retain their existing candidate counts. Temporal/grouped candidates now compare the extended lossless layout catalogue. To choose it explicitly:

```bash
python -m trajectory_codec encode positions.npy -o packed.trc \
  --times times.npy --valid valid.npy --method greedy-mixed \
  --storage-layout auto-bitplanes --epsilon 0.005 \
  --batch-tracks 128 --threads 1 --memory-mib 1536 --work-mib 64 \
  --cpu-seconds 600 --wall-seconds 600
```

`auto-bitplanes` retains every legacy packet candidate. `auto` keeps the legacy catalogue, while `zigzag-bitplanes` and `delta-zigzag-bitplanes` request individual new layouts. Python decoding supports both descriptor versions. Browser export restores the native layout before writing canonical stored spline controls, so existing static playback stays compatible.

The MDZ portfolio accepts `model_storage="auto-bitplanes"` (its default) or `"legacy"` for optional model/combined members. Direct `benchmarks.mdz_models` and `mdz_ordered_models` encoders keep `"legacy"` as their default; pass the new option explicitly. Complete model packets compete before correction coding, with every original predictor value retained exactly. The decoder reads its stored schema and does not need the original field.

`benchmarks.sperr_models` is a separate optional reference composition, with `profile="lattice"`, `ordering_profile="none"` or `"morton"`, and a pinned SPERR executable. `benchmarks.knot_paths` is a pilot-only interface: at most 8 fully observed float32 XYZ tracks × 64 original frames, exact float64 times and original uint32 IDs. It accepts `k_paths=1/4/8` and at most 128 complete packet trials. It is not a complete-field optimizer or an entropy-global solver.

## Reproduce the measurements

Prepare the exact original cloth data with [the pinned preparation workflow](../README.md#reproduce-the-cloth-study). Its manifest SHA must be `88d6690402d4a60cf01ed68c29427617b7d1eeee1d3a5bbd85090ff4d7bc8782`. Obtain the original pilot recipe from [the earlier frozen protocol](../round2/protocol/knot-pilot.json); it preserves the original selected IDs/windows and complete-clip normalization.

Build the pinned [SPERR reference](../round2/reproduce.md) and [MDZ transport](../../../../benchmarks/reference_drivers/README.md) outside the checkout. Retain their author manifests and notices. No GPU, new training or additional dataset is used.

Each command below installs the recorded one-CPU, memory, workspace and deadline caps before numerical imports, serializes trials under the shared heavy-job lock, and refuses an occupied output directory:

```bash
python -m benchmarks.component_study --mode packing \
  --data-manifest /path/to/manifest.json --output-dir /new/packing-study

python -m benchmarks.component_study --mode pilot \
  --data-manifest /path/to/manifest.json \
  --pilot-protocol /path/to/original-knot-pilot.json --output-dir /new/pilot-study

python -m benchmarks.component_study --mode sperr \
  --data-manifest /path/to/manifest.json \
  --sperr-binary /path/to/sperr2d --sperr-author /path/to/sperr/author_manifest.json \
  --output-dir /new/sperr-study

python -m benchmarks.component_study --mode models \
  --data-manifest /path/to/manifest.json \
  --mdz-binary /path/to/mdz_transport --mdz-author /path/to/mdz/author_manifest.json \
  --output-dir /new/models-study
```

Run these modes sequentially. They contain respectively **42, 69, 45 and 84** planned trials, including calibration. Selection requires every calibration clip to pass; profile order resolves exact byte ties. The first three modes were measured before the model-packing follow-up. Their definitions remain unchanged; both exact code snapshots and all raw records are preserved under [evidence](evidence/manifest.json). For byte-level reproduction, use the corresponding source snapshot and pinned numerical dependencies rather than silently treating a later checkout as the original source.

After measurement, independently replay retained native archives and verify lossless geometry/model identity:

```bash
python scripts/audit_component_archives.py --mode packing \
  --study-dir /path/to/packing-study --output /new/packing-pairs.json
python scripts/audit_component_archives.py --mode models \
  --study-dir /path/to/models-study --binary /path/to/mdz_transport \
  --output /new/model-pairs.json
```

The audit does no fitting or encoding. Each pair runs in an isolated worker and must exit normally. It verifies archived hashes/lengths, exact decoded positions/clocks/topology, and model/residual/predictor identity where applicable. Existing archives are read-only. Use the figure command in [development](../../../development/README.md) to rebuild tables and plots from the saved reports; the renderer verifies aggregates rather than trusting precomputed totals.
