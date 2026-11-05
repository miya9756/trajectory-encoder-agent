# Reproduce the matched refresh

This refresh uses the previously measured GrowFields bake, six cloth evaluation fields and six DeformingThings4D fields. They are development-known data. No calibration field is included in the mesh timing table and no source observation is subsampled. Existing profiles, binaries, error ceilings and resource limits are frozen before the first field run.

## Rerun measurements

Prepare the original inputs and pinned author configuration using the [cloth reference instructions](../../demos/cloth/unified/reproduce.md) and [DeformingThings4D preparation](../../demos/deformingthings4d/reproduce.md). The [GrowFields demo](../../demos/growfields/README.md) describes the original bake. Check all source, array, clock, mask, label, topology and decoder dependency hashes against the saved protocols. Relocated or rebuilt inputs require separately identified local protocols; do not rewrite the original measured evidence.

The mesh coordinator consumes a complete prior 216-case study only to validate the existing scope and profiles. It recomputes every timing and archive; it does not replay historical costs. Its three field pairs reverse method order at each bound, balancing pairwise precedence. GrowFields has one field, so it cannot counterbalance method position; its method order and this limitation are explicit.

Run the following **serially**, using fresh output directories. Each command installs resource limits and acquires the shared heavy-job lock itself. Do not wrap it in another acquisition of the same lock.

```bash
python -m benchmarks.growfields_study \
  --reference-report trajectory_agent/web/growfields/report.json \
  --data-dir /path/to/original-growfields-bake \
  --methods /path/to/pinned-methods.json \
  --output-dir /new/studies/growfields

python -m benchmarks.matched_study --corpus cloth \
  --reference-study /path/to/complete-prior-cloth-study \
  --methods /path/to/pinned-methods.json \
  --output-dir /new/studies/cloth

python -m benchmarks.matched_study --corpus dt4d \
  --reference-study /path/to/complete-prior-dt4d-study \
  --methods /path/to/pinned-methods.json \
  --output-dir /new/studies/dt4d
```

All three main studies must use the same frozen numerical source and runtime/hardware identity. The source inventory includes all top-level Python files in the four numerical packages. Each mesh plan contains 216 cases; GrowFields contains 13. Each case has three accepted encodes, one untimed isolated decode and three timed source-free decodes. The table records the first accepted packet size and retains any valid repetition variation. Original arrays are loaded only after all decoder timers finish. Whole-phase CPU, wall time, individual-process RSS and warmup remain separately visible.

Main study caps are one CPU, one numerical-library thread, 256 MiB numerical workspace, 768 MiB worker and author-child address-space caps, a 384 MiB coordinator soft cap, 90 seconds per phase, 2,700 seconds per study and 1 GiB study disk. A 272 MiB phase disk reserve is required. Caps are not measured memory peaks. Keep completed failures and incomplete studies; do not silently enlarge limits, retry completed scientific cases, remove fields or retune from outcomes.

## Temporal component screen

The separate twelve-cell diagnostic uses one deterministic full field per dataset: lexicographically first existing evaluation ID for cloth and DT4D, plus the sole original GrowFields bake. Its case recipe is frozen before execution, at the middle original error ceiling. It does not use a favorable subset of points from those fields.

```bash
python -m benchmarks.temporal_factorial \
  --cases /path/to/frozen-factorial-cases.json \
  --output-dir /new/studies/factorial
```

The JSON contains three explicit source specifications: `dataset`, `id`, `positions_path`, `times_path` and absolute `epsilon`, plus applicable `valid_path`, `organ_labels_path`, `track_ids_path` and `triangles_path`. The original recipe is retained with the report metadata. The diagnostic caps each phase at 90 seconds and the whole twelve-cell study at 600 seconds; it has no author child and uses the same 256 MiB workspace/768 MiB worker/384 MiB coordinator limits. Its diagnostic encoding times are not controlled performance comparisons.

T0 stores every canonical observed endpoint in the same polynomial grammar; T1 admits native greedy mixed-degree spans. Both use the same quantization ratio, origin, integer width, 128-track packet membership and Zstd level. S0 uses identity order and shuffled absolute controls; S1 uses a fixed source-motion order and spatial-delta-shuffle. S1 also includes within-run temporal differencing, so it is a compound control-storage toggle. Source reconstruction must be bitwise equal across S0/S1 for each temporal setting. All four cells must share their quantizer. T0 pays endpoint-index/degree overhead and is a mechanism counterfactual, not the strongest dense codec. See the [contribution audit](../../research/temporal-contribution-audit.md).

## Rebuild tables without numerical work

The separate post-hoc framing study uses the same thirteen first accepted GrowFields witnesses, without fitting again:

```bash
python -m benchmarks.framing_study \
  --reference-study /new/studies/growfields \
  --methods /path/to/pinned-methods.json \
  --output-dir /new/studies/framing
```

Use the product version with the common decoder and compact-envelope module. It receives a separate measured-source snapshot; product development need not stop while a benchmark executes from its own isolated code copy. The study applies the same wrapper to every method, times wrapper-only packaging separately, and measures plain/compact whole decoding with alternating order. Both modes finish all source-free timers before original arrays enter the process. Exact inner bytes and decoded fields must match, followed by fresh original-source audits. Its whole-study ceiling is 600 seconds; other main phase/work/AS/disk caps remain unchanged. This is a development-known, post-hoc transport ablation, not a refitted codec or a full encoder-latency measurement.

The report's `evidence/source-metadata.zip` contains the immutable main, factorial and framing reports, protocols, measured source snapshots and original main plan/case recipe. Extract that trusted archive into a temporary directory and pass it as `--studies-dir`. The builder reads metadata only; it neither needs nor opens the original arrays or author binaries.

```bash
python scripts/build_matched_three_report.py \
  --studies-dir /path/to/extracted-metadata \
  --output-dir /new/rendered-matched-report
```

`--update-readme` also refreshes the marked repository results region. The earlier `build_cross_dataset_report.py` deliberately rebuilds the historical scorecard; its optional README update would restore that older presentation. Use the matched builder for the current README.

Build the summary first, then generate the figure with `python scripts/plot_matched_three.py`. It consumes only summary metadata, applies its own bounded CPU/RAM/wall limits, and exports PNG/SVG plus plotting provenance under `figures/`. Its main-catalogue latency plots exclude the wrapper-only timings.

The builder rejects changed protocols/snapshots, omitted/duplicated cases, modified error ceilings, missing identity/coverage audits, altered resource caps and decoder timings that retained source arrays. It preserves failures and valid nondeterministic author outputs. The original reports, packets and old source snapshots remain distinct from regenerated presentation files.

[Current results](README.md) · [Codec extension contract](../../guides/extending-codecs.md)
