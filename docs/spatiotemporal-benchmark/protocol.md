# Spatiotemporal compression: calibration and fresh holdout

This extension evaluates shared spatial motion combined with temporal residual
compression. Its position-error contract matches the preceding trajectory study:
exact sample times and source visibility, original-sample Euclidean error after
decoded original-dtype casting, and no continuous-motion or derivative guarantee.

## Freeze and data identities

Before any new family was tuned, the new selection was frozen with SHA256
`04d8df6fff2e7c6fcb9fd5a4867463e9355d8b45a8cae9f1b7debd92f9b2ba25`.
Direct filenames are sorted by `SHA256(UTF8(dataset + "/" + filename))`.
Nested `tmp/` duplicates are excluded. There is no selection by motion, geometry,
visibility, codec success, or compressibility.

Reuse the **same six old calibration clips**, including their byte-identical
prepared float32 references. The old quality holdout has already been observed
and must not be represented as a fresh test set for these new methods.

The new quality holdout contains six Kubric files at zero-based ranks 521–526,
after excluding the old three calibration clips, six quality clips, and 512
million-scale clips. Each 3D source contributes two files at ranks 3–4, after
its old one calibration and two quality files. This produces twelve new clips.
Both names and actual complete source SHA256 hashes are checked for disjointness
from prior quality and million-scale data. The local ADT clips still come from
one parent scene, so this is not independent-scene generalization evidence.

The previously frozen 512 distinct Kubric clips remain the scale target. A new
million-track result requires an actual complete encode/decode/audit pass over
all 1,048,576 tracks. It cannot be extrapolated from calibration or one short clip.
Their 24-frame length remains a limitation when discussing long trajectories.

All original tracks and frames remain present. Kubric channels are x pixels,
y pixels, visibility, never XYZ. TAPVid-3D XYZ is in camera-coordinate meters.
Only numeric coordinate and visibility keys are read; images, predictions and
depths are not loaded. Source-visible positions form the reconstruction target;
invisible physical coordinates are outside it, identically for every method and
raw baseline. All-false tracks and isolated visible samples are retained.

The float32 reference conversion is explicit, records its rounding error, and
does not count as codec compression. Times are exact float64 frame indices.
Prepared third-party arrays stay local and must not be redistributed in the repo,
report or release assets. The manifest contains reproducible identities and counts.

## Calibration and final evaluation

Tune shared-motion structure **only on the old six calibration clips**. Candidate
families include fixed spatial blocks, at most eight anchors or basis modes,
affine local fields, and bounded temporal residual choices. Every automatically
tried alternative counts toward encoding time. Predictor values must be formed
from the actually serialized/decoded model before residual fitting and final
sample-time audit. A nominal split of two guessed error budgets is insufficient.

Freeze method names, options, source selection identity and trial bounds in a
configuration artifact before opening the new holdout to codec evaluation.
Held-out evaluation compares delta, field-predict, greedy-mixed, dp-mixed, PCA,
spatial anchors, spatial basis, affine fields, and the automatic combined selector.
Every method receives all the same tracks, times, masks and error limits:
0.1/0.5/1.0 pixels and 0.001/0.01/0.05 meters. The source-coordinate unit is
never normalized separately for a favorable method. Results retain failures.

Report actual complete packet bytes, including model factors, IDs/weights,
initial seeds, active-track maps, residual packets, fallbacks, headers, exact times
and packed masks. Nested component records are uncompressed before common outer
Zstd-3 compression, so every method pays for its complete self-contained model.
Compare actual byte totals within each source; do not average clip ratios or mix
pixel and meter errors. Include maximum and RMS fresh decoded errors, packet
hashes, encoder/decoder wall time, and CPU/memory measurements.

The process uses a hard 2 GiB address-space limit, a 256 MiB packet workspace
budget, CPU affinity to at most eight allowed workers, BLAS one thread, process
CPU-time limits, and wall-time checks between bounded operations. Blocks contain
at most 256 tracks; no global M-by-M pairwise matrix is allowed. Jobs are streamed
and run sequentially for benchmark timing. Compilation/cache loading is reported
separately from codec timing. Incremental JSONL preserves completed rows after
interruptions; incomplete or changing-code runs cannot become headline results.

## Controlled diagnostics

Keep synthetic data separate from real headline results. Fixed seed 20261102
generates the previous eleven cases plus an affine field, four independently
moving objects, independent oscillations, and object crossings with visibility
gaps. Sample times are irregular. Empty tracks and isolated visible samples
exercise residual-selection and mask semantics. These diagnostics expose spatial
model failures; they do not replace the new real holdout or the real scale pass.

## Harness and freeze artifact

Prepare with `python -m benchmarks.spatiotemporal.datasets --data-dir DATA`.
The previous preparation directory can be relocated with `--prior-data`.
Run calibration with `python -m benchmarks.spatiotemporal.run --data-dir DATA
--output RESULTS/calibration --split calibration --methods METHOD_LIST
--options-json OPTIONS.json`. The launcher establishes mandatory address-space,
CPU and affinity limits before numerical imports. Hard upper ceilings are 2 GiB
address space and 256 MiB packet work; smaller explicit budgets are allowed.

Before heldout or scale runs, write this JSON structure from calibration decisions:

```json
{
  "status": "frozen",
  "calibration_only": true,
  "selection_frozen_sha256": "04d8df6fff2e7c6fcb9fd5a4867463e9355d8b45a8cae9f1b7debd92f9b2ba25",
  "methods": ["delta", "field-predict", "greedy-mixed", "dp-mixed", "pca", "spatial-anchors", "spatial-basis", "affine-field", "auto-spatiotemporal"],
  "options_sha256": "SHA256 of the exact OPTIONS.json file bytes"
}
```

Add `--frozen-config FROZEN.json --options-json OPTIONS.json --split heldout`
to the runner. It rejects missing gates, a different selection, altered options,
or a method absent from the freeze. This check occurs before warmup or source-case
loading, so an accidental invocation cannot fit the new holdout before a freeze.
`--case-limit` is an explicitly labeled smoke test and never a complete result.
The analyzer at `benchmarks.spatiotemporal.analyze` additionally rejects reports
from the old experiment or mismatched freeze artifacts.

## Canonical end-to-end acceptance harness

The acceptance target was declared before blind fitting: at a middle error
budget, at least one complete real source group must use genuine shared motion
and store at most 90% of the sum of each clip's smallest old-five packet. The
old-five family is delta, field prediction, greedy mixed, DP mixed and PCA.
The harness uses integer byte arithmetic for the 10% boundary, retains negative
results, and additionally requires every decoded audit, exact time/mask identity,
source/frozen-option identity, complete splits, bounded resources, and identical
one/eight-worker million-scale packets. Quality and scale may use different
explicit calibration-frozen method profiles.

Validate already completed results without fitting or loading any trajectory
arrays:

```bash
python -m benchmarks.spatiotemporal.harness validate \
  --data-dir DATA \
  --options RESULTS/frozen-quality-options.json \
  --freeze RESULTS/frozen-quality-config.json \
  --scale-options RESULTS/frozen-scale-options.json \
  --scale-freeze RESULTS/frozen-scale-config.json \
  --calibration RESULTS/calibration.json \
  --heldout RESULTS/heldout.json --synthetic RESULTS/synthetic.json \
  --scale1 RESULTS/scale1.json --scale8 RESULTS/scale8.json \
  --output RESULTS/acceptance.json
```

For an explicitly requested complete rerun, replace `validate` and its five
report-path arguments with `run --results-dir RESULTS --scale-methods
delta,spatial-anchors --quality-threads 8 --cpu-seconds 1800 --wall-seconds 1800`.
The runner executes calibration first, creates or verifies the immutable freeze,
then executes heldout, synthetic and the two complete scale jobs sequentially.
Each child installs its hard resource limits before numerical imports. Existing
frozen artifacts are verified rather than silently overwritten. The process may
take substantial time because all claimed scale work is actually performed.
