# Recompress a legacy unified Gaussian package

These standalone commands compare the trajectory selector with the XYZ motion
movies already stored in a legacy `unified_compressed` directory. They read the
original package and write everything into fresh, separate directories. They do
not rerun PLAS, prune Gaussian rows, alter other attributes or change GOP order.

The primary comparison adds **zero error to the decoded RGB codes**. Each 8-bit
RGB sample is an exact float32 integer. The selector uses a maximum Euclidean
error of `0.49` code units; nearest-integer restoration then recovers the original
integer uniquely. Every restored byte is compared with the decoded input before
a shard is accepted. Original XYZ JSONs and the canonical NPZ are retained, so
the same legacy decoder receives identical dequantization inputs.

This preserves the delivered package's reconstruction. It does not recover the
training trajectories before the original quantization and lossy HEVC encoding.
The lossless `raw-zstd` and modulo-time-`delta-zstd` arms are separate controls,
not selector results.

## Package-level exact integer selection

The separate `select_package.py` workflow keeps the original HEVC streams as
valid candidates and compares **eleven fixed methods** on each complete GOP:
keep-original; six direct grid methods (raw, temporal delta, spatial delta,
space-time delta, lossless gray-channel HEVC and lossless RGB HEVC); and four
normalization-aware predictors (physical carry-forward, physical linear
extrapolation, and interpolation with four- or eight-frame knot spacing).
It reuses the original full-GOP grid without rerunning PLAS or using a GPU.
This package scope is separate from the existing float-field `balanced` profile
and the measured shard comparison below.

Every new packet must restore every decoded uint8 code exactly. Physical
predictors use the retained original min/max JSONs; knot codes are serialized
and decoded before prediction. Exact integer residuals preserve remaining detail,
including arbitrary codes on zero-range axes. No additional geometry
quantization, row removal or cross-GOP identity matching is performed.

```bash
UNIFIED_INPUT=/media/disk2/experiments/siggraph_26/neu3d_finale/0006/flame_steak/unified_compressed
UNIFIED_DECODED=/media/disk2/experiments/trajectory-encoder-agent-evaluations/flame-steak-unified-20261110/decoded-reference
UNIFIED_INTEGER_RESULTS=/absolute/path/to/NEW-flame-steak-integer-comparison
UNIFIED_FFMPEG=/absolute/path/to/ffmpeg
UNIFIED_FFPROBE=/absolute/path/to/ffprobe

python scripts/unified_compare/select_package.py \
  --source "$UNIFIED_INPUT" --decoded "$UNIFIED_DECODED" \
  --output "$UNIFIED_INTEGER_RESULTS" \
  --ffmpeg "$UNIFIED_FFMPEG" --ffprobe "$UNIFIED_FFPROBE"

python scripts/unified_compare/decode_package.py \
  "$UNIFIED_INTEGER_RESULTS/selected" \
  --output "$UNIFIED_INTEGER_RESULTS/restored-again" --dynamic-positions \
  --ffmpeg "$UNIFIED_FFMPEG" --ffprobe "$UNIFIED_FFPROBE"
```

Both result and decode directories must be fresh. The decoded cache is read-only
and its code, clock and provenance hashes are checked. All source assets other
than replaced XYZ movies, including the original JSONs and canonical NPZ, remain
present and counted once. Selection charges complete packet and decoder-manifest
bytes before publication. If the proposed mixed package does not beat the
complete original, `selected/` is an exact copy of the original package with no
new manifest added. The decision and benchmark evidence live outside that
counted bundle. The decoder handles either publication without reading the
original source directory or decoded cache.

Numerical work uses one CPU and one library thread, a 256 MiB declared workspace,
a 2 GiB address-space cap per worker and a separate 768 MiB cap for serial video
children. Trials have 180-second CPU/wall limits; individual codec calls receive
120 seconds. The study has a 3,600-second deadline and monitored 2 GiB output cap.
The workflow explicitly retains the supplied 30-frame/five-frame-overlap export
convention; GOP-local indices remain authoritative, not an inferred physical
sampling clock.

### Measured package selection, 11 November 2026

All **132/132 trials passed** across the same twelve GOPs. Complete sizes include
the unchanged assets and all required decoder framing:

| Representation | Complete package bytes |
| --- | ---: |
| Existing PLAS + HEVC | **18,200,207** |
| Selected package: keep-original | **18,200,207** |
| Best fixed direct-grid codec: lossless gray-channel HEVC | 25,103,663 |
| Direct grid temporal delta + Zstd | 25,556,911 |
| Best fixed normalization-aware codec: physical carry-forward | 26,428,562 |

Every GOP selected its original stream. The proposed mixed wrapper would add
24,839 bytes, so the global complete-byte check rejected that wrapper and
published an exact original-package copy instead. These additions improve the
selection contract but did not reduce storage on this zero-added-loss case.

The study completed in **129.787 seconds**. Peak recorded individual-process RSS
was **135.563 MiB**, including the final audit; this is not an aggregate system
memory peak. All **28 new tests** passed. All 1,776 source files remain unchanged,
and source-free reconstruction passed every code across **17,037,571 motion XYZ
observations**, plus independent legacy-NumPy physical-offset/position checks.
The original pre-HEVC training states and rendered-quality comparison remain
outside this experiment.

New outputs and frozen-source evidence are separate from the source and the
earlier measurements: [full report](/media/disk2/experiments/trajectory-encoder-agent-evaluations/flame-steak-unified-20261111-lossless-v2/RESULTS.html).

## Measured flame_steak example

The supplied package contains **18,200,207 B**, including **3,761,481 B** of XYZ
movies. This comparison uses the ten-candidate `balanced` selector, 8,192-row
shards and exact decoded-RGB restoration. Both controls completed all 80 shards.

| Transport | Complete package bytes | Outcome |
| --- | ---: | --- |
| Existing PLAS + HEVC package | 18,200,207 | Reference |
| Raw RGB + Zstd | 38,168,300 | Complete |
| Temporal delta RGB + Zstd | 28,812,193 | Complete |
| Balanced selector | Unknown | Lower bound **18,370,888 B** after 17/80 shards |

With `--stop-when-larger`, the selector stopped after 17 verified shards; 63 were
not encoded. Copied common assets plus those finalized shard bytes already
exceed the source package, proving that this fixed independent-shard
configuration cannot save space. It has no complete selector archive or measured
full compression ratio. These results do not test additional lossy world-space
compression or establish a universal ranking of the codecs.

The delta bundle also completed source-free decoding across all twelve GOPs.
Use the same decoder for either completed control: replace `bundles/selector`
below with `bundles/delta-zstd` or `bundles/raw-zstd`, choose a fresh output
directory, and omit the MDZ/HRTC flags for these controls.

## Run from this checkout

Use the project's Python dependencies, FFmpeg and FFprobe. No Torch, GPU or
hosted model is needed for this comparison. All output paths below must be new.

```bash
UNIFIED_INPUT=/media/disk2/experiments/siggraph_26/neu3d_finale/0006/flame_steak/unified_compressed
UNIFIED_RESULTS=/absolute/path/to/NEW-flame-steak-comparison
UNIFIED_FFMPEG=/absolute/path/to/ffmpeg
UNIFIED_MDZ=/absolute/path/to/mdz_transport
UNIFIED_HRTC=/absolute/path/to/hrtc_binary_io

python scripts/unified_compare/decode_mkvs.py \
  --source "$UNIFIED_INPUT" --output-dir "$UNIFIED_RESULTS/decoded" \
  --ffmpeg "$UNIFIED_FFMPEG"

python scripts/unified_compare/compare_selector.py probe \
  --source "$UNIFIED_INPUT" --decoded "$UNIFIED_RESULTS/decoded" \
  --output "$UNIFIED_RESULTS/probe" --count 8192 --profile balanced \
  --mdz "$UNIFIED_MDZ" --hrtc "$UNIFIED_HRTC"

python scripts/unified_compare/compare_selector.py run \
  --source "$UNIFIED_INPUT" --decoded "$UNIFIED_RESULTS/decoded" \
  --output "$UNIFIED_RESULTS/full" --chunk-rows 8192 --profile balanced \
  --mdz "$UNIFIED_MDZ" --hrtc "$UNIFIED_HRTC"
```

The probe measures only its named shard; use a different output directory for
the full run. The full run selects independently on every shard and audits every
source code. `balanced` requests ten candidates. Optional authored binaries must
match the recorded MDZ/HRTC pins; omitting their flags records unavailable
candidates explicitly and runs the compatible native candidates. A separate
checkout can be selected with `--project-root` on comparison/decoding commands.

For an optional storage-only early decision, add `--stop-when-larger` to `run`.
It stops the selector once unchanged asset bytes plus its finalized accepted
shard bytes reach the original package size. Remaining shards and the decoder
manifest can only add bytes, so this fixed configuration cannot finish smaller.
The raw/delta controls still run to completion. This rule assumes independent
shards and no later global recompression; it does not establish an optimum over
other chunk sizes, profiles or representations.

The flag is off by default. A stopped selector is labelled **dominated**, with
processed/pending counts and its measured byte lower bound. Its complete size
and compression ratio stay null, and it has no published selector manifest.
The decode command below applies only to completed bundles; a dominated run
does not claim that every source trajectory was encoded.

Decode a completed selector bundle without the original movies or code cache:

```bash
python scripts/unified_compare/decode_selector.py \
  "$UNIFIED_RESULTS/full/bundles/selector" \
  --output "$UNIFIED_RESULTS/restored-selector" --dynamic-positions \
  --mdz "$UNIFIED_MDZ" --hrtc "$UNIFIED_HRTC"
```

The decoder writes GOP-local `code.npy`, `times.npy` and `physicaloffset.npy`;
`--dynamic-positions` also writes `dynamicpositions.npy`. Only matching decoder
binaries actually used by the selected shards are required. These are NumPy
trajectory outputs; the compressed bundle uses the standalone decoder rather
than the original movie loader.

## Scope and accounting

- Rows are stable within each GOP. No cross-GOP dynamic identity map is stored,
  so fields remain independent, including their overlapping frames. All stored
  rows and motion samples remain in scope; the source exporter already pruned
  rows to a square image grid.
- Video pacing is not a recorded physical observation clock. GOP-local motion
  indices are authoritative; any global `25 * gop_id` offset is the explicitly
  declared 30-frame/five-frame-overlap export convention.
- Upper-byte XYZ decoding uses `(uint16(rgb) << 8) / 65535`, with the original
  float32 min/max stages. Dividing by 255 would produce different positions.
- `summary.json` and per-trial records live outside the counted bundles. A full
  size is available only if every required shard passes. A failed subset cannot
  establish a complete-scene saving.
- Counted storage includes all unchanged source assets except the replaced XYZ
  movies, every new shard and the minimal decoder manifest. XYZ JSONs remain
  required and counted. Reports separate XYZ payload savings from whole-package
  savings; caches, logs and the source provenance inventory are separate evidence.

The default comparison uses one CPU, a 256 MiB declared workspace, a 2 GiB
address-space cap per shard worker and separate 768 MiB author children. Shards
have 180-second CPU/wall budgets; the full comparison has a 3,600-second wall
budget and monitored 2 GiB output cap. The source inventory and code hashes are
checked before and after processing. Existing output directories are refused.
