# Trajectory Encoder Agent

Bounded, evidence-driven encoder selection for dense trajectory fields. Inspect a field, measure actual encoders on deterministic pilot tiles, choose the smallest passing pilot representation, stream the selected encoder over the field, and audit the reconstructed original samples.

![Trajectory Encoder Agent: the GrowFields bake shrinks from 3.77 MB of dense playback records to a 177 kB browser bundle, 21.31 times smaller and 26.7 percent smaller than dense delta, with all visible samples covered and maximum position error at most 0.5 source units.](docs/assets/readme-teaser.png)

**Measured example: 21.31× smaller, with bounded error and smooth playback.** On a locally trained [GrowFields](https://joaquin-gajardo.github.io/growfields/) bake, 2,981 particles over 97 times use a **177 kB browser trajectory bundle**, **26.7% fewer bytes than dense delta**. All track identities, timestamps, visibility and organ labels are preserved. Maximum position error is **below 0.5 source units (~mm)** across all 236,045 original visible samples; RMS is 0.267. Stored splines support continuous playback without extra frames.

This is one reduced local model, with compression measured against its bake. Bundle sizes include metadata but exclude application code and the optional comparison reference; the error bound applies at original sample times. [Audited measurements](trajectory_agent/web/growfields/report.json) · [Vector figure](docs/assets/readme-teaser.svg) · [Build the figure](scripts/build_readme_teaser.py).

The agentic workflow is a sequence of inspectable tools and saved decisions. It needs no external language model, API key or hosted service. A coding agent can drive the workflow through the included [selection skill](.agents/skills/choose-trajectory-encoder/SKILL.md); the Python selector itself is deterministic and finite.

This is a focused project extracted from Fit Outline's trajectory-compression work. It contains the trajectory codecs and encoder-selection workflow. The legacy image-boundary fitter, sketch tools and their website are outside this project's scope. [Source provenance](SOURCE_PROVENANCE.json) records the extraction and codec hashes.

## Install

Use Python 3.10 or newer in an environment with the CPU dependencies:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python -m trajectory_agent --help
```

No GPU is required. Optional comparison codecs may need additional dependencies; the default selection profiles use the bundled CPU encoders.

## Input and error contract

Positions are a C-order numerical `.npy` array of shape `(tracks, frames, 2 or 3)`, with `float32` or `float64` values and at most 4,096 frames per track. Optional timestamps are a strictly increasing `float64` vector of length `frames`; otherwise frame indices are used. An optional boolean `(tracks, frames)` visibility mask identifies original observations; otherwise finite positions determine visibility. Visible coordinates must be finite.

Supply `--epsilon` in the input's coordinate units. For example, `0.01` means one centimeter only when coordinates are in meters.

Strict compression keeps every original track, timestamp and visible sample. After decoding and casting to the source dtype, the maximum Euclidean position error at each original visible sample must be at most epsilon. This is a sample-time position guarantee; it does not certify derivatives or intermediate continuous time. Invisible coordinates decode as NaN.

## Inspect, select, compress

Each command uses a fresh run directory. Existing nonempty run directories are rejected so their evidence is not silently replaced.

```bash
python -m trajectory_agent inspect tracks.npy \
  --times times.npy --valid visible.npy --output-dir runs/inspect

python -m trajectory_agent select tracks.npy \
  --times times.npy --valid visible.npy --epsilon 0.01 \
  --profile balanced --pilot-tracks 256 --tile-tracks 128 \
  --max-pilot-samples 65536 --batch-tracks 128 \
  --threads 1 --memory-mib 2048 --work-mib 256 \
  --cpu-seconds 600 --wall-seconds 600 --output-dir runs/select

python -m trajectory_agent compress tracks.npy -o field.trc \
  --times times.npy --valid visible.npy --epsilon 0.01 \
  --profile balanced --pilot-tracks 256 --tile-tracks 128 \
  --batch-tracks 128 --threads 1 \
  --memory-mib 2048 --work-mib 256 \
  --cpu-seconds 600 --wall-seconds 600 --output-dir runs/compress

python fit_trajectories.py decode field.trc -o restored.npy \
  --threads 1 --memory-mib 2048 --work-mib 256
```

`select` measures complete pilot packets, including headers, permutations and model parameters. `compress` performs its own selection, then applies the selected method and options to bounded full-field batches. Every final packet is freshly decoded and audited against retained original samples before archive publication. These packet audits collectively cover the complete field. A pilot is a recommendation for the rest of the field, not a proof that the chosen codec is globally smallest or beats a baseline on the full field.

The default profile is `balanced`. `quick` tries fewer families; `thorough` permits more expensive alternatives. The objective is the smallest complete pilot packet sum among passing candidates. Timing and coverage remain separate evidence, rather than an unexplained combined score. See [the selection method](docs/encoder-selection.md) for profiles, boundaries and interpretation.

CLI defaults request up to 256 pilot tracks in 128-track tiles, matching the default 128-track encoding batch where the sample budget permits. The 65,536-position pilot ceiling may reduce the actual track or tile count. Keep `--tile-tracks` near `--batch-tracks` when changing packet width; the saved decision warns when pilot packet sizes differ from the final batch. Direct library calls retain smaller 128-track/32-track defaults unless overridden.

Completed `inspect` runs write `inspect.json` and `report.html`. Completed `select` runs write `decision.json`, `evidence.json` and `report.html`; `compress` also writes `summary.json` with full-field bytes, timing, coverage and audit results. The decision records selected method/options, measured alternatives and resource settings. CLI dataset fingerprints are streamed whole-file SHA-256 hashes; geometry summaries remain pilot-only. The library's fingerprint covers its sampled positions, timestamps, mask and original track IDs; it is explicitly a sampled fingerprint.

Handled failures write `failure.json` in a run directory owned by that action. If every candidate fails, the rejected candidate rows are preserved in `evidence.json`. A failed run has no verified full-field result.

The default run directory is `trajectory-agent-run` for `inspect`/`select`, or the archive path with its suffix replaced by `.run` for `compress`. Archive output paths must also be new; existing files are not overwritten.

## Optional coverage loss

Strict coverage is the default. An explicit `--drop-fraction 0.05` permits removing up to 5% of nonempty tracks per batch. It is a maximum budget, not a target, and does not limit the fraction of visible observations lost. The encoder accepts a subset only if its complete wrapped packet is smaller than the corresponding strict packet; otherwise it keeps all tracks.

Removed coordinates decode as NaN in their original rows. The error guarantee then applies only to retained original samples. Coverage archives retain the original visibility mask and retained identities; the decoder exports `.valid.npy`, `.retained.npy` and `.source-valid.npy` sidecars so coverage loss is explicit. Read the coverage metrics before interpreting reconstruction error.

## Existing evidence

The bundled [technical report](docs/trajectory-grouped-improvement-report.html) re-evaluates the previous frozen 12-clip holdout, with identical 128-track batches and dataset-specific error budgets. Across that recorded collection, the strict grouped Auto extension used **8.74% fewer bytes** than the previous Auto and **5.39× the encoding time**. The whole heldout job used one CPU core, a hard 2 GiB address-space limit and approximately **232 MiB peak resident memory**.

These are historical codec-comparison measurements, not a new benchmark of this project's pilot selector and not newly unseen data. The report includes negative cases, per-dataset results, complete packet accounting and frozen raw evidence. It does not assign per-codec memory rankings from whole-job peaks.

## Reproduce and develop

```bash
python scripts/run_tests.py --memory-mib 2048 --cpu-seconds 240

python -m pip install -e '.[reports]'
python scripts/build_grouped_report.py \
  --evidence-dir docs/trajectory-grouped-benchmark \
  --checkout . --output-dir outputs
```

The report builder renders saved evidence without rerunning compression experiments. Numerical work should run under explicit CPU, address-space and wall-time limits. Full-field processing streams bounded batches; it never requires a global pairwise matrix over all trajectories. Candidate failures and budget exhaustion belong in the evidence, not in an optimistic quality claim.

Read [AGENTS.md](AGENTS.md) before changing the project. The longer [encoder-selection guide](docs/encoder-selection.md) explains how a human or agent should use and interpret the workflow.

For a small reproducible example with three rigid objects, visibility gaps and nonuniform timestamps:

```bash
python scripts/make_example.py --output-dir example-data
python -m trajectory_agent compress example-data/tracks.npy -o example.trc \
  --times example-data/times.npy --valid example-data/valid.npy \
  --epsilon 0.005 --profile balanced --output-dir example.run
```

## Visualize trajectories

The player shows trajectory points and gap-aware trails at their original timestamps, with 2D pan, 3D orbit, zoom, time scrubbing and playback. It needs no images or depth maps.

For native compressed archives, start the local decoder and open its printed URL:

```bash
python -m trajectory_agent.player serve --archive-dir /path/to/archives --port 8767
```

The server decodes one packet per request, uses one CPU core and a 2 GiB address-space ceiling, and keeps one bounded archive index. The browser holds one preview: at most 1,024 whole tracks and 262,144 sampled positions. It draws at most 32,768 trail segments at 30 fps and stops animating while paused. Large fields are explored through packet windows; original IDs, timestamps and visibility gaps remain intact. The directory chooser lists at most 128 archives and reports truncation; other files can be opened explicitly. Browser uploads are limited to 256 MiB; larger files can be read from the archive directory.

Portable `.tview` previews open directly in the static player. Export a selected packet, or build a self-contained HTML player with the bundled synthetic demo:

```bash
python -m trajectory_agent.player export field.trc -o preview.tview --packet 0
python scripts/build_player.py --output public --standalone trajectory-player.html
```

A `.tview` contains display positions, masks and original IDs for one selected window. It is a visualization export, and its size is separate from the compressed `.trc` archive. Display coordinates use float32; the player reports the measured additional cast error when the source archive uses float64. Native `.trc` files use the local Python decoder. The standalone HTML and `.tview` playback work without a Python server or remote dependencies.

CI runs the Python contracts and browser parser tests, and builds the static player as a downloadable artifact. To run the browser tests locally, use `node --max-old-space-size=256 tests/player.test.mjs`.

## Storage of the available local corpus

The [storage report](docs/trajectory-storage-report.html) inventories 15,569 unique local trajectory fields: 24.63 million track rows and 1.024 billion dense positions. Audited, source-dtype-preserving pilots estimate about **0.923 GB of native archives**, including stream framing, at 0.5 pixels for Kubric and 0.01 meters for the 3D datasets, with no track removal. Original coordinate arrays occupy 15.84 GB. The observed pilot-ratio envelope is 0.543–1.298 GB; this is an extrapolation, not a completed all-corpus encode or a confidence interval.

The inventory includes additional ADT numeric fields under `tmp`, excludes matching aliases, and counts only the local source roots identified in the report. Images, depth maps, display-preview exports and external filename manifests are outside the archive estimate. Reproduce the bounded study with `python -m benchmarks.trajectory_storage --help`.

## GrowFields WebGL study

The packaged [GrowFields](https://joaquin-gajardo.github.io/growfields/) demo uses real organ-labelled plant scans and the author's shared SIREN trainer from a separate local checkout. A reduced, locally trained 5,000-step model produces 2,981 stable particles over 97 times, including organs that first appear on days 2 and 7. This is a small local demonstration, not the released paper checkpoint or a reproduction of its accuracy.

```bash
python scripts/build_growfields_demo.py --output public/growfields \
  --standalone growfields-comparison.html
python scripts/build_growfields_demo.py --output public/growfields-playback \
  --standalone growfields-playback.html --without-reference
```

Both HTML files are self-contained WebGL2 applications. Stored-spline playback is the default for the temporal codecs; it evaluates the encoded Bézier curves between baked times, including at 0.25× speed, without storing extra frames. Birth times and gaps remain intact. Baked/overlay/error comparison modes use audited sample times. The position-error certificate applies to those baked samples, not to every intermediate time or derivative. The browser decompresses a bounded gzip bundle containing the same quantized polynomial controls or integer differences as the native codec, then reconstructs trajectories locally. The comparison page also embeds a separate lossless reference; the playback-only page omits it. Total HTML/download cost includes code, base64 and any reference payload and is reported separately from the compressed trajectory bytes.

For this bake, raw float32 XYZ, byte visibility, timestamps and organ labels occupy 3,771,741 bytes. The measured browser-selected representation is 177,001 bytes (21.31× smaller), while its native archive plus the same static organ labels is 175,976 bytes. Maximum compression error is 0.49999 and RMS 0.26675 source units, under a 0.5 budget, with all point identities and times retained. The dataset describes its coordinate scale as consistent with millimetres; use the qualification “source units (~mm)”. These errors compare against the model's bake, independently of the model's fit to real scans.

The [study record](trajectory_agent/web/growfields/report.json) contains the complete eight-candidate measurements, input and source fingerprints, training provenance and independently audited browser reconstruction. A different tested candidate has a smaller native-only archive; the default viewer instead selects the smallest complete browser bundle. This finite comparison establishes no universal optimum. The original neural checkpoint and seed representation are a separate storage baseline; the reported gain is for baked playback arrays.

Optional training and bake-replay helpers are `scripts/train_growfields_demo.py` and `scripts/verify_growfields_bake.py`. Run them in an environment satisfying the author's GrowFields requirements, with explicit source/data/output paths. The reduced run used one CPU, a 4 GiB address-space ceiling and about 518 MiB peak RSS; 5,000 steps took 66.31 seconds. The application does not require Torch or neural-field inference for playback. Raw third-party scan files are not bundled.
