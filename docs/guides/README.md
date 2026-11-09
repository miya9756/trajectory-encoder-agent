# Install and compress trajectories

Run these commands from the repository root. Use Python 3.10 or newer; hard CLI CPU and address-space limits use Linux. Default profiles use bundled CPU encoders and require neither a GPU nor an external model service. Optional comparison codecs can require extra dependencies.

## Install

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python -m trajectory_agent --help
```

For a small example with three moving rigid objects, visibility gaps and nonuniform times:

```bash
python scripts/make_example.py --output-dir example-data
python -m trajectory_agent compress example-data/tracks.npy -o example.trc \
  --times example-data/times.npy --valid example-data/valid.npy \
  --epsilon 0.005 --profile balanced --output-dir example.run
```

The example generator and compression command refuse existing outputs; choose new paths when repeating a run.

## Input and error contract

| Input | Required format |
| --- | --- |
| Positions | C-order numerical `.npy`, shape `(tracks, frames, 2 or 3)`, `float32` or `float64`, at most 4,096 frames per track |
| Optional timestamps | Strictly increasing finite `float64` vector of length `frames`; omitted means frame indices |
| Optional visibility | Boolean `(tracks, frames)` `.npy`; omitted means all finite positions are visible |

Visible coordinates must be finite. Supply `--epsilon` in the coordinate units: `0.01` means one centimetre only if positions are in metres.

Strict compression keeps every original track, timestamp and visible observation. After decoding and casting to the source dtype, maximum Euclidean position error at original visible sample times must be at most epsilon. Invisible coordinates decode as NaN. The bound does not certify derivatives or every intermediate continuous time.

Temporal curves store polynomial control vectors, including interior curve parameters, rather than only a subset of original positions. They still reconstruct every retained observation. A smaller control count and a smaller complete archive measure different things; the [cloth control-count and RD analysis](../demos/cloth/morton-lattice/README.md#temporal-sparsification-in-context) reports both.

For an explicit short-window fitting experiment, the [bounded temporal refinement recipe](temporal-refinement.md) compares LS and LP-enhanced complete native packets while retaining the LS incumbent. Its eight-track, 64-frame limits are separate from this streaming CLI. The matched cloth study found negligible gains at much higher encoding cost, so this recipe remains outside default profiles.

The [shared temporal-knot experiment](shared-temporal-knots.md) instead tests common partitions within fixed groups of fully observed XYZ trajectories, with bounded complete-packet reranking. Its explicit library formats and full-field benchmark are separate from these streaming defaults.

## Inspect, select, compress and decode

Use a fresh run directory for each action:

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
  --max-pilot-samples 65536 --batch-tracks 128 --threads 1 \
  --memory-mib 2048 --work-mib 256 \
  --cpu-seconds 600 --wall-seconds 600 --output-dir runs/compress

python fit_trajectories.py decode field.trc -o restored.npy \
  --threads 1 --memory-mib 2048 --work-mib 256
```

`select` compares complete pilot packets, including headers, permutations and models. `balanced` is the default profile; `quick` tries fewer policies and `thorough` permits more alternatives. The smallest passing pilot packet sum wins; timing and coverage are recorded separately.

`compress` performs its own selection, streams the selected method/options through full-field batches, and freshly decodes and audits every final packet before archive publication. A previous `select` output is a recommendation; the CLI does not currently consume it as an execution plan. Pilot selection does not prove globally smallest storage or full-field savings over unmeasured alternatives. Read the [selection guide](../encoder-selection.md) for exact policy and audit semantics.

## Resource settings

| CLI default | Value |
| --- | --- |
| Pilot request | Up to 256 tracks, in 128-track tiles |
| Pilot ceiling | 65,536 track–time slots; actual track count can shrink |
| Full-field batch | 128 tracks |
| Workers | 1, with one numerical-library thread |
| Process address space | 2 GiB |
| Packet workspace | 256 MiB |
| Whole-action deadlines | 600 CPU seconds and 600 wall seconds |

Keep `--tile-tracks` near `--batch-tracks` where budgets allow: headers and shared models affect packet bytes. The decision warns when pilot packet sizes differ from the final batch. Direct library calls retain smaller 128-track/32-track defaults unless overridden. Full-field processing streams bounded batches without a whole-field pairwise matrix. Respect budget failures; record any changed configuration in a new run.

## Saved outputs

| Action | Files in the run directory |
| --- | --- |
| `inspect` | `inspect.json`, `report.html` |
| `select` | `decision.json`, `evidence.json`, `report.html` |
| `compress` | Selection files plus `summary.json` with full-field bytes, timing, coverage and audits; archive at `-o` |
| Handled failure | `failure.json`; all-candidate rejection also retains candidate rows in `evidence.json` |

The decision records actual candidates/options, measured alternatives and resource settings. CLI dataset fingerprints are streamed whole-file SHA-256 hashes; geometry summaries are pilot-only. The library fingerprint covers sampled positions, times, masks and original pilot IDs, so it is explicitly a sampled fingerprint.

Existing nonempty run directories and existing archive outputs are rejected. Without `--output-dir`, `inspect`/`select` use `trajectory-agent-run`; `compress` uses the archive path with its suffix replaced by `.run`. An incomplete or failed run has no verified full-field result. A hard OS termination may prevent failure evidence from being written.

## Optional coverage loss

Strict coverage is the default. An explicit `--drop-fraction 0.05` permits removing up to 5% of nonempty tracks per batch. This is a maximum, not a target, and does not bound the fraction of visible observations lost. A subset is accepted only if its complete wrapped packet is smaller than the strict witness.

Removed coordinates remain NaN in their original rows. Error is audited only on retained original samples. Coverage streams retain original visibility and identities; decode exports `.valid.npy`, `.retained.npy` and `.source-valid.npy` sidecars. Report both track and visible-sample coverage. See the [coverage policy](../encoder-selection.md#coverage-is-explicit-and-optional) before enabling removal.

## Optional mesh and MDZ workflows

The [native mesh workflow](../demos/cloth/README.md) compares complete fixed-topology 3D geometry archives, including triangle indices. Its 3/7/11-policy profiles are independent of the generic streaming profiles used above.

The [experimental MDZ portfolio API](../demos/cloth/morton-lattice/usage.md) adds an optional pinned author binary and fully observed `float32` mesh fields. It can compare direct MDZ, a calibrated lattice predictor, Morton ordering, their fixed joint composition and an audited native archive witness. These are library options, separate from the generic CLI profile names. The API's epsilon is still absolute in source units; the cloth report's bounding-box percentages are a measurement convention.

This experiment materializes bounded complete reconstructions. Follow its usage guide for the external build, [MDZ attribution](../demos/cloth/morton-lattice/attribution.md) and controller/worker/child resource limits. The generic streaming workflow above remains the entry point for larger trajectory collections and visibility gaps. See the [measured comparison](../demos/cloth/morton-lattice/README.md) for complete-byte results, actual decoded RMS and the limits of the six-clip evidence.

[Watch the result](../trajectory-player.md) · [Documentation index](../README.md)
