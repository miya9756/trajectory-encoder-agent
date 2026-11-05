# Trajectory Encoder Agent

Compress dense 2D/3D trajectory fields by measuring encoder candidates, selecting a policy, and auditing reconstructed positions. Runs on CPU with bounded resources; no external model or API key is required.

![GrowFields trajectory compression: 21.31 times smaller than dense playback records, with full observation coverage and maximum position error below 0.5 source units.](docs/assets/readme-teaser.png)

## Results

<!-- cross-dataset-results:start -->
[Full three-dataset scorecard and reference coverage](docs/benchmarks/cross-dataset/README.md) · [Search-cost comparison](docs/demos/selector-cost/README.md)

| Dataset / shipped path | ★ Complete shipped output | Measured size comparison | Current encode / decode |
| --- | --- | --- | --- |
| [GrowFields browser demo](docs/demos/growfields/README.md) | **177,001 B (21.31×)** | **0.26% fewer bytes** than the best other browser candidate (grouped-plas); academic baselines unmeasured | Unified timing not yet measured |
| [Cloth](docs/demos/cloth/performance/README.md) | **3.348 MB (19.02×)** | **23.91% fewer bytes** than MDZ | **22.77 / 0.84 s** |
| [DeformingThings4D](docs/demos/deformingthings4d/README.md) | **2.360 MB (13.13×)** | **7.04% fewer bytes** than MDZ | **17.72 / 0.64 s** |

Mesh rows use `epsilon = 0.0005 × D0`. Each dataset has six complete fields; times sum six per-field medians from three repetitions. The latest encoding/decoding times are from the paired shipped-code run; reference bytes come from the full-catalogue studies and remain comparable through exact packet equality. Current all-reference timing reruns are still missing.

GrowFields is one local bake with 236,045 visible samples and a 0.5 source-unit (~mm) bound. Its browser bundle excludes application code and the optional comparison reference. Its exploratory candidate-only times do not satisfy the mesh benchmark timing contract. Browser/native objectives have different winners.

All results retain full observation coverage. ★ identifies the shipped output for each input scope; the GrowFields browser path and optional MDZ mesh selector are distinct. **The evidence supports useful storage gains on both mesh corpora, with paid selection cost; it does not yet establish SOTA across all three datasets.**

The latest exact search optimization preserves winning packets while reducing verified encoding time by **5.97% on cloth** and **14.30% on DT4D** against contemporaneous frozen controls. Priority gaps are GrowFields author-codec coverage, current all-method timings, and a fresh multi-sequence holdout.

[Component and knot-allocation studies](docs/demos/cloth/components/README.md) · [Historical mixed-trajectory comparison](docs/benchmarks/README.md#grouped-codec-comparison-historical-12-clip-holdout) · [Mesh pipeline and attribution](docs/demos/cloth/morton-lattice/usage.md)
<!-- cross-dataset-results:end -->

## Quickstart

Python 3.10 or newer; the CLI's hard resource limits use Linux. From this checkout:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .

python scripts/make_example.py --output-dir example-data
python -m trajectory_agent compress example-data/tracks.npy -o example.trc \
  --times example-data/times.npy --valid example-data/valid.npy \
  --epsilon 0.005 --profile balanced --output-dir example.run
```

For your own data, supply a C-order `.npy` array shaped `(tracks, frames, 2 or 3)` and an error tolerance in its coordinate units. Strict coverage is the default. The CLI defaults to one worker and a 2 GiB address-space limit. Use fresh output paths for every run. [Input contract and full CLI workflow](docs/guides/README.md).

## Documentation

| Start here | What it covers |
| --- | --- |
| [Usage guide](docs/guides/README.md) | Installation, inputs, inspect/select/compress/decode, limits and outputs |
| [Illustrated codec guide](docs/codec-guide/README.md) | LaTeX/PDF report, codec diagrams and agent flowchart |
| [Contracts and capabilities](docs/contracts.md) | Input scopes, discovery, module ownership and trial-result semantics |
| [Encoder selection](docs/encoder-selection.md) | Candidate profiles, audits, optional coverage loss and agent skill |
| [Trajectory player](docs/trajectory-player.md) | Local archive viewer and portable offline previews |
| [GrowFields demo](docs/demos/growfields/README.md) | WebGL spline playback, build commands and measured results |
| [Fixed-topology meshes](docs/demos/cloth/README.md) | Complete-mesh codec selection, cloth study and offline surface comparison |
| [Long mesh sequences](docs/guides/mesh-sequences.md) | Independent temporal blocks, bounded file I/O, frame/time seeking and full NPY reconstruction |
| [Experimental MDZ pipeline](docs/demos/cloth/morton-lattice/usage.md) | Optional author engine, fitted predictors, Morton ordering and measured RD points |
| [Benchmarks](docs/benchmarks/README.md) | Historical comparisons and corpus storage estimates |
| [Development](docs/development/README.md) | Tests, report builds, CI and source provenance |

The workflow is deterministic and finite. A coding agent can drive it through the [selection skill](.agents/skills/choose-trajectory-encoder/SKILL.md). Extracted from Fit Outline's trajectory work; see [source provenance](SOURCE_PROVENANCE.json).
