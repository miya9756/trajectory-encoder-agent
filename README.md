# Trajectory Encoder Agent

Compress dense 2D/3D trajectory fields by measuring encoder candidates, selecting a policy, and auditing reconstructed positions. Runs on CPU with bounded resources; no external model or API key is required.

![GrowFields trajectory compression: 21.31 times smaller than dense playback records, with full observation coverage and maximum position error below 0.5 source units.](docs/assets/readme-teaser.png)

**GrowFields example:** 3.77 MB of dense playback records → **177 kB**, **21.31× smaller** and **26.7% fewer bytes than dense delta**, with full coverage and maximum error below **0.5 source units (~mm)**. This measures one locally trained bake at original sample times; bundle sizes exclude viewer code and the optional comparison reference. [Measurements and provenance](docs/demos/growfields/README.md).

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
| [Encoder selection](docs/encoder-selection.md) | Candidate profiles, audits, optional coverage loss and agent skill |
| [Trajectory player](docs/trajectory-player.md) | Local archive viewer and portable offline previews |
| [GrowFields demo](docs/demos/growfields/README.md) | WebGL spline playback, build commands and measured results |
| [Fixed-topology meshes](docs/demos/cloth/README.md) | Complete-mesh codec selection, cloth study and offline surface comparison |
| [Benchmarks](docs/benchmarks/README.md) | Historical comparisons and corpus storage estimates |
| [Development](docs/development/README.md) | Tests, report builds, CI and source provenance |

The workflow is deterministic and finite. A coding agent can drive it through the [selection skill](.agents/skills/choose-trajectory-encoder/SKILL.md). Extracted from Fit Outline's trajectory work; see [source provenance](SOURCE_PROVENANCE.json).
