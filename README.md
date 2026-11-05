# Trajectory Encoder Agent

Compress dense 2D/3D trajectory fields by measuring encoder candidates, selecting a policy, and auditing reconstructed positions. Runs on CPU with bounded resources; no external model or API key is required.

![GrowFields trajectory compression: 21.31 times smaller than dense playback records, with full observation coverage and maximum position error below 0.5 source units.](docs/assets/readme-teaser.png)

## Tested examples

| Example | Tested scope | Recorded result |
| --- | --- | --- |
| [GrowFields plant growth](docs/demos/growfields/README.md) | One local bake: 2,981 tracks, 97 times, 236,045 observations | 3.77 MB → 177 kB browser trajectory data, **21.31×**, maximum error ≤ 0.5 source units (~mm) |
| [Cloth: size, error and speed](docs/demos/cloth/performance/README.md) | 12 methods; 6 already-seen clips, all 240 frames; 3 bounds and 3 repetitions | At the middle bound: **19.02×** compression, **21.14 s** verified selection/encoding and **0.67 s** decoding across six clips; **2.26×** faster selection than the earlier unified run |
| [Fresh animated meshes](docs/demos/deformingthings4d/README.md) | 6 frozen DeformingThings4D animations, 2.53 million vertex–frames; 12 methods and 3 bounds | At the middle bound: complete geometry **30.99 MB → 2.36 MB (13.13×)**; **20.77 s** verified selection/encoding and **0.65 s** decoding across six fields |
| [**★ Shipped mesh selector**](docs/demos/selector-cost/README.md) | Same 6 cloth and 6 animation fields; paired frozen/optimized source, 3 bounds | **Identical winning archives**; at the middle bound, **5.97% less encoding time on cloth** and **14.30% less on animations**, using contemporaneous controls |
| [Components from baselines](docs/demos/cloth/components/README.md) | Same cloth clips and error bounds; 240 bounded trials | Native temporal branch **18.80% smaller** with identical decoded geometry; separate controlled knot-allocation pilots |
| [Mixed 2D/3D trajectories](docs/benchmarks/README.md#grouped-codec-comparison-historical-12-clip-holdout) | Historical 12-clip codec comparison: Kubric, ADT, PStudio and DriveTrack | Strict grouped Auto uses **8.74% fewer packet bytes** with **5.39× encoding time** versus previous Auto |

These examples preserve full observation coverage. **★ Shipped** identifies the current mesh selector in comparisons; historical pages retain their measured timing version. Storage scopes and coordinate units differ; the linked reports give accounting and provenance. The optional MDZ mesh API is separate from the generic streaming profiles.

![Source and decoded cloth example, with the measured six-clip compression results.](docs/assets/cloth-teaser.png)

The cloth illustration records the earlier 18.85× study; the performance report above gives the current size and timing measurements. All 216 before/after archive and decoded-array hashes match. Timings compare earlier and current same-host runs; the report retains repetition ranges and unchanged reference controls.

[Cloth pipeline usage and MDZ attribution](docs/demos/cloth/morton-lattice/usage.md) · [Performance follow-up](docs/demos/cloth/performance/README.md) · [Original unified comparison](docs/demos/cloth/unified/README.md) · [PFPL, SPERR, Mix-Piece and knot-allocation tests](docs/demos/cloth/round2/README.md)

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
