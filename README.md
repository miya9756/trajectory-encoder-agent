# Trajectory Encoder Agent

Compress dense 2D/3D trajectory fields by measuring encoder candidates, selecting a policy, and auditing reconstructed positions. Runs on CPU with bounded resources; no external model or API key is required.

![GrowFields trajectory compression: 21.31 times smaller than dense playback records, with full observation coverage and maximum position error below 0.5 source units.](docs/assets/readme-teaser.png)

## Results

<!-- cross-dataset-results:start -->
[Fresh matched three-dataset table, all methods and error ceilings](docs/benchmarks/matched-three-dataset/README.md)

[Five-point RD curves and the most frequently selected pipelines](docs/benchmarks/rd-three/README.md)

[Shared temporal knots on four held-out subjects](docs/benchmarks/shared-temporal-knots/README.md)

| Dataset / tested path | Complete archive | Matched authored reference | Verified encode / decode |
| --- | --- | --- | --- |
| GrowFields native candidate | **0.153 MB** (Native temporal (greedy)) | 8.37% more bytes than HRTC | 0.65 / 0.09 s |
| Cloth | **★ 3.348 MB (19.02×)** | **23.91% fewer bytes** than MDZ | **22.54 / 0.84 s** |
| DeformingThings4D | **★ 2.360 MB (13.13×)** | **7.04% fewer bytes** than MDZ | **17.73 / 0.64 s** |

One recorded baseline source cohort; three repetitions per encoder and isolated decoder. Mesh rows sum six complete fields at `ε = 0.0005 × D0`; GrowFields is one complete bake at 0.5 source units. All observations, identities, clocks, visibility and mesh topology are retained. Context widths and complete transports are documented in the full table. These development-known inputs do not establish universal SOTA.

★ marks the shipped mesh selector. The GrowFields row is the smallest measured native candidate, not the browser transport or a new 13-way selector. The shipped [GrowFields browser demo](docs/demos/growfields/README.md) remains **177,001 B (21.31× dense playback compression)**.

The optional **lossless framing follow-up** stores the same accepted Native grouped motion inner archive in **129,747 B**, versus **137,297 B** for HRTC with the same envelope (5.50% fewer bytes). At the same 0.5-unit maximum-error ceiling, RMS is 0.26675 versus 0.24941. This changes framing, not fitting; paired source-free decoding and full source audits are reported separately. Wrapper packing time is not whole encoder time.

[Temporal contribution and related-work audit](docs/research/temporal-contribution-audit.md) · [Knot-allocation comparison and mathematical report](docs/benchmarks/knot-allocation/README.md) · [Exact selector search-cost comparison](docs/demos/selector-cost/README.md) · [Common bounded archive decoder and compact CLI](docs/guides/archive-decoding.md)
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
| [Extend a codec](docs/guides/extending-codecs.md) | Encoder/decoder boundaries, versioned formats, optional dependencies and acceptance tests |
| [Encoder selection](docs/encoder-selection.md) | Candidate profiles, audits, optional coverage loss and agent skill |
| [Trajectory player](docs/trajectory-player.md) | Local archive viewer and portable offline previews |
| [Common archive decoder](docs/guides/archive-decoding.md) | Registered bounded formats, optional author dependencies and lossless compaction |
| [GrowFields demo](docs/demos/growfields/README.md) | WebGL spline playback, build commands and measured results |
| [Fixed-topology meshes](docs/demos/cloth/README.md) | Complete-mesh codec selection, cloth study and offline surface comparison |
| [Long mesh sequences](docs/guides/mesh-sequences.md) | Independent temporal blocks, bounded file I/O, frame/time seeking and full NPY reconstruction |
| [Experimental MDZ pipeline](docs/demos/cloth/morton-lattice/usage.md) | Optional author engine, fitted predictors, Morton ordering and measured RD points |
| [Benchmarks](docs/benchmarks/README.md) | Historical comparisons and corpus storage estimates |
| [Development](docs/development/README.md) | Tests, report builds, CI and source provenance |

The workflow is deterministic and finite. A coding agent can drive it through the [selection skill](.agents/skills/choose-trajectory-encoder/SKILL.md). Extracted from Fit Outline's trajectory work; see [source provenance](SOURCE_PROVENANCE.json).
