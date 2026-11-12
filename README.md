# Trajectory Encoder Agent

**A modular toolkit and practical cookbook for dense spatiotemporal trajectory compression.** Combine established temporal and spatial methods, select by complete decodable bytes, and audit every reconstructed observation under explicit error and resource limits. Ordinary encoders use the CPU; optional PLAS preprocessing uses CUDA. No hosted model or API key is required.

**Our conclusion:** this is a practical encoding and selection system, with compatible codec compositions, explicit data/decoder contracts and reproducible measurements. On the tested fields, representation and encoder choice matter more than increasingly elaborate knot allocation. The evidence does not establish a new compression principle or a generally superior knot-allocation algorithm. Existing methods retain their references.

**Long-term direction:** a reusable component for dynamic Gaussian compression, beginning with position trajectories, persistent identities, births and retirement. Current validation covers trajectories and meshes; a complete Gaussian codec and rendered-quality evaluation remain future work.

[Technical cookbook: HTML](docs/cookbook/report.html) · [PDF](docs/cookbook/report.pdf) · [Source](docs/cookbook/report.md) · [Evidence index](docs/evidence.md)

## Architecture

A compatible finite plan runs bounded candidates, adds required identity framing, then verifies and compares complete archives. The fixed decoder registry reconstructs typed records without the source arrays, refitting or spatial sorting. Shared contracts and runtime support both directions; benchmarks own study policy and evidence.

![Current encoding, selection, archive and source-free decoding architecture.](docs/benchmarks/unified-current/assets/architecture-overview.png)

## Latest three-dataset comparison

Same **13 complete fields**: one GrowFields bake, six cloth fields and six DeformingThings4D fields. The cleanup refresh includes **1,021 full-field cases**, producing **201 complete dataset/settings points**. Every point retains identities, visibility, observation coverage and its own declared error ceiling. These are development-known inputs.

| Dataset | Method | Complete MB | RMS (%D0) | Verified E (s) | New cold D (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| GrowFields | **★ Current selector** | 0.139 | 0.2626 | 10.27 | 0.414 |
| GrowFields | PLAS + HEVC byte planes · v4 | 0.239 | 0.2824 | 4.77 | 0.362 |
| Cloth | **★ Current selector** | 3.351 | 0.0285 | 25.66 | 1.613 |
| Cloth | PLAS + HEVC byte planes · v4 | 4.758 | 0.0286 | 42.28 | 3.440 |
| DeformingThings4D | **★ Current selector** | 2.360 | 0.0281 | 19.94 | 0.739 |
| DeformingThings4D | PLAS + HEVC byte planes · v4 | 4.176 | 0.0277 | 35.53 | 2.805 |

Middle ceilings are **0.5 source units** for GrowFields and **0.0005 × initial-frame diagonal** for each mesh field. Decimal MB includes all decoder side information. E includes selection/encoding and fresh acceptance; D is newly measured source-free decoding. The optional video encoder includes CUDA startup and sorting. These timing boundaries and resource limits are documented in the [current study](docs/benchmarks/unified-current/index.html).

## Rate and distortion

**★ marks the current selector**, with thirteen tested ceilings per dataset. Straight lines connect measured settings only; they do not imply produced intermediate archives. Rate counts the complete packet per observed XYZ. RMS combines observation-weighted squared errors after normalizing each field by its initial-frame diagonal.

![Unified rate versus actual RMS for GrowFields, cloth and DeformingThings4D, with straight measured-point connectors.](docs/benchmarks/unified-current/assets/rd-unified-overview.png)

Eight-bit geometry quantization with PLAS + HEVC can offer low rates when average distortion is the objective. Its large error tails exceed the earlier strict maximum-error caps; crosses identify those settings. The second view shows the worst normalized error across all fields, so these tradeoffs remain explicit.

![Unified rate versus worst Euclidean error for the same three datasets, with straight measured-point connectors.](docs/benchmarks/unified-current/assets/rd-max-error-overview.png)

Retained reference packets were decoded, given required topology framing and freshly audited; their reconstructed geometry is unchanged. Their **original encoding times are not relabelled as new measurements**. All current selector settings and the byte-plane v4 control were freshly encoded. [Every point, hull definitions, timings and provenance](docs/benchmarks/unified-current/index.html). Earlier [rate–encoding and rate–decoding curves](docs/cookbook/report.html#evidence) remain available under their recorded protocols.

## Run it

Python 3.10 or newer; hard CLI resource limits require Linux. From this checkout:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .

python scripts/make_example.py --output-dir example-data
python -m trajectory_agent.observed compress example-data/tracks.npy \
  --times example-data/times.npy --valid example-data/valid.npy \
  --epsilon 0.005 --profile balanced --output-dir example.run
```

The observed-field command accepts bounded C-order `.npy` arrays shaped `(tracks, frames, 3)`, with optional timestamps, visibility, IDs and labels. Epsilon bounds maximum Euclidean error at original observed times. Births, retirement and visibility gaps are supported; strict coverage is the default. Use fresh output paths. The accepted packet is `example.run/archive.trc`.

[Choose a workflow](docs/cookbook/report.html#recipes) · [Decode](docs/cookbook/report.html#archive-decoding) · [Mesh sequences](docs/cookbook/report.html#mesh-sequences) · [Playback](docs/cookbook/report.html#playback) · [Extend the pipeline](docs/cookbook/report.html#extension)

Discover compatible capabilities before loading implementations:

```bash
python -m trajectory_agent capabilities --scope observed-field
python -m trajectory_agent capabilities --scope trajectory
python -m trajectory_agent capabilities --scope mesh
```

The code layout is mapped in [ARCHITECTURE.md](ARCHITECTURE.md). Selection is deterministic and finite. An external coding agent can use the [selection skill](.agents/skills/choose-trajectory-encoder/SKILL.md). See [source provenance](SOURCE_PROVENANCE.json) and the cookbook's [references](docs/cookbook/report.html#references) for attribution, dependency requirements and optional CUDA/video recipes.
