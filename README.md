# Trajectory Encoder Agent

**A practical cookbook and CPU tool for dense spatiotemporal trajectory compression.** Measure compatible encoders, select by complete storage, and verify the reconstructed observations under explicit resource limits. No hosted model or API key is required.

**Our conclusion:** encoder choice and representation matter more than increasingly elaborate knot allocation on the fields we tested. Spatial ordering and shared predictors around the existing MDZ compressor give the strongest measured mesh results. Temporal sparsification remains useful for suitable trajectories, including GrowFields, but fewer control vectors do not guarantee fewer encoded bytes. We are closing the knot-search refinement round and retaining its implementation and evidence.

The contribution is a reusable, bounded selection and verification pipeline with a documented set of recipes. The underlying compression ideas have established references; the results support the tested workloads rather than a universal SOTA claim.

**Read the cookbook:** [HTML](docs/cookbook/report.html) · [PDF](docs/cookbook/report.pdf) · [editable source](docs/cookbook/report.md)

![GrowFields trajectory compression and reconstructed playback.](docs/assets/readme-teaser.png)

## What we measured

| Dataset / tested path | Complete archive | Comparison with authored reference | Verified encode / decode |
| --- | --- | --- | --- |
| GrowFields, native greedy temporal | 0.153 MB | 8.37% more bytes than HRTC | 0.65 / 0.09 s |
| Cloth, **★ shipped mesh selector** | **3.348 MB (19.02×)** | **23.91% fewer bytes than MDZ** | 22.54 / 0.84 s |
| DeformingThings4D, **★ shipped mesh selector** | **2.360 MB (13.13×)** | **7.04% fewer bytes than MDZ** | 17.73 / 0.64 s |

Matched maximum-error ceilings, complete decoder side information, full observation coverage. Mesh rows sum six complete fields at `epsilon = 0.0005 × D0`; GrowFields is one complete bake at 0.5 source units. Timings include verification and use the recorded baseline cohort. Actual RMS errors differ. These inputs were development-known.

The new **★ observed-field selector** handles births, retirement and visibility gaps. On the complete GrowFields bake, its guarded ten-candidate run selects **138,915 B** in plain mode and **114,260 B** in compact mode, retaining every observation at a 0.5-unit maximum-error ceiling. Compact selection takes **9.77 s** with **0.106 s** source-free decoding. This is a separate timing/identity cohort with original signed labels; see [all twelve validation cases](docs/benchmarks/observed-field/points.csv). The shipped browser bundle is **177,001 B (21.31×)** and uses a separate playback transport.

On four additional subject-disjoint DeformingThings4D fields, shared temporal allocation with entropy-aware reranking remained **3.65–3.81× larger** than the shipped selector. Reranking saved only **0.064–0.160%** over shared additive allocation. This is the principal stopping evidence for further knot-search tuning.

[Results and ★ shipped-selector RD curves](docs/cookbook/report.html#evidence) · [Evidence and reproduction index](docs/evidence.md)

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

The observed-field command accepts bounded C-order `.npy` arrays shaped `(tracks, frames, 3)`, with optional timestamps, visibility, IDs and labels. The generic native streaming workflow also supports 2D data. Epsilon is a maximum Euclidean position error in source units at original observed times. Strict coverage is the default. Use fresh output paths for each run.

[Choose a workflow](docs/cookbook/report.html#recipes) · [Decode an archive](docs/cookbook/report.html#archive-decoding) · [Long mesh sequences](docs/cookbook/report.html#mesh-sequences) · [Playback](docs/cookbook/report.html#playback) · [Extend the pipeline](docs/cookbook/report.html#extension)

For fields with **births, retirement or visibility gaps**, the bounded [observed-field selector](docs/cookbook/report.html#observed-field) compares native codecs with optional MDZ/HRTC candidates while preserving exact IDs, labels and observations. Use `trajectory-field compress ... --output-dir NEW`; missing optional decoder binaries are recorded. The accepted archive is `example.run/archive.trc`. Use the generic native streaming workflow for larger fields or 2D data.

Discover compatible capabilities before loading implementations:

```bash
python -m trajectory_agent capabilities --scope observed-field
python -m trajectory_agent capabilities --scope trajectory
python -m trajectory_agent capabilities --scope mesh
```

The runtime makes deterministic, finite measured choices. An external coding agent can use the [selection skill](.agents/skills/choose-trajectory-encoder/SKILL.md). See [source provenance](SOURCE_PROVENANCE.json) and the cookbook's [references](docs/cookbook/report.html#references) for attribution.
