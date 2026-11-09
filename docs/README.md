# Documentation

Start with the [usage guide](guides/README.md) to compress a field, or the [illustrated codec guide](codec-guide/README.md) to understand the representations and agent workflow.

| Topic | Guide |
| --- | --- |
| Install and run | [Inputs, commands, resource limits and saved outputs](guides/README.md) |
| Understand the method | [Illustrated report, LaTeX source and reusable diagrams](codec-guide/README.md) |
| Discover capabilities | [Observation contracts, scoped index and shared modules](contracts.md) |
| Choose an encoder | [Finite profiles, pilot selection, full-field audits and coverage](encoder-selection.md) |
| Watch trajectories | [Local archive player and offline previews](trajectory-player.md) |
| Try spline playback | [GrowFields WebGL demo and provenance](demos/growfields/README.md) |
| Compress a mesh cache | [Fixed-topology cloth workflow, algorithms and surface viewer](demos/cloth/README.md) |
| Compare cloth encoders | [MDZ/HRTC baselines](demos/cloth/trajectory-baselines/README.md), [MDZ compositions](demos/cloth/mdz-hybrids/README.md), and [Morton + lattice with RD/temporal analysis](demos/cloth/morton-lattice/README.md) |
| Borrow baseline components | [Reversible packing, entropy-aware allocation and residual-engine measurements](demos/cloth/components/README.md) |
| Inspect execution improvements | [Same-data speed comparison, exact packet checks and cache-off ablation](demos/cloth/performance/README.md) |
| Reduce selector search cost | [Exact byte bounds, paired old/new timings and unchanged winning packets](demos/selector-cost/README.md) |
| Check transfer to fresh meshes | [Frozen DeformingThings4D comparison, codec regret and indexed-access trade-offs](demos/deformingthings4d/README.md) |
| Compress and seek long mesh sequences | [Independent indexed temporal blocks and bounded NPY/CLI workflow](guides/mesh-sequences.md) |
| Interpret results | [Benchmarks and storage estimates](benchmarks/README.md) |
| Compare across the three datasets | [Fresh matched author baselines, complete bytes and all-method timings](benchmarks/matched-three-dataset/README.md) |
| Assess the research contribution | [Temporal ablations, finite-allocation guarantees and related work](research/temporal-contribution-audit.md) |
| Compare knot allocation | [Matched SplineOP comparison and mathematical report](benchmarks/knot-allocation/README.md) · [Minimax-proposal follow-up and practical recommendation](benchmarks/minimax-proposals/README.md) |
| Compare rate-distortion and selected pipelines | [Five measured tolerances across GrowFields, cloth and DeformingThings4D](benchmarks/rd-three/README.md) |
| Test shared temporal knots | [Subject-disjoint full-field comparison with independent greedy/DP and the shipped selector](benchmarks/shared-temporal-knots/README.md) · [Method and limits](research/shared-temporal-knots.md) |
| Refine a small temporal window | [Explicit bounded LP recipe, native decoder and effort limits](guides/temporal-refinement.md) |
| Extend the pipeline or decoder | [Codec boundaries, versioned formats, dependency handling and acceptance tests](guides/extending-codecs.md) |
| Decode or compact a supported archive | [Bounded file commands, dependency paths, saved fields and source-free limits](guides/archive-decoding.md) |
| Contribute or reproduce | [Tests, builds and CI](development/README.md) |

Historical reports and raw evidence remain at their original paths so saved hashes, citations and reproduction commands keep working.

[Project overview](../README.md)
