# Trajectory Encoder Agent

**A modular toolkit and practical cookbook for dense spatiotemporal trajectory compression.** Combine established temporal and spatial methods, compare complete archive sizes, and verify reconstructed observations under explicit error and resource limits. Ordinary encoders use the CPU; optional PLAS preprocessing can use CUDA. No hosted model or API key is required.

**Our conclusion:** our strongest contribution is a practical encoding/selection system and reproducible empirical cookbook. The technical work is in compatible codec compositions, selection by complete decodable bytes, explicit data/decoder contracts, full observation audits and bounded execution. On the fields tested, representation and encoder choice matter more than increasingly elaborate knot allocation. These measurements do not establish a new compression principle or a generally superior knot-allocation algorithm; the underlying methods retain their references.

**Long-term direction:** a reusable trajectory-compression component for **dynamic Gaussian compression**, beginning with position trajectories, persistent identities, births and retirement. Current validation covers trajectory and mesh reconstruction. A complete Gaussian codec and evaluation of rendered quality remain future work.

**HEVC finding:** an 8-bit PLAS + HEVC follow-up contributes five points on cloth and five on DeformingThings4D to the expanded rate–RMS envelope, after adding coarse selector controls. No new native8 GrowFields point survives. These choices exceed the original maximum-error caps; the existing selectors remain the recommended starting point for strict bounds. [Study, full error tails and evidence](docs/benchmarks/hevc-native8/index.html).

**Read the cookbook:** [HTML](docs/cookbook/report.html) · [PDF](docs/cookbook/report.pdf) · [editable source](docs/cookbook/report.md)

## What we measured

| Dataset / tested path | Complete archive | Verified encode / decode |
| --- | --- | --- |
| GrowFields, **★ shipped observed selector** | **0.139 MB** | 9.70 / 0.10 s |
| GrowFields, optional GPU PLAS + HEVC byte planes | 0.236 MB | 4.76 / 0.28 s |
| Cloth, **★ shipped mesh selector** | **3.348 MB** | 22.54 / 0.84 s |
| Cloth, optional GPU PLAS + HEVC byte planes | 4.716 MB | 42.34 / 2.93 s |
| DeformingThings4D, **★ shipped mesh selector** | **2.360 MB** | 17.73 / 0.64 s |
| DeformingThings4D, optional GPU PLAS + HEVC byte planes | 4.169 MB | 35.71 / 2.42 s |

Matched maximum-error ceilings, complete decoder side information, full observation coverage. Mesh rows sum six complete fields at `epsilon = 0.0005 × D0`; GrowFields is one complete signed-label bake at 0.5 source units. CPU baselines retain their recorded timing cohorts; the new HEVC branch uses one CPU plus A6000 sorting, with GPU startup and verification included. Actual RMS errors differ. These inputs were development-known. [Full table, RMS and provenance](docs/cookbook/report.html#evidence).

The lossless byte-plane PLAS + HEVC composition passes all thirteen fields but uses **69.75%, 40.86% and 76.61% more bytes** than the respective shipped selectors. The optional eleven-candidate GrowFields run still selects native temporal: **138,915 B**, 16.22 s verified encoding. The mesh selectors retain **23.91% / 7.04% fewer bytes than MDZ** on cloth / DT4D.

The **★ observed-field selector** handles births, retirement and visibility gaps. On the complete GrowFields bake, its guarded ten-candidate run selects **138,915 B** in plain mode and **114,260 B** in compact mode, retaining every observation at a 0.5-unit maximum-error ceiling. Compact selection takes **9.77 s** with **0.106 s** source-free decoding; see [all twelve validation cases](docs/benchmarks/observed-field/points.csv). The shipped browser bundle is **177,001 B (21.31×)** and uses a separate playback transport.

On four additional subject-disjoint DeformingThings4D fields, shared temporal allocation with entropy-aware reranking remained **3.65–3.81× larger** than the shipped selector. Reranking saved only **0.064–0.160%** over shared additive allocation. This is the principal stopping evidence for further knot-search tuning.

[★ Shipped-selector RD and execution-cost curves](docs/cookbook/report.html#evidence) · [Evidence and reproduction index](docs/evidence.md)

## Rate, distortion and cost

Plain complete archives throughout; **★ marks the shipped selector**. Each curve joins five measured error ceilings. PLAS + HEVC has only the middle-ceiling table measurement and is omitted from these curves. Compare methods within a dataset at the same ceiling; the points do not form a fixed-quality speed frontier.

![Rate versus actual RMS distortion for GrowFields, cloth and DT4D.](docs/cookbook/assets/rd-overview.png)

![Rate versus verified encoding time, including the selector's full search and reconstruction audits.](docs/cookbook/assets/rate-encoding-overview.png)

![Rate versus source-free decoding time; identical GrowFields archives share a decode timing witness.](docs/cookbook/assets/rate-decoding-overview.png)

Time is in seconds for one GrowFields bake or six complete fields per mesh dataset. Numbers 1-5 on the time plots identify shipped-selector points from strictest to loosest error ceiling; open circles mark reused GrowFields half-unit standalone timings. Recorded timing cohorts and warmup limits are explained in the [cookbook](docs/cookbook/report.html#evidence).

The **8-bit PLAS + HEVC follow-up** evaluates 156 cases and adds 104 coarse-bound selector controls on the same thirteen complete fields. Its expanded RMS-only envelope contains these new choices:

| Dataset | New native8 hull settings | Rate reduction versus extended ★ selector envelope |
| --- | ---: | ---: |
| GrowFields | 0 | — |
| Cloth | 5 | 11.6–34.0% |
| DeformingThings4D | 5 | 3.6–21.0% |

The reductions compare complete measured HEVC packets with the selector's **ideal interpolated MSE envelope**, not produced equal-RMS archives. Every surviving native8 setting exceeds the old maximum-error ceiling: worst errors range **8.54–220.50% of D0** on cloth and **7.04–46.17%** on DT4D, versus the old **0.1%** cap. Full identity, visibility and observation coverage are retained. These are average-distortion tradeoffs; strict acceptance still requires a fresh maximum-error audit.

![Native8 PLAS + HEVC with expanded selector controls; rings identify native8 hull settings and crosses mark old maximum-error violations.](docs/benchmarks/hevc-native8/native8-rd.png)

[All settings, encoding/decoding times and reproducibility](docs/benchmarks/hevc-native8/index.html). The earlier [native12 sweep and diagnostics](docs/cookbook/report.html#hevc-crf) remain preserved under their original protocol.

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

The explicit `with-video-cuda` profile additionally tries upstream GPU PLAS + lossless HEVC. Its [recipe](docs/cookbook/report.html#observed-field) declares FFmpeg, the CUDA Python environment and an 8 GiB process allowance. Decoding needs the matching FFmpeg binary and no GPU.

Discover compatible capabilities before loading implementations:

```bash
python -m trajectory_agent capabilities --scope observed-field
python -m trajectory_agent capabilities --scope trajectory
python -m trajectory_agent capabilities --scope mesh
```

The runtime makes deterministic, finite measured choices. An external coding agent can use the [selection skill](.agents/skills/choose-trajectory-encoder/SKILL.md). See [source provenance](SOURCE_PROVENANCE.json) and the cookbook's [references](docs/cookbook/report.html#references) for attribution.
