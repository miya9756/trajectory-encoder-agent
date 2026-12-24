# Working on Trajectory Encoder Agent

This is a bounded compression tool for dense trajectories: it chooses an encoder by measurement.

## Find your way

- [ARCHITECTURE.md](ARCHITECTURE.md) is the module map: packages, the static tables (decoder registry, capability cards, candidate catalogue), the single search loop and where to change things. Read it first.
- [README.md](README.md) is the short introduction for people. [README.agent.md](README.agent.md) is the full reference: the commands and calls for each kind of input, what is guaranteed, and the current results. Before changing a codec or route, read [where to change things](ARCHITECTURE.md#where-to-change-things).
- The paper, [paper/trajectory-encoder-agent.pdf](paper/trajectory-encoder-agent.pdf), is the technical report for human readers: main text and supplement in one file, covering the method as shipped, the formats and every measurement. It describes what the system is, not how it came about. Its sources are in `paper/`.
- [ROADMAP.md](ROADMAP.md) is the development record: the order of the experiments, what was tried and dropped, which data each component was designed and tested on, and the decisions that steered the work. Chronology belongs there, not in the paper.
- For compression or selection work, follow the [selection skill](.agents/skills/choose-trajectory-encoder/SKILL.md).
- Everything else under `docs/` is recorded evidence. Open it only to check a specific claim.

Ownership: `trajectory_codec` owns representations, author adapters and compositions; `trajectory_agent` owns selection, file workflows and publication; `trajectory_common` owns shared contracts, static discovery, decoder routes and runtime helpers; `benchmarks` owns experiments and imports the product adapters directly.

From Python, `trajectory_agent.compress` runs every scope and `trajectory_agent.decode` opens every file it writes ([one call](README.agent.md#python)). Discover compatible capabilities before importing numerical implementations:

```bash
python -m trajectory_agent capabilities --scope trajectory
python -m trajectory_agent capabilities --describe trajectory/balanced
```

Scopes are distinct and so are their profiles: `trajectory` (native streaming point fields), `observed-field` (bounded XYZ fields with births, retirement or gaps, comparing native and optional author codecs with all original identities and observations in scope), `mesh` (fully visible fixed-topology meshes), `mesh-staged` (the same meshes through staged pipelines: an order, a stack of bases and an author correction, every combination a catalogue row), `mesh-sequence` ([indexed temporal blocks](README.agent.md#long-mesh-sequences) for long sequences), `primitives` ([4EVER scenes](README.agent.md#4ever-scenes): parametric 4D ellipsoids as a streamable `.4evs` archive, accepted per attribute instead of by `epsilon`) and `splats` ([splat sequences](README.agent.md#splat-sequences): dynamic 3D Gaussians as a streamable `.tgs` file, positions, rotations and optional scales and base colours bounded by `epsilon`, the rest of the appearance reported). Optional author engines require their pinned decoder dependencies.

## Acceptance

- Keep original identities, clocks, dtype, visibility and fixed topology.
- Freshly decode and audit every original observed position before accepting output.
- Coverage loss requires explicit permission and separate track/sample accounting. So does a changed primitive order in the `primitives` scope.
- Count complete storage, including models, indices, intervals, permutations and decoder side information.
- Failed or partial candidates cannot win.
- Form residuals against the serialized-and-decoded predictor.
- A pilot does not certify a complete field.

## Evidence

- Keep raw benchmark evidence, measured source snapshots, manifests and original witnesses intact.
- Human documents retired before the cookbook are preserved by original path and hash in `docs/history/narrative-snapshot.zip`. The cookbook that replaced them was itself removed in favour of the paper and remains in the git history. Current explanations live in the paper and the two READMEs, and the development record in `ROADMAP.md`; do not add another narrative document under `docs/`.
- New measurements receive new source/configuration fingerprints. Previously tested inputs cannot be called newly unseen.
- Do not weaken a historical source guard to accept a refactored checkout.
- Decoder formats may evolve: version incompatible changes and regenerate compressed assets with new identities. `.4evs` version 1 is shared with the 4EVER viewer: keep it byte-compatible with `viewer/compress_4ever.py` there. `.tgs` version 1 is decoded by the [TEA splat viewer](https://github.com/miya9756/tea-splat-viewer), a separate repository: keep its decoder bit-exact (the compatibility test runs it when `TEA_SPLAT_VIEWER_DIR` is set). Do not present regenerated files as original measured witnesses.
- `SOURCE_PROVENANCE.json` records extraction history.
- The current evidence supports practical selection among measured candidates, not a new general temporal-allocation or universal SOTA claim.
- The paper's figures and tables are generated by `paper/make_assets.py` from hash-pinned files in `paper/data` and from `docs/benchmarks/unified-current/points.csv`; no number in a table is typed by hand. After editing `paper/main.tex`, `paper/supplement.tex` or the data, rebuild with `make -C paper`, which also writes the combined PDF.

## Resource bounds

- Use one CPU and one numerical-library thread by default, explicit process memory/work/deadline limits, bounded batches and small synthetic checks.
- Keep pairwise geometry inside small tiles.
- Charge caches and search ledgers to the same workspace cap.
- Preserve failures and interruptions; never silently enlarge budgets to rescue a candidate.
- Every call that only some operating systems offer (resource limits, CPU affinity, alarm signals, process groups, a rename that refuses an existing target) goes through `trajectory_common/platform_limits.py`. On Linux a limit that cannot be installed is an error; elsewhere it is noted, reported once and written into the run's record. Do not call `resource`, `os.sched_setaffinity`, `signal.setitimer` or `os.killpg` directly in product code.
- Ordinary encoders are deterministic CPU software. The explicit PLAS CUDA + HEVC branch runs pinned upstream sorting in a bounded GPU helper; keep its allocator cap, context exclusions and external environment explicit. Never silently substitute the CPU port or raise a memory limit. Decoding requires FFmpeg but no GPU.
- An external coding agent can drive saved plans and evidence; no external LLM or API key is required inside the compression loop.

## Module boundaries

- Keep numerical imports out of capability and decoder-route discovery.
- Archive bytes cannot select imports or executable paths; only the explicit product registry and trusted caller configuration can do so.
- Preserve the different packet, field, mesh, stream and indexed-sequence interfaces. Shared contracts do not erase their different limits or typed records.
- There is one viewer, `trajectory player`. It decodes through the decoder registry; do not add a second decoder in another language beside it.
- Use shared runtime helpers rather than importing private infrastructure from another codec.
- Keep modules small and place a new codec module in its family subpackage (`native`, `mesh`, `author` or `video`).

## Checking a change

- Product packages are formatted with `ruff format` (settings in `ruff.toml`).
- Run the bounded isolated test runner and the affected roundtrip/dispatch checks after a refactor:

```bash
python scripts/run_tests.py --memory-mib 2048 --cpu-seconds 240
python scripts/run_tests.py --module test_trajectory_api.py
```

- GitHub Actions ([tests.yml](.github/workflows/tests.yml)) runs the same suite on Python 3.10 and 3.12, the format check and the player's browser contracts on every push and pull request; [pages.yml](.github/workflows/pages.yml) builds the home page from `site/` with `scripts/build_site.py` and publishes it at each push to `master`. Tests that need FFmpeg, CUDA, zfpy or an author binary skip there, so run those locally when a change touches them.
- Inspect normalized trial results and the search ledger: an outer profile count is not the number of numerical subtrials.
- Use the [reproduction commands](README.agent.md#reproducing-the-study) for recorded experiments.
