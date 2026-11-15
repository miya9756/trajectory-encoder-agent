# Working on Trajectory Encoder Agent

This is a practical cookbook and bounded compression tool for dense trajectories.

## Find your way

- [ARCHITECTURE.md](ARCHITECTURE.md) is the module map: packages, the static tables (decoder registry, capability cards, candidate catalogue), the single search loop and where to change things. Read it first.
- The [cookbook](docs/cookbook/report.md) is the single current usage and method guide. Start from its [data contract](docs/cookbook/report.md#data-contract); use the [recipes](docs/cookbook/report.md#recipes) for a task and the [extension recipe](docs/cookbook/report.md#extension) before changing a codec or route.
- For compression or selection work, follow the [selection skill](.agents/skills/choose-trajectory-encoder/SKILL.md).
- Everything else under `docs/` is recorded evidence. Open it only to check a specific claim.

Ownership: `trajectory_codec` owns representations, author adapters and compositions; `trajectory_agent` owns selection, file workflows and publication; `trajectory_common` owns shared contracts, static discovery, decoder routes and runtime helpers; `benchmarks` owns experiments and imports the product adapters directly.

Discover compatible capabilities before importing numerical implementations:

```bash
python -m trajectory_agent capabilities --scope trajectory
python -m trajectory_agent capabilities --describe trajectory/balanced
```

Scopes are distinct and so are their profiles: `trajectory` (native streaming point fields), `observed-field` (bounded XYZ fields with births, retirement or gaps, comparing native and optional author codecs with all original identities and observations in scope), `mesh` (fully visible fixed-topology meshes), `mesh-staged` (the same meshes through staged pipelines: an order, a stack of bases and an author correction, every combination a catalogue row) and `mesh-sequence` ([indexed temporal blocks](docs/cookbook/report.md#mesh-sequences) for long sequences). Optional author engines require their pinned decoder dependencies.

## Acceptance

- Keep original identities, clocks, dtype, visibility and fixed topology.
- Freshly decode and audit every original observed position before accepting output.
- Coverage loss requires explicit permission and separate track/sample accounting.
- Count complete storage, including models, indices, intervals, permutations and decoder side information.
- Failed or partial candidates cannot win.
- Form residuals against the serialized-and-decoded predictor.
- A pilot does not certify a complete field.

## Evidence

- Keep raw benchmark evidence, measured source snapshots, manifests and original witnesses intact.
- Retired human documents are preserved by original path and hash in `docs/history/narrative-snapshot.zip`; current explanations live in the cookbook.
- New measurements receive new source/configuration fingerprints. Previously tested inputs cannot be called newly unseen.
- Do not weaken a historical source guard to accept a refactored checkout.
- Decoder formats may evolve: version incompatible changes and regenerate compressed assets with new identities. Do not present regenerated files as original measured witnesses.
- `SOURCE_PROVENANCE.json` records extraction history.
- The current evidence supports practical recipe selection, not a new general temporal-allocation or universal SOTA claim.
- The cookbook outputs are hash-pinned by `docs/cookbook/build-manifest.json`, which also pins `pyproject.toml`. After editing `docs/cookbook/report.md`, rebuild with `python scripts/build_cookbook.py`.

## Resource bounds

- Use one CPU and one numerical-library thread by default, explicit process memory/work/deadline limits, bounded batches and small synthetic checks.
- Keep pairwise geometry inside small tiles.
- Charge caches and search ledgers to the same workspace cap.
- Preserve failures and interruptions; never silently enlarge budgets to rescue a candidate.
- Ordinary encoders are deterministic CPU software. The explicit PLAS CUDA + HEVC branch runs pinned upstream sorting in a bounded GPU helper; keep its allocator cap, context exclusions and external environment explicit. Never silently substitute the CPU port or raise a memory limit. Decoding requires FFmpeg but no GPU.
- An external coding agent can drive saved plans and evidence; no external LLM or API key is required inside the compression loop.

## Module boundaries

- Keep numerical imports out of capability and decoder-route discovery.
- Archive bytes cannot select imports or executable paths; only the explicit product registry and trusted caller configuration can do so.
- Preserve the different packet, field, mesh, stream, indexed-sequence and browser interfaces. Shared contracts do not erase their different limits or typed records.
- Use shared runtime helpers rather than importing private infrastructure from another codec.
- Keep modules small and place a new codec module in its family subpackage (`native`, `mesh`, `author` or `video`).

## Checking a change

- Product packages are formatted with `ruff format` (settings in `ruff.toml`).
- Run the bounded isolated test runner and the affected roundtrip/dispatch checks after a refactor:

```bash
python scripts/run_tests.py --memory-mib 2048 --cpu-seconds 240
python scripts/run_tests.py --module test_trajectory_api.py
```

- Inspect normalized trial results and the search ledger: an outer profile count is not the number of numerical subtrials.
- Use the [reproduction recipe](docs/cookbook/report.md#reproduction) for recorded experiments.
