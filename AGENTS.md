# Working on Trajectory Encoder Agent

This project compresses dense trajectory fields through finite measured encoder selection. `trajectory_codec` implements representations; `trajectory_agent` selects and applies them. Boundary and sketch fitting belong to the upstream Fit Outline project.

## Read only the relevant contract and workflow

Read [encoder contracts](docs/contracts.md) for shared acceptance, coverage, byte and resource semantics. For compression/selection tasks, use the [selection skill](.agents/skills/choose-trajectory-encoder/SKILL.md). Discover compatible capabilities before loading detailed implementations:

```bash
python -m trajectory_agent capabilities --scope trajectory
python -m trajectory_agent capabilities --describe trajectory/balanced
```

Route fully visible fixed-topology meshes through the separate [mesh workflow](docs/demos/cloth/README.md). Optional author references and the [MDZ composition API](docs/demos/cloth/morton-lattice/usage.md) have narrower capability cards and external decoder requirements. They are not generic streaming defaults. Load their attribution and build instructions only when using them.

For long fixed-topology sequences, discover `--scope mesh-sequence` and read the [indexed temporal-block workflow](docs/guides/mesh-sequences.md). Preserve all original frames/vertices; apply one source-unit epsilon across blocks. A source-free seek verifies archive integrity and identity, while source distortion requires the original positions.

## Preserve acceptance and evidence

Keep original identities, clocks, source dtype and visibility. Freshly decode and audit original observed positions. Coverage loss requires explicit permission and separate track/sample accounting. Count complete packets and all decoder side information; failed or partial results cannot win. Form residuals against the serialized-and-decoded predictor. A pilot pass does not certify the complete field or establish full-field byte savings.

Keep raw benchmark evidence and source snapshots intact. Decoder formats may evolve when useful: version incompatible changes and regenerate compressed assets with new identities. Do not present regenerated files as the original measured witnesses. `SOURCE_PROVENANCE.json` records extraction history. New measurements require new source/configuration fingerprints; previously tested clips cannot be called newly unseen.

## Keep work bounded

Use one CPU and one numerical-library thread by default, explicit process memory/work/deadline limits, bounded track batches and small synthetic checks. Keep pairwise geometry inside small tiles. Shared search caches and ledgers must stay bounded; source changes, interruptions and partial evidence must remain visible. Never enlarge budgets silently to rescue a candidate.

Keep numerical modules out of capability discovery. Use shared contracts/runtime helpers rather than importing private infrastructure from another codec. Preserve distinct input scopes and per-engine limits. Inspect normalized trial results and the search ledger; an outer profile count is not a count of all numerical subtrials.

The runtime is deterministic CPU software; no external LLM or API key is required. An external coding agent can drive it through saved plans and evidence.
