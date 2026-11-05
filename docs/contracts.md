# Encoder contracts and module boundaries

Every encoder is judged on decoded observations and complete storage under a declared resource budget. Capability discovery describes which interface can accept a request; a measured encode, fresh decode and source audit establish whether it succeeds.

## Observation contracts

| Contract ID | Observations and identity | Scope |
| --- | --- | --- |
| `points-observed-euclidean-v1` | 2D/3D float32/64 positions, shared canonical float64 clock, original row identities and visibility | Bounded packets; the generic CLI streams large fields |
| `mesh-full-euclidean-v1` | Fully observed XYZ, original vertex order, clock and lossless fixed triangle connectivity | Bounded complete meshes; individual author references further restrict dtype and size |
| `knot-pilot-euclidean-v1` | Selected original float32 XYZ tracks, exact clock and explicit original uint32 IDs | Declared small allocation windows; no full-field storage extrapolation |

Epsilon is an absolute maximum Euclidean position error in source coordinate units, checked after decoding and casting back to the source dtype at every original observed time. A benchmark may derive epsilon from a bounding-box ratio; codecs still receive an absolute tolerance. Between-sample motion and derivatives require separate guarantees.

The indexed mesh-sequence workflow uses `mesh-full-euclidean-v1` over all original sequence frames. Its temporal blocks own disjoint `[start, stop)` ranges covering the complete clock and retain every original vertex. Global metadata/index and each complete independent payload count in storage. Every source block receives a fresh source-position audit before publication. Source-free seeking validates identity/integrity and reports that original-source error was not re-audited.

Strict coverage is the default. The point workflow permits track removal only under an explicitly authorized nonzero budget. Preserve original visibility and retained IDs, return NaN for removed observations, and report track coverage and sample coverage separately. Mesh and knot interfaces retain all declared observations.

Format validators retain their own structural requirements. For example, a decoder that defines clamping can validly answer timestamps beyond its first or last stored key. A common observation contract does not impose another format's key-placement rules; the full decoded-source audit remains required.

## Complete storage and acceptance

Count the complete decodable packet or archive: headers, clocks, masks, topology, permutations, models, dictionaries and nested streams needed by its decoder. Shared installed decoder software is outside per-archive storage; optional author archives record the required executable and dependency identities.

Construct prediction residuals against serialized-and-decoded predictors. A candidate succeeds only after its complete packet passes the applicable identity, dtype, coverage and position-error checks. Failed or partial candidates have no winning complete-byte count. A sampled pilot certifies its samples; final encoding must audit every retained observation across the field.

The MDZ composition APIs may assemble private, unverified payloads internally. Those payloads have no accepted source-audit status and cannot win selection. Public results still require a fresh complete decode and an audit against the original input. Normal diagnostics describe the final mesh and can be disabled explicitly; they do not replace position acceptance. The portfolio checks every potential winner's original positions and defers normal diagnostics until it has selected a winner.

The portfolio may stop private work using an already accepted incumbent's complete byte count. Its uncompressed outer containers store serialized models, permutations, clocks, topology packets and completed author streams unchanged, so those known bytes form conservative lower bounds; undecided framing and streams contribute zero to the bound. A lower bound at least as large as the incumbent cannot win because ties retain the earlier candidate. Nested wrappers translate bounds back to the complete candidate's byte domain. A `dominated` ledger row is explicitly unverified, has null winning bytes and distortion, and records its lower bound, incumbent and stage. Every potentially smaller packet still receives fresh complete-source acceptance; the final diagnostic audit and original deadline remain intact. `prune_dominated=False` retains eager acceptance for controlled comparisons. These rules remove work, without predicting quality or pruning profiles from observed datasets.

Exact shared work belongs to one encoding request. Ordering, permuted inputs and topology packets may be reused only for matching source content and options, with cached bytes charged against the same workspace cap. There is no cross-request cache, and a model fitted on original rows is not substituted for a model fitted on reordered rows. A workspace failure while a cache reservation is active may trigger one cache-evicting retry, retaining its attempted-work record and the original deadline.

## Results and resource bounds

`trajectory_common.contracts` defines the observation IDs and the additive `trajectory-trial-result-v1` projection. The generic pilot selector and migrated reference-study workers retain their existing fields and attach a `trial_result` with contract and observation scope, complete bytes, explicit coverage evidence, failure origin/phase/cause, and known or unknown resource measurements. Raw errors remain available. A missing CPU/RSS measurement stays null with a reason; a cap is not a measured peak. When a supervisor kills a worker after it wrote a result, preserve its reported snapshots separately and leave final CPU/RSS totals unknown.

`max_work_bytes` governs the declared numerical workspace and bounded search storage. Process address-space limits also cover interpreter, JIT and native-library allocations. CLI actions and reference studies install hard limits before numerical imports. Library callers must install their own process limits. Every action has a finite candidate plan and deadline; a limit hit is evidence, not permission to raise the budget silently.

## Capability discovery

The static index imports no numerical runtime and does not probe optional packages or author executables:

```bash
python -m trajectory_agent capabilities --scope trajectory \
  --dimensions 3 --dtype float32 --visibility gaps
python -m trajectory_agent capabilities --describe trajectory/balanced
python -m trajectory_agent capabilities --describe reference/sperr
```

Compact cards provide IDs, scope, maturity and compatibility. Detailed descriptions provide entry points, options, limits, dependencies and documentation. Scoped profile IDs such as `trajectory/balanced` and `mesh/balanced` distinguish the existing command meanings. Discovery preserves existing profile membership. Listing a reference or library-only experiment does not register it in a selector.

## Module ownership

| Module | Responsibility |
| --- | --- |
| `trajectory_common.capabilities` | Static discovery and scoped profile descriptions |
| `trajectory_common.contracts` | Observation semantics and normalized result records |
| `trajectory_common.reference_runtime` | Explicit per-engine budgets, subprocess execution and common input preflight |
| `trajectory_common.reference_exec` | Stdlib-only post-exec resource setup before same-PID author execution; no Python preexec callback in numerical workers |
| `trajectory_common.reference_transport` | Common reference envelope and source-audit mechanics; adapters retain native format checks |
| `trajectory_common.reference_encoding` | Explicitly unverified private MDZ payloads, mandatory complete-source acceptance and bounded request-local reuse |
| `trajectory_common.npy_io` | Shared sequential NPY input and bounded C-order temporal windows without whole-file mappings |
| `trajectory_common.experiment_runtime` | Worker process groups, resource reporting, provenance helpers and trial records |
| `trajectory_codec.search` | Bounded request-local search graph and reuse of exact successful witnesses |
| `trajectory_codec.motion_model` | Shared first-party predictor fitting, model decoding and reversible float-word packing |
| `trajectory_codec.temporal_paths` | Bounded K-best additive path catalogue; complete-packet reranking has its own finite trial budget |
| `trajectory_codec` | Numerical representations, prediction, reversible layouts and archive codecs |
| `trajectory_agent` | Inspection, finite policy selection, streaming application and full-field audit |
| `trajectory_codec.mesh_sequence` | Versioned indexed temporal-block container, integrity checks, exact identities and mandatory source audits |
| `trajectory_agent.mesh_sequence` | File input/publication, explicit block-codec policies, bounded full decoding and seek CLI |
| `benchmarks` | Frozen study plans, optional author adapters and experiment-specific analysis |

Archive metadata must identify its decoder format. Incompatible format changes receive a new version/tag and explicit artifact regeneration; compatibility is useful but not a constraint on future development. Keep original benchmark records and code snapshots intact. Regenerated files receive new identities and are not represented as original measured witnesses. Refactors receive new source fingerprints and validation records.

[Selection workflow](encoder-selection.md) · [Development and validation](development/README.md)
