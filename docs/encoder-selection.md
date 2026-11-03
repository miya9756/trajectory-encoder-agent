# Choosing an encoder for a dense trajectory field

The workflow answers a practical question: given this field, a position-error tolerance and a resource budget, which available encoder is worth applying? It measures real representations instead of predicting compression from a descriptive statistic alone.

An external agent can inspect the outputs, choose a profile and invoke the tools. The tools themselves are ordinary deterministic CPU programs. No language model runs inside the compression loop, and no hosted API is required.

## The two decisions

There are two separate decisions:

1. A profile limits the candidate families and therefore the pilot search cost.
2. The selector chooses the smallest passing complete pilot packet sum among those candidates.

Encoding and decoding times, coverage and resource failures remain visible. The current objective does not hide them inside a weighted score. If an application values latency more than bytes, choose a smaller profile or restrict the candidate list explicitly, then record that constraint. “Balanced” is a candidate budget, not a theorem that a particular latency–storage tradeoff is optimal.

## Discover compatible interfaces first

The [shared contracts and module map](contracts.md) define observation, coverage, storage and failure semantics. Use the static capability index before loading an implementation:

```bash
python -m trajectory_agent capabilities --scope trajectory \
  --dimensions 3 --dtype float32 --visibility gaps
python -m trajectory_agent capabilities --describe trajectory/balanced
```

Discovery imports no numerical/backend modules and does not probe optional dependencies. Compact cards identify compatible scopes and maturity; detailed descriptions provide entry points, options and limits. `trajectory/balanced` and `mesh/balanced` describe the existing distinct command aliases. References and library-only experiments are listed without being promoted into generic profiles.

## Input semantics come first

The field has shape `(N, T, D)`, where `D` is 2 or 3. Track rows retain their original identities across time. All tracks share the increasing timestamp vector. A boolean validity mask marks observed positions and may contain gaps or singletons. Without an explicit mask, finite coordinates determine validity.

Epsilon is a maximum Euclidean position error in source coordinate units. It is not a normalized percentage of image size or scene extent. A value of `0.5` pixels and a value of `0.01` meters are different application choices; results using those units should not be pooled into one physical error average.

Every visible source coordinate must be finite. Invalid coordinates can remain NaN. Preserve timestamps, gaps and source `float32`/`float64` dtype rather than resampling a convenient curve and then auditing only its new sample locations.

## Bounded inspection and pilot construction

`inspect` checks the input structure and summarizes a bounded sample. Motion and geometric descriptors can suggest useful candidate families, but neither smooth displacement nor a few stable pair distances certifies that an entire field is rigid.

The selector samples deterministic local track tiles at fixed positions along the track axis. All candidates receive the same sampled original IDs, timestamps and masks. Local tiles preserve some spatial or object coherence that a globally scattered list can destroy. CLI defaults request at most 256 pilot tracks in 128-track tiles, usually two local tiles, with a 65,536-position sample ceiling. The sample ceiling reduces actual track count when necessary; the field is not loaded into RAM merely to choose a codec. Direct library calls keep smaller defaults of 128 tracks and 32-track tiles unless explicitly overridden.

Sampling can miss rare objects or abrupt changes outside the pilot. Record the chosen IDs and preserve the full-field audit step. A pilot containing one rigid object does not prove that all later batches share that motion.

Packet boundaries also affect bytes through header amortization and opportunities for sharing motion. The CLI's requested 128-track pilot width matches its default 128-track final batch. Small fields, long trajectories or the sample cap can still produce smaller pilot packets, and a changed `--batch-tracks` can introduce another mismatch. The decision records `encoding_batch_tracks` and warns about differing pilot packet sizes. Where budgets permit, pass `--tile-tracks` near the final batch width; for a close decision, a separate pilot can provide additional evidence. Keep both runs rather than replacing earlier measurements. The full-field audit alone still does not compare whole-field storage against alternative codecs.

## Candidate families

The available profiles make the search finite:

| Profile | Intended use | Candidate direction |
| --- | --- | --- |
| `quick` | Three candidates | Dense delta, temporal sparse with automatic integer layout, motion-ordered knot groups |
| `balanced` | Five candidates; default | Quick families plus spatial affine prediction and shared rigid groups |
| `thorough` | Nine candidates | Balanced plus grouped/rigid PLAS-inspired ordering and previous/new Auto alternatives |

The temporal and grouped policies now use `storage_layout="auto-bitplanes"`, retaining the original complete packets while testing reversible byte/bit packing of the same integer controls. Explicit `storage_layout="auto"` keeps the legacy layout catalogue. [Same-data component measurements](demos/cloth/components/README.md) report the storage and CPU tradeoff; this adds no outer policy candidates.

The saved plan records the actual candidate methods and options. Profile counts describe outer candidates, not every nested encode or backend model/layout trial. That list, rather than a broad profile name, is the reproducible specification. The library accepts at most 12 explicit candidates and ensures that a delta baseline is included. Geometry coherence changes trial priority only: all candidates in the chosen profile are measured unless execution is interrupted.

Dense delta stores quantized sample differences and can win on short or noisy trajectories. Temporal sparse fitting replaces redundant samples with polynomial spans. Grouped sparse fitting orders complete records by actual stored control count, including the seeds of visibility runs. Shared affine or rigid models compress motion common to multiple tracks, then store per-track corrections.

Polynomial control vectors include interior curve parameters, so their count is not a count of retained original positions. Temporal sparsification still reconstructs every observed sample. In the [cloth control-count and RD audit](demos/cloth/morton-lattice/README.md#temporal-sparsification-in-context), it stores 20.99% as many control vectors as dense position vectors at the middle error budget and has lower measured RMS than direct MDZ at that maximum-error ceiling. Compare complete bytes and actual decoded errors as well as control counts; packet sizes and prediction context affect the result.

The PLAS-inspired option is a bounded CPU heuristic, distinct from the upstream PLAS implementation. It works inside small auxiliary grids, preserves every track by default and stores the inverse identity information. It does not truncate arbitrary tails to obtain a square.

The generic codec registry also exposes `control-field` for an explicit candidate list. It fits shared virtual corner-control motion with implicit bilinear/trilinear weights and stores decoder-referenced trajectory corrections. It has not been added to the generic 3/5/9-policy profiles. A coarse spatial predictor is a proposal; its complete measured bytes and final decoded audit decide whether it helps.

For a small fully observed fixed-topology mesh, use the separate [mesh workflow](demos/cloth/README.md). It compares every configured policy on the **complete mesh**, with lossless faces counted once, rather than extrapolating from a pilot. Its mesh-specific profiles contain 3/7/11 policies and include the mesh-only `mesh-graph` reference; these profile names and counts are independent of the generic profiles above. The graph reference uses whole-mesh topology context while native policies retain bounded track packets, a distinction recorded in the benchmark evidence.

## Reuse nested search work within a request

The selector shares a bounded search session across its pilot candidates and tiles. Auto composites retain their original child order and exact-packet competition. When a leaf request has identical source bytes, dtype, shape, clock, mask, epsilon, effective options, budget and producer/decoder identity, an already audited immutable packet can be reused. Failed and unverified results are not cached. A direct leaf encode outside a session keeps its ordinary path.

Every outer candidate still receives a fresh decode, identity/coverage check and source audit. Cache data is evicted against producer and decoder workspace headroom, then released on exit. Each final field packet is audited independently. Search reuse changes execution cost rather than packet format or the byte objective.

`decision.json` includes a `search` graph with parent/reuse edges and separate request, executed-leaf, cache-hit and failure counters. These counters cover codec API calls; internal fitting, model and layout searches have their own limits. Detailed nodes are bounded; `ledger_complete`, dropped-node counts and missing-detail reasons make truncation explicit while aggregate counters and per-method failure counts remain available.

The CLI exposes pilot controls:

```text
--search-cache-mib 0          disable packet reuse
--search-max-nodes 256        bound detailed graph storage
--search-max-leaf-trials 32   optional cap on executed pilot API leaves
```

Library equivalents are `search_cache_bytes`, `search_max_nodes` and `search_max_leaf_trials` on `select_encoder`. A leaf-budget interruption aborts the selection with no partial winner. These controls apply to pilot selection; the action's existing CPU/wall/memory limits still govern the complete streaming run. An outer candidate count, leaf allowance and backend subtrial limit are different budgets.

## Optional MDZ mesh compositions

The [experimental portfolio API](demos/cloth/morton-lattice/usage.md), `benchmarks.mdz_pipeline.encode_candidate`, accepts fully observed `float32` 3D fields with fixed triangle connectivity and requires a pinned external MDZ binary. Direct MDZ always competes. Optional `model_profile="lattice"`, `ordering_profile="morton"` and `combined_profile="morton-lattice"` add our fitted predictor, complete-trajectory permutation and their joint composition. A native archive can also compete after a fresh source audit. The selected complete archive is returned verbatim, with its existing decoder tag and all model/permutation bytes counted.

Optional model/combined members now use `model_storage="auto-bitplanes"` in the portfolio, choosing complete lossless model packets while retaining the legacy witness. Set `model_storage="legacy"` to reproduce the earlier layout. Predictor values remain bit-identical; the [paired follow-up](demos/cloth/components/README.md) records the resulting gains and audits. Direct model encoders keep their legacy default for controlled comparisons.

These options are separate from the generic streaming CLI's 3/5/9-policy profiles. The MDZ API materializes bounded complete mesh fields; it has not demonstrated million-trajectory scaling. Its epsilon remains an absolute maximum XYZ error in source units. The [latest cloth report](demos/cloth/morton-lattice/README.md) uses an initial-bounding-box ratio only as a benchmark convention. Model and ordering choices come from three calibration clips; the joint profile was fixed before its trials. The report retains failures, actual RMS measurements and per-clip winners on the same six already-seen evaluation clips.

The compression engine uses [MDZ (Zhao et al., ICDE 2022)](demos/cloth/morton-lattice/attribution.md). Our additions compose that authored engine with native predictors, ordering, complete transport and finite selection. Follow the linked usage instructions to install process limits before importing numerical libraries and to build the external binary with its required notices.

## Experimental author-codec comparison

The [round-two cloth study](demos/cloth/round2/README.md) tests pinned PFPL, SPERR and Mix-Piece implementations, with calibration-frozen layouts and a bounded two-attempt selector replay. It separately compares uniform, greedy and discrete-DP knot allocation under a common native grammar, and tests the author bbsolver key allocator. These are development measurements on already-seen cloth clips, separate from the generic streaming profiles and production selector. Complete bytes, actual RMS, search cost and resource failures are retained.

## What a pilot trial measures

For each candidate, the selector encodes the same pilot tiles, counts complete packets, decodes them freshly and audits the retained original samples. Header bytes, permutations, seeds, shared model parameters, nested residual packets and optional coverage metadata all count.

Strict passing candidates must preserve the full original mask and identities, return exact timestamps and source dtype, and satisfy:

```text
max Euclidean distance(source, decoded) over original visible samples <= epsilon
```

The plan saves packet bytes, encoding/decoding/audit times, coverage and candidate failures. A failed audit or exhausted budget is not a successful compression result. The winning plan is the smallest complete measured representation among passing candidates. It is not a global optimum over model partitions, pilot choices or unseen parts of the field.

Candidate bytes are deterministic for a fixed source, configuration and software stack. Wall times can vary and are reported as measurements. A single run has no confidence interval; repeat timing when a latency decision depends on a small difference.

## From recommendation to a complete archive

`select` writes a reviewable decision without compressing the whole field. `compress` performs its own selection in a fresh run; it does not yet consume a previous decision file. It applies the selected method/options to bounded full-field batches and freshly decodes and audits every final packet before publication. These packet audits collectively check every retained original sample across the field. The archive is published only after all batches pass; no separate reopened-archive audit is implied.

The pilot's maximum error is not substituted for the final audit. A rigid predictor can work on the pilot and fail elsewhere; the encoder must still meet epsilon on every retained original sample in later batches. Decoder-referenced residuals account for predictor quantization and parameter sparsification before the final source-dtype check. This full-field audit certifies tolerance and coverage, not that the whole-field packet size beats an unmeasured baseline.

The existing codec stream format contains independently checked packets. Full-field RAM use therefore depends on a bounded live batch rather than the total number of tracks. No global pairwise matrix is needed across millions of trajectories.

## Coverage is explicit and optional

Default `drop_fraction=0` retains all observations. A nonzero budget permits removing whole nonempty tracks within each outer batch, up to the supplied fraction. This differs from allowing a larger position error. There is no position prediction for a removed observation; its decoded coordinate is NaN in the original row.

The current coverage policy proposes square-tail removals from initial temporal-control-count buckets. It preserves complete tiles and existing all-invalid identities. The retained subset is re-encoded, so its final knot counts or PLAS-inspired groups need not be square. The policy is a storage heuristic, not a proof that discarded tracks are redundant for a downstream task.

Each proposed subset competes against the exact strict packet, with all wrapper bytes included. If the subset is not strictly smaller, the original strict packet is returned unchanged. A 5% budget may therefore remove no tracks. More importantly, 5% of tracks is not 5% of visible observations when track lifetimes differ.

For every coverage result report both:

```text
track coverage  = retained nonempty tracks / original nonempty tracks
sample coverage = retained visible observations / original visible observations
```

Position error is audited on retained original samples only. The archive stores original visibility and retained identities. The decoded `.valid.npy` is the covered mask; coverage streams also export `.retained.npy` and `.source-valid.npy`. Keep these sidecars with the reconstructed field.

## Resources and stopping conditions

The CLI defaults to one worker, one BLAS thread, a 2 GiB process address-space ceiling, a 256 MiB packet-work setting and 600-second CPU/wall deadlines. Hashing, inspection, candidate trials and full-field encoding share the same process CPU limit and whole-action wall deadline. Pilot tracks, local tile width, pilot sample count and full-field batch size are independently bounded. Process address space and resident memory are different measurements; a whole-job peak is not a per-codec RAM ranking.

The selection library caps a pilot at 512 tracks, each tile at 256 tracks, the pilot at 262,144 position samples, timestamps at 4,096 frames and candidate profiles at 12. The default lower sample budget is 65,536. If it cannot hold one complete trajectory, the call rejects the request; otherwise it reduces sampled track count instead of dropping timestamps. Direct library callers must supply their own hard process limits.

Use a smaller batch or candidate profile when a budget is insufficient. Record that change in a fresh run rather than silently raising limits until a trial succeeds. A plan is incomplete if no candidate passes. A compression run is incomplete if its final full-field audit fails or its deadline prevents completion; preserve its failure evidence rather than claiming a verified archive.

A shared rigid model's search is also finite: small tiles, at most four motion groups, bounded invariant probes, and at most 21 model trials per tile (17 for the default group-count configuration). PLAS-inspired ordering permits at most 256 grid slots and 16 passes. Temporal fitting caps frame count and candidate/sample work. These bounds complement the CLI's process limits.

## Saved evidence and identity

Use a new output directory for every command. Nonempty directories are rejected and archive outputs are never overwritten. `inspect` writes `inspect.json` and `report.html`; `select` writes `decision.json`, `evidence.json` and `report.html`; `compress` adds `summary.json`, including full-field coverage and audit results. The default directory is `trajectory-agent-run` for inspection/selection, or the archive path with its suffix replaced by `.run` for compression.

Handled errors write `failure.json` only inside the run directory created or accepted by that action. An all-candidate rejection preserves the failed plan and its measured candidate rows; it does not assign a winner or count failed partial bytes as a zero-byte success. The selector records its own code and codec hashes at trial start/end and rejects a source change during measurement.

The file workflow computes dataset fingerprints with streamed SHA-256 reads, so hashes do not require a whole-field allocation. The in-memory selection library fingerprints sampled positions, timestamps, mask and original pilot IDs, with an optional caller-provided `data_id`. This is deliberately a sampled fingerprint: it cannot detect an unsampled edit elsewhere in the field. Preserve a versioned source identity or the CLI's whole-file hashes when reproducibility requires that distinction.

Record the Python/package versions and configuration along with the source identity. A reported gain should compare the same prepared data, error budget, coverage contract and outer batch partition. Do not compare a strict packet against a dropped packet as if their fidelity contracts were identical.

## Python entry point

```python
from trajectory_agent import select_encoder

plan = select_encoder(
    X, times, valid, epsilon=0.01,
    profile="balanced",
    pilot_tracks=256,
    tile_tracks=128,
    max_pilot_samples=65536,
    max_work_bytes=256 << 20,
    threads=1,
    drop_fraction=0.0,
    data_id="my-field-version-1",
)
selected_method = plan["selected"]["method"]
selected_options = plan["selected"]["options"]
```

The example explicitly requests the CLI-aligned pilot width; these are not the library's smaller defaults. The returned plan is evidence, not a complete archive. Use the streaming CLI for a dense file or apply the selected codec through an equivalently bounded and audited application pipeline.

## Earlier codec evidence

The [bundled report](trajectory-grouped-improvement-report.html) records the previous frozen 12-clip evaluation. At matched 128-track batches and dataset-specific error budgets, the grouped Auto extension reduced total packet bytes by 8.74% versus the previous Auto while increasing encoding time by 5.39×. The heldout job used one CPU core, a hard 2 GiB address-space limit and approximately 232 MiB peak RSS.

Those measurements motivate trying real alternatives and retaining negative results. They are not newly unseen evaluation data, a benchmark of the new pilot selector, or a promised gain on another field. The raw [heldout measurements](trajectory-grouped-benchmark/heldout.json), [calibration measurements](trajectory-grouped-benchmark/calibration.json), [synthetic measurements](trajectory-grouped-benchmark/synthetic.json) and [frozen tests](trajectory-grouped-benchmark/tests.json) remain available for inspection.
