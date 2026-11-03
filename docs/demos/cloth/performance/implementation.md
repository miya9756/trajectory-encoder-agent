# Execution changes and acceptance boundaries

The [measured comparison](README.md) changes how existing candidates are evaluated. Candidate profiles, error ceilings, prediction models and archive formats remain fixed. The baseline's numerical source is preserved separately from the new source snapshot.

## Descending greedy scan

At the start sample `a` of a temporal segment, the greedy fitter chooses the farthest feasible endpoint `b` from its finite candidate family. At each endpoint it tries degrees in the same order and accepts controls only after quantization and evaluation in the decoder's arithmetic. The earlier implementation scanned endpoints in increasing order, continually replacing the best feasible endpoint. The new implementation scans them in decreasing order and stops at the first feasible endpoint.

This preserves the greedy result without assuming that feasibility changes monotonically with interval length. Suppose the old scan returns endpoint `b*`. Every candidate beyond `b*` failed; the new scan encounters those same failures first and then accepts `b*`. Degree preference, control fitting and quantization are unchanged, so it emits the same segment. Applying this argument after every emitted segment gives the same whole trajectory. Scratch control rows used by a successful candidate are initialized before emission; failed higher-degree fits cannot supply its controls.

The change saves tests of shorter endpoints after the winner is found. It offers little benefit when the winning endpoint is near the beginning of the candidate list. Candidate-family and conservative work-admission limits remain unchanged. It does not change the dynamic-programming allocator or make the greedy allocator globally optimal.

## Private construction, public acceptance

MDZ compositions contain nested streams. For example, the joint Morton/lattice path orders trajectories, serializes a lattice predictor, codes its residual with the authored MDZ engine and wraps the permutation around the result. Previously, nested public encoder calls decoded and audited intermediate residual surfaces, including normal diagnostics on surfaces that were not the final output.

Private payload builders now construct these nested bytes and mark their metrics `audit_passed=False` and `audit_status="unverified-payload"`. They cannot enter the selection competition. Residuals still use the serialized-and-decoded predictor.

A public encoder freshly decodes the **complete** archive, verifies source dtype and shape, exact clock bits and original topology, and audits all original positions against the requested Euclidean error ceiling. A candidate can win only after this acceptance succeeds. Standalone encoders perform normal diagnostics on that complete geometry by default. `normal_diagnostics=False` omits the descriptive normals; it does not bypass position acceptance.

The four-way selector requests complete position acceptance for each candidate with normal diagnostics deferred. It then freshly decodes and audits the winner and computes its normals once. With four successful members and default options this is five source-position audits and one normal diagnostic. The benchmark adds its own common fresh decode/source acceptance inside the verified-encoding timer. That additional check remains in every comparison.

## Bounded, exact reuse

One selector request owns a cache of at most 32 MiB. Source-content fingerprints and options identify an exact Morton permutation, permuted positions, remapped faces and the original/ordered compressed topology packets. Cached arrays are owned and read-only. The inverse permutation is used to remap faces and then discarded. No floating-point predictor fit is transferred between different vertex orders: changing row order can change floating-point reduction results.

The cache reservation is subtracted from member workspace, along with bytes of the internally retained current-best archive. Unselected packet references are released. Before the final winner audit, the cache is released and the retained winner bytes are reserved from audit workspace. Caller-owned source arrays and an optional caller-owned native witness are inputs; process address-space limits bound total memory beyond numerical workspace.

If a member raises a workspace error while the cache reservation is active, selection can evict the cache and retry once with the original workspace minus the retained archive. The retry uses the same remaining outer deadline. The attempt ledger retains failed work and counters, and stores exception text rather than exception objects or tracebacks, allowing failed allocations to be released before retry. A failed or partial packet cannot win.

`reuse_work=False` disables this cache while retaining the same public acceptance and normal-diagnostic policy. The separate 18-case ablation measures its marginal effect. A cache hit is evidence of avoided computation; wall-time measurements determine whether the saving is practically useful.

## Verification

The regression tests compare the new greedy implementation against a literal frozen ascending reference, including exact controls, complete packets and decoded arrays. Cases cover float32/64 inputs, irregular clocks, visibility gaps, short and long runs, corners, noise and failed higher-degree control fits. MDZ contract tests cover unchecked private payloads, mandatory acceptance with normals disabled, exact cache on/off packets, content-key invalidation, read-only arrays, bounded eviction/retry and release of failed traceback allocations.

The full study compares all 216 before/after first-packet hashes and complete decoded-array hashes, plus 18 cache-off/cache-on pairs. Same-host timing against an earlier baseline is reported with repetition ranges and four unchanged adapter controls; small differences are not treated as statistically established gains. See the [reproduction protocol](reproduce.md) for timing and resource boundaries.
