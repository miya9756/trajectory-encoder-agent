# Exact selector search-cost round

![Contemporaneous verified encoding cost with unchanged packets](figures/selector-cost.png)

This round measures exact implementation changes on the same complete cloth and DT4D fields, three fixed error ceilings, and unchanged four-branch MDZ profiles. Both corpora are now development data. Every comparison runs the frozen old source and current source in separate workers, alternating which arm runs first. The earlier reports are independent packet/decoded-geometry witnesses, not headline timing controls.

[Method and proof](method.md) · [metadata](summary.json) · [evidence](evidence/manifest.json) · [reproduction](reproduce.md)

**★ Shipped** identifies the current four-way MDZ selector with exact byte pruning. The marker follows implementation status, independently of the best value in a column. Frozen controls retain the earlier implementation.

The pre-run source freeze at `2026-11-05T10:00:19.221208+00:00` binds 80 current Python files against the exact 79-file control snapshot, the admitted method configuration and both 72-case plans. The preserved base revision is `dd202f1`. The report verifies these identities against both measured protocols.

## Whole-field APIs

72 completed arm-cases form 36 old/new pairs; 0 failed cases and 0 unequal pairs. Equality covers all three encoding packets, source-free full decoded arrays, source error/coverage, and selected label or block-choice counts. Sequence pairs also compare every indexed-frame hash. Losing-candidate ledgers may change when exact work is skipped.

At `epsilon/D0 = 0.0005`, cloth verified encoding changes from **24.221 s to 22.774 s**: **5.97% less time** (1.064× speedup), with identical stored packets and decoded arrays. Across all three fixed bounds the time reduction is 5.49–7.07%.

At `epsilon/D0 = 0.0005`, dt4d verified encoding changes from **20.674 s to 17.717 s**: **14.30% less time** (1.167× speedup), with identical stored packets and decoded arrays. Across all three fixed bounds the time reduction is 12.69–14.30%.

| Corpus / policy | ε / D0 | Arm | Complete MB | Verified encode s | Full decode s | Pass |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| cloth/selector-four | 0.01% | Frozen control | 5.680 | 24.684 [24.434, 25.760] | 0.884 [0.877, 0.888] | 6/6 |
| cloth/selector-four | 0.01% | **★ Shipped** | 5.680 | 23.330 [23.078, 24.057] | 0.884 [0.879, 0.956] | 6/6 |
| cloth/selector-four | 0.05% | Frozen control | 3.348 | 24.221 [24.048, 25.049] | 0.877 [0.837, 0.918] | 6/6 |
| cloth/selector-four | 0.05% | **★ Shipped** | 3.348 | 22.774 [22.462, 23.401] | 0.842 [0.834, 0.847] | 6/6 |
| cloth/selector-four | 0.10% | Frozen control | 2.612 | 24.041 [23.976, 25.001] | 0.845 [0.834, 0.891] | 6/6 |
| cloth/selector-four | 0.10% | **★ Shipped** | 2.612 | 22.341 [22.258, 23.313] | 0.845 [0.835, 0.850] | 6/6 |
| dt4d/selector-four | 0.01% | Frozen control | 3.661 | 20.855 [20.761, 21.732] | 0.679 [0.646, 0.704] | 6/6 |
| dt4d/selector-four | 0.01% | **★ Shipped** | 3.661 | 18.167 [18.084, 19.094] | 0.678 [0.646, 0.702] | 6/6 |
| dt4d/selector-four | 0.05% | Frozen control | 2.360 | 20.674 [20.618, 21.635] | 0.657 [0.653, 0.684] | 6/6 |
| dt4d/selector-four | 0.05% | **★ Shipped** | 2.360 | 17.717 [17.668, 18.803] | 0.641 [0.637, 0.648] | 6/6 |
| dt4d/selector-four | 0.10% | Frozen control | 1.928 | 20.613 [20.559, 21.529] | 0.650 [0.642, 0.666] | 6/6 |
| dt4d/selector-four | 0.10% | **★ Shipped** | 1.928 | 17.998 [17.968, 18.980] | 0.650 [0.647, 0.652] | 6/6 |

| Corpus / policy | ε / D0 | Shipped/control encode speedup | Full decode speedup | Indexed-frame speedup |
| --- | ---: | ---: | ---: | ---: |
| cloth/selector-four | 0.01% | 1.06× | 1.00× | — |
| cloth/selector-four | 0.05% | 1.06× | 1.04× | — |
| cloth/selector-four | 0.10% | 1.08× | 1.00× | — |
| dt4d/selector-four | 0.01% | 1.15× | 1.00× | — |
| dt4d/selector-four | 0.05% | 1.17× | 1.02× | — |
| dt4d/selector-four | 0.10% | 1.15× | 1.00× | — |

Times sum six per-field medians; brackets sum observed minima/maxima from three local repetitions. They are not confidence intervals. Failed arms cannot contribute partial sizes. A pooled speedup is shown only when all six pairs also pass the exactness checks.

### Work counters at the middle bound

| Corpus | Arm | Position-audit invocations | Normal diagnostics | Author encode-stream invocations | Byte-bound stops | Complete-candidate stops | Partial-byte stops | Peak cache MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cloth | Frozen control | 30 | 6 | 72 | — | 0 | 0 | 11.17 |
| cloth | **★ Shipped** | 23 | 6 | 72 | 7 | 0 | 7 | 11.17 |
| dt4d | Frozen control | 30 | 6 | 72 | — | 0 | 0 | 8.05 |
| dt4d | **★ Shipped** | 15 | 6 | 69 | 15 | 0 | 15 | 8.05 |

Counters describe only the first verified encoder call for each of six fields; they are not multiplied by the three timing repetitions. Invocation counts sum across fields; cache bytes use the maximum. Position-audit counts refer to the selector acceptance function, excluding the common worker audit and individual internal distance calculations. Byte-bound stops include complete and partial stops. A late partial stop can occur after all three author streams were encoded; only the author encode-stream count establishes avoided stream invocations. Missing frozen-old instrumentation is shown as unknown, not zero. Sequence workers expose end-to-end file costs and block-choice counts, not these inner counters.

At the middle bound, cloth acceptance-audit invocations change from 30 to 23; author encode-stream invocations change from 72 to 72. These are direct first-call observations. A late byte stop can save a losing decode/audit even when it saves no author stream.

At the middle bound, dt4d acceptance-audit invocations change from 30 to 15; author encode-stream invocations change from 72 to 69. These are direct first-call observations. A late byte stop can save a losing decode/audit even when it saves no author stream.

## Real indexed sequence files

72 completed arm-cases form 36 old/new pairs; 0 failed cases and 0 unequal pairs. Equality covers all three encoding packets, source-free full decoded arrays, source error/coverage, and selected label or block-choice counts. Sequence pairs also compare every indexed-frame hash. Losing-candidate ledgers may change when exact work is skipped.

| Corpus / policy | ε / D0 | Arm | Complete MB | Verified encode s | Full decode s | Pass |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| dt4d/sequence-b64 | 0.01% | Frozen control | 4.375 | 34.498 [34.054, 35.101] | 1.117 [1.094, 1.153] | 6/6 |
| dt4d/sequence-b64 | 0.01% | **★ Shipped** | 4.375 | 30.314 [29.950, 31.354] | 1.113 [1.096, 1.133] | 6/6 |
| dt4d/sequence-b64 | 0.05% | Frozen control | 2.983 | 33.975 [33.838, 34.991] | 1.122 [1.087, 1.144] | 6/6 |
| dt4d/sequence-b64 | 0.05% | **★ Shipped** | 2.983 | 29.058 [28.983, 30.141] | 1.101 [1.074, 1.127] | 6/6 |
| dt4d/sequence-b64 | 0.10% | Frozen control | 2.558 | 33.884 [33.691, 35.029] | 1.094 [1.086, 1.129] | 6/6 |
| dt4d/sequence-b64 | 0.10% | **★ Shipped** | 2.558 | 29.022 [28.838, 30.024] | 1.124 [1.105, 1.182] | 6/6 |
| dt4d/sequence-whole | 0.01% | Frozen control | 3.906 | 21.921 [21.783, 22.761] | 0.665 [0.664, 0.683] | 6/6 |
| dt4d/sequence-whole | 0.01% | **★ Shipped** | 3.906 | 19.166 [19.101, 20.083] | 0.660 [0.657, 0.665] | 6/6 |
| dt4d/sequence-whole | 0.05% | Frozen control | 2.606 | 21.702 [21.610, 22.664] | 0.660 [0.655, 0.678] | 6/6 |
| dt4d/sequence-whole | 0.05% | **★ Shipped** | 2.606 | 18.742 [18.673, 19.626] | 0.671 [0.653, 0.676] | 6/6 |
| dt4d/sequence-whole | 0.10% | Frozen control | 2.173 | 21.628 [21.592, 22.588] | 0.661 [0.656, 0.679] | 6/6 |
| dt4d/sequence-whole | 0.10% | **★ Shipped** | 2.173 | 19.110 [18.769, 19.996] | 0.660 [0.656, 0.664] | 6/6 |

| Corpus / policy | ε / D0 | Shipped/control encode speedup | Full decode speedup | Indexed-frame speedup |
| --- | ---: | ---: | ---: | ---: |
| dt4d/sequence-b64 | 0.01% | 1.14× | 1.00× | 1.00× |
| dt4d/sequence-b64 | 0.05% | 1.17× | 1.02× | 1.01× |
| dt4d/sequence-b64 | 0.10% | 1.17× | 0.97× | 1.00× |
| dt4d/sequence-whole | 0.01% | 1.14× | 1.01× | 1.00× |
| dt4d/sequence-whole | 0.05% | 1.16× | 0.98× | 1.01× |
| dt4d/sequence-whole | 0.10% | 1.13× | 1.00× | 0.99× |

Times sum six per-field medians; brackets sum observed minima/maxima from three local repetitions. They are not confidence intervals. Failed arms cannot contribute partial sizes. A pooled speedup is shown only when all six pairs also pass the exactness checks.

## Why dominated work can stop

An accepted incumbent occupies B bytes. If already-final packet contributions and proved mandatory wrapper bytes give a lower bound L on a later complete candidate, then L ≥ B means that candidate cannot replace the incumbent: the unchanged tie rule retains the earlier candidate. A stopped payload is marked byte-dominated, not source-audited or geometrically accepted. Improving candidates still pass the complete original-source audit, and the final winner retains its acceptance and normal-diagnostic checks. A partial bound can avoid later author streams; a complete-candidate bound can avoid a losing decode/audit. No prediction about the eventual compression ratio or source error is used as a pruning certificate.

## Timing, resources, and scope

The primary timer encloses the complete public encoder, all internal search/acceptance work, then a common fresh full decode and original-source audit. The sequence timer instead encloses the real file workflow, source hashes/window I/O/publication/internal audits, then common full file decode/source audit. These boundaries remain the historical worker implementations. Full decoders run in separate workers after one untimed full warmup and before original arrays load. Sequence workers release the complete reconstruction before five warmed indexed-frame queries, then perform the preserved extra untimed full audit reconstruction.

The decoder algorithms and stored packets are unchanged. Isolated decoding/frame ratios describe local timing variation; this round proposes no decoder acceleration.

Every job is serial on one CPU: 256 MiB numerical workspace, 768 MiB worker/author address-space caps, 1,920 MiB declared combined ceiling, 90-second phase caps, and separate 2,700-second/1 GiB budgets for primary and sequence studies. Caps are not observed simultaneous RSS. The report retains raw producer/supervisor records, unknown resource costs, all equality outcomes, and exact old/new source snapshots.

The catalogue, candidate order, byte tie rule, author binary, source dtype/coverage, clocks/topology and global initial-frame D0 error ceilings are fixed. Passing byte identity establishes unchanged storage and reconstructed arrays on this finite grid; it does not prove arbitrary-input equivalence or broader generalization. A speedup is an implementation result, not a new rate–distortion claim or evidence that temporal knot allocation improves these fields.

MDZ remains the authored numerical compressor. [Authored references and adapter scope](../cloth/unified/README.md#attribution). Earlier results remain intact: [cloth](../cloth/performance/README.md) and [DT4D](../deformingthings4d/README.md).
