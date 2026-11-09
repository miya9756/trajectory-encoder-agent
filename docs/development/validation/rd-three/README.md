# Three-dataset RD validation

This detached validation record supports the [five-point RD report](../../../benchmarks/rd-three/README.md). It is outside the report's hashed output tree so that an independent review can bind the complete final report without a circular self-hash. Production encoder and decoder files are unchanged in this round.

## Results

All **353 new encode cases** pass: 65 GrowFields, 144 cloth and 144 DeformingThings4D. Every GrowFields plain archive also passes its paired compact-envelope checks. Combining these with 432 preserved mesh anchor cases produces **785 plain records, 65 compact transports and 250 complete aggregate RD points**. Original coverage, clocks, identities, source dtype, visibility/labels and mesh connectivity remain required.

The measured mesh selector returns Morton + MDZ in **28/60 cases (46.7%, a plurality)**, Morton + lattice + MDZ in 12, lattice + MDZ in 10 and direct MDZ in 10. Each field/bound contributes one vote. GrowFields catalogue minima are separate post-hoc comparisons.

| Check | Receipt |
| --- | --- |
| Original data, author executable, calibration and participating-source parity | [Source parity](parity.json) |
| Recorded Python, libraries, host and one-thread runtime parity | [Runtime parity](runtime-parity.json) |
| Eight exact native GrowFields half-unit anchors and authored variations | [Anchor review](growfields-anchor.json) |
| Complete GrowFields packets, paired transports, timing/source-audit records and resources | [GrowFields review](growfields-complete-review.json) |
| Complete cloth extension | [Cloth review](cloth-complete-review.json) |
| Complete DeformingThings4D extension | [DT4D review](dt4d-complete-review.json) |
| Independent recomputation of all 250 aggregates, public tables/HTML and output hashes | [Final report review](rd-report-review.json) |
| 33 targeted tests, five relevant modules, no failures/skips | [Targeted tests](targeted-tests.json) |
| Actual embedded JavaScript: eight states, 60 decisions, ten GrowFields minima and zero-error markers | [HTML functional checks](rd-html-functional.json) |
| All seven scientific figures inspected | [Visual review](rd-visual-review.json) |
| Real browser controls, tooltip, decision disclosure, chart/diagram layout, no console errors | [Browser review](rd-browser-review.json) |
| Metadata-only rebuild from the shipped evidence bundle | [Portable rebuild](rd-portable-rebuild.json) |

The portable rebuild reproduces all fourteen PNG/SVG files, both CSVs, the Markdown table and README byte-for-byte. Four receipt source-path strings change when evidence is relocated; normalized values and HTML data remain identical. This distinction is explicit in the receipt.

## Bounds and retained diagnostics

New numerical studies ran serially on one CPU with one numerical-library thread, 256 MiB declared workspace, explicit per-process address-space caps, 90-second phase CPU/wall caps and 1 GiB disk limits per study including a reserved workspace allowance. Controller, worker and optional authored-child caps are distinct; the observed **323.50 MiB maximum individual RSS is not a whole-process-tree peak**. GrowFields completed in 368.58 s, cloth in 811.45 s and DT4D in 636.57 s, within their declared study deadlines. [The predeclared plan](round-plan.json), complete-case reviews and original study protocols retain the detailed bounds.

The [measurement contract](../../../research/rd-measurement-contract.md) explains the unchanged historical mesh anchors, source/runtime checks, new one-encode timing cohort, source-free decoding and complete-byte accounting. Historical three-encode medians are not pooled with new single encodes into a fresh speed claim.

This folder retains the small synthetic diagnostics and initial reviewer failures. The synthetic ratio fixture was corrected to use the declared literal ratio; its process-limit fixture was corrected to match the actual soft/hard controller limits. An early mesh reviewer used sorted JSON keys instead of the original definition order; its reviewer was corrected. The initial final-report reviewer expected only the two GrowFields post-run receipts; it was extended to verify both newly bundled mesh receipts too. These were fixture/reviewer corrections, with no failed real case retried or budget enlarged. Their logs remain alongside the successful checks.

The precommit whitespace check also stopped on standard CSV CRLF line endings and extra final blank lines in the builder. The builder now emits deterministic LF CSV files. Presentation/provenance was regenerated and independently rechecked from the same frozen measurements; pre-normalization reviews remain as `*-before-lf` records. The [exact formatting-change review](rd-lf-packaging-change.json) confirms all fourteen figures, scientific summary, HTML, README and immutable evidence are byte-identical. [Packaging diagnostic](packaging-line-endings.json).

[Original checkout hashes](baseline.json), numerical progress logs, review scripts and the read-only test harness are preserved here. Machine-specific paths describe the recorded run. For portable figure regeneration, use the bundled metadata and commands in the [report](../../../benchmarks/rd-three/README.md); no source arrays, compressor or decoder executions are needed. Packet witnesses remain in their original local study directories and their exact hashes remain in the bundled evidence.
