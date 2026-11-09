# Measurement evidence

Read the [cookbook](cookbook/report.md#evidence) for conclusions, methods and commands. This index points to the original saved measurements, rather than maintaining a second set of conclusions. Complete bytes, actual distortion, coverage and timing scope must be read together; the development-known three-corpus studies and the later subject-disjoint experiment are separate cohorts.

| Study | Tables and records | Frozen inputs and identities |
| --- | --- | --- |
| Matched GrowFields, cloth and DT4D | [Aggregate JSON](benchmarks/matched-three-dataset/summary.json) | [Source manifest](benchmarks/matched-three-dataset/source-manifest.json), [portable metadata](benchmarks/matched-three-dataset/evidence/source-metadata.zip) |
| Five-bound rate–distortion grid | [Every point](benchmarks/rd-three/rd-points.csv), [selector decisions](benchmarks/rd-three/selector-choices.csv), [JSON](benchmarks/rd-three/summary.json) | [Source manifest](benchmarks/rd-three/source-manifest.json), [baseline metadata](benchmarks/rd-three/evidence/baseline-source-metadata.zip), [added measurements](benchmarks/rd-three/evidence/new-source-metadata.zip) |
| Same-grammar knot allocation | [JSON](benchmarks/knot-allocation/summary.json) | [Saved evidence](benchmarks/knot-allocation/evidence/), [measured source](benchmarks/knot-allocation/evidence/measured-source.zip) |
| Bounded minimax/LP proposals | [JSON](benchmarks/minimax-proposals/summary.json) | [Saved evidence](benchmarks/minimax-proposals/evidence/), [measured source](benchmarks/minimax-proposals/evidence/measured-source.zip) |
| Shared knots, four unused DT4D subjects | [Aggregate CSV](benchmarks/shared-temporal-knots/aggregate.csv), [72 cases](benchmarks/shared-temporal-knots/cases.csv), [paired comparisons](benchmarks/shared-temporal-knots/comparisons.csv), [JSON](benchmarks/shared-temporal-knots/summary.json) | [Original manifest](benchmarks/shared-temporal-knots/source-manifest.json), [portable metadata and source](benchmarks/shared-temporal-knots/evidence/study-metadata.zip) |
| Cloth execution and selector cost | [Performance JSON](demos/cloth/performance/summary.json), [selector JSON](demos/selector-cost/summary.json) | [Performance evidence](demos/cloth/performance/evidence/manifest.json), [selector evidence](demos/selector-cost/evidence/manifest.json) |
| Complete DT4D fields and indexed sequences | [JSON](demos/deformingthings4d/summary.json) | [Evidence manifest](demos/deformingthings4d/evidence/manifest.json) |
| Earlier predictor compositions and author references | [Unified cloth](demos/cloth/unified/summary.json), [Morton/lattice](demos/cloth/morton-lattice/summary.json), [author-codec round](demos/cloth/round2/summary.json) | [Unified evidence](demos/cloth/unified/evidence/manifest.json), [round evidence](demos/cloth/round2/evidence/manifest.json), [MDZ attribution](demos/cloth/mdz-hybrids/attribution.md), [bibliography](demos/cloth/mdz-hybrids/references.bib) |

The [development validation records](development/validation/) preserve independent reviews, source parity checks and their original scripts. The [GrowFields bake record](../trajectory_agent/web/growfields/report.json), [grouped-codec evidence](trajectory-grouped-benchmark/) and [corpus inventory](trajectory-storage-inventory.json) retain their narrower historical scopes; a pilot storage extrapolation is not a completed corpus encode.

Superseded guides and human reports were removed from the live documentation. One [historical narrative snapshot](history/narrative-snapshot.zip) preserves all 80 retired baseline files byte-for-byte; its [retirement manifest](history/retirement-manifest.json) records each original path, size, SHA-256 and replacement cookbook section. One older Morton usage guide named by a historical build manifest is preserved separately in a small [prose-variant supplement](history/prose-variants.zip), with its [original Git revision and hash mapping](history/prose-variants.json). Original scientific manifests remain unchanged: recorded report hashes resolve to original snapshot members, and the older guide's hash resolves to the supplement. To restore an old report with its old relative links, extract the baseline snapshot over a separate copy of this repository's preserved evidence tree. These historical pages describe their recorded version, rather than current product instructions.

Verify all archived prose and every preserved baseline document artifact with:

```bash
python scripts/consolidate_documents.py --verify
```

This check reads bounded metadata and artifact bytes; it performs no fitting, encoding or decoding. New report builds should use fresh output directories and receive new producer hashes. They do not replace the original witnesses.

The [cookbook consolidation review](development/validation/cookbook-round/summary.json) records the current ownership/decoder refactor, regression checks, exact-byte historical preservation and report QA.
