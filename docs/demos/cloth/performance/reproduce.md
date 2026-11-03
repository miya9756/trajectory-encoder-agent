# Reproduce the performance round

This study changes execution work while preserving the same candidate definitions, error ceilings and complete-archive accounting as the [unified study](../unified/reproduce.md). It uses the six already-seen evaluation cloth fields, every original float32 vertex and all 240 frames. Error ceilings remain `epsilon = r × D0` for `r ∈ {0.0001, 0.0005, 0.001}`, using each complete initial-frame box diagonal in original coordinate units. There is no profile retuning or new held-out-data claim.

## Freeze inputs and executable dependencies

Follow the [unified preparation and author-build instructions](../unified/reproduce.md#inputs-and-optional-references). Reuse its exact data manifest, method configuration and five authored executable/runtime dependencies. The original data-manifest SHA-256 is `88d6690402d4a60cf01ed68c29427617b7d1eeee1d3a5bbd85090ff4d7bc8782`.

Keep the earlier complete unified study and its raw phase records. The recorded baseline's unmodified `report.json` SHA-256 is `4dbb378be184c29a0a4e36dc6f48a7399a68501dee7cce1dde871591ef75a800`. Its measured-source ZIP and old documentation remain separate from the new source snapshot. The comparison is against an earlier saved same-host run, rather than a contemporaneously interleaved before/after experiment.

The primary and reuse ablation must have the same numerical Python source, runtime versions, CPU affinity, thread environment and authored decoder identities. Do not modify the numerical or benchmark modules between their measurements. The harness freezes and rechecks their hashes before each phase. Report scripts and documentation are outside that measured numerical source snapshot.

## Measure the primary run

Use the unchanged unified driver and a new empty output directory:

```bash
python -m benchmarks.unified \
  --data-manifest /path/to/cloth-data/manifest.json \
  --methods /path/to/pinned-methods.json \
  --output-dir /new/performance-primary
```

This runs the same twelve methods × six clips × three bounds = **216 complete cases**. Four unchanged adapter controls—HRTC, PFPL, SPERR and Mix-Piece—are rerun along with the improved first-party integrations. Their observed timing changes describe local timing drift; they do not statistically correct the other measurements. MDZ's authored numerical engine remains unchanged, but its Python adapter is refactored in this round, so MDZ's accepted-API time is not an unchanged-adapter control.

The complete public encoder call and the common fresh decode/original-source acceptance audit remain inside the verified-encoding timer. Three encoder repetitions are retained, with the first supplying the stored packet and distortion. Decoder workers perform one untimed full decode followed by three timed full decodes, before loading original source arrays. Setup and the dedicated native-runtime warmup helper remain outside these timers and in the phase resource records. See the [full timing boundaries](../unified/reproduce.md#timing-boundaries).

## Isolate request-local reuse

After the primary has completed, run the updated selector with only its shared-work cache disabled:

```bash
python -m benchmarks.performance_study \
  --data-manifest /path/to/cloth-data/manifest.json \
  --methods /path/to/pinned-methods.json \
  --reference-study /path/to/earlier-unified-study \
  --primary-study /new/performance-primary \
  --output-dir /new/performance-reuse-off
```

The **18-case ablation** repeats all six evaluation clips and all three bounds with `reuse_work=False`. Candidate profiles, model fitting, normal-diagnostic policy, archive format and mandatory final-source position audits stay identical to the primary selector. The child delegates to the same unified worker and timing functions; it extends only the process-local definition catalogue with the declared no-reuse option. This avoids maintaining a second measurement implementation.

The ablation freezes the completed baseline and primary reports as evidence, verifies the original data and host contracts, and requires the primary's exact current numerical source. The public selector counts its mandatory source-position audits, normal diagnostics, order/topology computations and cache hits. Metrics retained by the unified worker are from its **first timed public call per clip**; the report sums those six calls. The common outer acceptance audit is additional. Audit counters count actual audit invocations, including a failed invocation; payload-build and authored-stream counters count attempted function entries, not necessarily a launched child after a preflight failure. Cache peak bytes are a maximum per request, never a summed RAM measurement. Missing counters remain unknown.

`--case-limit 1` permits a bounded diagnostic smoke run. A missing `--primary-study` also marks the run diagnostic. The final report renderer rejects either diagnostic subset. Do not select a faster repetition, replace a failed method with partial archive bytes or enlarge a resource budget after a failure.

## Resource envelope

Both drivers serialize numerical jobs with the shared heavy-job lock and install the same limits before numerical imports: one CPU/thread; 256 MiB numerical workspace; 768 MiB worker address-space ceiling; 768 MiB author/helper ceiling; 384 MiB coordinator soft address-space ceiling; and a declared 1,920 MiB combined ceiling. Each phase has a 90-second CPU/wall cap; each study has its own 2,700-second deadline, 1 GiB disk cap and 272 MiB per-phase disk reserve. Ceilings are not measured simultaneous RSS.

Retain an incomplete run if its global deadline expires. The same [metadata continuation workflow](../unified/reproduce.md#run-the-bounded-study) can finish pending primary cases under fresh, separately declared bounds without rewriting completed evidence. Each execution segment must preserve the exact frozen source/data/configuration and its own elapsed/resource records. The no-reuse study has only 18 cases and requires a completed full primary reference.

## Render and inspect

Run the renderer only after numerical measurements have stopped. It reads metadata, never source trajectory arrays, and performs no codec or network calls:

```bash
python scripts/build_performance_report.py \
  --baseline-study /path/to/earlier-unified-study \
  --current-study /new/performance-primary \
  --ablation-study /new/performance-reuse-off \
  --output-dir docs/demos/cloth/performance
```

It uses the original strict unified validator to cross-check complete planned case sets, protocol/source hashes, all supervised phase requests/results, exact original clock/identity/coverage flags, accepted first-packet bytes, and three timed decoded-array hashes against each fresh source-validated warmup decode. A timing value is unavailable when a required case fails. Before/after packet, size and complete decoded-array equality are reported separately; valid output variation remains visible rather than silently substituted.

The output contains Markdown, a self-contained HTML report, JSON, a ≤12 KiB agent discovery summary and PNG/SVG figures. `evidence/current/` and `evidence/reuse-off/` retain compressed raw reports/protocols, measured source, phase metadata and portable configuration copies. The unchanged `../unified/evidence/` remains the baseline archive; `evidence/baseline-reference.json` names and hashes those existing artifacts instead of duplicating them. Native archives, input arrays, executable binaries and JIT/scratch caches are excluded from the documentation bundle. All original local archives remain intact.

To rebuild on another machine, materialize each evidence namespace using the [unified metadata extraction recipe](../unified/reproduce.md#render-saved-evidence), then pass the three extracted study paths to the report command. The repository's old unified summary/evidence is still required for its baseline identity check. Rendering requires the existing `reports` extra and should run serially with one CPU under the same local memory discipline.
