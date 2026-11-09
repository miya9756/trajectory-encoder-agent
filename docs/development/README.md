# Development and reproduction

The [matched three-dataset refresh](../benchmarks/matched-three-dataset/README.md) records **445/445 baseline cases**, **12/12 temporal component cells** and **13/13 lossless framing cases** passing under bounded execution. The final product suite runs **815 tests across 100 isolated modules: 807 pass and eight skip**. [Validation, resource measurements and portable rebuild checks](validation/matched-three-round/review.json) distinguish the baseline and framing source versions. All 80 previously existing numerical modules remain byte-identical; the common archive decoder, shared observed-field framing and compact envelope are additive modules.

The [archive extension guide](../guides/extending-codecs.md) and [bounded decoder CLI](../guides/archive-decoding.md) describe the new public boundary. Offline wheel packaging verifies the new modules and console entry without global installation or network access. Numerical witnesses, prior reports and source snapshots retain their original identities.

Read [AGENTS.md](../../AGENTS.md) before changing the project. Keep the decoded source-sample error and coverage contracts intact, count complete packets, and use explicit CPU, memory, workspace and time limits. Frozen reports are evidence; new algorithm measurements need new configurations and source identities.

## Shared infrastructure

[Encoder contracts and module boundaries](../contracts.md) identify the neutral capability, result, reference-runtime, transport and experiment-runtime modules. The generic selector exposes a bounded request-local search graph and reuses successful audited leaf packets. Existing decoder formats remain unchanged in this refactor; future incompatible changes can use new tags/versions and regenerate artifacts.

Frozen source ZIPs and benchmark records retain their original source identities. In particular, the round-two endpoint-only revalidation intentionally accepts exactly its original source patch. Reproduce that historical experiment from its saved source snapshots; a refactored checkout must use a new validation identity rather than weakening the old guard.

## Tests

From the repository root:

```bash
python scripts/run_tests.py --memory-mib 2048 --cpu-seconds 240 --wall-seconds 300

node --max-old-space-size=256 tests/player.test.mjs
node --max-old-space-size=256 tests/browser-codec.test.mjs
node --max-old-space-size=256 tests/growfields-webgl.test.mjs
node --max-old-space-size=256 tests/mesh-player.test.mjs
```

The [architecture review](validation/architecture-review.json) records 503 tests across 59 isolated module workers (7 optional ZFP skips), a clean exit for every worker, offline wheel discovery, unchanged packet/decoder witnesses, and the bounded search-reuse checks. It retains the single-process native-teardown failure as a diagnostic limitation. The [full Python log](validation/architecture-python-tests.log) and [regression harness](validation/architecture-harness.zip) are available on demand.

The [MDZ review validation](validation/mdz-review.json) records the full Python/browser check results and the validation-only change after the measurements.

The [round-two final validation](../demos/cloth/round2/evidence/final-tests.json.gz) records 452 tests completing successfully (7 optional ZFP skips), with unchanged tested sources, one CPU and a 1.5 GiB address-space cap. The [full test log](../demos/cloth/round2/evidence/final-tests.log.gz) is preserved.

The Python runner applies process limits and runs test modules sequentially in separate workers, requiring a clean interpreter exit for each. The supervisor tracks cumulative CPU usage and an overall wall deadline, then kills each worker process group. This avoids retaining unrelated native JIT/OpenMP/solver runtimes across the whole suite. `--single-process` remains available for diagnosing cross-module interactions. Two player HTTP tests bind localhost sockets; a restricted environment must permit loopback sockets to run them. They do not contact an external service. Numerical work should use bounded batches and one worker by default. Candidate failures or exhausted budgets belong in the saved evidence; do not silently increase limits to obtain a preferred result.

The [component validation](validation/components-review.json) records the new codec/solver/model checks, browser export, paired archive audits and bounded study identities. The [component report](../demos/cloth/components/README.md) links all 240 original trial records and both frozen source snapshots.

## Build documentation and figures

The [shared temporal-knot holdout experiment](../benchmarks/shared-temporal-knots/README.md) retains a new immutable measured source, four subject-disjoint complete DT4D fields and all 72 accepted cases. Its [validation record](validation/shared-knots/README.md) binds source exclusion, bit-exact preparation, bounded synthetic/integration checks, packet/seed identities and independent aggregate/public-report audits. Portable metadata regeneration reproduces every public report artifact byte-for-byte without fitting or decoding source geometry. The new library codec and its two archive kinds remain explicit experiments, outside existing selector defaults.

The [five-point three-dataset RD report](../benchmarks/rd-three/README.md) adds bounded measurements without changing the production codecs. Its report builder reads saved metadata only; the [measurement contract](../research/rd-measurement-contract.md) defines source/runtime parity, complete-byte accounting and the historical/new timing cohorts. The [validation record](validation/rd-three/README.md) preserves independent case and aggregate reviews, targeted tests and presentation checks.

```bash
python -m pip install -e '.[reports]'

python scripts/build_codec_guide.py --output-dir outputs/codec-guide
python scripts/build_readme_teaser.py --output-dir outputs/readme-teaser

python scripts/build_grouped_report.py \
  --evidence-dir docs/trajectory-grouped-benchmark \
  --checkout . --output-dir outputs
```

The [illustrated guide](../codec-guide/README.md) requires LaTeX (`latexmk` and `pdflatex`). Its figure builders use deterministic schematic examples and its measurement table uses the saved GrowFields study. The teaser builder also needs Node.js with `DecompressionStream` support; it decodes the packaged bundles and verifies their original-sample errors. The grouped-report builder renders frozen evidence without rerunning compression experiments. Install the report extra in addition to the normal project dependencies.

The README also has an [audited cloth teaser](../assets/cloth-teaser.json). Rebuilding it requires the preserved external prepared arrays and winning archives referenced by the cloth study, plus the exact MDZ decoder binary; these files are not shipped in Git:

```bash
python scripts/build_cloth_teaser.py --root . \
  --binary /path/to/mdz_transport --output-dir outputs/cloth-teaser
```

This read-only builder verifies all six selected archive byte counts and hashes, freshly decodes/audits one complete 240-frame clip, then renders one source/decoded frame pair. It uses one CPU and at most 2 GiB concurrent effective address space. Only PNG, SVG and provenance JSON are written to the output directory. An optional external frame cache permits presentation-only camera changes without another full decode; the JSON records that distinction.

The [round-two reference study](../demos/cloth/round2/README.md) adds PFPL, SPERR, Mix-Piece and a same-grammar discrete knot-allocation diagnostic. Its [reproduction guide](../demos/cloth/round2/reproduce.md) rebuilds the scientific figure using only compressed JSON evidence, including separately preserved runtime and validation follow-ups.

Rebuild the component figure and tables from saved external study directories:

```bash
python scripts/build_component_report.py \
  --packing /path/to/packing-study --pilot /path/to/pilot-study \
  --sperr /path/to/sperr-study --models /path/to/models-study \
  --packing-audit /path/to/packing-pairs.json --model-audit /path/to/model-pairs.json \
  --output outputs/components
```

This command recomputes totals and verifies calibration choices from JSON. It runs no encoders and downloads no datasets. [Component reproduction and usage](../demos/cloth/components/reproduce.md) describes the bounded measurement commands and read-only archive-pair audits.

The [unified performance study](../demos/cloth/unified/README.md) uses one contract for verified encoding, isolated decoding and live selector cost. Rebuild its figures and tables from saved metadata after the numerical study has finished:

```bash
python scripts/build_unified_report.py \
  --study-dir /path/to/unified-study --output-dir outputs/unified
```

The builder checks the frozen protocol/source snapshot and recomputes complete-case totals and repetition statistics. It loads no trajectory arrays and runs no codecs. The [reproduction guide](../demos/cloth/unified/reproduce.md) states the exact timing boundaries and hard-resource semantics.

The [performance follow-up](../demos/cloth/performance/README.md) retains that baseline and adds a full before/after run plus the shared-work ablation. Rebuild it from three complete saved studies:

```bash
python scripts/build_performance_report.py \
  --baseline-study /path/to/earlier-unified-study \
  --current-study /path/to/performance-primary \
  --ablation-study /path/to/performance-reuse-off \
  --output-dir outputs/performance
```

Its renderer performs strict metadata validation and runs no codecs. The [execution notes](../demos/cloth/performance/implementation.md) explain the greedy equivalence proof, private payload status, public source audits and cache accounting. The [measurement protocol](../demos/cloth/performance/reproduce.md) states the fixed inputs, optional authored engines and resource limits.

The [performance validation record](validation/performance/review.json) retains 169 passing unit/regression checks, all 234 measured cases, bounded process logs and a metadata-only replay of the bundled baseline/current/ablation evidence. Earlier unified evidence files remain byte-identical.

The [fresh mesh-sequence evaluation](../demos/deformingthings4d/README.md) measures the frozen twelve-method portfolio on six new complete animation fields, indexed whole-file versus 64-frame blocks, and a separate static per-frame Draco reference. Its [reproduction guide](../demos/deformingthings4d/reproduce.md) describes the input/source freeze and metadata-only report rebuild. All 270 planned cases passed. The [validation record](validation/mesh-sequence-round/review.json) retains 705 passing checks, seven optional skips and bounded process logs, counting each distinct test once across the full suite and final metadata follow-up. Two localhost fixtures initially encountered sandbox socket restrictions; their unchanged module passed with loopback permitted, and both attempts remain recorded.

The [exact selector-cost round](../demos/selector-cost/README.md) compares frozen old and optimized workers on the same cloth/animation inputs and bounds. All 144 arm-cases passed; every one of 72 pairs preserves winning packet bytes, decoded geometry, quality and choices, including indexed frames. Its [method note](../demos/selector-cost/method.md) proves the mandatory-byte bound. The [validation record](validation/selector-cost/review.json) retains 735 passing checks, seven optional skips, original diagnostics and the metadata-only replay proof. Old reports and archives remain unchanged.

## Build the local/offline viewers

```bash
python scripts/build_player.py --output public --standalone trajectory-player.html
python scripts/build_growfields_demo.py --output public/growfields \
  --standalone growfields-comparison.html
python scripts/build_growfields_demo.py --output public/growfields-playback \
  --standalone growfields-playback.html --without-reference
```

See [trajectory visualization](../trajectory-player.md) for native archive decoding and portable previews, and [GrowFields](../demos/growfields/README.md) for bundle accounting and spline interpolation.

The [fixed-topology mesh guide](../demos/cloth/README.md) includes a synthetic surface example, full-mesh codec comparison and offline WebGL2 build commands. `scripts/prepare_cloth_data.py` reproduces a pinned nine-clip cloth selection outside the checkout; the bounded `benchmarks.cloth_mesh` calibration/evaluation jobs save native witnesses and auditable failures. `scripts/build_cloth_report.py` renders those saved measurements without rerunning compression. The [method diagrams](../demos/cloth/algorithm.md) are generated by `scripts/build_mesh_method_figure.py`.

## Optional author-core references and saved cloth reports

The [reference-driver guide](../../benchmarks/reference_drivers/README.md) provides pinned MDZ/HRTC sources, build commands and license notices. Build third-party numerical cores and binaries outside the checkout. The ordinary installation and CI tests require no author binary, compiler, dataset download or external service; transparent transport mocks test contracts, while the linked study evidence records actual author-core runs. A historical archive requires the exact decoder-binary SHA stored in its header. A rebuild with another compiler is not assumed to have that identity.

The [cloth guide](../demos/cloth/README.md) links the native study, author-core comparisons and subsequent compositions. The latest [Morton + lattice usage](../demos/cloth/morton-lattice/usage.md) documents the optional portfolio API. New trials use one CPU, a 512 MiB controller plus 768 MiB worker plus 768 MiB author child, 90 seconds per trial, 256 MiB numerical work, a 3,600-second study deadline and a 768 MiB archive/scratch cap. Library callers must install their own hard process limits.

After installing `.[reports]`, rebuild the latest report using only its saved evidence:

```bash
python scripts/build_mdz_combined_report.py \
  --native docs/demos/cloth/morton-lattice/evidence/native-evaluation.json \
  --reference docs/demos/cloth/morton-lattice/evidence/mdz-hrtc-reference.json \
  --hybrids docs/demos/cloth/morton-lattice/evidence/hybrid-study-v2.json \
  --study docs/demos/cloth/morton-lattice/evidence/combined-study.json \
  --measured-source docs/demos/cloth/morton-lattice/evidence/measured-source.zip \
  --archive-validation docs/demos/cloth/morton-lattice/evidence/archive-validation.json \
  --temporal-stats docs/demos/cloth/morton-lattice/evidence/temporal-header-stats.json \
  --pipeline-smoke docs/demos/cloth/morton-lattice/evidence/pipeline-smoke.json \
  --output outputs/morton-lattice
```

The figure builder does not load source coordinates or rerun encoders. It checks evidence identities and records its own and its helper's source hashes. The temporal-header inspection script additionally reproduces control/segment and framing counts from saved native witnesses without decoding trajectory payloads; those external witness files are required to rerun that inspection.

Each measured code version is retained in its report's source ZIP. The current portfolio additionally rejects non-object metadata or a non-string decoder kind before dispatch, recording an invalid optional witness as a failure while continuing valid candidates. This validation fix leaves valid benchmark archives and measurements unchanged. Preserve the measured snapshots rather than rewriting their source hashes to match later maintenance edits.

## CI configuration

The [minimax-proposal validation record](validation/minimax-proposals/review.json) retains 54 passing matched scientific cases, exact preceding-study LS witnesses, independent metadata checks and the 18-case product-framing replay. Regression evidence accounts for 856 distinct checks (848 pass, eight optional skips), retaining the full-suite address-space failure diagnostics and the successful isolated affected-check rerun at the same cap. The [study](../benchmarks/minimax-proposals/README.md) records the negative return on extra LP effort; the [usage guide](../guides/temporal-refinement.md) keeps the optional recipe and unchanged production defaults explicit.

The [knot-allocation validation record](validation/knot-allocation/review.json) preserves the 162-case matched SplineOP/native comparison, independent metadata review and 836 distinct regression checks (828 pass, eight optional skips). The first suite launcher had an import-path error; a later single-worker configuration conflicted with three explicit thread-identity tests. Original diagnostics and the successful one-CPU, multiworker identity rerun are retained. The [study guide](../benchmarks/knot-allocation/README.md) links the mathematical report, provenance and metadata-only figure builder. Existing production numerical modules and earlier measured reports are unchanged.

The supplied [GitLab CI configuration](../../.gitlab-ci.yml) runs Python contracts and browser tests, then builds the static viewers as downloadable artifacts. The repository does not currently contain a GitHub Actions workflow; pushing to GitHub alone does not run the GitLab configuration there.

## Source provenance and agent use

This project extracts the trajectory codecs and selection workflow from Fit Outline. The legacy boundary fitter, sketch tools and website are outside its scope. [SOURCE_PROVENANCE.json](../../SOURCE_PROVENANCE.json) records the extraction and codec hashes.

The [encoder-selection guide](../encoder-selection.md) describes how to interpret pilots, final audits and saved decisions. A coding agent can follow the [selection skill](../../.agents/skills/choose-trajectory-encoder/SKILL.md); the Python selector remains deterministic, finite and independent of external language-model services.

[Documentation index](../README.md)
