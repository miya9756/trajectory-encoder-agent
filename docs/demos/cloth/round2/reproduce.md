# Reproduce the round-two comparison

Use Linux, Python 3.10+, a C++17 compiler, CMake and Java 11 with the `jdk.compiler` module. No GPU is used. Keep third-party code, build products, arrays and trial archives outside the Git checkout. Install this project's normal Python dependencies first.

The wrappers in [`benchmarks/author_drivers`](../../../../benchmarks/author_drivers/) are first-party build/I/O helpers. They do not vendor the authors' numerical code. The published author manifests record exact revisions, source archive/dependency hashes, commands, compiler/runtime, source hashes and measured bounds. Those manifests describe the measured machine; a rebuilt executable will generally have another SHA256, so generate and retain a fresh manifest for a new run rather than pretending it is the original binary.

Use an external staging layout:

```text
EXPERIMENT/
  project/                 # this checkout/copy
  authors/
    pfpl/source/           # exact pinned author archive
    sperr/source/          # exact pinned author archive
    sperr/cli11/           # pinned CLI11 dependency
    mixpiece/              # author source, Java/JNI dependencies and drivers
    bbsolver/              # source, bundled dependencies and replay binary
  methods.json
  codec-study/             # must be new/empty
  knots-study/             # must be new/empty
```

The [bbsolver staging instructions](../../../../benchmarks/author_drivers/bbsolver/README.md) and [Mix-Piece staging instructions](../../../../benchmarks/author_drivers/mixpiece/README.md) describe their exact fetch/build steps. For PFPL, copy the three C++ files from `benchmarks/author_drivers/pfpl/` beside `authors/pfpl/source`; for SPERR, stage CLI11 from the dependency revision recorded in its author manifest. Copy `benchmarks/author_drivers/build_pfpl_sperr.py` to `authors/` and run it once for `pfpl` and once for `sperr`. It uses a shared lock, one compiler job and the fixed build caps. It never installs or fetches dependencies. Do not run an unbounded `make -j` to reproduce the resource measurements.

Prepare the original nine clips following the [existing data recipe](../README.md#reproduce-the-cloth-study), using the same pinned dataset revision. The original native and MDZ/HRTC study reports supply the immutable complete-clip scale and raw-byte references for this incremental comparison. Keep those reports intact. Relocated input paths require a newly recorded manifest/reference pair with the same file content hashes; do not hand-edit the old evidence and call it the same run.

Each author manifest must contain `binary` (absolute path), `binary_sha256`, `author_commit`, `profiles` (ordered list) and `decoder_files_sha256` (absolute-path → SHA256 mapping for every extra decoder dependency). For Mix-Piece, include its transport JAR, Zstd JAR, JNI shared library and dependency sidecar. Compute SHA256 with streamed file reads. PFPL/SPERR have no extra per-codec decoder files; their mapping may be empty. Additional provenance fields are retained but do not replace these checks. The runner validates revisions/profile lists against the pinned adapter constants before any measurement.

Create `methods.json` with absolute paths to the newly verified author manifests:

```json
{
  "pfpl": {"author_manifest": "/absolute/EXPERIMENT/authors/pfpl/author_manifest.json"},
  "sperr": {"author_manifest": "/absolute/EXPERIMENT/authors/sperr/author_manifest.json"},
  "mixpiece": {"author_manifest": "/absolute/EXPERIMENT/authors/mixpiece/author_manifest.json"}
}
```

From `project/`, run the bounded whole-field study:

```bash
python -m benchmarks.round2_codecs \
  --data-manifest /absolute/cloth-data/manifest.json \
  --reference /absolute/original-mdz-hrtc-study/report.json \
  --methods /absolute/EXPERIMENT/methods.json \
  --output-dir /absolute/EXPERIMENT/codec-study
```

The command writes the source/configuration snapshot before trials, calibration choices and a two-attempt policy before evaluation, then a checkpointed `report.json`. It records all failures. A family is ineligible if none of its frozen profiles passes all three calibration cases. Only eligible families enter evaluation. No automatic retry with higher resources or different numerical settings is allowed.

The knot diagnostic uses the [predeclared original IDs/windows](protocol/knot-pilot.json), independent of motion scores. See `python -m benchmarks.round2_knots --help` for explicit recipe/author paths. It executes all seven native allocators and the one bbsolver profile at the three evaluation tolerances, plus the middle tolerance on calibration clips. It does not turn the eight sampled tracks into a fake mesh or extrapolate their bytes to the complete field.

The reports retain complete packet paths and SHA256 witnesses locally. Published evidence includes compact reports and manifests, not third-party arrays or compiler products. The generated study summary/figure reads the reports; it does not rerun encoders or change their results. New numerical changes require a new source snapshot and a new run directory.

## Rebuild the published report without source data

Install the existing `reports` extra, then use a fresh output directory:

```bash
python scripts/build_round2_report.py \
  --codec-study docs/demos/cloth/round2/evidence/codec-study.json.gz \
  --knot-study docs/demos/cloth/round2/evidence/knot-study.json.gz \
  --previous-summary docs/demos/cloth/morton-lattice/summary.json \
  --validation-supplement docs/demos/cloth/round2/evidence/validation-supplement.json.gz \
  --mixpiece-runtime-study docs/demos/cloth/round2/evidence/mixpiece-runtime-study.json.gz \
  --output-dir outputs/round2-report
```

This reads only saved JSON and renders figures under one CPU, 768 MiB address space and a 60-second CPU/wall ceiling. It never loads original trajectories or invokes an encoder. The optional runtime and endpoint-validation inputs remain separate sections rather than replacing the original outcomes.

The Mix-Piece allocator repeat is documented in the [runtime-only note](../../../../benchmarks/author_drivers/mixpiece/runtime-arena1.md). It freezes the same two profiles, heap settings, native dependencies and outer caps before repeating all six calibration and eighteen evaluation trials. Its one allocator environment change resolves the original memory-failing case while all previously passing byte/error results remain identical.

For the bbsolver endpoint correction, `benchmarks.round2_knots_validation` accepts a completed original study, a separately built/pinned replay manifest, and a new output directory. It repeats only completed endpoint-envelope rejections under identical authored fitting settings. The [published supplement](evidence/validation-supplement.json.gz) contains the narrow first-party patch, original-study hash and fresh full-sample audit; original timeouts and successes are retained.

The final [repository test record](evidence/final-tests.json.gz) and [test log](evidence/final-tests.log.gz) cover 452 tests (7 optional ZFP skips), under one CPU, 1.5 GiB address space and a 240-second CPU ceiling. [Independent witness verification](evidence/codec-independent-validation.json.gz) also checks every one of the 68 initially accepted author-codec archives against its complete byte count and SHA256, plus all measured source-ZIP members and decoder dependencies. No original coordinate arrays are read by that verification.
