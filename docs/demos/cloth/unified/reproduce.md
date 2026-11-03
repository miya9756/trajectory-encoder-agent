# Reproduce the unified benchmark

The [report](README.md) compares complete archives, verified encoding latency and isolated decoding. It uses the same already-seen six evaluation clips as the previous studies, with all original vertices and all 240 frames. The three calibration clips establish prior frozen choices; this run does not retune them. Error ceilings remain `epsilon = r × D0`, `r ∈ {0.0001, 0.0005, 0.001}`, with the complete initial-frame box diagonal and original world-coordinate units.

## Inputs and optional references

Prepare and verify the pinned data using the [cloth preparation workflow](../README.md#reproduce-the-cloth-study). The original manifest SHA-256 is `88d6690402d4a60cf01ed68c29427617b7d1eeee1d3a5bbd85090ff4d7bc8782`. Keep arrays and compressed witnesses outside the checkout.

Build the pinned MDZ/HRTC [reference drivers](../../../../benchmarks/reference_drivers/README.md) and PFPL/SPERR/Mix-Piece [author adapters](../round2/reproduce.md). Mix-Piece uses the separately recorded `MALLOC_ARENA_MAX=1` launcher; its original numerical engine and Java heap remain unchanged. The benchmark does not replace an author's numerical core with an approximation. The selected profiles are MDZ `adp-full`, HRTC `qp25`, PFPL `abs-serial`, SPERR `planes-tn`, and Mix-Piece `flat-nt`. First-party model/ordering choices are lattice, Morton and their joint composition. Native temporal alternatives share greedy-mixed fitting, 128-track packets and all settings except lossless packing.

`--methods` supplies a JSON configuration with the exact author executables, commits and decoder dependencies, plus hashes of the earlier calibration evidence. Its structure is:

```json
{
  "authors": {
    "mdz": {
      "binary": "/absolute/path/to/mdz_transport",
      "author_commit": "the-pinned-author-commit",
      "decoder_files_sha256": {
        "/absolute/path/to/mdz_transport": "sha256"
      }
    }
  },
  "calibration_evidence_sha256": {
    "/absolute/path/to/frozen-calibration.json": "sha256"
  }
}
```

Supply corresponding entries for `hrtc`, `pfpl`, `sperr` and `mixpiece`. For launchers, pin the underlying binary/JARs and scripts as well as the executable entry point. The frozen protocol records every decoder dependency used. Relocating files requires a new local configuration and provenance; it does not change the source/data/decoder bytes. Do not substitute a rebuilt binary for an archived SHA identity and describe it as the original measured executable.

## Run the bounded study

Use a new output directory:

```bash
python -m benchmarks.unified \
  --data-manifest /path/to/cloth-data/manifest.json \
  --methods /path/to/pinned-methods.json \
  --output-dir /new/unified-study
```

The static plan contains 12 methods × 6 clips × 3 error bounds = 216 method/clip/bound cases. Each accepted case has three timed verified encodes and three timed decodes. The harness runs jobs serially under the shared heavy-job lock, pins one CPU and one numerical-library thread, and installs process limits before numerical imports. The frozen protocol contains the exact worker/author/coordinator address-space caps, numerical workspace, per-process CPU/wall limits, cumulative deadline and disk reserve. A limit hit remains a failure; the harness does not increase limits to rescue a method.

The methods include a **live four-way MDZ portfolio**. It runs direct, lattice, Morton and Morton–lattice branches during every selection call. It receives no precomputed native witness. The externally measured latency charges all attempted branches and their validations. Its returned winner's internal `encode_seconds` is diagnostic and is never treated as total selection time.

`--methods-include` and `--case-limit` are available for bounded diagnostic checks. They mark the protocol as a diagnostic subset. The final report builder refuses to present such a subset as the complete unified benchmark. An interrupted study receives an incomplete status; use fresh output paths for a new run and retain the original evidence.

If the report lists separately bounded execution segments, read them as separate runs. A metadata-only continuation can execute pending phases/cases with the same frozen numerical source, data, methods, bounds and per-phase caps. It does not retry completed failures. The combined report preserves both original segment reports, records their summed elapsed time and all attempted-process costs, and is not described as one 45-minute run. The continuation/assembly driver sources and hashes are preserved with the phase records.

For an original run stopped solely by its global coordinator deadline, the preserved [continuation driver](../../../../scripts/continue_unified.py) can finish unmerged cases:

```bash
python scripts/continue_unified.py \
  --project /path/to/the/frozen/project \
  --original /path/to/incomplete-unified-study \
  --output-dir /new/unified-continuation \
  --combined-dir /new/unified-combined
```

The driver requires the exact original numerical source, prepared-input hashes, author dependencies, hardware/runtime, CPU affinity and thread environment. It preserves completed successes and failures, reuses only normally exited accepted orphan phases, and records interrupted attempts with unknown final costs where necessary. Render the new combined directory with the report command below. The recorded study used this path for its final three cases; both execution segments retain their own protocols and deadlines.

## Timing boundaries

Encoder workers load the complete source outside timers and invoke the same tiny native-runtime warmup in a dedicated helper process. This is benchmark preconditioning, not a production requirement for author codecs. Separating the helper also avoids loading the native Numba threading runtime into author-only workers. Earlier harness shutdown diagnostics are preserved separately; their measurements are not substituted into the final frozen study. A verified-encoding timer starts before the public encoder call, includes all fitting/search/packing/internal verification, then encloses a common fresh decode and independent original-source audit. The timer ends only after that common acceptance check. Accepted-output latency describes the public APIs being used; it is not the raw authored compression kernel's time.

The decoder runs in a separate worker, using a complete archive already resident in memory. It performs one untimed full decode and then three timed full decodes. No original source array is loaded before those timers finish. Output consistency checks and the original-source audit occur outside decoder timers. Decoder timing includes the complete archive decoder, including author subprocess startup when the decoder API requires it, but excludes interpreter/import setup, archive file input and final source audit. Reported values describe warmed complete reconstruction; they do not establish cold-start or random-access playback latency. Peak individual-process RSS covers complete benchmark phases, including the artificial helper where it runs; it is not an isolated codec-memory ranking.

These are desktop CPU native-archive measurements. Optional author decoders require their pinned external executable/JAR/runtime identities. Installed decoder software is outside per-archive byte totals. Browser-portable bundles, transfer bytes, WebGL frame rate and stored-spline playback use different transport/runtime paths and require separate measurements.

The first encoding repetition supplies the retained representative packet and measured distortion. Later repetitions cannot replace it with a smaller packet. Valid nondeterministic output is recorded through repeated sizes/hashes and does not become a codec failure solely because padding or bytes differ. Every accepted encoding repetition must pass its own original-source audit.

For every pooled method/bound point, the report sums **per-clip median** times. Its brackets sum the six per-clip minima and maxima. This observed envelope is not a confidence interval. RMS is weighted by original vertex–frame counts after per-clip normalization by `D0`; maximum error is the largest measured `max_error/epsilon`. Complete pooled bytes and throughput are unavailable if any required clip fails or is missing.

## Render saved evidence

After the numerical run has finished, install the report extra and render metadata only:

```bash
python -m pip install -e '.[reports]'

python scripts/build_unified_report.py \
  --study-dir /path/to/unified-study \
  --output-dir outputs/unified
```

This command loads no trajectory arrays, reruns no codec, and makes no network calls. Run it serially under the usual one-CPU/memory limits; do not compete with a running timing study. It recomputes pooled values from raw repetitions, checks the separate frozen protocol and measured-source ZIP, preserves compressed raw evidence and emits Markdown, JSON, PNG/SVG and a self-contained HTML companion. Historical reports and archives remain untouched.

The evidence includes every supervised phase request/result/row/progress record and process/warmup log, including failed or unmerged attempts. `phase-records.zip` excludes native archives, numerical scratch and JIT caches. `configuration.zip` contains the exact method configuration and prior calibration selections, with portable hash-named copies and an inventory. Decoder dependencies retain hashes in the protocol; binaries and source trajectories are not embedded. Aggregate metadata input is capped at 64 MiB, individual phase records/logs at 16 MiB, and the phase inventory at 10,000 files.

To rebuild from the bundled evidence on another machine, first materialize its metadata into a fresh directory. No original absolute data/decoder paths are needed for rendering:

```bash
mkdir /new/unified-metadata
gzip -dc docs/demos/cloth/unified/evidence/report.json.gz > /new/unified-metadata/report.json
gzip -dc docs/demos/cloth/unified/evidence/protocol.json.gz > /new/unified-metadata/protocol.json
python -m zipfile -e docs/demos/cloth/unified/evidence/phase-records.zip /new/unified-metadata
python -m zipfile -e docs/demos/cloth/unified/evidence/configuration.zip /new/unified-metadata
cp docs/demos/cloth/unified/evidence/measured-source.zip /new/unified-metadata/
python scripts/build_unified_report.py \
  --study-dir /new/unified-metadata --output-dir outputs/unified-rebuilt
```

The renderer validates exact original-clock/identity flags and `N × T` sample coverage for every encoding audit, all three source-free decoder digests against the warmup/source-validated witness, canonical protocol identity and complete planned case counts. It cross-checks merged timings against raw worker results and normally exited supervisor records before accepting them.

The finite-oracle table is a descriptive per-case storage envelope. Its winning candidate times are not substituted for the time required to discover those winners. The full selector call is measured separately.
