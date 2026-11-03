# Round-two evidence

`codec-study.json.gz` contains the 15 calibration and up to 54 full-field evaluation trials; `knot-study.json.gz` contains the separately frozen allocation diagnostic. Failed and budget-exhausted attempts remain in their rows with no byte credit. The original, uncompressed reports are preserved in the external experiment directory. Use `gzip -dc FILE.json.gz` to inspect a published copy.

[`manifest.json`](manifest.json) records both the exact original-byte SHA256 and stored-file SHA256. Report-builder provenance hashes refer to the original report bytes. The two measured-source ZIPs contain first-party code used during measurement; they do not vendor author numerical implementations or trajectory arrays. Study reports retain the complete archive paths and SHA256 witnesses, while those archives remain outside Git.

The author folders preserve source/archive pins, build commands and limits, untouched-source checks, binary/decoder identities and small implementation-validation evidence. Mix-Piece's two `initial-*` logs are **pre-freeze infrastructure failures** (JVM mapping reservations and temporary JNI extraction), resolved under the same outer caps before measured calibration. They are separate from the scored trial failure count. PFPL's safe binary-I/O driver and Mix-Piece's exact-size Zstd metadata decode are transport adaptations; author numerical cores remain unchanged.

`coordination-limits.json.gz` records the knot coordinator's soft address-space reduction from 512 to 384 MiB before starting a second 384 MiB coordinator. The shared lock permits only one active worker/author pair. Together with the complementary 512/768 MiB active worker/child limits, this keeps the effective concurrent address-space allowances within 2 GiB. Individual-process RSS and CPU are unavailable for some killed/exceptional author trials; their enforced caps are not substituted for measurements.

When present, `mixpiece-runtime-study.json.gz` is a separate, predeclared repeat of all 6 calibration and 18 evaluation Mix-Piece trials with `MALLOC_ARENA_MAX=1`. Numerical settings, Java heap/reservations, author JARs and outer resource caps are unchanged. Its frozen plan/new launcher identity are included. It does not overwrite the initial study or its selector replay.

`validation-supplement.json.gz` preserves the later endpoint-envelope correction. One valid authored key range was initially rejected by our first-party I/O checks even though the author evaluator legally clamps the tails. The supplemental packet is freshly decoded/audited under the same numerical settings. Its original-study hash, narrow patch, new first-party replay identity and source snapshot are retained separately; initial outcomes and costs remain unchanged.

See [protocol](../protocol.md), [reproduction](../reproduce.md) and the [measured report](../README.md).
