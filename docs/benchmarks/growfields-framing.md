# What occupies the GrowFields archives?

The fresh matched study retains all 236,045 observed positions, 2,981 tracks, 97 original timestamps, births, visibility, row IDs and organ labels at the original maximum error of 0.5 source units. The native temporal candidate occupies **152,992 B**; the HRTC author reference occupies **141,180 B**, an 11,812 B gap. These are native archives; the existing browser bundle is a separate format and objective.

The [stdlib framing analyzer](../../scripts/analyze_growfields_framing.py) verifies the retained first accepted archive's SHA-256 against the report and repetition zero, checks numerical-container CRCs and descriptors, and sums saved byte ranges. It reads no original arrays, decompresses no payloads, and invokes no coordinate encoder or decoder. Its JSON retains report, protocol, numerical source snapshot, analyzer and archive identities, plus all repetition sizes/hashes. Four small contract tests cover CRC/descriptor validation and variable successful repeats.

| Measured component | Temporal native candidate | HRTC author reference |
| --- | ---: | ---: |
| Compressed native packet payloads / complete author-native streams | 120,744 B | 132,537 B |
| Native packet JSON headers and binary prefixes | 24,952 B | Included in author streams above |
| Native stream header and packet lengths | 277 B | Included in author streams above |
| Exact identity sidepacket | 6,678 B | 7,134 B |
| Outer framing | 341 B | 1,509 B |
| **Complete archive** | **152,992 B** | **141,180 B** |

The exact gap decomposes into **−11,793 B** for the first row, **+24,061 B** for framing outside those streams, and **−456 B** for the identity sidepacket. Native packet headers alone occupy 16.31% of its complete archive. This is a component accounting result, not a measured smaller redesign: a compact schema still needs descriptors, quantization, origins, shape, clock, visibility and identities.

These partitions are format-specific. HRTC's native streams include its own internal headers, while native temporal stores some required quantization state in JSON. The first row alone is not an algorithm ranking; complete archives remain the comparison unit. The subsequent [lossless framing experiment](matched-three-dataset/README.md#lossless-framing-follow-up) tests one common envelope on all thirteen accepted archives, separately from fitting and whole-encoder timings.

The temporal headers describe 9,328 polynomial segments and **27,905 stored control positions**, versus 236,045 observed input positions. These are serialized control triples, not distinct knots or a globally optimal allocation. The complete temporal archive is 46.55% smaller than the matched native delta candidate (286,215 B). HRTC still wins complete size, with actual RMS errors of 0.2494 versus temporal's 0.2668; both satisfy the common maximum-error ceiling.

Context differs. Native methods use 24 packets, at most 128 original tracks per packet. Author streams use three exact visibility groups: 2,048 tracks over frames `[0,97)`, 421 over `[24,97)`, and 512 over `[84,97)`. Temporal polynomial fitting remains per trajectory. Larger groups affect framing and entropy/layout context; three author groups do not imply a shared spatial motion predictor. Repeated native clocks occupy 18,624 raw bytes before compression; headers alone do not reveal their compressed contribution because each packet's arrays share one Zstd payload.

The grouped-motion variant illustrates another opportunity. It stores the same declared segment/control counts as temporal. Its compressed packet payload is 2,883 B smaller, but its packet headers are 20,962 B larger, leaving the complete archive 18,079 B larger. Of those headers, **18,455 B** serialize the encoder's `grouping` diagnostics; the current grouped decoder reconstructs from the stored permutation and polynomial representation. This motivates separating search diagnostics from decoder state in a future version. It does not constitute a new encoded result or remove the need for a full source audit after a format change.

The next controlled study can compare compact/shared headers, a separate diagnostics record and larger bounded entropy contexts. Keep a fixed-control packing ablation separate from refitting with another batch width, and test common outer/header compression for **both** native and author transports. Preserve coverage, the absolute error ceiling, CPU/RAM caps and existing evidence; use a new frozen protocol and archive identities. The current measured transport is unchanged.

Reproduce the metadata audit from the saved study:

```bash
python scripts/analyze_growfields_framing.py \
  --study-dir /path/to/studies/growfields --output growfields-framing.json
python scripts/analyze_growfields_framing.py \
  --study-dir /path/to/studies/growfields --output growfields-framing.json --check
```

The CLI has a one-CPU, 128 MiB address-space, 10 CPU-second cap, bounded headers/files and a 64 MiB cumulative archive-input cap. It creates a new output by default; `--check` deterministically verifies an existing result. Saved bytes refer to the first accepted packet. GrowFields MDZ's successful repetitions were 147,453 / 147,453 / 148,781 B, so its variability remains visible rather than being called deterministic. All other methods in this study had stable packet bytes/hashes across the three repetitions.

[Codec extension boundaries](../guides/extending-codecs.md) · [Author driver pins, licenses and citations](../../benchmarks/reference_drivers/README.md)
