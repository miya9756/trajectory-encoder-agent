# 8-bit PLAS + HEVC revisited

**The final expanded RMS-only hull contains ten new native8 settings: none on GrowFields, five on cloth and five on DeformingThings4D.** They remain after adding the selector's coarser operating points. All ten exceed the earlier strict maximum-error ceilings. An older accepted native12 endpoint may still contribute on GrowFields; “none” here refers specifically to the new native8 settings.

![Measured native8 tradeoffs and the final combined envelope.](native8-rd.png)

| Dataset | Native8 settings on final hull | RMS range (% D0) | Rate reduction against interpolated reference envelope |
| --- | ---: | ---: | ---: |
| GrowFields | 0 | — | — |
| Cloth | 5 | 0.467–3.450 | 11.6–34.0% |
| DeformingThings4D | 5 | 0.329–2.115 | 3.6–21.0% |

These reductions compare measured native8 rates with the previous accepted methods plus coarse-selector **MSE envelope at the same normalized MSE**. The envelope interpolates ideal statistical mixtures; no equal-RMS selector archive was produced at each native8 point. Membership on the final hull additionally compares native8 settings with one another.

## Matched fields and complete storage

The study uses the same thirteen development-known fields: one complete GrowFields bake, six cloth fields and six DeformingThings4D fields. Native8 tests two layouts—three gray coordinate streams or one RGB/gbrp stream—at true lossless video and CRF 0, 8, 16, 24 and 32. All 156 cases pass their explicit exploration contract, producing 36 complete dataset/settings. A separate 104-case selector extension adds 24 aggregate points at epsilon/D0 = 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2 and 0.5.

Every point retains all observations, clocks, identities, visibility, labels and applicable topology. Complete size includes anchors, ranges, row maps and every decoder side packet. RMS normalizes each field by its initial-frame bounding-box diagonal D0 and weights its squared error by observed XYZ count; maximum error reports the worst normalized field maximum. Aggregation requires every field; a passing subset cannot win.

Native8 uses the existing first-observed anchors, field-wide residual ranges and PLAS anchor descriptors. It rounds whole coordinate samples into 0–255 before video encoding. Lossless video preserves those quantized samples; it does not remove geometry-quantization loss. CRF 0 is a separate lossy setting. Native8 requires a CTU16 compatibility profile after a wrapped synthetic test exposed nominal-lossless CTU32 mismatches; the old native12 profile remains CTU32. This therefore changes precision and compatibility settings together, rather than isolating bit depth alone.

## Quality policy matters

The old maximum-error ceilings are 2 source units on GrowFields and 0.001 D0 on each mesh field. Two new GrowFields settings meet its old ceiling, but neither survives the expanded hull. None of the new mesh settings meets the old mesh ceiling.

The ten hull survivors have maximum errors of **8.54–220.50% D0 on cloth** and **7.04–46.17% D0 on DeformingThings4D**. Their lower RMS rates are useful evidence for a lossy operating range, but do not establish better worst-error control. Some cloth outliers exceed the initial object diagonal. Rendered quality was not evaluated.

The exploratory native8 ceiling is the predeclared source-only formula `8 * sqrt(3) * (P + 1)`, with P the largest absolute visible source coordinate. It lets complete outputs be retained while old-cap compatibility is checked separately. Coarse-selector candidates instead satisfy their own requested per-field maximum-error ceilings. Thus the RMS comparison does not match the two methods' maximum errors.

## Final hull and selector transport

The gray dashed envelope contains 138 retained points and three accepted native12 lossless-video controls. Teal dash-dot shows the selector's old and coarse points. Dark-blue solid shows the final combined envelope of those 141 references, 24 coarse-selector points and 36 native8 points. Dark open rings identify the ten new native8 hull settings. Rejected native12 diagnostic settings do not enter this accepted hull.

The coarse experiment retains the numerical selector. A counted topology-dtype envelope restores cloth's original signed index dtype around unchanged MDZ bytes; canonical unsigned-32 packets pass through unchanged. The worker chooses its smallest audited inner packet before adding this transport. Final bytes and time include the envelope, but candidates were not reranked after wrapping, so small framing differences could change a near tie. This is a measured selector recipe, not a claim of optimal final wrapped bytes.

## Execution and evidence

Main native8 execution takes 1,122.85 seconds; the separate CPU-only coarse cohort takes 481.30 seconds. All 47 pinned input files remain unchanged. Every result receives fresh source-free reconstruction and full-source auditing. Failed/interrupted predecessors remain preserved and excluded.

Both studies use one CPU/thread and 256 MiB declared workspace. Native8 workers have 768 MiB soft/8 GiB hard **host address-space** limits; their serial CUDA helper has a separate 8 GiB host limit and a 512 MiB PyTorch **device allocator** cap excluding context/driver allocations. FFmpeg children have a 768 MiB cap. Coarse workers have 2 GiB soft/hard host limits and make no GPU calls. Peak individual RSS is 1,141.06 MiB for native8, including its external helper, and 404.25 MiB for coarse selection; neither is an aggregate memory peak.

[HTML report](index.html) · [All native8 points](points.csv) · [Coarse selector points](coarse-points.csv) · [Final frontier and witnesses](frontier-with-coarse.json)

This is an empirical extension of the compression cookbook. It supports keeping native8 HEVC as an optional RMS-oriented component, while retaining strict maximum-error methods for requests that require those guarantees. It does not establish a new compression principle or universal SOTA result.
