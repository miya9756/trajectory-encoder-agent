| Dataset | Method | Complete MB | RMS (%D₀) | Verified E (s) | New cold D (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| GrowFields | **★ Current selector** | 0.139 | 0.2626 | 10.27 | 0.414 |
| GrowFields | PLAS + HEVC byte planes · v4 | 0.239 | 0.2824 | 4.77 | 0.362 |
| Cloth | **★ Current selector** | 3.351 | 0.0285 | 25.66 | 1.613 |
| Cloth | PLAS + HEVC byte planes · v4 | 4.758 | 0.0286 | 42.28 | 3.440 |
| DeformingThings4D | **★ Current selector** | 2.360 | 0.0281 | 19.94 | 0.739 |
| DeformingThings4D | PLAS + HEVC byte planes · v4 | 4.176 | 0.0277 | 35.53 | 2.805 |

Matched maximum-error ceilings: GrowFields 0.5 source units; cloth and DT4D 0.0005 × D₀. Each mesh row sums six complete fields; GrowFields is one complete bake. Actual RMS differs. MB is decimal complete archive storage. Verified E is a fresh one-run measurement including reconstruction and source acceptance. New cold D is one source-free decode call in a separate process, excluding interpreter startup and the subsequent original-source audit; it is not a historical replay median.
