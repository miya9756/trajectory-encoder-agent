# Attribution

Kai Zhao, Sheng Di, Danny Perez, Xin Liang, Zizhong Chen, and Franck Cappello. MDZ: An Efficient Error-bounded Lossy Compressor for Molecular Dynamics. ICDE 2022, pp. 27–40. DOI: [10.1109/ICDE53745.2022.00007](https://doi.org/10.1109/ICDE53745.2022.00007). The MDZ numerical engine is unchanged; the self-contained transport and domain-predictor/permutation compositions are our adaptations, not the unmodified MDZ CLI, its official archive format, or new MDZ contributions. MT means Multilevel Time-Based compression. See [attribution.md](attribution.md), [references.bib](references.bib), [pipeline usage](usage.md), and the [previous detailed attribution](../mdz-hybrids/attribution.md).

The new combined family has one predeclared profile, morton-lattice: a spatial Morton permutation plus the existing fitted lattice predictor and authored MDZ residual engine. It was fixed before these new calibration/evaluation trials; no evaluation profile search is performed. Three calibration clips test eligibility, followed by six clips at three bounds. The earlier lattice and Morton families retain the profiles chosen on their earlier calibration. A lattice field predictor is distinct from MDZ's scalar coordinate levels; all of MDZ's authored adaptive prediction, quantization and entropy coding remain credited to MDZ.

The existing MDZ discussion distinguishes authored VQ/VQT/MT/ADP, our stream transport, fitted predictors, persistent vertex permutations, and established low-rank framework ingredients. These reports make no first automatic-compressor or first agentic-framework claim.

SZ3 acknowledgment: "This product includes software produced by UChicago Argonne, LLC under Contract No. DE-AC02-06CH11357 with the Department of Energy."
