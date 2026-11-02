# Academic baseline addendum: HPEZ with author code

[HTML report](report.html) · [Saved comparison data](summary.json) · [Full figure](comparison.svg) · [Original cloth study](../results/README.md)

The native workflow stores the six previously evaluated cloth clips in **5.182 MB**, versus **6.496 MB for HPEZ**, at maximum position error equal to 0.05% of each initial-frame bounding-box diagonal: **12.29× versus 9.80× compression**, or **20.2% fewer native bytes**. This is an additional baseline on already-seen cases, not a new unseen test set or a dynamic-mesh state-of-the-art claim.

| ε / bbox diagonal | Native MB | HPEZ MB | Native ratio | HPEZ ratio | Native fewer bytes |
|---|---|---|---|---|---|
| 0.01% | 8.299 | 10.196 | 7.67× | 6.24× | 18.6% |
| 0.05% | 5.182 | 6.496 | 12.29× | 9.80× | 20.2% |
| 0.10% | 4.039 | 5.241 | 15.76× | 12.15× | 22.9% |

![Storage, position error and normal quality](comparison.png)

**What ran.** [HPEZ / QoZ2](https://doi.org/10.1145/3639259) is a SIGMOD 2024 structured-array compressor using auto-tuned interpolation, including cubic splines. Its [unmodified author implementation](https://github.com/szcompressor/QoZ/tree/a506cb0b1599f810c6f56e75edfdc418f9fd226f) was pinned to `a506cb0b1599f810c6f56e75edfdc418f9fd226f` and run with full `-q 4 -T CR -M ABS`. Three layouts were compared on three separate calibration clips; summed complete bytes froze `planes-nt` (three C-order vertex-by-time scalar planes) before all 18 evaluation trials. All 27 calibration/evaluation trials passed fresh float32 vertex audits. All original vertices, 240 frame times and triangle faces remain present.

**Fairness limits.** HPEZ uses one frozen configuration over whole-field arrays. Native results choose a complete archive per case from ten policies; point policies use 128-track batches, while mesh-graph uses whole-field context. This compares measured workflows, not equal search effort. HPEZ bounds each coordinate by `nextafter(ε/√3, 0)`: an inscribed error cube is conservative relative to a Euclidean ball. Both sides meet the same maximum Euclidean position budget, but RMS errors and normals differ. Complete bytes count streams, headers, exact timestamps and static topology; unrelated NPZ attributes are excluded on both sides.

**Negative cases matter.** HPEZ wins **Collision 204 at all three budgets**. The native workflow wins the other 15 settings. At the middle budget a post-hoc per-case minimum would total **5.053 MB (12.60×)** before routing/package overhead; this is a theoretical lower envelope, **not an implemented combined selector**. The HTML table retains maximum/RMS errors, normal p95, flips and degeneracies. Position tolerance does not certify normals, collisions or contact.

**Resources and timing.** HPEZ trials used one CPU and a concurrent address-space budget of 512 MiB parent + 512 MiB worker + 1 GiB author process = 2 GiB. Each trial has a 90-second wall deadline, hence at most 90 CPU seconds on one core. The study took 42.48 seconds and retained 33.24 MB of archives, under 1,800 seconds/256 MiB. The largest observed **individual-process** RSS was 163.8 MiB; concurrent RSS was not summed. Compilation peaked near 1,040 MiB. Historical native timings and the new run have different warm-up/load conditions, including overlapping TVMC component work, so no controlled steady-state speedup is claimed.

**TVMC attempt.** [TVMC (MMSys 2025)](https://doi.org/10.1145/3712676.3714440), pinned to `9f4c3f3e2058`, remained dependency-blocked under a fixed 32 MiB fetch cap: the standard .NET SDK and Open3D wheel alone are 218.5 MB and 399.7 MB. This is not an algorithm failure; CPU paths exist and open cloth is not categorically excluded. A reference-center MDS component passed in 39.4 seconds/245.7 MiB, but it produced no complete codec result. The released evaluator also uses original uncompressed displacement/reference geometry for ordering. A fair future DRC-only comparison requires recovering or transmitting those mappings and decoding in isolation.

**Reproduction and evidence.** [HPEZ measurements](evidence/hpez.json), [immutable native measurements](evidence/native.json), [author provenance](evidence/author.json), and [TVMC audit](evidence/tvmc.json) are exact saved inputs; [build provenance](build-provenance.json) fingerprints the generated report artifacts. The [measured source snapshot](measured-source.zip) preserves the HPEZ harness and project code; author implementation is separately pinned. The builder reads only JSON, performs no encoding and opens no source arrays. Rebuild with `python scripts/build_academic_baseline_report.py --help`; pass these four evidence files and a fresh output directory. Author source, binaries, raw fixtures and large native archives stay outside Git.

HPEZ acknowledgment: “This product includes software produced by UChicago Argonne, LLC under Contract No. DE-AC02-06CH11357 with the Department of Energy.”
