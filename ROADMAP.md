# Roadmap and development record

This file records how the Trajectory Encoder Agent reached its present form: the order of the experiments, what each measured, what was tried and dropped, and the conversations that changed the direction of the work. The paper ([paper/trajectory-encoder-agent.pdf](paper/trajectory-encoder-agent.pdf)) describes the method as shipped; this file records how it got there.

## Reading this file

- Dates are commit dates (UTC+1), all in 2026. Commit ids are short hashes on `master` unless a branch is named.
- The public repository starts from one snapshot of this history, taken after `1384923`. The commit ids cited here and in the evidence refer to the development history, which is not public.
- *The study* is the comparison on thirteen fields: one GrowFields point field with births, six cloth meshes and six DeformingThings4D (DT4D) meshes, each at thirteen tolerances (169 selections).
- Rates are bits per observed position (b/p); raw float32 positions cost 96. The *middle tolerance* is `0.0005 x` the diagonal of the first frame's bounding box (0.5 source units for GrowFields).
- Every number is copied from a commit message, a frozen plan, the paper and README as of commit `db4c653`, or a file under `paper/data` or `docs/`. Items marked *session record* come from the log of the working sessions and have no file in the repository.
- A field counts as new only the first time an encoder reads it. Each round says which fields it was developed on.
- The codec modules were extracted from an earlier project; `SOURCE_PROVENANCE.json` records the base commit and the file hashes.

## Rounds at a glance

| ID | Date | Commits | Round | Outcome |
| --- | --- | --- | --- | --- |
| A1 | 2 Nov | `ce5a619`, `16468b4` | Native temporal and spatial codecs, pilot selection, GrowFields bake | First bounded selector and browser playback |
| A2 | 2 Nov | `72dd0fe` | Native mesh codecs and the cloth study | Full-field mesh selector; 180 evaluation trials passed |
| A3 | 2-3 Nov | `c77fd44`, `f5c1f69`, `0b47702` | Author encoders: HPEZ, MDZ, HRTC, PFPL, SPERR, Mix-Piece | MDZ compositions become the strongest mesh candidates |
| A4 | 3 Nov | `15760c1` | Bit-plane layout of the native integers | Native temporal bytes fall 18.80% at the middle bound |
| A5 | 3-5 Nov | `429e4e4`, `f0e70e7` | Cost of the mesh selection | 47.72 s to 21.14 s; dominated work skipped |
| A6 | 4 Nov | `dd202f1` | Indexed mesh sequences; six complete DT4D animations | 270 cases passed |
| A7 | 5 Nov | `6d25ce8`, `e0bec15`, `09293d9` | Matched three-dataset benchmark; common archive decoding | 470 cases passed |
| A8 | 3-5 Nov | `0b47702`, `c8d3a06`, `c3cf232` | Optimal breakpoints: dynamic programming, SplineOP, linear programming | Negative: a few percent on small windows, nothing on complete fields |
| A9 | 9 Nov | `ddad735` | Complete rate-distortion curves on three datasets | 353 new cases, 250 aggregates |
| A10 | 9 Nov | `ca6d341` | Shared temporal breakpoints | Negative: missed its stated target |
| A11 | 9 Nov | `0a73957` | Observed-field selector with births, retirement and gaps | Ten-member point-field selector |
| A12 | 10-11 Nov | `178637c`, `c0b20b9` | PLAS grid with HEVC video | Negative under a hard bound: all 65 lossy cases fail |
| A13 | 11 Nov | `0a02137` | First unified study | 1,021 cases, 201 points |
| B1 | 12 Nov | `826905c` to `ef5a432` | Consolidation; removal of the breakpoint pilot family | Behaviour unchanged |
| B2 | 12 Nov | `30e782c`, `678c5a1` | One fresh study driver | Reproduces all 201 points byte for byte |
| B3 | 12-13 Nov | `ffc942d` to `d7e1ba1`, `3344a33` | Structural refactor in five stages | One record, catalogue, adapter, loop, parser, command |
| B4 | 13 Nov | `4cc36dd`, `7611d11`, `df2f3e1` | Paper draft and a timing rerun | Sizes of the rerun match all 201 points |
| C1 | 13 Nov | `f3e1fa2`, `34ee06f` | Learned components: network base, online enhancer | Negative; by-product: the linear base |
| C2 | 13 Nov | `b255e67`, `d59feed` | Integer linear base as fifth mesh member | DT4D 7.46 to 3.41 b/p |
| C3 | 14 Nov | `ac31885` | Held-out test of the linear base | 16 new characters 8.49 to 4.06 b/p |
| C4 | 14 Nov | `1a8f45a`, `0e90d31` (branch), `b50cd7e` | Shared stages of the native tile encoders; per-tile mix | Byte-neutral refactor; mix is negative |
| C5 | 14 Nov | none | Real data: captured people, one Gaussian scene, tracked centres | Exposed a workspace failure on large point fields |
| C6 | 15 Nov | `049da96` | Tiling of point fields above the limits | Whole Gaussian scene encodes, 15 tiles |
| C7 | 15 Nov | `66f2798`, `dc90e83` | Fitted integer rig as sixth mesh member | Held-out characters 4.06 to 3.43 b/p |
| C8 | 15 Nov | `b943921`, `0fbd253`, `55dfd8c` | First repetition of the study, six mesh members | 169 and 120 cases passed |
| C9 | 15 Nov | `f947414`, `3651adb` | Bases in the point-field selector; second repetition | GrowFields 4.71 to 2.73 b/p |
| C10 | 15 Nov | `246094f` | Three further sources under a frozen plan | 456 cells passed; fluids do not gain |
| C11 | 15 Nov | none | Where the bytes go: a diagnostic | Characters: model and triangles, not residual |
| C12 | 15 Nov | `9f91189`, `437a566` | Compact triangle packet; stage axes in the catalogue | Triangles 16-22 bits; space around six members is flat |
| C13 | 16 Nov | `2f36f3e` | Compact identities; tiled meshes | Classic meshes 5.40 to 3.89 b/p sent whole |
| C14 | 16 Nov | `61ad308` to `63600af` | Sparse corrections as a second residual stage | No MDZ pipeline wins any of 140 selections |
| C15 | 16 Nov | `a2e919d`, `e8b254c` | Self-contained defaults; third repetition | Cloth 4.99 to 4.11, DT4D 2.90 to 1.87 b/p |
| C16 | 16 Nov | `765cd6c` | Profile `fast`: one path, no choice | About an eighth of the selection time |
| C17 | 16 Nov | `1fab40f`, `873acd2` | Rank of the linear base computed from its spectrum; fourth repetition | Cloth 4.11 to 3.40; fluids 7.26 to 5.17 b/p |
| C18 | 17 Nov | `45e0b54` | Exact speed-ups | Encoding 24% less, decoding 54% less, same bytes |
| C19 | 17 Nov | `db4c653` | Rig-or-not from estimates; cheaply fitted rig; two mesh rows | Estimates dropped; on 17 unread sequences 0.5% larger, 3.2 times faster |
| C20 | 17 Nov | `8cc5457` | Fifth repetition of the study; the paper becomes a report on the shipped method; this file | 169 selections in 1,372 core-seconds; history moved here |
| C21 | 17 Nov | `e56403d` | One viewer for every archive; data notice; dead references removed | The player opens meshes, fields with births and tiled fields through the registry |
| C22 | 17 Nov | `d0b3c20` | The GrowFields and mesh demo pages retired | One viewer, one decoder; no third-party geometry in the repository |
| C23 | 17 Nov | `35e3843` | Seven archives of CC BY data under `archives/`, with Git LFS | Six cloth meshes and the GrowFields field at the tightest tolerance, 4.6 MB |
| C24 | 17 Nov | `2c5d0ed` | The program runs on macOS and Windows | Same archives; missing operating-system limits are reported and recorded |
| D1 | 11 Dec | `15d810c` | 4EVER scenes as the sixth scope, `primitives` | The 4EVER compressor's bytes, audited per attribute on every primitive |
| D2 | 11 Dec | `1384923` | Bounds on appearance and on centres | The appearance bound dropped; an optional bound on the centres, a few percent |
| D3 | 11 Dec | `1384923` | The working-memory estimate recalibrated | Same archives; peaks below the estimate on four scenes |
| D4 | 12 Dec | after `1384923` | The public release prepared | Apache-2.0, a public snapshot, the archives on Hugging Face; directory publication works on macOS and Windows |

## Selector lists over time

Each row is a list that the study was run with. Rates are the study totals at the middle tolerance.

| List | Commit | Mesh selector | Point-field selector | GrowFields | Cloth | DT4D | Distinct winners | Core-seconds, 169 selections | Record |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| First study | `0a02137` | four: MDZ, Morton, lattice, both | ten (`balanced`) | 4.71 | 5.09 | 7.46 | - | - | `docs/benchmarks/unified-current/points.csv` |
| First repetition | `b943921` | six: adds linear base, rig under it, both closed by MDZ | ten | 4.71 | 4.99 | 2.90 | 8 | 2,198 | `paper/data/selector6_*.csv`, `bases_points.csv` |
| Second repetition | `3651adb` | six | twelve (`with-bases`) | 2.73 | 4.99 | 2.90 | 8 by the paper's count (9 labels in the record) | 2,247 | `paper/data/selector12_*.csv` |
| Third repetition | `a2e919d` | six sparse pipelines, ranks 16, 32, 64 | seven sparse and native rows | 1.32 | 4.11 | 1.87 | 7 | 4,968 | `paper/data/selector_sparse_*.csv`, `sparse_points.csv` |
| Fourth repetition | `1fab40f` | four, linear base at its computed rank | four | 1.29 | 3.40 | 1.87 | 3 | 4,152 | `paper/data/selector_spectrum_*.csv`, `spectrum_points.csv` |
| Fifth repetition | `db4c653` | two: `basis+sparse`, `rig32+basis64+sparse`, rig bones fitted on every fourth vertex | four | 1.29 | 3.40 | 1.87 | 3 | 1,372 | `paper/data/selector_quick_*.csv`, `quick_alone_points.csv` |

Core-seconds are the sums of the verified encoding times in each case file. Between the first study and the first repetition, a five-member mesh selector (the four plus the linear base) existed only in sweeps: 4.99 b/p on cloth and 3.41 on DT4D (`paper/data/basis_sweep.csv`). In the fourth repetition `basis+sparse` wins 148 selections, `rig32+basis64+sparse` 18 and `morton+basis+sparse` 3.

## Phase A: the original implementation and the first study (2 to 11 November)

Commits from 3 to 11 November carry a Codex co-author line. The narrative reports of this phase were retired; they are preserved by path and hash in `docs/history/narrative-snapshot.zip`, and the raw evidence stays under `docs/`, indexed by `docs/evidence.md`.

### A1. Native codecs and the GrowFields bake (2 November; `ce5a619`, `16468b4`)
- Question: can a bounded tool choose among native temporal and spatial encoders and audit every original sample?
- Result: selection on a pilot of tracks, temporal and spatial compression, and browser-side spline decoding. All 236,045 visible GrowFields samples were verified against the packaged browser decoder.
- Evidence: `docs/trajectory-benchmark`, `docs/spatiotemporal-benchmark`, `docs/trajectory-grouped-benchmark`, `docs/demos/growfields/report.json`.

### A2. Native mesh codecs and the cloth study (2 November; `72dd0fe`)
- Question: do control-field and mesh-graph codecs compress fixed-topology meshes under a complete-packet account?
- Result: a full-field mesh selector, frozen on three calibration clips and evaluated on six; 180 evaluation trials passed.
- Evidence: `docs/demos/cloth/results`, `docs/demos/cloth/benchmark`.

### A3. Author encoders (2 to 3 November; `c77fd44`, `f5c1f69`, `0b47702`)
- Question: how do published encoders compare on the same cases, bounds and accounting?
- Measured: HPEZ (27 trials passed), MDZ and HRTC on the frozen cloth cases, then PFPL, SPERR, Mix-Piece and bbsolver. A reproduction of TVMC stopped at dependency failures and produced no codec result.
- Result: MDZ led on meshes. Shared predictors and a Morton order were composed with MDZ; these compositions are the origin of the four-member mesh selector. The HPEZ and Draco adapters were removed later (`678c5a1`).
- Evidence: `docs/demos/cloth/academic-baselines`, `mdz-hybrids`, `morton-lattice`, `trajectory-baselines`, `round2`.

### A4. Bit-plane layout (3 November; `15760c1`)
- Question: does the layout of the stored integers matter to the entropy coder?
- Result: 240 predeclared trials. At the middle bound native temporal bytes fell 18.80% and the SPERR composition 11.12%; the allocation pilot gained 0.92%. The paper later states the same finding: the layout mattered more than the choice of breakpoints.
- Evidence: `docs/demos/cloth/components`.

### A5. Cost of the mesh selection (3 and 5 November; `429e4e4`, `f0e70e7`)
- Question: can selection cost less without changing any packet?
- Result: verified selector encoding went from 47.72 s to 21.14 s at the middle bound (216 cases, all packet hashes equal). Skipping provably dominated MDZ work saved a further 5.97% on cloth and 14.30% on DT4D (144 cases, 72 identical pairs).
- Evidence: `docs/demos/cloth/performance`, `docs/demos/cloth/unified`, `docs/demos/selector-cost`.

### A6. Indexed mesh sequences (4 November; `dd202f1`)
- Question: can long sequences be stored as independent, seekable blocks?
- Result: block container with frame and time queries; six complete DT4D animations frozen; 270 cases passed.
- Evidence: `docs/demos/deformingthings4d`.

### A7. Matched three-dataset benchmark (5 November; `6d25ce8`, `e0bec15`, `09293d9`)
- Question: how do five author cores and twelve mesh policies compare on GrowFields, cloth and DT4D at the same error ceilings?
- Result: 470 cases passed. A shared observed-field archive and a whitelisted decoder facade were added. The scorecard avoided a three-dataset state-of-the-art claim.
- Evidence: `docs/benchmarks/matched-three-dataset`.

### A8. Optimal breakpoints (3 to 5 November; `0b47702`, `c8d3a06`, `c3cf232`)
- Question: is a byte-optimal choice of breakpoints worth more than the greedy pass?
- Measured: dynamic programming against the greedy pass, an audited SplineOP reference (162 of 162 policy cases), and a linear-programming refinement (54 matched cases).
- Result: negative. On six small cloth windows dynamic programming saved 3.3% (10,301 against 10,651 bytes); linear programming saved five more bytes at about 73 times the encoding cost. The pilots were capped at 8 tracks by 64 frames and did not carry over to complete fields. The pilot family was removed on 12 November (`ef5a432`).
- Evidence: `docs/benchmarks/knot-allocation`, `docs/benchmarks/minimax-proposals`.

### A9. Complete rate-distortion curves (9 November; `ddad735`)
- Result: 353 new full-field cases on the fixed inputs, 250 aggregates and the 60 actual mesh selector decisions.
- Evidence: `docs/benchmarks/rd-three`.

### A10. Shared temporal breakpoints (9 November; `ca6d341`)
- Question: do tracks that share breakpoints store less? Stated target: at least 5% smaller than the selector at no more than twice its time.
- Result: negative. Six methods at three bounds on four previously unused DT4D subjects, 72 cases, all passed. Archives of 5.00 MB against the selector's 1.31 MB; the target was missed at all three tolerances. Reranking saved 0.064 to 0.160% over shared additive dynamic programming.
- Evidence: `docs/benchmarks/shared-temporal-knots`.

### A11. Observed-field selector (9 November; `0a73957`)
- Question: can fields with births, retirement, gaps and exact identities be selected over native and author candidates?
- Result: the observed-field portfolio, whose `balanced` profile had ten candidates in the first study, measured at five GrowFields ceilings with 100 passing candidate records. A short-run probe of the pinned MDZ encoder was guarded; earlier MDZ measurements on GrowFields were kept as diagnostics.
- Evidence: `docs/benchmarks/observed-field`, `docs/benchmarks/observed-field-rd`.

### A12. Grid and video (10 to 11 November; `178637c`, `c0b20b9`)
- Question: does sorting tracks into a grid (PLAS) and coding it with HEVC compete?
- Result: negative under a bound on the worst point. In the 12-bit sweep (78 cases) all 65 lossy cases exceeded the declared ceilings and only the 13 lossless ones passed. An 8-bit study added 156 cases and 104 coarse selector controls. The route stays as an optional candidate; lossless byte planes are its only form that passes.
- Evidence: `docs/benchmarks/plas-hevc`, `docs/benchmarks/hevc-crf`, `docs/benchmarks/hevc-native8`.

### A13. First unified study (11 November; `0a02137`)
- Result: 1,021 accepted cases forming 201 complete points (one per dataset, method and setting). These points remain the reference for every later neutral change.
- Evidence: `docs/benchmarks/unified-current/points.csv`.

## Phase B: refactor and first paper (12 to 13 November)

### B1. Consolidation (12 November; `826905c`, `c5c9901`, `5b3eae8`, `7e27bf7`, `3ef25b5`, `537c4d0`, `3873fc7`, `4fe13e2`, `ef5a432`)
- Question: can duplicated code go without changing a packet?
- Result: shared validators, one native method table, codec modules in four family subpackages (`native`, `mesh`, `author`, `video`), an architecture map. The breakpoint pilot family and three old report scripts were deleted; their recorded results stay under `docs/`.

### B2. One study driver (12 November; `30e782c`, `678c5a1`)
- Question: can one driver measure every series fresh, so that the old runners can go?
- Result: `benchmarks/rd_study.py` ran all 1,021 cases, each a verified encode in one bounded process and a cold decode in another, and reproduced all 201 points byte for byte. Every benchmark module except the driver, its worker and the audit was then removed.

### B3. Structural refactor (12 to 13 November; `ffc942d`, `42dfe8a`, `13aeae5`, `d7e1ba1`, merged as `3344a33`)
- Question: would one record, one catalogue, one adapter, one loop, one header parser and one command improve the code?
- Result: five stages. After stage 1 the study passed 1,021 of 1,021 cases with all 201 points byte-identical. The paper reports three complete reruns on different revisions, all identical in size and error.

### B4. Paper draft and timing rerun (13 November; `20fe90b`, `4cc36dd`, `7611d11`, `df2f3e1`)
- Result: main text and supplement generated from the published points. One complete rerun on one core with Turbo Boost off supplied encode and decode times.
- Evidence: `paper/data/timing_points.csv`.

## Phase C: additions to the list (13 to 17 November)

### C1. Learned components (13 November; `f3e1fa2`, `34ee06f`)
- Question: can a network as the base, or a network that enhances the decoded result, beat the selector?
- Measured: pilots on the twelve mesh fields at the middle tolerance against the four-member selector; all bytes counted, weights included.
- Result: negative. Two-layer coding with the selector alone was already 1.21 to 1.64 times the direct archive. A coordinate network gave 2.0 times the selector's size on cloth and 1.35 times on DT4D; a network of 32 shared curves 2.0 and 1.20 times. The enhancer (a reimplementation from the text of NeurLZ; no author code was available) gave 1.10 to 1.23 times at equal RMS error, and 0 to 5% smaller only with the weights free. By-product: a plain linear base with the same number of curves beat its network counterpart on every dataset.
- Evidence: `benchmarks/neural_*.py`; supplement section on learned components.

### C2. Linear base as fifth mesh member (13 November; `b255e67`, `d59feed`)
- Question: does a principal-component base, stored as integers and closed by MDZ, win as a candidate?
- Measured: twelve mesh fields at eight tolerances, selector with four and with five members. Rank 64 and the precisions were chosen on these fields in a floating-point pilot.
- Result: on DT4D the base won on all six fields at every strict tolerance; 7.46 to 3.41 b/p at the middle tolerance. On cloth it was never chosen at the two tightest tolerances and saved 2 to 4% at the next three.
- Evidence: `paper/data/basis_sweep.csv`.

### C3. Held-out test of the linear base (14 November; `ac31885`)
- Plan: nineteen DT4D fields chosen from names and headers before their geometry was read; code frozen at `d59feed`.
- Result: all 304 archives passed. On sixteen new characters the base won on every field at every tolerance; 8.49 to 4.06 b/p at the middle tolerance (43 to 51% of the four-member size).
- Evidence: `paper/data/basis_holdout_plan.json`, `basis_holdout.csv`.

### C4. Shared stages and the per-tile mix (14 November; `1a8f45a`, branch `tile-mix` at `0e90d31`, `b50cd7e`)
- Question: if the five native tile encoders share their stages, does choosing the motion model tile by tile win?
- Result: the shared stages are byte-neutral (66 packets hash the same). The mix is the smallest native archive, 2% below the best single model on cloth and 9% on DT4D, but 1.7 and 1.3 times the four-member selector at 45 and 26 times its encoding time. It would not be chosen on any of the twelve fields and was not merged. Conclusion at the time: the residual coder, not the motion model, is where the native encoders lose to MDZ.
- Evidence: `paper/data/tile_mix.csv`.

### C5. Real data (14 November; no commit, *session record*)
- Question: does the pipeline hold on captured data?
- Measured: ten captured sequences of people (Vlasic et al.) cut into 24 vertex ranges; one scene of Dynamic 3D Gaussians (tennis, 52,387 foreground Gaussians, 150 frames); 1,000 tracked centres over 50 frames bundled with Open4D, which hosts codecs and no datasets.
- Result: on the captures the linear base gained about 12% at the middle tolerance, far less than on DT4D. On the Gaussian centres the MDZ compositions stopped fitting the 256 MiB workspace; this led to C6.

### C6. Tiling (15 November; `049da96`)
- Question: how can a field above the selector's limits be encoded without raising a limit?
- Result: tracks are sorted along a Morton curve and cut into tiles, each a complete selection. The whole tennis foreground (15 tiles) needs 9.65, 5.46, 4.35 and 1.99 b/p at four tolerances with the ten-member selector.
- Evidence: commit message; supplement table of Gaussian scenes (development row).

### C7. Fitted rig as sixth mesh member (15 November; `66f2798`, `dc90e83`)
- Question: if a character follows a few bones, can a fitted rig be the base?
- Measured: a pilot outside the repository, then the integer member on twelve mesh fields and 24 capture ranges at eight tolerances with 16, 32, 64 and 128 bones: 1,440 selections.
- Result: with 64 bones the captures went from 6.68 to 5.94 b/p at the middle tolerance (89%), DT4D to 84 to 90% at the six stricter tolerances, cloth within 3%. A rig alone under MDZ was larger than the linear base alone; the gain comes from the two in sequence. Held-out, under a plan frozen at `66f2798`: all 760 archives passed and the sixteen new characters went from 4.06 to 3.43 b/p.
- Failures kept: the first development run started twenty processes at once and 54 selections exceeded the 88 s limit; they were repeated on pinned cores and one still has no size.
- Evidence: `paper/data/rig_sweep.csv`, `rig_holdout_plan.json`, `rig_holdout.csv`.

### C8. First repetition of the study (15 November; `b943921`, `0fbd253`, `55dfd8c`, `b610ae3`)
- Result: selector series with six mesh members, 169 cases passed; the two added compositions as fixed series, 120 cases passed. The GrowFields selector of the first study was reproduced byte for byte.
- Evidence: `paper/data/selector6_points.csv`, `selector6_cases.csv`, `bases_points.csv`.

### C9. Bases in the point-field selector; second repetition (15 November; `f947414`, `3651adb`)
- Question: do the two bases help point fields, fitted per visibility interval?
- Measured: four base profiles on six tiles of the tennis scene at four tolerances.
- Result: the linear base beat the ten-member winner on 4, 5, 6 and 6 of the six tiles. The rig with the linear base was larger in all 47 comparisons and stayed out of the profile. Profile `with-bases` has twelve members. GrowFields fell from 138,915 to 80,492 bytes at the middle tolerance. The second repetition passed 169 cases and reproduced the first on every mesh case.
- Evidence: `paper/data/further_tiles_dev.csv`, `selector12_points.csv`, `selector12_cases.csv`.

### C10. Three further sources (15 November; `246094f`)
- Plan: frozen at `f947414` before any encoder read the data, with two amendments written before the jobs they concern. Five Gaussian scenes (393,883 foreground centres), four Water-3D trajectories, five classic mesh animations (Sumner and Popovic) in 16 vertex ranges.
- Result: all 456 cells passed. Gaussian scenes 4.69 to 3.64 b/p at the middle tolerance; classic meshes 8.81 to 5.40; fluids unchanged at the three tighter tolerances (7.27 b/p at the middle one) and 2.29 to 1.72 at the loosest. In a side check the rig lost to the linear base on all 115 Gaussian tiles.
- Recorded then, revised in C17: no base helps a fluid at a strict tolerance.
- Evidence: `paper/data/further_plan.json`, `further_plan_amendment_1.json`, `further_plan_amendment_2.json`, `further_gaussian_inputs.json`, `further_tiled.csv`, `further_meshes.csv`.

### C11. Where the bytes go (15 November; no commit, *session record*)
- Question: why does every new dataset need a new candidate?
- Measured: a byte breakdown of the winning archives on the twelve meshes and eight tiles, and entropy estimates of each pipeline.
- Result: at the middle tolerance cloth archives were 76% residual, while DT4D archives were 5% residual, 67% model and 27% triangles, clock and headers. Triangles cost 38 bits each. A simple entropy estimate picked the real winner in 38 of 60 mesh cases, so it could prune candidates but not replace running them. This set the order of C12 to C14.

### C12. Compact triangles and stage axes (15 November; `9f91189`, `437a566`)
- Question: can the side information be cheaper, and can the catalogue hold stages instead of hand-picked pipelines?
- Result: an exact triangle packet at 16 to 22 bits per triangle instead of 37 to 39; the six-member archive becomes 86% on six characters and 96% on six cloth fields at the middle tolerance (47 fields, no failure, no change of winner). The scope `mesh-staged` holds one row per order, base stack and residual coder (26 rows at the time), run by the one search loop.
- Negative: a sweep of twenty MDZ pipelines chose a `dense` profile that was 92 to 99.6% of the six members on the development meshes but 99.3 to 100% at strict tolerances on 35 other fields. The space around the six members is nearly flat. A sweep on point fields found at most 1.1%.

### C13. Compact identities and tiled meshes (16 November; `2f36f3e`)
- Result: identities as differences in byte planes, about a byte per row instead of five; Gaussian scenes 3.64 to 3.41 b/p at the middle tolerance. A mesh above 8,192 vertices is tiled as points with its triangle list stored once: classic meshes 3.89 b/p where the hand-made cut needed 5.40, captures 4.52 against 6.00. Sixty selections, none failed.

### C14. Sparse corrections (16 November; `61ad308`, `4a95266`, `fea5261`, `ca29900`, `958348c`, `c87cd42`, `759d79e`, `7d0a839`, `a90bb56`, `11dd72d`, `63600af`)
- Question: under a bound on the worst point, why pay for samples the base already places within the tolerance?
- Built: a residual stage that stores an integer correction only where the decoded base misses the tolerance. Three choices are made inside a row by measured bytes and add no rows: the coefficient step, plain or predicted coefficients, and the predictor (triangle neighbours, or nearest earlier rows that the decoder finds itself).
- First measurements: one Gaussian tile 157 kB instead of 211 kB at the middle tolerance; GrowFields 49,880 bytes instead of 74,208.
- Tests: three rounds under plans written before their jobs started. First: of 140 selections among six MDZ and six sparse pipelines on the held-out characters and the classic ranges, no MDZ pipeline won one. Third: all 280 mesh selections and 36 tiled cells passed.
- Failures kept: a twelve-row tile profile with four rig fits ran out of its 120 s on 13 of 15 whole meshes and was withdrawn. The first nearest-row predictor made a row slower and one Gaussian cell timed out; the run restarted under a new plan after a speed-only change. With 21 selections running at once, tiles took 25 to 35 s longer; later cells ran eight at a time, with no limit changed.
- Measured and not built: ranks 8, 24, 48, 96 and 128 were within 3% of the three in the profile; predicting rig bones and weights from neighbours gained nothing; predicting a row from the previous row in Morton order gained nothing.
- Development fields: the twelve study meshes, GrowFields, tiles of the tennis scene, two tiles of one fluid trajectory, one held-out character (triangle predictor) and one tile of the collapsing camel (timing).
- Evidence: `paper/data/sparse_plan_final2.json`, `sparse_plan_final3.json`, `sparse_plan.json`, `sparse_meshes.csv`, `sparse_tiled.csv`, `sparse_tiled_meshes.csv`.

### C15. Self-contained defaults; third repetition (16 November; `a2e919d`, `e8b254c`)
- Decision: the profiles without the author rows became the default, since no MDZ row had won on the held-out meshes and nothing then needs to be installed.
- Result: 169 selector cases and 120 fixed-series cases passed. At the middle tolerance GrowFields 1.32, cloth 4.11 and DT4D 1.87 b/p. The selector was smaller than the second repetition in 167 of 169 cases; two garments at the tightest tolerance were 0.9% and 1.3% larger. Selection took 4,968 core-seconds against 2,247.
- Documents: the cookbook and the codec guide were removed; the paper became the one document for readers, with main text and supplement in one file.
- Evidence: `paper/data/selector_sparse_points.csv`, `selector_sparse_cases.csv`, `sparse_points.csv`, `sparse_corrections.csv`.

### C16. Profile `fast` (16 November; `765cd6c`)
- Question: what does a caller lose who runs one path only?
- Result: at first `basis64+sparse`, the row that stays closest to the selection when run alone, at about an eighth of the selection's time. Since C17 the profile is `basis+sparse`; the README table gives its cost on every source.

### C17. Rank from the spectrum; fourth repetition (16 November; `1fab40f`, `873acd2`)
- Question: the rows at rank 16, 32 and 64 differ in one integer. Can the rank be read from the decomposition before anything is encoded?
- Pilot: the estimate was written before its first result and has no fitted constant. Against recorded sizes it named the smallest of the three rows in 150 of 152 cases on the held-out characters (misses of 0.3% and 1.3%). Against real archives at ranks 16 to 384 on the twelve study meshes it named the best measured rank in 31 of 36 cases; the worst miss cost 4.4%. On cloth the best rank lay above 64 in 16 of 18 cases, as high as 384.
- Change after the pilot: the rank grid was extended to 1 to 512 because picks sat at both ends, and an early stop was added. Nothing else.
- Fourth round on the outside sources (plan frozen at `1fab40f`): 280 mesh selections, 36 tiled cells and 60 whole-mesh cells, all passed. Of the 280, 179 became smaller, 87 stayed the same and 14 became larger, by 2.0% at most. Fluids went from 13.4, 7.3 and 5.4 b/p at the three strict tolerances to 10.9, 5.2 and 3.6, which reverses the finding of C10.
- Fourth repetition: 169 and 60 cases passed. One path wins 148 of 169 selections. Cloth 4.11 to 3.40 b/p; GrowFields 1.32 to 1.29; DT4D unchanged at 1.87 (33 bytes larger in total). Five selections are larger than with fixed ranks, by 0.6% at most. Selection took 4,152 core-seconds against 4,968.
- Evidence: `paper/data/spectrum_pilot_estimate.py`, `spectrum_pilot_ranks.csv`, `spectrum_pilot_heldout.csv`, `spectrum_plan.json`, `spectrum_study_plan.json`, `spectrum_meshes.csv`, `spectrum_tiled.csv`, `spectrum_tiled_meshes.csv`, `selector_spectrum_points.csv`, `selector_spectrum_cases.csv`, `spectrum_points.csv`, `spectrum_corrections.csv`.

### C18. Exact speed-ups (17 November; `45e0b54`)
- Question: where does the time of the single path go, and what can be saved without changing a byte?
- Result: the base product is formed in float64, exact because every partial sum stays at or below 2^53; the rank estimate counts corrections in two passes. On 48 check encodes of the study fields, archives, decoded positions and estimates are identical; encoding took 223 s before and 170 s after, decoding 8.7 s and 4.0 s. The study's timings were not measured again.

### C19. Rig or not; a cheaply fitted rig; two mesh rows (17 November; `db4c653`)
- Question: the three rig rows take 85% of the study's mesh selection time and win 18 selections. Can the row be picked from estimates, and can a rig be fitted on a fraction of the vertices?
- Three pilots on the 436 recorded mesh selections (47 fields, all used before), each with a plan written before its jobs started and after the previous one was scored.
  - First: picking the row with the smallest estimate failed. Archives were 4.8% larger in total than the recorded smallest rows, against 2.1% for always taking `basis+sparse`. Cause: the estimate counts coefficients as they are, while the coder stores them after prediction from neighbours; the estimated model of `basis+sparse` was 1.52 times the stored one on the study's characters.
  - Second: with coefficients counted as the coder stores them, the pick was 0.25% larger in total and 5.8% on the worst cell, but needs both full rig fits, which are most of the rig rows' time. The same correction changed the chosen rank in 55 of 436 archives and their total by -0.01%, so the shipped rank estimate stays.
  - Third: bones fitted on every fourth vertex, bones and weights of all vertices solved once against them. Two rows with the cheap rig were 0.31% larger in total than the four rows with full fits, at a third of their time. Every eighth vertex was 0.98% larger and 20% on the worst cell (*session record*) and was dropped.
- Built: the rig is fitted on every fourth vertex where at least 512 remain; the model and its decoder are unchanged. The staged mesh default `sparse` is `basis+sparse` and `rig32+basis64+sparse`; the four earlier rows are `sparse-thorough`. Catalogue version 17. The README and the paper describe it from C20 on.
- Test: 17 DT4D sequences chosen from names and headers that no run had read, all new motions of known characters, at eight tolerances (136 cells). Per field the previous default, the new default and `sparse-thorough` are run on one core. Expected from the pilots: 0.45% larger in total, 8.1% on the worst cell, a third of the time. The development fields and the study (169 and 60 cases) follow.
- Result of the test: all 136 cells passed in all three configurations. The new default is 0.5% larger in total than the previous one (four rows, rigs fitted on all vertices) and takes 0.32 of its time; it is smaller in 10 cells, identical in 86 and larger in 40, by 8.0% at most. `sparse-thorough` with the cheap rig wrote the same 136 archives as the default at 1.8 times its time. `basis+sparse` alone is 3.3% above the default and 35% on the worst cell.
- Development fields again: on the 19 held-out characters the default is 0.7% above the four rows, on the 16 classic ranges equal to within 0.01%. The 15 whole meshes, whose tiles keep the list `sparse-rig`, are within 0.02% with the cheap rig, in 0.65 and 0.70 of the time; slowest tile 46 s.
- Evidence: `paper/data/rig_pilot_cells.csv` (one row per recorded selection, all three pilots), `rig_pilot_plan1.json` to `plan3.json`, the four pilot scripts `rig_pilot_*.py`, `quick_plan.json`, `quick_fields_plan.json`, `quick_test.csv`, `quick_meshes.csv`, `quick_tiled_meshes.csv`.

### C20. Fifth repetition of the study; the paper as a report (17 November)
- Fifth repetition, alone on one core with Turbo Boost off, from `db4c653`: 169 selections and 60 cases of `basis+sparse` alone, all passed. Cloth and GrowFields are identical to the fourth repetition byte for byte; the six characters are 0.0 to 0.8% larger per tolerance. The linear base wins 154 selections, the rig under it 12, the Morton order 3. Middle tolerance: 3.3, 90 and 36 s to encode (3.8, 253 and 111 before) and 0.08, 0.93 and 0.77 s to decode (0.08, 2.23, 1.00). The 169 selections take 1,372 core-seconds, fewer than the MDZ lists of the second repetition (2,247). Two document helpers were editing text on other cores during this run; the plan's "nothing else running" holds for computation only.
- The owner asked for the paper to describe the shipped method as a formal report and for the history to move here. The main text was reorganized (problem, method, system, evaluation, limitations); the supplement was rewritten in the present tense with earlier lists as named comparison configurations and one table of design data and test data per component; this file was written.
- Citations were audited against publisher records. Three entries were corrected (HRTC's author list, PFPL's paper, the published version of NeurLZ), twelve completed, and seventeen added. Two facts changed the text: the cloth meshes are six simulations of the ClothTransformer dataset, and the "GrowFields" field is the output of a reduced GrowFields model trained locally on a maize sequence of the processed TrackPlant3D release, not measured data.
- Evidence: `paper/data/selector_quick_*.csv`, `quick_alone_points.csv`, `quick_corrections.csv`, `quick_study_plan.json`; every number the paper quotes for the default is pinned in `QUOTED` in `paper/make_assets.py`.
- Open after the audit: ACM article numbers of four bibliography entries, and the versions of FFmpeg and x265 behind the recorded video runs (the build's version string is stored in every archive; the bibliography names no version).

### C21. One viewer, the data notice, dead references (17 November)
- The owner's decisions after the audit: delete dead files of earlier rounds; one viewer for the compressed files instead of a page built for GrowFields; follow the licences of the data; keep the project self-contained; affiliation ETH Zurich; keep the author statement as long as it does not inflate.
- Viewer: `trajectory player` opened only native streams. It now opens every archive of the common decoder registry (`trajectory_agent/player_fields.py`): a mesh, a field with births or a tiled field is decoded whole and shown as one packet; the preview carries mesh edges among the displayed vertices and labels (TVIEW header version 2). Checked in a browser on three archives of the fifth repetition (a character, a garment, GrowFields). The GrowFields and mesh demo pages, which decode their own bundles in JavaScript, are unchanged apart from the credits.
- Data: `paper/video` (a console animation of the first four-member selector, with a vertex sample of one DeformingThings4D character) was not referenced anywhere and is deleted; it remains in the git history. After that the only third-party geometry in the repository is the GrowFields demo bundle, derived from CC BY 4.0 data; `LICENSES/DATA-NOTICE.md` and the page footer now credit the dataset, TrackPlant3D and Pheno4D and state the changes made.
- Dead references: the requirements file that repeated `pyproject.toml`, two personal fallback paths to Node, and the unexplained "4d-relight" in the video adapter's docstring.
- Author statement: reworded so that the directions the owner set are credited to the owner.

### C22. The two demo pages retired (17 November)
- The owner's decision: retire the GrowFields page and the mesh demo page now that the player covers them.
- Removed: `trajectory_agent/web/growfields` and `web/mesh` with their JavaScript decoders, the browser bundle bridge `trajectory_agent/browser_codec.py` (format BTRJ), the scripts that baked and built the two pages, their tests and fixtures, and the bundled GrowFields trajectories. They remain in the git history up to `e56403d`.
- Kept: the bake's record and provenance, now `docs/demos/growfields/report.json` and `provenance.json`; the browser validation records under `docs/`; `scripts/train_growfields_demo.py` and `scripts/verify_growfields_bake.py`, which prepare and check the GrowFields field of the study.
- Consequence: archives are decoded by Python only. A page that decodes in the browser without a server no longer exists; `trajectory player export` still writes a preview that the player page opens offline. `AGENTS.md` no longer lists a browser interface and asks for one viewer and one decoder.

### C23. Archives passed on with the repository (17 November; `dba125d`, `35e3843`)
- The owner asked for the archives at the lowest error of the rate curves, through Git LFS. At the tightest tolerance the default's archives are 73 files and 119 MB over all sources; only the 13 of the study existed as files. Only cloth (ClothTransformer, CC BY 4.0) and the GrowFields field (CC BY 4.0 source data) may be passed on; the owner chose those.
- Added: `archives/` with seven `.trc` files (4.6 MB), each decoded from its bytes and checked against its source first, a manifest with tolerance, measured error and hash, and the credits. The other sources are not included.

### C24. Platforms (17 November)
- On the owner's Mac every command stopped: macOS refuses an address-space limit. First the viewer alone was let through (`63628cb`); the owner then asked that the program run on macOS and Windows.
- All calls that only some systems offer now go through `trajectory_common/platform_limits.py`. Linux is strict as before. Elsewhere the limits that exist are installed, the missing ones are named once on stderr and written into the run's record (`platform_limits`). Without alarm signals a deadline is delivered by a timer thread and takes effect between Python instructions.
- Checked by hiding capabilities in fresh processes on Linux (`tests/test_platform_limits.py`): the quick start for points and for a mesh, decoding and the viewer's export run with the limits of macOS and of Windows hidden, and the archives are byte-identical to those written with all limits. The owner ran the viewer on a Mac. Windows has not been run natively; the author encoders and the GPU sorter remain Linux programs.

## Phase D: scenes of primitives (from 11 December)

### D1. 4EVER scenes as a scope (11 December)
- Before this round, outside this repository (8 to 10 December, *session record*): the owner compressed the 17 scenes of the 4EVER release (Hahlbohm et al., 2026), 1 to 3 million dynamic 4D ellipsoids each, into a streamable format of their own, `.4evs` version 1, and offered it to the 4EVER authors as `viewer/compress_4ever.py` with a browser decoder (fork `miya9756/4EVER`, branch `compressed-streams`, `2d61f98`). Positions were not the problem there: each primitive moves on one linear segment, so the trajectory codecs had nothing to fit. The working route was a space-time Morton order, a k-means palette of the spherical-harmonic codes and lossless WebP planes, cut into blocks by the one-second segments in which primitives are visible. 1,260.8 MB became 349.2 MB (3.61 times) at 35.0 to 44.0 dB against renders of the original files. In that work, PLAS inside 64-by-64 tiles saved 2.3% on Coffee Martini; predicting a short-lived primitive from the one it replaces cost more bits than storing it.
- The owner's question: should that compressor live in this repository, and does it differ so much that it should be a branch at the top? The reply: a sixth scope, beside the others, since `compress_scope` already branches by scope. Below that branch it shares the loop, the catalogue, the adapter, the decoder registry, the capability cards and the limits. What is its own is the record (`PrimitiveSet`, not `Field`), the acceptance (per attribute instead of `epsilon`) and a permission to reorder, as coverage loss needs one.
- Built: `trajectory_codec/primitives/` (the `.4ever` file, palette, orders, planes, lifespan blocks, archive, audit), the selector `trajectory_agent/primitives.py`, its command line, catalogue rows `morton` and `morton+plas` (profiles `fast` and `thorough`), a decoder route, a capability card and contract `primitives-fever4d-exact-geometry-v1`. Catalogue version 18. The ported code raises errors instead of exiting, checks every length and index of an archive before it allocates, and groups blocks with one sort instead of a scan per segment pair; the bytes it writes are unchanged.
- Acceptance: each candidate is decoded from its bytes, packed into the `.4ever` file the viewer reads, parsed again and compared with its source through the permutation the encoder wrote: header and every geometry code bit-exact, SH codes exact or their palette entry, every block inside the visible span of its primitives. The palette's error is reported per degree, not bounded.
- Test: `fast` writes the bytes of `compress_4ever.py` on a synthetic scene (both SH modes; also checked against a live run of the script) and on Bike 1, the one 4EVER scene re-encoded here: the file equals the recorded one (sha256 `f7a227de`), written in 683 s on one core, 563 s of them for the palette. PLAS on the synthetic scene: 1% smaller.
- Memory: the 4EVER script peaks at 2.6 GB resident on Bike 1, and the first port, which also audits, at 3.0 GB; the estimate checked before the run said 1.2 GB. Most of it was unpacking the SH codes of the whole scene at once (about 1.2 kB per primitive) and the audit's float64 copies. Unpacking, packing and the audit now take 32,768 primitives at a time and write the same bytes; the peak is 1.4 GB, and the estimate (1.5 GB) is calibrated on measured stages so that it covers it.
- Evidence: `docs/benchmarks/4ever-scenes/` (sizes, hashes and PSNR of the 17 scenes, no scene data); `tests/test_primitives_codec.py`, `tests/test_primitives_selector.py`.
- The paper describes the scope (a section of the main text and of the supplement), and the README became two, a short one for people and `README.agent.md`. The 17 scenes are development data for every later change to it; nothing about it has been tested on a scene that was new when it ran.

### D2. Bounds on appearance and on centres (11 December)
- Asked first: a palette with sparse corrections, which would bound the appearance error the way the sparse coder bounds positions. The bound: by Unsöld's theorem the squared spherical harmonics of one degree sum to (2l+1)/4π in every direction, and the viewer's residual activations are 1-Lipschitz, so sqrt(15/4π) times the largest per-channel norm of a primitive's coefficient error bounds its colour error in every viewing direction. Measured on Coffee Martini against its 65,536-entry palette (`docs/benchmarks/4ever-scenes/bounds/appearance.json`): the median primitive is 0.144 colour units off (37/255), the 99th percentile 142/255. At 16/255, 79% of the primitives need a correction and the exact corrections take 10.3 MB, against 12.4 MB for every SH code; only at 128/255 are the corrections sparse (1.7%, 0.36 MB). Weighting by opacity moves this by about one row. Dropped: the bound per primitive is far stricter than anything the render PSNR responds to, and corrections that meet it rebuild the exact mode.
- Then, with the owner's choice of bounded geometry: where the geometry bytes are. On Coffee Martini the position images are 3.95 MB of 18.0 (the low bytes 3.0 MB, nearly random), the rotations 4.6 MB and the scales 2.0 MB, both already 8-bit codes. fp16 spaces the coordinates there about 0.001 apart (median), and the median smallest scale of a primitive is 0.0075.
- Measured: each centre moved within a bound by clearing low bits of its fp16 codes, every other value and the primitive order kept, so the renders differ from the original's only by the moved centres; a byte-identical copy rendered identically (`docs/benchmarks/4ever-scenes/bounds/positions.csv`). 0.001 scene units saved 0.9% of the archive at 59.1 dB; 0.004 saved 4.4% at 45.1 dB; a quarter of the smallest scale saved 2.2% at 48.4 dB. Renumbering the palette so that neighbours get nearby labels, which is lossless, saved at most 0.7% of the archive (by first use): the labels are nearly random in any numbering.
- Reported to the owner as not worth building; the owner chose to ship it as an option. Built: `trajectory_codec/primitives/bounded_positions.py`; `prepare(position_bound=..., position_bound_unit=...)` keeps the source centres for the audit and encodes the moved ones; the audit checks that the archive holds exactly the assigned centres and that each lies within its bound of the source, and reports the largest error; contract `primitives-fever4d-bounded-centres-v1`; `--position-bound` and `--position-bound-unit` on the command line. The file stays version 1, so the 4EVER viewer plays it unchanged; without a bound the bytes are those of `compress_4ever.py` as before. The snapping runs in slices of 65,536 primitives and is counted in the workspace estimate.
- Run: Coffee Martini through `trajectory compress` with the default palette, at a quarter of the smallest scale and at 0.004 scene units, two runs at once on the M2: 17.64 MB (2.2% less than without the bound) and 17.24 MB (4.4% less), both audited, the largest error 0.99 and 0.93 of the bound, 1,059 s and 1,043 s. Without a bound the same command wrote the recorded archive byte for byte (933 s alone). Memory: the peaks, 1.63 GB and 1.61 GB with the bound and 1.72 GB without, are all above the estimate made before the run (1.59 and 1.58 GB), which covers Bike 1 but not this scene; resolved in D3. Rendered: 37.9 and 37.5 dB against 38.2 dB without the bound, as the two measured errors predict when added (`docs/benchmarks/4ever-scenes/bounds/summary.json`). The archives and decoded files stay outside the repository; the paper reports the bound in the results and in a supplement table.
- Test: snapping on every kind of fp16 value (zeros, subnormals, the largest finite values, infinities and a NaN), both units, the audit's refusal of a centre outside its bound and of one the archive does not hold, a version-1 round trip, the selection under the new contract and the command line (`tests/test_primitives_codec.py`, `tests/test_primitives_selector.py`).

### D3. The working-memory estimate recalibrated (11 December)
- The finding left open in D2: on Coffee Martini every selection peaked above the estimate made before it (1.72 GB without a bound against 1.58 GB), although the same estimate covered Bike 1.
- Measured per stage with a probe that takes one candidate through the fit, encoding, decoding and the audit and reads the resident peak and the live numpy buffers after each (`docs/benchmarks/4ever-scenes/memory/scripts/probe.py`): the peak was in the palette fit, and it differed between the two scenes of one size, 1,380 and 1,637 MiB after two iterations, for the same 851 MiB of live buffers. Two kinds of allocation stayed resident after they were freed: the three 256 MiB distance matrices formed for every chunk, and the two float copies of every code made while the degrees were joined (a 514 MiB rise for 171 MiB of values on Coffee Martini, `scripts/fine.py`).
- Changed: the fit writes the distances of every chunk into one buffer allocated once and scales the codes into one array, with the same operations in the same order, so the palette and the archives are unchanged (the conformance tests against `compress_4ever.py`, recorded and live, pass, and both scenes below rewrite their recorded files). The peak after the fit fell to 876 and 878 MiB, and the fit takes half the time, since the fresh matrices had to be faulted in for every chunk.
- The estimate compared the fit with the later stages and took the larger, which held only while freed memory was reused. The fit's share is now added to the larger of encoding and decoding, and the fit counts its float codes once. On four scenes of 1.0 to 3.0 million primitives (Bike 1, Coffee Martini, Flames, Face Paint 1) one candidate peaks at 1,011 to 1,615 MiB against estimates of 1,289 to 2,716 MiB, so the largest scene of the release stays within the default 3,072 MiB.
- Run: three selections through `trajectory compress`, one at a time on the M2. Bike 1: the recorded file in 396 s, 278 s of them for the palette (683 s and 563 s in D1), at 996 MiB against 1,291 MiB. Coffee Martini: the recorded file in 621 s (933 s in D2) at 1,022 MiB (1,644 MiB in D2) against 1,289 MiB. Coffee Martini with a bound of 0.004 units: the archive of D2 again (`9c984fe8`), in 633 s at 1,008 MiB (1,532 MiB in D2) against 1,313 MiB.
- Evidence: `docs/benchmarks/4ever-scenes/memory/` (the probes before and after each change, the three decisions, the scripts). The runs of D1 and D2 stay as they were measured; the paper and `README.agent.md` quote the new ones.

### D4. The public release prepared (12 December)
- Asked: put the compressed assets that may be passed on on Hugging Face, open the code, and announce it in a post.
- Licence: the code is under Apache-2.0 (`LICENSE`, `pyproject.toml`). The PLAS port keeps its author's notice, and the reference drivers keep the terms of the encoders they adapt (the HRTC driver is GPL-3.0-or-later). The seven archives of C23 go to a Hugging Face dataset under CC BY 4.0, with the same credits. The other sources, the 4EVER scenes included, either state no licence or forbid passing the data on.
- The public repository is one snapshot of this history, taken after `1384923`, not the history itself. The history holds a vertex sample of a DT4D character (`paper/video/points.npz`, deleted in `e56403d`), whose terms forbid passing it on. Checked in the snapshot:
  - No run of 3,000 or more numbers in any text file, zip member or gzip file.
  - The only large base64 payloads are PNG and SVG charts in the retired reports.
  - No e-mail address except the upstream licence contacts, and no token or key.
  - Workstation paths remain in the evidence, which is kept as it was measured.
- Found while installing the snapshot afresh on the Mac: `trajectory decode --output-dir` and the observed-field command stopped on macOS, and would have stopped on Windows. Publishing a new directory called Linux `renameat2` directly, and the hidden capabilities of C24 could not simulate that call.
  - `platform_limits.rename_noreplace` now refuses an existing target on every platform: `renamex_np` with `RENAME_EXCL` on macOS, `os.rename` on Windows. A test runs the real call.
  - `scripts/run_tests.py` called `resource` directly and stopped on macOS before any test. It now uses the platform layer.
- The whole suite on the M2: 106 modules, 938 tests, 197 s, with `TMPDIR` set to a path without symlinks (the default temporary folder of macOS lies under a symlink, which the archive commands refuse).
  - 11 modules fail, as they do at `1384923`: their tests install Linux limits in their own children (an address-space cap, CPU affinity, a Python `preexec_fn`) or need CUDA.
  - The two tests of the archive command that the rename fixes now pass.
  - Linux has not been run since the change.
- Viewer: 4EVER's viewer decodes its scenes in the browser; this player decodes only in Python, and its server answers only `127.0.0.1`. The viewer is therefore a static Hugging Face Space: the page of `build_player.py`, a preview exported from each of the seven archives (float32, at most 1,024 tracks), and a page that opens each through `?preview=`. The previews sit below the player page, because the host's firewall refuses a query that contains `../` (a CloudFront 403 on the first upload). On such a page, with no decoder behind it, the player now calls the view a hosted preview instead of offering a local server it does not have.

### D5. Splat sequences (22 December)
- Asked: compress the 33 trained Gaussian scenes of an earlier project of the owner (the SIGGRAPH 2025 experiments of `time_interpolate`: D-NeRF, HyperNeRF interp and Neu3D scenes, each with a tri-plane and a ResFields deformation field), and make them decode and play smoothly in a browser. Their dense per-frame attributes were exported first: positions and rotations, and scales or SH coefficients where the field changes them.
- First route, dropped: the bundle of an earlier viewer project of the owner (GOPs of TEA point fields with a SOG reference). On hellwarrior (tri-planes, 29k Gaussians) it was 4.14 MB, 76% of it a 788 KB static reference repeated in every GOP. Its page decodes about 1.2 µs per Gaussian-frame on one worker, enough below about 28k moving Gaussians; these scenes hold 29k to 228k.
- The owner then asked for a viewer designed for TEA. Measured on hellwarrior at the same bound: tiled fields of 25-frame blocks took 0.77 MB for the positions and 0.22 MB for the rotations, the point-field archives 3.07 MB and 1.15 MB. Hence a new format, `.tgs`: the appearance and the static Gaussians once, then per block a tiled field of each moving attribute of the moving Gaussians. The owner chose a separate viewer repository, a stored and counted row permutation, and a product scope now with the paper later.
- Built: `trajectory_codec/splats/`, the selector `trajectory_agent/splats.py`, `trajectory compress --scope splats`, the decoder route `gaussian-sequence-tgs-v1`, the contract `splats-gaussian-sequence-bounded-motion-v1` and the card `splats/sequence-tgs` (catalogue version 19). Tiles are restricted to raw samples and the linear integer basis with sparse corrections, so the browser decoder stays small.
- Measured and not built:
  - Rotations relative to the first frame or a block's key frame: 132 KB per 50-frame block against 177 KB, but each Gaussian then needs a stored reference of about 100 KB in all. A net loss on short scenes, about 12% on long ones.
  - Lossless WebP planes for the appearance: only the base colour shrinks (86.8 to 72.8 KB on hellwarrior).
  - Moving Gaussians grouped by how far they move before the Morton order inside each group, from the owner's question whether one scene's large and small motions are coded well together. The groups are bounded by the largest excursion in bounds: one edge at 4, four edges at 2, 8, 32 and 128, or nine powers of two from 1 to 256. On blocks of 60 frames, against each scene's own encode: sear_steak (closed box) 3.7%, 6.9% and 7.6% smaller; lego (ResFields) 2.6% and 2.5%; hellwarrior (tri-planes) 1.5% and 1.1%; chickchicken 0.1% larger and 0.4% smaller. Every variant passed the audit. A candidate for a measured choice inside the row; not built.
- The SH palette: on hellwarrior 256 entries took 10 KB plus 26 KB of labels at an RMS error of 0.052, and 4,096 entries 147 KB plus 46 KB at 0.037. The default became one entry per about 24 Gaussians, 256 to 4,096.
- Scale: hand1-dense-v2 is the one scene without moving SH whose Gaussians change size. Its exported scale is signed (39% of the values ≤ 0; the renderer squares them), and no Gaussian stays within half a bound of its first frame. Built as an optional third block field with the bound ε_pos / 3, so a Gaussian's 3σ edge moves by at most ε_pos, the rule the rotation bound follows.
- The viewer (`tea-splat-viewer`, Apache-2.0, a separate repository): WebGL2 splats, decode workers that each hold every K-th tile of a block and form frames on demand, a depth-sort worker and its own Zstandard decoder.
  - It forms every sample bit for bit as TEA does: 17,353,800 words of the hellwarrior pilot and the moving scales of a synthetic scene, none differing. TEA's tests run its tile decoder when `TEA_SPLAT_VIEWER_DIR` is set, and its own tests decode TEA-written fixtures.
  - In the desktop app's browser pane (an Intel RPL-S integrated GPU): the hellwarrior pilot (1.33 MB) plays at 30 fps, frame ticks 16.7 ms at the median and 16.8 ms at p95, with block decoding 7 to 9% of a block's playing time. flame_salmon_1 (216,478 Gaussians, 300 frames) plays at 30 fps, a frame formed in 1.6 ms at the median, block decoding 1.3 to 2.3%.
- The first bound and its results: ε_pos = 0.0005 × the first frame's 1%-99% diagonal, as for the point-field archives. The six Neu3D tri-plane scenes took 4.15 to 6.32 MB; blocks of 60 frames were 12 to 26% smaller than blocks of 30 on each.
- Floaters: the owner found the Neu3D scenes too large, expanded by far floaters, and asked for a box around the room.
  - The box of each scene is derived from it: the 0.5% to 99.5% range of the opaque canonical Gaussians between z = 7 and 30, widened by 2%, with the near plane z = 7 of the old project's floater rule. A Gaussian is kept when it stays inside at every frame.
  - It drops 5.9% to 8.8% of the kitchen scenes' Gaussians and 22.7% and 22.9% of the two scenes with windows, whose outdoor view goes dark. Rows and samples dropped are counted per scene.
  - A size rule (largest scale above 1) was previewed in the viewer and rejected: walls and blinds lost Gaussians and showed holes.
  - The box's back face was then removed. The owner found a dark, see-through smudge on sear_steak's blinds. The blinds are semi-transparent in the trained scene and the Gaussians behind them fill in their colour: hiding the 527 Gaussians the back face had cut darkened that region by 20 of 255 on average in the unpruned scene, while hiding the near or side floaters changed nothing there. Open at the back, the box drops 6,304 to 9,885 Gaussians of the kitchen scenes and 35,588 and 36,672 of the window scenes, whose view through the window behind the cook returns; the side windows stay dark.
- The bound: the owner asked whether it should come only from the moving points. Projected at the moving Gaussians from the first held-out camera at the training resolution, the first rule gave 0.25 to 0.49 px on D-NeRF, 0.88 to 1.75 px on HyperNeRF, about 1 px on the Neu3D kitchen scenes and 14 to 46 px on the two window scenes, whose far background set the diagonal. The moving points' extent does not fix it: the far Gaussians move too (on coffee_martini the moving ones span 1,006 units). The owner chose half a pixel everywhere: ε_pos = 0.5 × the median depth of the moving Gaussians / the focal length in pixels; the rotation and scale rules are unchanged. All 24 scenes were encoded again.
- Appearance outliers: the appearance is reported, not bounded, and its largest errors looked large (base colour up to 7.47, log-scale up to 3.78 on flame_salmon_1). Rendered in the viewer with the source's exact values swapped in for every Gaussian off by more than 0.1 (4,057 to 8,361 per scene, sear_steak, lego and flame_salmon_1):
  - the base-colour errors never showed (at most 3 of 255);
  - near the training cameras the size errors changed at most 0.3% of the pixels by 24 of 255 or more (PSNR 41 to 61 dB), a faint smear in flame_salmon_1's window;
  - from 2.6 times farther back, outside the room, 3.8% of flame_salmon_1's pixels changed, by up to 210. The cause is the codebook, a one-dimensional k-means weighted by count: its top entry (log-scale 2.09) averages a rare tail, so the 33 largest Gaussians (up to 4.68) are coded smaller and their needle streaks shorter;
  - the owner chose to keep the codebook. A codebook covering the tail would cost no bytes and stay decodable by the same viewer, but was not measured.
- Results, at the half-pixel bound with the Neu3D scenes in the box open at the back: all 24 scenes pass the audit. Every position, rotation and (on hand1-dense-v2) scale sample of every kept Gaussian was decoded afresh and lies within its bound. They take 203.4 MB in all: 1.13 to 5.20 MB for the 16 D-NeRF scenes, 5.60 to 9.65 MB for the six Neu3D scenes, 13.65 MB for chickchicken and 101.53 MB for hand1-dense-v2 (228,073 Gaussians, 1,733 frames, 46% of it the scale field). Blocks of 60 frames won on every scene.
  - Beside the point-field archives of the same scenes (positions and rotation vectors of every source Gaussian at 0.0005 × the diagonal), the parts both code, the file less its appearance and scale, took 17% to 34% of the archives' bytes on D-NeRF, where the half-pixel bound is 1.02 to 2.02 times the archives'. On both bouncingballs fields, where the two bounds are within 4%, they took 34%. On the two HyperNeRF scenes they took 19% and 43% at 0.55 and 0.47 times the archives' bound, and on Neu3D 46% to 72% at 0.02 to 0.57 times, with 5.6% to 17.3% of the Gaussians outside the box.
  - Played in headless Chrome on the same integrated GPU (hardware WebGL2, 1200 × 900, 10 s after the preroll; the app's pane throttles timing when it is not on screen): every scene at 30 fps with no stalls and no late frames, block decoding at most 12% to 50% of a block's playing time, preroll 0.5 to 1.9 s. hand1-dense-v2 forms a frame in 19 ms at the median, the others in 2 to 11 ms.
- Test: `tests/test_splats_codec.py` (round trips with and without scale, the container, every part's refusal), `tests/test_splats_selector.py` (selection, the command line, the viewer's decoder); the whole suite passes on Linux (108 modules).
- Designed on hellwarrior, flame_salmon_1 and coffee_martini; the other scenes come from the same project and are not new data for it.

### D6. A moving base colour (23 December)
- Asked: the nine scenes whose spherical harmonics change over time (the ResFields fields of the six Neu3D scenes and of three HyperNeRF scenes), then: "We can drop 3rd order if it is not compressible, and say it explicitly". Their SH were exported again per frame (16 coefficients per colour); the six Neu3D scenes were cut to the room box open at the back, derived from each ResFields model, which drops 6.0% to 8.4% of the kitchen scenes' Gaussians and 15.0% and 16.5% of the window scenes'.
- Measured before building, on sear_steak (frames 0 to 60, every fifth Gaussian), with fields bounded so that the displayed colour moves by at most 2/255:
  - all 48 SH values as tiled fields took 12.9 bits per Gaussian-frame, degrees 0 to 2 5.6; degree 3 was 46% of the SH bytes. The viewer's decoder formed all 48 in 39.6 ms per frame for those 21,897 Gaussians, about 5.6 CPU-seconds per second of playback for the whole scene at 30 frames per second, more than its four decoding workers have;
  - dropping degree 3 outright moved the displayed colour by a median of 78 to 135/255; holding it at each Gaussian's time mean, by 0.4 to 20;
  - holding degrees 1 to 3 at the time mean and moving only the DC: a median of 1.0 to 20.2/255 over the nine scenes (each Gaussian's worst of 64 directions and all frames, sampled Gaussians).
- The owner chose the base colour only. Built: an optional fourth block field, `dc` (the SH DC, r g b), bounded and coded like the scale field and part of the static rule. `trajectory compress` takes `sh.npy` (Gaussians, frames, 1 + k, 3) with `--epsilon-dc`, reads it a chunk of Gaussians at a time (so a source larger than the address-space limit works), holds the rest coefficients at their time mean in the palette and reports their departure as `sh_held`. Files without the field are unchanged byte for byte; the viewer decodes the field bit for bit (a third fixture) and uploads the moving Gaussians' DC every frame. The bound: ε_dc = (2/255) / 0.28209 = 0.0278, so the DC alone moves the displayed colour by at most 2/255 per channel.
- cut-lemon1 (165,566 Gaussians, 1,661 frames) was stopped after two hours at frame 711 at the owner's request: its HyperNeRF data is considered wrong.
- Results: eight scenes, 110.3 MB, every position, rotation, scale and DC sample within its bound. The six Neu3D scenes take 6.16 to 10.33 MB (static Gaussians 14% to 80%), slice-banana 16.55 MB and torchocolate 44.11 MB (no static Gaussians; the scale field 36% to 39%). The DC field is 7.8% to 15.8% of a file. Blocks of 60 frames won on every scene measured with both; blocks of 30 were 1.27 to 1.49 times larger.
- The displayed colour against the trained model, measured on every Gaussian and frame from the opening camera (`sh_colour_shift.py` of the experiment directory), median and 99th percentile in 1/255:
  - holding degrees 1 to 3 still: 0.1 to 0.5 and 6.8 to 21.3 on Neu3D, 4.4 and 26.3 on slice-banana, 2.2 and 18.6 on torchocolate;
  - the DC's bound: at most 0.6 and 1.4;
  - the palette that codes degrees 1 to 3 (in every `.tgs` file, the 24 earlier scenes included): 7.4 to 14.7 and 34.6 to 73.7. It explains 61% to 80% of those coefficients' variance (hellwarrior, lego, the tri-plane coffee_martini), and is the largest colour error of the files. It is measured per Gaussian, not in rendered images, where Gaussians blend; open.
- Played in headless Chrome on the integrated GPU (6 CPUs, 10 s after the preroll): all eight at 29.4 to 30.1 fps, with 2 stalls on torchocolate, whose frames take longest to form (20.7 ms at the median and 31.2 ms at p95: four fields of 217,541 moving Gaussians), and 1 on cut_roasted_beef; through the bundled page and a token gate all eight at 30 fps with none. On the private Space, sear_steak played at 30 fps and torchocolate at 29.2 fps with 2 stalls.
- Tests: the field's round trip, the static rule and refusals (`tests/test_splats_codec.py`), the command line with `sh.npy` and the viewer's decoder on a file with the field (`tests/test_splats_selector.py`); the whole suite passes on Linux (108 modules, 968 tests).
- Designed on sear_steak; the other scenes come from the same project and are not new data for it.

### D7. Trajectories in the splat viewer (23 December)
- Asked: "can we add trajectories visualization to HF? And we can control the number of frames to track (max is the entire video".
- Built in the viewer (tea-splat-viewer b8344ee), not in TEA: a *tracks* button and a slider that set a trail of 2 frames up to the whole sequence for at most 4,096 moving Gaussians, fewer when the sequence is long (hand1-dense-v2: 2,308, keeping the history under 48 MB). They are spread evenly in the file's spatial order among the Gaussians at least 30% opaque. A Gaussian whose positions over the trail's blocks span less than 16 position bounds (about 8 pixels at the median depth, by the half-pixel bound of D5) is not drawn: on cook_spinach 333 of 4,096 remain, the cook and the pan; on the HyperNeRF scenes nearly all do, the background included.
- The trails use the decoded positions. Playback records them as frames are formed; a separate worker decodes the frames playback has not formed from the position field alone, evaluating only the sampled rows of each tile (`evalRows`, checked bit for bit against whole frames). Whole-video trails filled in 1.3 s a block on slice-banana and 1.7 s on hand1-dense-v2, 45 s for its 29 blocks.
- Cost: vertices, not line width. On torchocolate the splats took 9.6 ms a frame on the integrated GPU and 4,096 whole-video trails 4.5 to 7.7 ms more; drawing each trail as one strip and capping all trails at 480,000 points kept the frame near 17 ms. With 30-frame trails the scenes played as before (29.7 to 30.4 fps); with whole-video trails torchocolate played at 29.9 fps without a stall for 10 s and at 28.6 fps with 5 across the loop.
- The gallery gives every scene a *Tracks* link that opens it with trails shown.

### D8. A health pass for agents (23 December)
- Asked whether the project needed a code review: "whether the documents are clear for AI use, whether the components are well modularized". The documents held up: every link, anchor and module or function they name exists, and discovery imports no numerical library. Three things an agent would trip on were fixed.
- Discovery. The profiles of `observed-field`, `mesh-staged`, `primitives` and `splats` were listed only inside their selector's card, so `capabilities --scope` showed none and `--describe SCOPE/PROFILE`, the form the agent README prescribes, refused every default it names (`observed-field/sparse`, `mesh-staged/fast`, `primitives/fast`). They are now profiles like the point and mesh ones, each marked `selector_default` where it is the one its selector runs; catalogue version 20. A test describes every profile of the catalogue.
- The test runner. `--cpu-seconds` and `--wall-seconds` were budgets for the whole suite, and the documented command stopped after 91 of 106 modules on the workstation, among the unrun the API round trip that AGENTS.md names. They now bound each module; a module that exceeds one fails with the reason (CPU budget, wall deadline) and the rest still run. The whole suite: 108 modules, 969 tests, 310 s.
- Documents: stale scope counts, and `splats` missing from the scope tables of the agent README and the skill. Unused imports and variables removed, two files formatted.
- Found and left as they are: no single Python entry point across the selectors, whose signatures and return values differ; `trajectory_common/reference_transport.py` and `reference_encoding.py` import from `trajectory_codec`; about 110 calls to another module's private functions, most within the MDZ compositions.
- CI. The checks ran from a GitLab file, which nothing ran since the repository moved to GitHub. A GitHub Actions workflow replaces it: the suite on Python 3.10 and 3.12, `ruff format` on the code directories (not the hash-pinned scripts under `paper/data`) and the player's browser contracts and static build. Rehearsed in clean environments first, where pip chose NumPy 2.2 on Python 3.10 and NumPy 2.5 on 3.12, against NumPy 1.24 with MKL on the workstation. Two modules failed there and nowhere else. A header holding an integer beyond float64 stopped the temporal-layout reader with an `OverflowError` instead of being refused, because NumPy 2 no longer converts such an integer for a comparison; the bound is now a Python float, which compares exactly. And with bones fitted on a quarter of the vertices, the rig's worst vertex was 2.01 times the full fit's (1.48 with NumPy 1.24) while the RMS ratio stayed at 1.5; that test now allows three times for the worst vertex.
- The same rehearsal showed that the encoder's bytes follow the linear-algebra library. On a 600-vertex test mesh the default archive was 6,914 bytes with MKL and 6,897 with OpenBLAS (the same under NumPy 1.24 and 2.x with OpenBLAS), at the same largest error; a fitted rig also differs between NumPy versions. Decoding is integer arithmetic and gives the same positions everywhere. The READMEs said the same input gives the same file on every machine; they now say this.
- CI: the first run of the workflow, on `26beb03`, passed all four jobs (format, player, Python 3.10, Python 3.12).

### D9. The paper brought up to date (23 December)
- Asked: update the paper, "main paper should be high-level (under 12 page) and human-readable (not dry)", with the interesting findings in the supplement and its redundancy pruned.
- The main text was rewritten around one idea, that a bound on every position lets a sample the base already serves cost nothing, with a new first figure that shows it on one coordinate. Scenes of 4D ellipsoids and dynamic Gaussian scenes became one section, *Beyond trajectory fields*, and the dynamic Gaussian scenes a results subsection with a table per group (`table_splats`). Moved to the supplement: the rate-time figure with its times, the lossy-video table, the full entries of what did not help, and the reproducibility paragraph. The main text is 11 pages with the references.
- The supplement gained the `.tgs` file (source, static rows, order, appearance, blocks and tiles, the file, the audit), its data and bounds in the protocol, a per-scene table and a colour table, its design and test data, and four entries of what did not help (motion grouping, every harmonic as a field, rotations against a key frame, WebP appearance). The paragraphs that repeated the main text (the system, the default lists, four *Idea* paragraphs) were removed.
- Evidence copied into the repository for this: `docs/benchmarks/splat-sequences` (the tables of D5 and D6, every run's `summary.json`, both block lengths per scene, the scripts, and the motion-grouping and harmonics trials under `design/`), and `docs/benchmarks/linear-algebra-bytes`, which reruns the byte comparison of D8 in four environments and decodes both archives in each: the same positions everywhere. The paper's tables read hash-pinned copies in `paper/data` (`splats_*.csv`), and `make_assets.py` checks every number the text quotes from them.
- Found while writing: in the captured rooms the rotations cost 1.75 to 3.37 times the centres, against 0.71 to 1.43 on D-NeRF, because the rotation rule follows the largest Gaussians and sits at or near its floor of 0.001 rad there. The permutation of a `.tgs` file is 0.5 to 10.8% of it.

### D10. One Python call for every scope (24 December)
- Asked, after D9, for the next step that would help; the answer was the one D8 left open, a single Python entry point, and the owner said "Yes, entry point".
- `trajectory_agent.compress(source, epsilon=..., ...)` picks the scope from its inputs by the rules of the command line, runs that scope's selector with its defaults, and returns a `Result` (the complete file, the scope, the function that ran, the winner, the largest measured error, and the selector's own audit and plan). It takes the tiled selector above a selector's limits, passes the other options by name and refuses a name the selector does not take, with the list of those it does. `trajectory_agent.decode(data)` opens every file by its leading bytes: native streams, one archive or a tiled container, mesh sequences, `.4evs` and `.tgs`.
- The stream writer of `trajectory compress` moved to `point_stream.py`, and the command line's pilot defaults (256 tracks in tiles of 128, against the selector's own 128 in tiles of 32) became named constants that the Python call uses too: a point field from Python is the command line's stream byte for byte, which a test checks.
- Found while building it, both before this change: (1) the tiled containers had no route in the decoder registry, so `trajectory decode` and the player, whose documents said they open a tiled field, refused one ("Unsupported archive decoder kind"). They now have routes, `decode_archive` sends them to their decoders, and the tiles share one deadline. (2) A workspace above 256 MiB made every sparse row fail, because the selector passed its whole budget to the base models, which refuse more than their own cap: an observed field selected with 512 MiB got `native-temporal` at 11,411 bytes instead of `basis+sparse` at 5,805, and a mesh run with `--work-mib 512` would have had no passing staged row. The models now get at most their cap; a run that passed before is unchanged.

### D11. The budget as a ceiling (24 December)
- Asked again for the next step; a sweep of every scope through `compress` under a 256 MiB and a 1 GiB budget showed that D10 passed a budget straight to each selector, and three valid budgets failed: a mesh sequence refused 1 GiB (its writer admits 256 MiB), an observed field refused any wall time above 120 s, and a tiled mesh failed at 256 MiB, because one tile always took 256 MiB and left nothing for the tiles already kept. The owner said "Yes, fix budgets".
- Each selector now receives the smaller of the budget and its own maximum, and the caps are named in their modules (`observed.MAX_WALL_SECONDS`, `mesh_sequence.MAX_WORK_BYTES`, `tiled_field.MAX_TILE_WORK_BYTES`). A tiled selector without a named tile workspace gives one tile half the field's, up to that cap (`tiled_field.tile_workspace`): the default 1 GiB field and the splat selector's 3 GiB still give 256 MiB, so no default result changed. `Result.limits` records what the selector received.
- Measured on the test fixtures, every scope gives the same file under 256 MiB and 1 GiB; a test checks it for the whole field, the tiled field and mesh, the mesh sequence and a Gaussian scene. Smaller budgets still fail honestly: 64 MiB is too little for a tile of the tiled field (32 MiB), and the 9,000-primitive example scene states that it needs 541 MiB.

### D12. The Python call on real inputs (24 December)
- Asked again for the next step; D10 and D11 had run `compress` on fixtures only, so the answer was a check on real data, and the owner said "Yes, real data".
- One input per scope, all measured before: the basketball foreground of Dynamic 3D Gaussians (112,592 tracks by 150 frames) as a stream and as an observed field, which `compress` tiles above 8,192 tracks; AMA D_bouncing.p0 (5,001 vertices by 175 frames) as a staged mesh, a native mesh and a mesh sequence; the three vertex ranges of Sumner camel-gallop joined into 21,887 vertices, which `compress` tiles; and the D-NeRF hellwarrior export behind the gallery (28,923 Gaussians by 100 frames). No real 4EVER scene is on the machine, so `primitives` was not checked. Results, scripts and a generated summary are in [docs/benchmarks/python-entry-real-data](docs/benchmarks/python-entry-real-data/summary.json).
- Every Python file equals, byte for byte, the command line's on the same files or the tiled selector's called directly. `decode` opened each at its default budget (the 33-tile field in 3.4 s), every position is within ε, and the fresh audit equals the selector's own (the stream's to the last place). Nothing needed fixing.
- What it showed: a field without identities streams through the native encoders only. On the basketball tracks the stream was 15.1 MB in 157 s; the same positions as an observed field (bases with sparse corrections, 33 tiles) were 2.9 MB in 450 s. The scope rule is the command line's and stays as it is; the README now says how to ask for the bases.

### D13. A home page (24 December)
- Asked for the next step or a home page; the repository had a paper, a gallery and archives but no page joining them, so the answer was the home page. The owner said "Yes, home page", then that it would be perfect if it held several representative interactive results.
- `scripts/build_site.py` fills `site/index.html` from the repository: the paper's title, authors and abstract, its rate figure and the bits per position of its middle-tolerance table, the archives' manifest and the counts of the 4EVER and Gaussian-scene evidence, so no number on the page is typed by hand. `site/results.json` lists five interactive results. A falling sheet plays when the page opens. A grasped garment and the growing maize plant play in the trajectory player built beside the page, from previews exported at build time. Two Gaussian scenes, Neural 3D Video flame steak and D-NeRF T. rex, play in the gallery's viewer on Hugging Face with the gallery's cameras, so their data stays there. `.github/workflows/pages.yml` builds and publishes the page at each push to `master`.
- The player gained `?embed=1`: the view and its playback bar only, the whole sequence once in `seconds`, and no lookup of a local decoder, which a static host answers with a 404.
- Found while building it: the player frames the whole sequence, and two of the cloth archives travel about four units, so their cloth looks small; the page uses the two that stay in frame.
- Found after the push: Python 3.12 failed in an older test of the process-group kill (`test_observed_cli`). It read `/proc` for an orphaned child that the system may reap between two reads, or during `Path.exists`, which then raises instead of answering false; on any Python version, and run 150 times in a row here it failed 63 times. It now counts a process as ended when it is gone, a zombie or dead, and still fails when a child survives.

## Negative results in one list

| Tried | Round | Outcome |
| --- | --- | --- |
| Byte-optimal breakpoints, linear-programming refinement | A8 | 3.3% on small windows; nothing on complete fields |
| Shared temporal breakpoints | A10 | 5.00 MB against 1.31 MB |
| Lossy video (HEVC at any CRF) | A12 | worst error an order of magnitude above the bound |
| Network as base; online enhancer | C1 | 1.10 to 2.0 times the selector |
| Per-tile choice of the native motion model | C4 | 1.3 to 1.7 times the selector at 26 to 45 times the time |
| Rig in point-field tiles | C9, C10 | larger than the linear base in all 47 comparisons and on all 115 tiles |
| Denser grid of MDZ pipelines | C12 | within 1% at strict tolerances on fields it was not chosen on |
| Twelve-row tile profile with four rig fits | C14 | timed out on 13 of 15 whole meshes |
| Predicting rig bones, or a row from its Morton predecessor | C14 | no gain |
| Simple entropy estimate in place of running candidates | C11 | right in 38 of 60 mesh cases |
| Estimates to choose between rig and linear base | C19 | no cheaper than encoding the cheap rig row |
| Rig fitted on every eighth vertex | C19 | loss triples for little extra speed |
| Palette with sparse corrections under a worst-direction appearance bound | D2 | 79% of Coffee Martini's primitives corrected at 16/255; 10.3 MB of corrections against 12.4 MB of exact SH |
| Palette renumbered so that neighbours get nearby labels | D2 | 0.7% of the archive at best |

## What each addition was tested on

| Addition | Developed on | Test on data new when it ran |
| --- | --- | --- |
| Linear base (meshes) | twelve study meshes | yes: nineteen DT4D fields (C3) |
| Fitted rig | twelve study meshes, 24 capture ranges | partly: the nineteen fields, new to the rig, already used for the base (C7) |
| Bases in point fields | six tiles of the tennis scene | yes: five Gaussian scenes, four fluid trajectories (C10) |
| Sparse corrections | study fields, tennis tiles, two fluid tiles | no: every test field had been used before (C14) |
| Rank estimate | written before its first result; first compared on the twelve study meshes | no (C17) |
| Cheap rig, two mesh rows | 47 mesh fields of the pilots | 17 unread DT4D sequences, new motions of known characters: 0.5% larger than four rows with full fits, 3.2 times faster (C19) |
| 4EVER scope (`primitives`) | the 17 scenes of the 4EVER release | no: the scope reproduces a compressor designed on those scenes (D1) |
| Position bound | Coffee Martini, one of those scenes | no (D2) |
| Working-memory estimate | Bike 1, Coffee Martini | Flames and Face Paint 1, measured once the estimate was fixed, but scenes of the same release (D3) |
| Splat sequences (`splats`) | the hellwarrior pilot, flame_salmon_1, coffee_martini | no: the other 21 scenes come from the same project, and the bound and the box were derived on them (D5) |
| Half-pixel bound | the first held-out camera of each of the 33 scenes | no: derived on the scenes it is used on (D5) |
| Moving base colour (`dc` field) | sear_steak | no: the other seven scenes come from the same project (D6) |

There is no held-out cloth in any round.

## Conversations that steered the work

Quotes are the owner's words, shortened where marked. The date is that of the message.

| Date | The owner said | What it led to |
| --- | --- | --- |
| 12 Nov | "It is one router+ loop unified encoder and decoder for dense trajectories ... do we need to check if we have clean modularization (not just treating each method as a standalone folder, we need unified modules with same functions)." | Family subpackages, one method table, shared validators (B1) |
| 12 Nov | "Check if R-D curve is expected (no need to be identical), then we can remove" and "go ahead and remove the pilot family" | One fresh study driver; the breakpoint pilots and old runners deleted once all 201 points were reproduced (B1, B2) |
| 12 Nov | "If we are allowed to have a structural refactor of the project, do you think if it will improve?" | The five-stage refactor (B3) |
| 13 Nov | "this project is more like a cookbook, putting things together ... Put the interesting and structural design (which is our real contribution) in the main text and the implementation details of each module in the supp" | The paper draft in two parts (B4) |
| 13 Nov | "The paper reads like a timeline of how we converge on a solution ... I want to start from the shipped product itself instead of how the authors work behind it." | The paper opens with the selection problem; breakpoints become a measured finding (`7611d11`) |
| 13 Nov | "One way to 'increase novelty' is to introduce some deep learning. Do you think Implicit Neural Representation (INR) ... can help with compression ...?" and "My personal read: the NN may help in very limited cases" | The learned pilots; negative, as predicted, and the source of the linear base (C1, C2) |
| 14 Nov | "So, going beyond a router, we work on what maths, which breaks existing routed methods into more fine-grained modules, and then make the logic neater." | Shared stages of the native tile encoders and the per-tile mix (C4) |
| 14 Nov | "The compressor should shine on real data ... This project will finally become a module of our dynamic GS system, but for the paper, let's work on a small one." | Captured people and a Gaussian scene; the workspace failure that led to tiling (C5, C6) |
| 15 Nov | "if a rig is provided, or we can fit rigs, we store the rigs + residual compressed by the selector" | The rig pilot and the sixth mesh member (C7) |
| 15 Nov | "now the paper itself contains too much about how the selector involves ... treat the current selector as a unified shipped results and update main tables" | Main tables on the six-member selector; history moved to the supplement (`55dfd8c`) |
| 15 Nov | "Any other datasets we can try to test and potentially enlarge the selection pool?" and "For the gaussian, can we directly use the dynamic 3D's?" | Three further sources under a frozen plan (C9, C10) |
| 15 Nov | "can we have any analysis of why the current pipeline still looks far from converging? The engineer hasn't decomposed the methods in fine-grained ways, so the search space missed some potentially optimal solutions. ... What is your idea to reduce the tedious 'always growing the candidate when something new comes'?" | The byte diagnostic, the compact triangle packet and stage axes in the catalogue (C11, C12) |
| 15 Nov | "our efforts will be to decompose the existing methods into the most fine-grained modules, so the search space is dense and contains the potential best ones. And make sure the modules are grouped by function and have clear abstracts, so that the redundancies are removed and a selection path is neat." | The overnight work: staged pipelines, compact side information, sparse corrections with choices inside a row (C12 to C14) |
| 16 Nov | "Yes, adopt and rerun" | Sparse profiles as defaults and the third repetition (C15) |
| 16 Nov | "replace it with our new ACM main + supp (put them into one file), as the only entrance for human readers" and "Keep the evidence, just remove the narrative docs" | Cookbook and codec guide removed; one PDF (`e8b254c`) |
| 16 Nov | "does one pipeline actually dominate the choices? ... are we close to the 'first principle' in this topic?" | The reply named a test: predict the bytes from the singular-value spectrum and the tolerance before encoding |
| 16 Nov | "I think having an initial guess of rank from the data's SVD is a good point. This is already used in fitting a SIREN (sine as an activation function) to an image, and the frequency of the sine is decided by the image's DCT results ... Do you think if we can try similar idea?" | The spectrum pilot and the computed rank (C17) |
| 17 Nov | "do you think we need a new round of refactoring and some optimization to the speeds?" | A profile of where the time goes; the exact speed-ups; no broad refactor (C18) |
| 17 Nov | "If we can have faster selection of rank with minimal worse rate, then this balance is acceptable." | Two mesh rows with a cheaply fitted rig, accepted at 0.31% more bytes in the pilots (C19) |
| 17 Nov | "Now it still reads like a post that contains our COT. We can have a separate file to document our experiment order and our key conversations that steered the direction. ... make it into a formal tech report ... remove some text like 'after xxx new datasets we xxx', which contains no information for a reader." | The paper rewritten as a report on the shipped method; this file |
| 11 Dec | "Can we also have how we compress 4EVER in this repo, as part of the TEA ... should it be an 'if-else' at the highest level?" and "Yes, build phase 1" | 4EVER scenes as a sixth scope sharing the loop, tables and limits; the compressor's bytes kept (D1) |
| 11 Dec | "Let's start phase 2: palette with sparse corrections", then "Bounded geometry" and "Ship the position bound" | The appearance bound measured and dropped; the centre bound measured, reported as small and shipped as an option (D2) |
| 11 Dec | "Yes, recalibrate" | The palette fit's resident memory found and removed, and the estimate made to cover four scenes of the release (D3) |
| 12 Dec | "Do you think we can create a Hugging Face to host assets compressed by TEA (with the assets under a friendly license)? Then we can open source the code and make a Twitter post." and "Yes, prepare it" | The licence, a public snapshot without the history and the Hugging Face dataset prepared; two macOS failures found and fixed (D4) |
| 22 Dec | "tell me when all scenes are done. And also make sure they decode and play smoothly" (shortened), then "You can design a entire new viewer for TEA. These repos just give you some experience in how to render GS." | The earlier viewer's bundle dropped; the `.tgs` format, the `splats` scope and a separate viewer repository (D5) |
| 22 Dec | "The scene is too large, and expanded by far floaters." and "We can have a bbox around here" | A room box derived from each Neu3D scene; the dropped Gaussians counted per scene (D5) |
| 22 Dec | "Do you think if the bound which are used to compress trajectories should only come from moving points?" and "0.5 px everywhere" | The first bound measured in pixels; half a pixel at the moving Gaussians' median depth for every scene (D5) |
| 22 Dec | "will this time we solve the issue when large scale trajectories and small scales ones exist in on scene?" (shortened) and "Yes, test motion-grouped tiles on sear_steak" | Motion-grouped row order measured on four scenes; not built (D5) |
| 22 Dec | "Yes, check if the outliers are visible" and "Keep it as is" | The appearance errors rendered; the codebook kept (D5) |
| 22 Dec | "do we have any way to fix the darkened and semitransparent background sheet in sear_steak?" (shortened) and "All six scenes" | The box opened at the back on the six Neu3D scenes (D5) |
| 23 Dec | "now do the nine moving-SH scenes" and "We can drop 3rd order if it is not compressible, and say it explicitly in the hugging face" (shortened), then "Base colour only" | The SH DC as a bounded block field, degrees 1 to 3 held at their time mean and the cost stated on the gallery (D6) |
| 23 Dec | "we can skip cut lemon, since hyper-nerf this dataset is somehow wrong" and "keep slice-banana and torchocolate" | cut-lemon1 stopped; eight scenes (D6) |
| 23 Dec | "can we add trajectories visualization to HF? And we can control the number of frames to track (max is the entire video" | Trails in the splat viewer, 2 frames to the whole sequence, and a Tracks link per scene (D7) |
| 23 Dec | "Hey~ do you think if we need any code review for the health of this project?" (shortened), "Yes, quick fixes", "GitHub CI" | Profiles discoverable in every scope, per-module test budgets, a GitHub Actions workflow (D8) |
| 23 Dec | "main paper should be high-level (under 12 page) and human-readable (not dry), and feel free to put your interesting findings in supp" (shortened) | The paper rewritten, dynamic Gaussian scenes added, supplement pruned (D9) |
| 24 Dec | "GJ, what is the next step you think will help?" and "Yes, entry point" | `compress` and `decode` for every scope; tiled containers routed; the workspace of the base models capped (D10) |
| 24 Dec | "GJ, what is the next step you think will help?" and "Yes, fix budgets" | The budget of `compress` as a ceiling for every selector; one tile takes half the field's workspace (D11) |
| 24 Dec | "GJ, what is the next step you think will help?" and "Yes, real data" | `compress` and `decode` checked on one real input per scope: the command line's bytes, every position audited (D12) |
| 24 Dec | "Or we can pause a bit on improving and turn to build a home page for it?" (shortened), "Yes, home page" and "if a homepage can hold several representative interactive results, that would be perfect" | A home page on GitHub Pages built from the repository, with five interactive results (D13) |

Two working rules came from the same conversations: changes are merged straight to `master` (12 November), and the search space grows by splitting methods into stages and measured in-row choices, not by adding candidates (15 November).

## Open directions

From the "What is next" list of `README.agent.md`, in its order.

1. **The rest of a dynamic Gaussian scene.** For 4EVER scenes every attribute is stored, geometry exactly unless the caller bounds the centres (D1, D2). A bound on the centres buys a few percent and sparse corrections cannot bound the appearance cheaply (D2). Open: appearance quality between the palette (38.2 dB on Coffee Martini) and exact SH (55.2 dB) at bytes in between; evaluation by rendered image quality inside the selector.
2. **The other choices that may be parameters.** The rank of the base above a rig is fixed at 64 and the bone count at 32. Whether a rig lies under the base is decided by encoding both; an estimate can make that choice only from the fitted rig (C19). A statistic that says "no rig here" before any fit is open.
3. **Contract questions that are worth bytes.** A triangle list that may be reordered costs about 2 to 4 bits per triangle instead of 16 to 22; a Gaussian field whose rows may be reordered saves the stored row placement (7 to 8% of a tile).
4. **Selection time.** A compiled inner loop, one decomposition shared between rows that differ only in order, and a path that stops as soon as it cannot win.
5. **Models shared across tiles.** One rig or basis for a whole field instead of one per tile.
6. **Fluids.** A candidate built on neighbourhood prediction is still the missing row.
7. **Stronger evidence.** New characters and held-out cloth for the default list; a test of the sparse coder and of the rank estimate on data that is new when it runs; a comparison with published animated-mesh rates in that literature's error measure. Fifteen eligible DeformingThings4D sequences are still unread.
8. **A supplied rig.** When the data comes with a skeleton, use it instead of fitting one.
