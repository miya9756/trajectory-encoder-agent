# Trajectory Encoder Agent: a practical cookbook

<a id="conclusions"></a>
## Decisions and recommendations

This project compresses dense 2D/3D trajectory fields by comparing a finite set of compatible encoders, decoding their complete output, and accepting only results that meet an explicit observation contract. Its ordinary encoders run on the CPU with bounded execution. The optional PLAS video branch can use GPU preprocessing; no training, hosted language model or API key is required.

For a first use, choose the workflow from the data rather than from a codec name:

| Your input or goal | Start here | Main distinction |
| --- | --- | --- |
| Bounded XYZ points with births, retirement or gaps | Observed-field portfolio | Complete native and optional MDZ/HRTC candidates retain exact visibility and identity. |
| Larger point fields or 2D data | Generic streaming workflow | A bounded pilot proposes a method; final batches receive full audits. |
| A complete small fixed-topology mesh | Native mesh workflow | Every original vertex/frame and the triangles remain in scope. |
| Complete float32 meshes and an installed MDZ binary | Optional four-member MDZ selector | Direct MDZ, lattice, Morton and combined archives compete. |
| A long fixed-topology sequence or random frame access | Indexed sequence workflow | Independent temporal blocks preserve the original global clock. |
| Read an existing supported bounded archive | Common archive decoder | It reconstructs stored data without refitting or original positions. |

**Current recommendation.** Use the bounded observed-field portfolio when births, retirement or gaps must be supported across native codecs and optional MDZ/HRTC candidates. Keep the generic native streaming profiles for larger point fields and 2D data. For the tested complete mesh fields under the strict maximum-error ceilings, the optional MDZ compositions give the strongest measured storage results. Keep the new shared-temporal-knot method experimental: its held-out test missed the predeclared practical size/cost target at all three error ceilings. A smaller knot count is not the objective; complete decodable bytes are.

**Newer than the study tables.** A residual stage added after the study, an exact base with sparse corrections, is opt-in through the profiles `with-sparse`, `with-sparse-rig`, `sparse` and `sparse-rig`; it is in no default profile and in none of the study tables below. On data it was not designed on it gives archives of 62 to 79% of the six MDZ pipelines' on meshes and of 27 to 86% of the twelve-member point selector's on captured Gaussian scenes, and the two `sparse` profiles need no author binary at all. See the [observed-field recipes](#observed-field) and the [mesh recipes](#mesh-sequences).

The word *agentic* describes the inspect, propose, measure, select and verify workflow. The shipped selector is deterministic software. An external coding agent can drive its interfaces, but an LLM is not part of the numerical decoder or a requirement for reproducibility. A finite measured search does not establish an optimum over all possible encoders.

The handbook separates four statements that are easy to mix up: a method can preserve all observations, meet a maximum error, reduce bytes, and be fast enough for the application. Each statement needs its own evidence. The [evidence index](../evidence.md) points to the machine-readable measurements, exact source snapshots and independent reviews behind each cohort.

<a id="data-contract"></a>
## Data, fidelity and complete storage

### What is a trajectory field?

Write the input as an array `X` with shape `(M, T, D)`: `M` persistent rows, `T` sample times and `D` coordinates, usually two or three. `X[i,j]` is the position of row `i` at time `times[j]`. Positions use float32 or float64. The shared clock is finite, strictly increasing float64. If a command accepts an omitted clock, its canonical clock is the original frame indices, not an inferred physical frame rate.

A Boolean `(M,T)` visibility mask records which positions were observed. Visible positions must be finite. Invisible positions are absent observations, not zero-valued coordinates; reconstruction leaves them as NaN. A packet preserves its local row order. Arbitrary global IDs, organ labels and mesh connectivity require the corresponding field or mesh wrapper. Never infer those application identities merely from an array's size.

The maximum error is Euclidean position error at each original visible timestamp, after reconstruction is cast back to the source dtype:

```math
E_{\max}=\max_{(i,j):V_{ij}=1}\left\|X_{ij}-\operatorname{cast}(\widehat X_{ij})\right\|_2\leq\epsilon.
```

For example, errors of `0.009` on each of three axes have length about `0.0156`. They violate a `0.01` Euclidean bound even though each coordinate error is below `0.01`. A coordinatewise author codec therefore needs a conservative conversion and a final vector-error audit.

Epsilon has the source coordinates' units. `0.01` means one centimetre only when the coordinates are metres. Mesh experiments often use `epsilon = ratio * D0`, where `D0` is the initial-frame bounding-box diagonal. That convention normalizes a benchmark; it does not turn the encoder's absolute tolerance into a universal quality setting.

### What the guarantee does and does not cover

Strict coverage retains all original observed positions, rows and timestamps. For a fixed-topology mesh, it also retains all original faces and vertex indices. The source audit checks the complete result rather than only a pilot. Position accuracy alone does not certify velocities, tangents, triangle normals, collision behavior or continuous motion between samples. Smooth playback is useful, but it is not another error theorem.

Coverage removal is an explicit optional policy, never an implicit compression trick. A permitted fraction limits removed nonempty tracks per batch, not the fraction of observations. A track visible for 1,000 frames contributes more samples than one visible for two. Report both track and sample coverage, retain original row identities, and accept a subset only when its complete wrapper beats the strict witness. Ordinary examples in this cookbook use zero removal.

### Count what the decoder needs

Complete storage includes numerical values, polynomial controls, seeds, timestamps, masks, explicit IDs/labels, topology, permutations, shared models, routes, nested streams, headers and integrity information. Installed shared decoder software is outside per-archive bytes; an optional author binary is an explicit deployment dependency. Source pointers alone are not a decodable compressed representation.

```math
R=\frac{8\sum_i B_i}{\sum_i n_i}
```

Here `B_i` is a complete archive size and `n_i` counts observed XYZ vectors, not scalar coordinates. Raw-to-compressed ratios must name the raw baseline: dense coordinate slots, visible-only records, raw geometry including faces, and a browser preview have different denominators. A preview file and an application HTML download are also different from a native compressed archive.

![A schematic observation and acceptance contract. Hidden samples remain absent; decoded observed samples face the original source audit.](assets/contract.svg)

<a id="architecture"></a>
## The layered architecture

Think of the product as three layers. A numerical backend fits or predicts values. A versioned transport stores everything needed to reconstruct them. A selector measures compatible complete candidates under an observation contract and resource budget. Keeping these responsibilities separate makes new methods easier to review and prevents an encoder from silently changing fidelity or byte accounting.

| Owner | Responsibility |
| --- | --- |
| `trajectory_codec` | The shared packet API and container, plus four family subpackages: `native` representations, `mesh` archives and identity transports, `author` adapters and compositions, and `video` grid codecs. Source-free reconstruction. |
| `trajectory_agent` | Inspect/select/compress workflows, supervised CLIs, archive facade, streaming and sequence application. |
| `trajectory_common` | Static capabilities, fixed decoder route registry, observation/result contracts and bounded runtime helpers. |
| `benchmarks` | Study plans, measurement boundaries and evidence generation. |

Author implementations and their product adapters live under `trajectory_codec.author.reference_*`; the PLAS and HEVC codecs live under `trajectory_codec.video`. Benchmarks import these product modules directly; there is no second implementation or alias. The author numerical core remains credited to its authors. The external transport drivers and build pins remain explicit dependencies.

The current [architecture figure](assets/architecture-overview.svg) shows the encoding and source-free decoding paths. Shared metadata now has one owner for mesh policies, recursive bounded source inventories, immutable study bindings and race-safe disk accounting. Adding a module or moving a helper into a subpackage changes the measured source identity without exhausting the former 66-file mesh limit. Discovery still imports no numerical backend.

Public complete-field mesh encoders retain the original integer face dtype, shape and C-order bytes before an authored engine creates its canonical uint32 copy. A fixed, versioned topology-identity transport restores those original bytes when necessary. Each candidate receives its required transport before full-size comparison, dominance checks or winner selection. A partial inner-byte lower bound remains safe only when compared with the complete final incumbent. Matching already-preserved identity needs no additional envelope.

The generic topology transport accepts only fixed product-owned mesh kinds and derives its optional decoder family from that whitelist. It introduces no archive-controlled module or executable path. Native codecs keep their own larger admission limits; the shared identity helper is constrained by declared workspace rather than borrowing an author codec's smaller vertex or face caps. Indexed mesh sequences retain their separately declared uint32 topology format and do not automatically admit this complete-field envelope.

The capability index is descriptive and imports no numerical runtime. It answers compatibility, maturity, entry points, options and dependencies. It does not certify that an optional binary is installed, that a request fits memory, or that a method passes its error bound. The fixed archive route registry is a different object: it controls which versioned kinds may actually dispatch to which product decoder.

### A short format glossary

| Format | Meaning and route |
| --- | --- |
| Native point packet, `TRCODEC1` | One bounded numerical record with clock/mask and a whitelisted native method. |
| Observed field archive | Adds exact explicit row/organ identity and full observation framing. |
| Mesh archive | Adds lossless fixed topology around a bounded complete geometry representation. |
| Native file stream, `TRCSTREAM1` | An ordered collection of bounded packets; use the stream decoder/player. |
| Indexed sequence, `MSEQ0001` | Global identity/index plus independent complete mesh payloads; use the sequence reader. |
| Browser bundles | Deliberate playback/preview formats with their own parsers and byte scopes. |

A shared suffix such as `.trc` is a naming convention. Magic, schema, kind and decoder validation identify the format. A unified Python decoder for registered bounded archives is useful; it is not a universal parser, a browser implementation, or a replacement for streaming and indexed seeking.

<a id="codec-families"></a>
## How the codec families work

### Dense and predictive coding

A lossless raw/Zstd candidate is a useful reference. Byte shuffling groups the same byte lanes of successive numbers before entropy coding; reversing it recovers the original bits. Quantization changes values, whereas shuffling changes only layout.

Predictive encoders quantize values to integer coordinates and store differences. For positions `[10,12,14,16]`, first differences are `[10,2,2,2]`; repeated increments are easy to compress. The nested second-difference convention can produce `[10,-8,0,0]`, because the first record remains a seed. Differences are not automatically physical velocity: elapsed time matters. The exact clock remains separate.

Predictive stencils can also exploit neighboring trajectories after a reversible order. A permutation improves numerical locality only when the following coder benefits enough to pay for the stored mapping. The decoder must restore original row identities. A descriptive geometric order is a proposal, not evidence of fewer complete bytes.

**Morton ordering** makes a one-dimensional row order from spatial seed positions. Normalize their bounding box, bin each axis to ten bits, interleave the axis bits, then stably sort those keys. Nearby cells often receive nearby keys, giving a following predictor more useful neighbors. The binning chooses an order only: it does not quantize the transmitted coordinates. The stored inverse mapping restores the original rows.

### Temporal polynomials

Temporal sparse codecs replace many observations by a sequence of constant, linear, quadratic or cubic pieces, together with exact time indices and quantized controls. Interior Bezier handles are stored model parameters, not necessarily retained input positions. Fewer original knots, fewer pieces, fewer control vectors and fewer archive bytes are four different counts. The next chapter explains allocation precisely.

### Shared motion and spatial organization

A translation, affine motion, coarse lattice or low-rank model predicts motion shared by many rows. The encoder serializes the predictor, decodes it, then forms corrections against that decoded predictor. Computing residuals against a higher-precision untransmitted fit would give the decoder a different prediction.

**The lattice predictor** uses first-frame XYZ positions to attach each row to a bounding box. Trilinear weights blend eight corner-motion curves, or fewer corners on degenerate axes. Least squares fits dense XYZ corner positions at every frame; the serialized, decoded model predicts each row and MDZ codes its residual. This is a compact spatial motion model when many points move together.

The MDZ lattice composition has spatial weights and dense per-frame coefficient curves. Its spatial lattice controls are not temporal knots. The separate native control-field representation can temporally encode its controls. Similar helper names do not make these architectures identical. Grouped and rigid-motion candidates additionally pay for assignments, permutations and residuals; grouping can help or hurt.

![Shared motion prediction followed by corrections. The model, routing and correction packets all count.](assets/shared-motion.svg)

### Transforms and authored references

DCT and low-rank/PCA candidates express a block with transform coefficients or basis curves. They must store their coefficient selection, basis and corrections, then pass the same decoded observation audit. Smoothness or low rank can suggest a candidate but cannot replace its storage/error measurement.

MDZ supplies established spatial/time-based prediction, quantization, entropy coding and adaptive choices for molecular-dynamics-style data. Our product adds explicit complete transport, original-time/topology framing, optional Morton/lattice compositions and bounded selection. HRTC is an existing temporal trajectory compressor using quantization, support vectors and durations. SPOP/SplineOP is a close spline-allocation reference with a different continuity/state and reconstruction objective. PFPL, SPERR and Mix-Piece supply additional authored coding/layout, transform and segment-sharing approaches. Their adapters preserve scoped dependencies and attribution; none becomes a native default just by being available.

The practical question is which complete compatible archive wins for this request at acceptable cost. It is not whether one family sounds more sophisticated. [MDZ](#ref-mdz), [HRTC](#ref-hrtc) and [SPOP](#ref-spop) are particularly relevant prior work for interpreting this project's scope.

### PLAS grids and lossless HEVC

This optional composition applies the spatial-grid idea from PLAS to XYZ trajectories. Use each row's first observed position as an exact anchor and as its sorting descriptor; entirely hidden retained rows use a zero anchor. The upstream CUDA PLAS algorithm organizes these descriptors into a square grid; a separately labelled NumPy/SciPy port provides a bounded CPU option. Padding creates ghost slots, never removed trajectories. Store the complete grid-to-original-row map so decoding restores every original identity.

Subtract the exact anchors and uniformly quantize the residual XYZ coordinates. With Euclidean error ceiling `epsilon`, choose `Delta = 2 * (epsilon - reserve) / sqrt(3)`. Rounding each coordinate contributes at most `Delta/2`; the reserve covers floating-point arithmetic and the final source-dtype cast. Reject an exhausted reserve or an integer-range overflow rather than clipping. The complete decoded result still faces the original-source audit; the formula alone does not authorize acceptance.

Offset each integer axis to unsigned values and split it into gray8 byte planes, omitting constant planes. Lay out one grid image per original timestamp, then encode each plane with **lossless HEVC**, not a lossy CRF search. Decode and byte-compare every video plane during encoding. Quantization supplies the geometry loss; HEVC preserves the resulting integer planes exactly. Exact anchors, grid map, clock, visibility, IDs, labels or mesh triangles live in the charged side packet. Hidden samples use a canonical coding value and reconstruct as NaN.

The preserved byte-plane version-3 study used coding-tree units, the largest coding blocks, of at most 32 pixels (16 on the smallest grid). Its default nominal lossless configuration failed exactness on synthetic picture boundary tests and seven standalone fields; both the pinned and system decoders reproduced the mismatches. A 32-pixel CTU fixed the retained cloth, smooth and wrapped motion planes while keeping B-frames and interprediction. Disabling B-frames alone was insufficient. This is a compatibility choice for the tested build, not a compression innovation. Byte checks remain mandatory. The initial rejected study and diagnostic controls are preserved separately; current table values use the corrected source identity. The current shared pixel backend additionally verifies a wrapped gray8 boundary regression and uses CTU16 for new gray8/RGB8 streams. New byte-plane archives declare version-4 compatibility; version-3 archives still decode through their original profile, and native10/12 keep their CTU32 metadata. The geometry quantizers, exact anchors and row maps remain with the geometry adapters. Trusted FFmpeg identity is checked again before public results are returned.

This is a trajectory adaptation inspired by PLAS plus video coding, rather than a reproduction of a complete Gaussian compressor. It handles XYZ only; Gaussian scales, rotations, opacity, appearance and rendered-quality evaluation remain outside this codec. The current format requires the trusted FFmpeg executable to match the SHA-256 recorded during encoding. Decoding needs no PLAS, Torch, original source arrays or GPU.

<a id="temporal-allocation"></a>
## Temporal allocation, step by step

### Propose, quantize, decode, then admit

For one uninterrupted visible run, candidate breakpoints are original sample indices. First quantize canonical endpoint positions. For each candidate interval, try degrees 0 through 3 using deterministic endpoint-constrained least squares. Quantize the handles, reconstruct at the original clock and cast to the source dtype. Admit the lowest-degree proposal whose maximum Euclidean error passes.

```math
u=\frac{t-t_a}{t_b-t_a},\qquad q=\frac{r\epsilon}{\sqrt{D}}.
```

The ratio `r` belongs to the recorded profile. The controlled allocation/shared-knot studies use `r = 0.5`; do not assume every API or other codec has that default. Actual decoded auditing accounts for approximation, quantization and floating-point casting together.

For a quadratic, the curve combines quantized controls `P0,P1,P2` with weights `(1-u)^2`, `2(1-u)u` and `u^2`. Shared canonical endpoints make adjacent pieces position-continuous within a visible run. Tangents may change at a breakpoint, which can represent a corner. This is not a promise of C1/C2 spline continuity, an explicit corner detector, or permission to bridge a visibility gap.

An LS proposal is not a complete coefficient-feasibility oracle. Another polynomial can satisfy the error ceiling when that proposal fails. Consequently the allocator's exactness is conditional on its admitted finite graph, not on every possible polynomial or quantized endpoint choice.

### The byte graph

Create a directed edge from sample `a` to `b` for each admitted span. The edge records its chosen degree and controls. A degree-`d` native span stores an int32 end index, one degree byte and `d` coordinate vectors beyond its shared starting point. With `D` coordinates and `w` bytes per integer coordinate:

```math
c(a,b)=5+d(a,b)Dw.
```

The run seed and fixed metadata do not depend on the path. The shortest-path recurrence is therefore:

```math
C(0)=0,\qquad C(b)=\min_{(a,b)\ \mathrm{admitted}}\left[C(a)+c(a,b)\right].
```

A computer science graduate can read this as dynamic programming on a DAG: process endpoints in time order, retain the best predecessor, then backtrack. In XYZ/int32 storage, a line costs 17 variable bytes, a quadratic 29 and a cubic 41. A farthest-reach greedy choice can use a cubic followed by a line, while another path uses two lines. Their variable costs are 58 and 34 bytes. This conditional graph example explains why the farthest feasible span need not minimize storage.

For runs of at most 64 samples, the native DP considers every interval. Longer runs use a bounded family: short spans up to `max_span`, geometrically doubled longer lengths and spans ending at the last sample. Greedy and DP comparisons must use the same family. A count-first DP optimizes a different objective. The default whole-field temporal profiles use greedy fitting; DP is an explicit option, not the cause of every shipped result.

![Polynomial spans and an admitted-edge DAG. This is a schematic explanation, not a newly measured fit.](assets/temporal.svg)

### Entropy coding changes the question

Zstd can favor repeated records, byte patterns or a different layout. The path with the least additive record cost need not have the smallest final compressed packet. A bounded K-best method keeps several additive paths, serializes complete candidates and reranks their actual byte lengths. It preserves a seed witness and uses stable ties. This is a finite heuristic; it does not make entropy-coded size additive or establish a global compressed-byte optimum.

LP refinement addresses a different limitation: it proposes additional controls using coordinate-minimax fits, then quantizes and audits them. Coordinatewise LPs plus rounding are not a complete joint Euclidean/integer feasibility oracle. The explicit short-window recipe keeps the LS witness when a successful final packet comparison finds no improvement. Resource/fitting exceptions can still fail the call. The measured cloth follow-up saved only 10/5/3 total bytes across its three ceilings, with substantial extra cost, so extra LP search is not a default recommendation.

Shared temporal knots impose one partition on each original-row group while keeping a degree and controls per row/span. The shared arc cost is `4 + G + 3*w*sum(degrees)` in XYZ: one common end index, `G` degree bytes and all per-row controls. Shared-additive DP is exact only on that shared admitted graph. The entropy arm reranks up to eight complete group packets and retains exact additive group/field witnesses. Difficult rows can force extra boundaries on the rest. The held-out result in [the evidence chapter](#evidence) shows why this remains an experiment.

<a id="selection"></a>
## What the selector actually does

The workflow has five stages: inspect a compatible input; propose a finite profile; encode complete candidates; freshly decode and audit potential winners; publish the smallest accepted result. Geometry summaries can guide which candidates to try, but only measured complete outputs can win. Byte ties retain the earlier configured candidate. A deadline or incomplete required comparison is recorded rather than disguised as a certified result.

The generic point selector compares bounded pilot packets and then streams its chosen method/options across the complete field. Each final packet receives its own source audit. Pilot savings do not prove the smallest full-field result or unseen-data performance. Packet width matters: a model or header amortized over 128 rows can behave differently on 32 rows. The decision warns about pilot/final context mismatch.

The optional four-member MDZ mesh selector instead measures the complete bounded field. Direct MDZ, lattice+MDZ, Morton+MDZ and Morton+lattice+MDZ compete. An optional native witness can also be audited. Its archive is an existing member packet, without an extra selector wrapper. This is separate from `trajectory/balanced` and the native mesh `balanced` profile; neither automatically runs MDZ or a thirteen-way GrowFields catalogue.

### Reuse exact work, bound unverified work

Within one request, source-identical permutations, reordered inputs or topology packets can be reused under a bounded cache reservation. Different vertex orders do not share a fitted model merely because their method names resemble each other. Nested automatic searches expose execution/cache ledgers so outer profile counts are not mistaken for numerical trial counts.

The MDZ compositions may stop private work using conservative byte lower bounds. Already serialized models, permutations and completed streams contribute known bytes; unresolved parts contribute zero. If this lower bound cannot beat an accepted incumbent, the private candidate can be marked dominated. It is not source-certified and has no winning byte/error record. Every potential smaller winner still needs fresh full acceptance.

Those bounds apply to the uncompressed outer byte domain they were derived for. Wrapping archives in a compressed envelope changes that objective: inner byte counts are not lower bounds on envelope bytes. Compaction must remain a separate measured comparison unless the bounds are rederived. Bounded selection, cache reuse and pruning save work; they do not establish a new compression mechanism.

![The finite selection workflow. Decoder dependencies and source audits remain explicit.](assets/selection.svg)

<!-- pagebreak -->
<a id="recipes"></a>
## Recipes: inspect and compress a field

### Install and discover compatible capabilities

Use Python 3.10 or newer. Linux supplies the hard process/address-space and publication primitives used by the supervised CLIs. Run commands from the repository root and use fresh output names:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python -m trajectory_agent capabilities --scope trajectory
python -m trajectory_agent capabilities --describe trajectory/balanced
```

Installation provides one command, `trajectory`, and `python -m trajectory_agent` is the same program. Its subcommands are `capabilities`, `inspect`, `select`, `compress`, `decode`, `compact`, `frame` and `player`. `compress` chooses the workflow from `--scope` (`trajectory`, `mesh`, `mesh-sequence` or `observed-field`) or, without it, from the inputs: `--block-frames` or `--codec` mean a mesh sequence, `--triangles` a mesh, identity or author-decoder options an observed field, and anything else a streamed point field. The per-workflow module commands shown below remain available and take the same arguments.

The generic profiles are `quick`, `balanced` and `thorough`; they are finite native policies, not increasing levels of mathematical optimality. Static discovery does not load numerical modules or probe optional binaries. Request a detailed card before loading a narrow experimental or authored workflow.

### A complete small point example

The example has moving objects, visibility gaps and nonuniform times. The generator refuses existing outputs. The compressor performs its own selection; an earlier `select` result is not automatically consumed as an execution plan.

```bash
python scripts/make_example.py --output-dir example-data
python -m trajectory_agent inspect example-data/tracks.npy \
  --times example-data/times.npy --valid example-data/valid.npy \
  --output-dir runs/inspect
python -m trajectory_agent compress example-data/tracks.npy \
  --times example-data/times.npy --valid example-data/valid.npy \
  --epsilon 0.005 --profile balanced -o example.trc \
  --batch-tracks 128 --threads 1 --memory-mib 2048 --work-mib 256 \
  --cpu-seconds 600 --wall-seconds 600 --output-dir runs/compress
trajectory decode example.trc -o restored.npy \
  --threads 1 --memory-mib 2048 --work-mib 256
```

For selection without full-field compression, use `python -m trajectory_agent select` with the same positions/time/mask/epsilon. Its usual pilot request is 256 tracks in 128-track tiles, capped at 65,536 track-time slots. Keep `--tile-tracks` near `--batch-tracks` where possible. Defaults cap the action at one CPU/thread, 2 GiB process address space, 256 MiB packet work and 600 CPU/wall seconds. Numerical batches are bounded; input-format and workspace preflight can still reject a request.

Inspect `decision.json` for the selected method/options, `evidence.json` for alternatives and failures, and `summary.json` for final complete bytes, identities, coverage and audits. A hard OS termination may prevent a final failure file; an incomplete run supplies no verified full-field result. Repeating a run requires new paths, rather than overwriting preserved evidence.

### A bounded native packet in Python

Use direct APIs only inside a process whose hard CPU/address-space/wall limits are installed before numerical imports. This example assumes the small in-memory arrays already fit that process:

```python
from trajectory_codec import api

packet = api.encode(
    X, times, valid, epsilon=0.01, method="greedy-mixed",
    threads=1, max_work_bytes=256 << 20, verify=True,
)
record = api.decode(packet, max_work_bytes=256 << 20, threads=1)
quality = api.audit(X, record.positions, valid, 0.01)
assert quality["passed"]
```

The common native API owns clock/mask framing. Backend arrays cannot use its reserved underscore names. A native packet does not automatically store global IDs, organ labels or faces. Use the explicit observed-field or mesh wrapper when the application needs them.

### Explicit allocation experiments

Use `method="dp-mixed"` in the native packet call for the additive byte-DAG allocator. The optional `trajectory_codec.native.temporal_refinement.encode` accepts only 1-8 tracks, 1-64 frames and 2/3 coordinates, with at most 64 MiB declared work; it returns `(packet, evidence)` and uses the ordinary native decoder. Its `lp_strategy`, candidate/solver-call budgets and LP deadlines belong in the evidence. It is a small-window research API, not the generic streaming profile.

The separate `trajectory_codec.native.shared_temporal.encode(X, times, epsilon, policy="entropy", group_size=32, max_work_bytes=256 << 20, threads=1)` returns `(field_blob, evidence)`. Use `policy="additive"` for its retained K-best seed control; `decode(field_blob, ...)` returns the typed native record. This experimental API accepts fully observed XYZ float32/64 arrays only, up to 8,192 rows and 512 frames, with groups at most 32 and K at most 8. Defaults use `max_span=16`, `quantization_ratio=0.5`, `k_paths=8`, a library wall deadline of 88 seconds, 20 million candidate fits and one billion conservative sample visits. The frozen held-out protocol raises the declared sample-visit cap to two billion before measurement; it keeps all other fixed search settings and the hard process supervisor. These caps include reconstruction refits. Shape admission does not guarantee a request fits work, fit-count or wall limits. `pack_mesh(field_blob, faces, ...)` and `decode_mesh(...)` provide the explicit topology wrapper. It is not automatically added to native or MDZ default searches.

<a id="observed-field"></a>
## Recipes: select a codec with births and retirement

Births and retirement are visibility events, not permission to remove trajectories. A row may become visible late, retire early, appear for one sample, remain entirely hidden or contain several disjoint observed runs. The observed-field portfolio retains every original row and timestamp, exact visibility, source position dtype, integer track IDs and optional organ labels. Hidden coordinates reconstruct as NaN. It never connects gaps by invented observations.

The bounded complete-field selector compares native delta, temporal, grouped and affine candidates with optional direct MDZ/HRTC and group-local MDZ spatial compositions. The `quick`, `balanced` and `thorough` profiles contain four, ten and twelve named candidates. Their shared static policy definitions drive execution and capability discovery. A missing author executable or an incompatible float64 source is recorded as an ineligible candidate; the source is never narrowed to float32. A failed numerical trial records no winning partial size. A whole-action timeout leaves an explicitly incomplete plan and supplies no certified winner.

```bash
python -m trajectory_agent capabilities --scope observed-field
python -m trajectory_agent.observed compress tracks.npy \
  --times times.npy --valid visible.npy --track-ids ids.npy \
  --organ-labels organ_ids.npy --epsilon 0.5 --profile balanced \
  --decoder mdz=/absolute/path/to/mdz_transport \
  --decoder hrtc=/absolute/path/to/hrtc_binary_io \
  --objective plain --memory-mib 768 --work-mib 256 \
  --cpu-seconds 120 --wall-seconds 120 --output-dir observed.run
trajectory decode observed.run/archive.trc \
  --decoder mdz=/absolute/path/to/mdz_transport \
  --decoder hrtc=/absolute/path/to/hrtc_binary_io \
  --output-dir decoded-observed
```

`trajectory compress` is the installed equivalent (it picks the observed-field workflow from the identity and decoder options, or from `--scope observed-field`). Omit optional files and decoder flags when absent. Missing IDs are explicitly defined as the original row indices; missing labels remain absent. Supplied native-endian signed/unsigned integer IDs and labels retain their widths and values, including uint64 IDs beyond exact float precision. Duplicate IDs, Boolean/float identity arrays and unsupported byte orders are rejected. The native transport retains its original version-1 identity bytes for uint32 IDs plus uint32 labels; a version-2 identity sidepacket represents absent labels and other integer dtypes.

Publication creates one fresh directory containing the complete archive, decision and summary only after acceptance and input-identity checks. Decoding uses the registered bounded archive interface. The native streaming file decoder and browser bundle parsers remain separate interfaces.

The default objective counts each complete plain archive. Explicit `--objective compact` compares every complete candidate after the same lossless envelope, including all framing. It does not wrap only the plain winner or reuse inner-byte dominance bounds. Stable byte ties keep the earlier configured candidate. Candidate encoding, fresh decoding, full original-source acceptance and the retained incumbent share one workspace and cumulative deadline.

The portfolio's logical MDZ policy is `adp-safe`. It selects the existing `adp-batch10` mode for the whole field when any author-eligible visibility run has 11-18 frames, and otherwise retains `adp-full`. Exact raw fallback groups are excluded from this decision. Both requested and effective profiles are recorded. This avoids an out-of-range adaptive probe in the pinned author implementation without changing its executable or numerical kernels. Explicit full-mode encoding requests on affected inputs reject before invoking the author program; old recorded archives remain decodable. Spatial archives use an explicit version-2 kind that stores the effective inner profile and policy.

MDZ spatial candidates group rows by identical contiguous observed intervals. Within each fully observed group they may apply Morton ordering, a serialized-and-decoded lattice predictor, or both; corrections are coded by the unchanged author core. A row can have different local permutations in separate runs. Exact small/singleton-group fallbacks remain in scope. Models, permutations, routes, masks, labels and fallback samples all count in storage. Models are never fitted by filling missing source coordinates, and no triangle topology is fabricated. Every accepted output still faces the original-time source-dtype Euclidean audit.

This interface deliberately bounds a complete XYZ field to at most 8,192 rows, 4,096 frames and 1,048,576 track-time slots, with at most 256 MiB declared work. Optional author transports additionally bound visibility groups and routes. Those are admission ceilings, not a promise that every shape/profile fits the budget. Use the generic native streaming workflow for larger fields; whole-field selection does not establish million-trajectory throughput.

**Fields above these limits.** `trajectory_agent.tiled_field.select_tiled_field(X, times, valid, epsilon, decoder_binaries=...)` keeps every limit above and applies the same portfolio to spatial tiles. It sorts the tracks along a Morton curve of their first observed position, cuts the order into equal runs (by default as many tracks as fill 524,288 track-time slots, where the MDZ compositions still fit the 256 MiB tile workspace) and runs one complete selection per tile. Each tile has its own winner, fresh decode and audit; a tile without a winner fails the whole field. The result is one container holding the unchanged tile archives and the original row of every tile row, all counted. After packing, every tile is decoded again from the packed bytes and audited against the source. `iter_tiles(blob, ...)` decodes one tile at a time and `decode_tiled_field(blob, ...)` assembles the dense field when the declared workspace can hold it. Tiles share no model or prediction, so a field that fits one bounded selection is usually smaller there. Up to 1,024 tiles are accepted.

**Linear base for point fields.** The explicit `with-bases` profile adds two candidates to the ten balanced ones; `quick`, `balanced` and `thorough` keep their membership. `mdz-basis` fits the exact integer linear base (64 curves, the same model as the mesh selector's) inside every equal contiguous visibility interval and codes what it leaves with MDZ. `mdz-morton-basis` first reorders the interval rows along a Morton curve, so the correction is coded in spatial order. The base is decoded from its serialized integers before the correction is formed, and its bytes count per interval. Two rig rows, `mdz-rig` and `mdz-morton-rig` (64 fitted bones under the same linear base), are in the catalogue but in no profile: name them through `candidates` when a field is articulated. The two profile members were chosen on one development field, the tiled foreground Gaussian centres of one captured scene, where a rig row won no tile. On five further scenes of the same release, run once under a plan fixed beforehand, the profile's archives were 78%, 66% and 59% of the `balanced` ones at tolerances of 0.05%, 0.1% and 1% of the foreground diagonal, and 98% at 0.01%; on four fluid-particle fields it changed nothing except at the loosest of those tolerances; on GrowFields it is 58% of `balanced` at the half-unit ceiling. It costs about 13% more selection time. Pass `profile='with-bases'` to `select_field_encoder` or `select_tiled_field`, or `--profile with-bases` on the command line.

**Row identities.** An author candidate's archive returns the clock, the mask, the original row identities and the routes exactly. By default identities and routes are plain integers under Zstandard, about five bytes per row together: 17 kB for a tile of 3,500 tracks, whatever the tolerance. `identity_storage="compact"` (`select_field_encoder`, `select_tiled_field`) stores the same values as differences between successive rows in byte planes, about a byte per row; clock, mask and labels are unchanged, and every 64-bit identity round-trips. On the five captured Gaussian scenes the twelve-member selector's archives go from 3.64 to 3.41 bits per position at `epsilon` of 0.0005 diagonals (94%), and from 0.98 to 0.75 at 0.01 (77%); on GrowFields from 80,492 to 74,208 bytes at the half-unit ceiling (92%) and to 79% at the loosest. The saving is the same number of bytes at every tolerance, so it matters most where archives are small. The default stays `legacy`, which reproduces earlier bytes; native candidates have their own small identity packet and are not affected.

A tiled field with default identities (row `i` is track `i`) would still store those integers twice, as every tile's identities and as the tile's rows in the row placement. With `identity_storage="compact"`, `select_tiled_field` stores them once: the tiles number their rows from zero and the decoder puts the original numbers back from the placement (`iter_tiles` still yields original identities; identities you supply stay in the tiles). The placement itself is a partition and is kept in the smaller of two packets, each tile's ascending rows or the tile of each row; the second costs 2.3 to 2.6 bits per row on three captured scenes where the first costs 4.3 to 4.7.

**An exact base with sparse corrections.** The MDZ candidates quantize every coordinate of what a base leaves and pay for every one, including the coordinates of samples the base already places within `epsilon`. The `sparse` residual stage pays only for the others. In every visibility interval it fits an integer base (the linear base at rank 16, 32 or 64, a rig, or a rig under the linear base), decodes it, and stores a small integer correction for exactly the samples whose decoded value lies outside the tolerance. The encoder tests the float32 value the decoder will form, so the bound holds by construction; the archive is then decoded and audited like any other. Decoding is integer arithmetic and a fixed sequence of double-precision operations: the same bits on every machine and no external program.

Two things are chosen inside a row by measured bytes instead of by more candidates. The step of the base's coefficients: a coarser base is cheaper and leaves more to correct, so one fit is serialized at steps of 1, 2, 3, 4 and 6 tolerances, from fine to coarse, until a coarser one no longer pays. And the storage of the coefficients: as they are, or as differences from the mean of earlier rows. For a point field those are the four earlier rows nearest in the three leading coefficients, which are close to the rows' positions and which the decoder has first, so it rebuilds the same graph and nothing is stored for it; rows then need no stored Morton order to be coded well. On a mesh they can also be the neighbours along the triangles.

Rows are named by their path, `morton+basis32+sparse`; `trajectory capabilities --describe observed-field/base-sparse` lists the two orders and eleven bases that make the 22 of them. Four profiles use them. `with-sparse` puts five sparse rows next to the seven dense candidates that still win somewhere (strict fluids, the tightest and the loosest tolerances). `with-sparse-rig` is its counterpart for articulated fields such as the tiles of a large mesh: nine rows, two of them on one rig, which is fitted once. `sparse` and `sparse-rig` are the same two profiles without the rows that need an installed program, so `decoder_binaries` can be left out altogether:

```python
from trajectory_agent.tiled_field import select_tiled_field, decode_tiled_field
blob, plan = select_tiled_field(
    X, times, valid, epsilon, profile="sparse", identity_storage="compact")
field = decode_tiled_field(blob)
```

Measured with `select_tiled_field(..., profile="with-sparse", identity_storage="compact")` on the five captured Gaussian scenes (393,883 foreground tracks, 150 frames, 115 tiles; not the scene the stage was designed on, though all five have been used for earlier profiles): 7.04, 2.30, 1.33 and 0.27 bits per position at `epsilon` of 0.0001, 0.0005, 0.001 and 0.01 foreground diagonals, where the twelve-member `with-bases` selector recorded 8.15, 3.64, 2.43 and 0.98. The archives are 86%, 63%, 55% and 27% of the size. `profile="sparse"` gives the same archives at the three looser tolerances and is 5.5% larger at 0.0001, where an MDZ candidate still wins a quarter of the tiles. On four fluid-particle fields the stage changes nothing at 0.0001 and 0.0005, where the temporal native codec wins, and gives 96.5% at 0.001 and 61% at 0.01. On GrowFields, a development field, the half-unit ceiling takes 38,983 bytes (1.32 bits per position) where `with-bases` took 80,492; the selection takes about ten seconds and decoding 0.06.

Twenty Gaussian and sixteen fluid selections, none failed. The time needs watching: a tile has 120 seconds for all its candidates, and on slow cores with eight to sixteen selections running at once the slowest Gaussian tile took 70 of them and the slowest fluid tile 106; the strictest tolerance was run on fast cores, where a tile takes about half as long. A tile that runs out fails the whole field, so on a slow or busy machine read the tile times in the plan before relying on a profile.

### Engineering validation on the complete GrowFields bake

The guarded-policy run compares all ten balanced candidates separately, then runs the actual selector for plain and compact objectives. All twelve cases pass at a maximum Euclidean error ceiling of 0.5 source units, retaining all 2,981 rows, 97 timestamps and 236,045 observed positions, including the late-born 13-frame group. Original signed labels, uint32 row IDs and visibility are exact. This known bake primarily tests births; synthetic contract tests additionally cover retirement, repeated gaps, singleton and entirely hidden rows.

<!-- generated:table:observed:start -->

| Objective / chosen member | Bytes | Max L2 | RMS | E (s) | D (s) |
| --- | --- | --- | --- | --- | --- |
| Plain / temporal | 138915 | 0.499988 | 0.266751 | 9.698 | 0.103 |
| Compact / grouped motion | 114260 | 0.499988 | 0.266751 | 9.766 | 0.106 |

<!-- generated:table:observed:end -->

E measures the complete selection plus fresh common decoding and independent acceptance. D is the median of three source-free replays after one warm decode, with original arrays loaded only afterward. Imports, input/hash I/O and the common tiny native warmup are outside E but inside the hard action budget. This is a separate engineering timing/identity cohort from the historical table: labels retain their original signed dtype, and MDZ uses the guarded policy. Do not pool the timings or compare inner bytes with complete envelopes. The compact winner is selected by measuring every framed candidate; framing only the plain winner would yield 115,154 bytes instead of 114,260.

Every phase uses one CPU/thread, a 256 MiB declared workspace, 768 MiB worker address space and 120 CPU/wall seconds; an optional serial author child has its own 768 MiB cap. The study also has a 600-second wall limit and a 2 GiB monitored disk cap. Source identities and executable hashes are frozen before measurement and rechecked afterward. See [all twelve points](../benchmarks/observed-field/points.csv), [the summary](../benchmarks/observed-field/summary.json) and [portable receipts and measured source](../benchmarks/observed-field/metadata-evidence.zip). This validates compatibility and complete-byte selection on this bake, rather than establishing unseen-data generalization or optimality over every encoder.

### Optional GPU PLAS plus HEVC candidate

The explicit `with-video-cuda` profile adds one upstream GPU PLAS plus HEVC candidate to the ten balanced candidates. Existing `quick`, `balanced` and `thorough` profiles keep their membership. Supply a trusted FFmpeg build with `libx265`, and a separate installed Python environment with CUDA PyTorch, Kornia and the pinned upstream PLAS source. No packages are installed by the encoder. Static discovery lists dependencies without probing the GPU; the references and license notice below give the exact upstream pin.

```bash
python -m trajectory_agent.observed compress tracks.npy \
  --times times.npy --valid visible.npy --epsilon 0.5 \
  --profile with-video-cuda --decoder hevc=/absolute/path/to/ffmpeg \
  --plas-python /absolute/path/to/cuda-environment/bin/python \
  --memory-mib 8192 --work-mib 256 \
  --cpu-seconds 120 --wall-seconds 120 --output-dir video.run
trajectory decode video.run/archive.trc \
  --decoder hevc=/absolute/path/to/ffmpeg --output-dir decoded-video
```

Add identity and other optional decoder flags when available. A missing optional engine is recorded; CUDA failure never silently invokes CPU PLAS. The separate `with-video` profile requests the NumPy/SciPy CPU port and needs no CUDA interpreter. The older native ordering option named `plas` is a different tile heuristic, not either full-grid implementation.

The ordinary 768 MiB process default is unchanged. GPU preprocessing needs an explicitly declared 8 GiB hard address-space ceiling for Torch/CUDA library mappings; the parent codec's auxiliary workspace remains capped at 256 MiB, separately from the helper's host address-space cap. The CLI's explicit `--memory-mib 8192` sets both soft and hard worker limits to 8 GiB. The helper uses one CPU and limits the PyTorch caching allocator to 512 MiB. That GPU cap excludes CUDA context/driver allocations and other allocators; allocated/reserved peaks are recorded. FFmpeg children retain their own 768 MiB address-space cap and one encoder thread. Actual upstream sorting keeps its convergence schedule and is externally deadline-bounded. The CPU port instead has explicit loop caps and is not bitwise equivalent to upstream CUDA.

For a complete fully observed fixed-topology mesh, the Python `trajectory_codec.video.reference_hevc.encode` API accepts `triangles=faces`, `ordering="plas-cuda"` and `plas_python=interpreter`; omit observed-field IDs and labels. It produces a registered mesh record with exact original topology. Both transports are experimental, bounded complete-field branches, not streaming million-row encoders or browser video players.

<a id="archive-decoding"></a>
## Recipes: decode, compact and preserve identity

The common bounded archive facade reconstructs registered formats without original coordinates. Successful source-free decoding verifies structure and stored identity; it cannot independently certify source distortion. Decoder software is selected through a fixed product whitelist and trusted caller-supplied dependency paths, never through an arbitrary archive-named module or program.

```bash
trajectory decode accepted.trc --output-dir decoded-example \
  --memory-mib 768 --work-mib 256 --disk-mib 128 \
  --cpu-seconds 90 --wall-seconds 90
trajectory decode hrtc-example.trc --output-dir decoded-hrtc \
  --decoder hrtc=/absolute/path/to/hrtc_binary_io
```

`python -m trajectory_agent.archive_cli` is equivalent. The caller may provide the `mdz`, `hrtc`, `pfpl`, `sperr`, `mixpiece` and `hevc` families once each. The adapter checks executable/dependency identities. Native-only archives need no authored executable. Optional binaries are not bundled simply because their capability cards are listed. The `hevc` family means a trusted FFmpeg executable; it does not select a GPU decoder.

Every successful file decode writes `X.npy`, `times.npy` and `metadata.json`. Depending on the actual format, it also exports visibility, explicit IDs, labels, triangles or coverage flags. It does not fabricate missing fields. The manifest lists output shapes/dtypes/hashes, installed limits and `original_source_error_reaudited=false`.

```python
from trajectory_agent.archive import decode_archive
record = decode_archive(
    archive_bytes, decoder_binaries={"mdz": binary},
    max_work_bytes=256 << 20, wall_seconds=88, threads=1,
)
```

The in-memory inner record is at most 64 MiB. This route is distinct from native file streams, indexed sequences and browser bundles. The installed `trajectory decode` command reads the file magic and sends a native stream, an indexed sequence or a complete archive to its own decoder.

### Optional lossless compaction

```bash
trajectory compact accepted.trc -o compact.trc
trajectory decode compact.trc --output-dir decoded-compact
```

The version-1 `TRCENV01` envelope preserves every accepted inner byte and checks exact lengths, CRCs, SHA-256 and the bounded Zstd frame. It adds no geometry loss and performs no original-source audit. It always creates an envelope, even when larger. Compare complete input/output lengths. Recursive envelopes, streams and `.mseq` inputs are excluded. Wrapping a selector's winner does not prove the best compact candidate.

File actions use fresh supervised workers, one CPU/thread, bounded staging and new-output publication. The default worker address-space cap is 768 MiB, work 256 MiB, disk 256 MiB and CPU/wall 90 seconds. Parent and optional author-child ceilings are separate. Existing outputs and path collisions fail; insufficient resources are recorded rather than silently enlarged.

<a id="mesh-sequences"></a>
## Recipes: meshes and long sequences

### A complete small mesh

A mesh input is C-order `(vertices,frames,3)` float32/64, with integer `(faces,3)` triangles and a shared float64 clock. Every vertex exists at every frame and topology is fixed. The native mesh `quick`, `balanced` and `thorough` profiles are separate from generic point profiles.

```bash
python scripts/make_mesh_example.py --output-dir mesh-example
python -m trajectory_agent.mesh compress mesh-example/X.npy \
  --triangles mesh-example/triangles.npy --times mesh-example/times.npy \
  --epsilon 0.002 --profile balanced -o mesh-example.mtrc \
  --output-dir mesh-example.run --memory-mib 2048 --work-mib 256 \
  --cpu-seconds 600 --wall-seconds 600
```

This interface materializes a bounded complete reconstruction and caps dimensions/work. It is not the million-row streaming route. Its position bound also bounds corresponding barycentric points on the original triangles at sampled frames; it does not certify normals, flips or self-collisions.

### Optional authored MDZ selection

Build the pinned MDZ transport using the preserved [driver/build instructions](../../benchmarks/reference_drivers/README.md). Install process limits before importing numerical code. On a compatible complete float32 field:

```python
from trajectory_codec.author import reference_mdz_pipeline

blob, evidence = reference_mdz_pipeline.encode_candidate(
    X, times, faces, epsilon=epsilon, binary=binary,
    model_profile="lattice", ordering_profile="morton",
    combined_profile="morton-lattice", model_storage="auto-bitplanes",
    basis_profile="basis64", rig_profile="rig64-basis64",
    max_work_bytes=256 << 20, wall_seconds=88,
)
record = reference_mdz_pipeline.decode_archive(blob, binary=binary)
```

This is the current six-member selector. Its first four members (the three `*_profile` compositions and direct MDZ) are the four-member selector marked as shipped in the mesh tables, which were measured before the two bases existed; drop the last two options to reproduce those points. Count the returned complete archive and the entire measured search. Inspect its candidate ledger rather than inferring the chosen branch from separately timed component sizes. The [MDZ attribution](../demos/cloth/mdz-hybrids/attribution.md) distinguishes author prediction/quantization/coding from our wrappers and transport.

**The two bases.** The last two members are off unless named and compete like the others. `basis_profile="basis64"` puts an integer linear base under the MDZ correction. `rig_profile` fits a rig to the field (rigid bones, up to four convex weights per vertex, rest pose from the first frame) and stores it as integers: `rig16` to `rig128` are the rig alone, `rig16-basis64` to `rig128-basis64` add the linear base on what the decoded rig leaves. The decoder rebuilds both bases with integer products and a fixed order of double-precision operations, with no trigonometric function, so the correction is formed against the same base everywhere. On development data (24 parts of real captures and 6 animated characters, already used to develop other members, so not a held-out result) `rig64-basis64` made the selected archive 11% and 15% smaller than the selector with the linear base alone at `epsilon` of 0.0005 scene diagonals, and changed nothing on six cloth simulations. Fitting dominates the time: budget 20 to 60 CPU seconds for a 5,000-vertex, 200-frame field and raise `wall_seconds` accordingly, because a timeout ends the whole selection. A rig that ships with the data cannot be supplied yet; only fitted rigs are stored.

**Triangles.** Every mesh archive carries the triangle list exactly. By default it is the `(faces, 3)` index array under Zstandard, about 38 bits per triangle on the meshes measured here, which is a quarter of a character archive at tight tolerances and more at loose ones. `topology_storage="compact"` (the MDZ selector and its members) keeps the list bit for bit, row order and corner order included, and stores the smallest of three packets: the default one; differences between corners and between successive triangles; or, for each corner, its position among the vertices already known to share an edge with the previous corners, which the decoder rebuilds from the triangles it has decoded. That costs 16 to 22 bits per triangle. With it the six-member selector's archives are 86% of their size on six animated characters and 96% on six cloth simulations at `epsilon` of 0.0005 diagonals, 76% and 86% at 0.01, and 88% on nineteen further characters and 89% on five classic mesh animations at 0.0005; 47 fields at 8 or 13 tolerances, no failure, no change of winner. The default stays `legacy` so that earlier archives and recorded sizes are reproduced byte for byte; both packets decode through the same route.

**Staged pipelines.** The members above are points in a larger space. A composition around MDZ is a path through three stages: an order of the vertices (`given` or `morton`), a stack of bases (none, the lattice, the linear base at rank 16, 32 or 64, a rig of 16 to 128 bones, or a rig followed by the linear base), and the coder that bounds what is left. The catalogue generates one row for every combination and names it by its path, for example `morton+rig64+basis64+mdz`; `trajectory capabilities --describe mesh-staged/portfolio` lists the axes and all 26 rows. `select_staged_mesh` measures a profile of at most twelve of them in the same search loop as every other scope: each pipeline is encoded, decoded through the public decoder and audited, so every row has a size on record, and the winner is decoded and audited once more.

```python
from trajectory_agent.staged_mesh import select_staged_mesh
blob, plan = select_staged_mesh(
    X, times, triangles, epsilon,
    decoder_binaries={"mdz": "/abs/path/mdz_transport"}, profile="six")
```

```bash
trajectory compress X.npy --triangles F.npy --epsilon 0.002 \
  --pipelines six --decoder mdz=/abs/path/mdz_transport -o mesh.trc
```

`six` is the six members of the nested selector in the same trial order; with `topology_storage="legacy"` it returns that selector's bytes exactly, and by default it uses the compact triangle packet. It measures every pipeline in full instead of stopping one that cannot win, so it takes about one and a half times as long. What pipelines share is computed once per selection: the Morton order, the triangle packet, and a rig that several stacks start with.

`dense` adds six rows chosen on the twelve development meshes: ranks 16 and 32, a rig of 32 bones alone and under the linear base, a rig of 16 bones under the linear base, and a rig of 64 bones without the linear base. On those meshes it is 93 to 99% of `six` on cloth and 92 to 99.6% on characters, depending on the tolerance. On data it was not chosen on (nineteen further characters and five classic animations, 140 selections, none failed) it is 99.3 to 100% of `six` at `epsilon` of 0.0001 to 0.0005 diagonals, 98.0 to 99.7% at 0.001 and 94 to 98% at 0.01, for up to twice the selection time. The eight further pipelines we measured, a Morton order over each base among them, add 0.3% more on the development meshes on average and at most 1%. The space around the six members is therefore nearly flat: use `six`, and `dense` when encoding time is free and the tolerance is loose. The same sweep on point fields (other ranks and rigs inside each visibility interval) found at most 1.1%, and `with-bases` is unchanged.

**The sparse stage on meshes.** The same residual stage as for point fields (an exact base with sparse corrections, described under the observed-field recipes) is the third value of the residual axis: `basis64+sparse`, `rig64+basis64+sparse` and twenty more rows, 48 with the MDZ ones. A mesh archive of this stage holds its triangles in the compact packet and uses them a second time: the coefficients of a vertex are predicted from its neighbours along the triangles when that is smaller. The profile `with-sparse` is the six MDZ pipelines of `six` and six sparse rows; `sparse` is the six sparse rows alone and needs no decoder binary:

```python
from trajectory_agent.staged_mesh import select_staged_mesh
blob, plan = select_staged_mesh(X, times, triangles, epsilon, profile="sparse")
```

```bash
trajectory compress X.npy --triangles F.npy --epsilon 0.002 --pipelines sparse -o mesh.trc
```

Measured on meshes the stage was not designed on (fifteen further characters with new subjects, three with known rigs in new motions, and sixteen vertex ranges of five classic animations; 136 selections, none failed), the six sparse rows alone give 4.35, 2.24, 1.72 and 0.78 bits per position on the new subjects at `epsilon` of 0.0001, 0.0005, 0.001 and 0.01 diagonals, where the six MDZ pipelines give 5.67, 2.97, 2.28 and 1.17: archives of 77%, 75%, 75% and 67% of the size. On the known rigs they are 78%, 76%, 75% and 62%, and on the classic animations 79%, 75%, 73% and 69% (5.73, 3.60, 2.97 and 1.82 bits against 7.24, 4.79, 4.06 and 2.66). Both sides use compact triangles. One more character, on which the prediction from triangle neighbours was designed, gives 81%, 77%, 76% and 77%. In an earlier run of `with-sparse` on the same meshes, before the coefficient prediction existed, no MDZ pipeline won any of the 140 selections; that is why `sparse` is offered on its own. A selection takes 24 to 52 seconds on these meshes.

On the twelve development meshes the sparse rows are 76%, 75%, 75%, 58% and 49% of the six on characters at 0.0001 to 0.05 diagonals, and 97%, 85%, 76%, 52% and 43% on cloth. At 0.0001 an MDZ pipeline is still the smaller one on two of the six cloth fields, so use `with-sparse` when the tolerance is that tight and the motion is not articulated. After this stage the base model is about three quarters of a character archive at 0.0005 diagonals, the triangles a seventh and the corrections less than a tenth; further work on meshes belongs in how the model is stored.

**Meshes above the vertex limit.** The selectors admit 8,192 vertices. No order or base of the staged pipelines reads the triangles, so a larger mesh is cut like a large point field and its triangle list is not cut at all:

```python
from trajectory_agent.tiled_mesh import select_tiled_mesh, decode_tiled_mesh
blob, plan = select_tiled_mesh(
    X, times, triangles, epsilon,
    decoder_binaries={"mdz": "/abs/path/mdz_transport", "hrtc": "/abs/path/hrtc_binary_io"},
    profile="with-rig")
mesh = decode_tiled_mesh(blob, decoder_binaries={"mdz": "/abs/path/mdz_transport"})
```

The vertices go through `select_tiled_field`: tiles of neighbours, one complete observed-field selection per tile, each with its own winner, decode and audit. The triangles are stored once for the whole mesh in the compact packet, in their original row order, corner order and integer type, so none is lost or stored raw because its corners lie in different tiles. The vertices can be cut along a Morton curve of the first frame or in their given order; by default the cut that separates fewer triangles is taken, which needs no encoding (a mesh whose vertex numbering follows its limbs is better cut as given). Tiles use the compact identity packet. The complete archive is decoded once more and every vertex sample and the triangle bytes are compared with the source. `with-rig` offers a fitted rig to every tile; `with-bases` is the default.

Measured on whole meshes that we had previously cut by hand into ranges of the vertex list (crossing triangles stored raw, six-member selector per range): five classic animations of 8,431 to 42,321 vertices need 6.26, 3.89, 3.14 and 1.92 bits per position at `epsilon` of 0.0001, 0.0005, 0.001 and 0.01 diagonals, where the hand cut needed 7.85, 5.40, 4.68 and 3.27 (7.24, 4.79, 4.06 and 2.66 with compact triangles); ten captured sequences of 10,002 vertices need 10.32, 4.52, 3.01 and 0.99, where the hand cut needed 12.40, 6.00, 3.81 and 1.29. Sixty selections, none failed; the slowest tile took 94 of its 120 seconds on a slow core. The captured sequences were development data for the rig and the classic ones had been run once before, so these are not held-out numbers, and the two cuts differ in several things at once (tile shape, triangle and identity packets, candidate list). Tiles share no model, so a mesh that fits one selection is better left whole.

With the sparse stage the same whole meshes need less. `profile="with-sparse-rig"` gives 4.79, 2.81, 2.23 and 1.14 bits per position on the five classic animations at the four tolerances (76%, 72%, 71% and 60% of the `with-rig` figures above) and 9.64, 3.20, 1.87 and 0.59 on the ten captured sequences (93%, 71%, 62% and 60%). `profile="sparse-rig"`, which needs no decoder binary, gives the same archives except on the captured sequences at 0.0001 diagonals, where it is 0.1% larger. Both profiles, 120 selections, none failed, the slowest tile 49 seconds on a fast core. A tile has 120 seconds for all its candidates: an earlier `with-sparse-rig` of twelve rows with four rig fits ran out of them on 13 of these 15 meshes on slow cores, which is why the profile has nine rows and its two rig rows share one fit. These meshes have all been used before, so the figures are not held-out ones.

### Longer sequences and seeking

Temporal blocks keep every original frame and use the same absolute epsilon across blocks. They trade metadata/model duplication against bounded work and random access:

```bash
python -m trajectory_agent.mesh_sequence compress X.npy \
  --triangles triangles.npy --times times.npy --epsilon 0.005 \
  --codec temporal --block-frames 64 --memory-mib 768 --work-mib 256 \
  --cpu-seconds 600 --wall-seconds 600 -o sequence.mseq
python -m trajectory_agent.mesh_sequence inspect sequence.mseq
python -m trajectory_agent.mesh_sequence frame sequence.mseq \
  --index 120 -o frame.npy
python -m trajectory_agent.mesh_sequence decode sequence.mseq \
  --output-limit-mib 1024 -o restored-sequence.npy
```

Native choices include `temporal`, `delta`, `mesh-graph` and `mesh-balanced`. Authored `mdz`, `mdz-joint`, `mdz-selector` and `pfpl` require compatible float32 data and `--binary` pointing to the pinned executable. A block remains an existing complete mesh payload; global index/clock/topology and duplicated payload metadata all count.

`inspect` checks index/metadata integrity, not every unread payload. Frame seeking checks the requested payload. Full decoding preserves global shape, dtype, exact clock, original frame ownership and faces. Blocks own nonoverlapping original ranges, including a possible singleton final block. Bounded NPY time-window reads avoid mapping a complete long source file. Library readers still need a hard whole-action supervisor around callbacks/output.

<a id="playback"></a>
## Playback and smooth slow motion

The native player serves bounded packet previews on loopback. It draws positions/trails with stable IDs and does not connect visibility gaps:

```bash
python -m trajectory_agent.player serve --archive-dir /path/to/archives \
  --port 8767
python -m trajectory_agent.player export field.trc -o preview.tview \
  --packet 0 --max-tracks 512
python scripts/build_player.py --output public --standalone player.html
```

The portable `TVIEW001` preview stores a bounded visualization window, with float32 display positions, clock and coverage information. Its size is not the complete native archive size. A float64 source can incur an additional display cast; the player reports that distinction. The standalone page needs no remote scripts, but an ordinary native archive still uses the local Python decoder rather than acquiring a browser decoder automatically.

The separate GrowFields browser page can evaluate its stored quantized polynomial controls between baked times, including slow motion, with births/gaps intact:

```bash
python scripts/build_growfields_demo.py --output public/growfields \
  --standalone growfields-playback.html --without-reference
```

Its measured 177,001-byte playback bundle is a different format/objective from the native archives. Compression error is against the neural model's bake, separate from that model's reconstruction error against scans. The packaged example is a reduced local training demonstration, not an author checkpoint or a reproduction of the paper's accuracy.

Mesh comparison exports use `MVIEW001`, containing dense original and decoded display positions plus clock/topology. They are useful for surface overlays and error colors, not a new compressed storage result. Their default between-frame interpolation is linear; the native polynomial controls are not retained by that comparison format.

For indexed sequences, `frame --time 12.35` linearly interpolates adjacent canonical decoded frames, including across block boundaries. Smooth time queries do not establish a bound against unknown continuous original motion. Original sample comparisons remain the fidelity certificate. Keep preview sampling, application download bytes, compression bytes and source accuracy separate.

<a id="evidence"></a>
## Read the measurements fairly

### Current three-dataset refresh after contract cleanup

The [latest source-bound R-D study](../benchmarks/unified-current/index.html) uses the same one GrowFields bake, six cloth fields and six DeformingThings4D fields, with the same 47 original input identities. Gaussian package experiments are outside this round. The current selectors are freshly encoded at five strict and eight coarse settings; retained reference geometry is separately decoded, given lossless identity framing if needed, and fully audited again. New byte-plane version-4 controls are freshly encoded at the original middle bound. Retained packets receive new adaptation/decode receipts and no inherited encoding-time measurement.

Each cohort keeps its own exact source snapshot. A neutral disk-inventory helper and study supervision were refined after the selector study; numerical codec and selection sources stayed unchanged. The incomplete first coordinator run is preserved as a diagnostic and contributes no points. From the later retained batch, 660 individually successful mesh cases were independently closed with source, input, dependency and phase-witness checks before correcting an old GrowFields descriptor convention; the remaining 179 cases use a separate complete run. The original failed batch is never relabelled complete.

| Dataset | Method | Complete MB | RMS (%D0) | Verified E (s) | New cold D (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| GrowFields | **★ Current selector** | 0.139 | 0.2626 | 10.27 | 0.414 |
| GrowFields | PLAS + HEVC byte planes · v4 | 0.239 | 0.2824 | 4.77 | 0.362 |
| Cloth | **★ Current selector** | 3.351 | 0.0285 | 25.66 | 1.613 |
| Cloth | PLAS + HEVC byte planes · v4 | 4.758 | 0.0286 | 42.28 | 3.440 |
| DeformingThings4D | **★ Current selector** | 2.360 | 0.0281 | 19.94 | 0.739 |
| DeformingThings4D | PLAS + HEVC byte planes · v4 | 4.176 | 0.0277 | 35.53 | 2.805 |

Matched maximum-error ceilings: GrowFields 0.5 source units; cloth and DT4D 0.0005 × D0. Each mesh row sums six complete fields; GrowFields is one complete bake. Actual RMS differs. MB is decimal complete archive storage. Verified E is a fresh one-run measurement including reconstruction and source acceptance. New cold D is one source-free decode call in a separate process, excluding interpreter startup and the subsequent original-source audit; it is not a historical replay median.

The [unified RMS figure](assets/rd-unified-overview.svg) and [maximum-error figure](assets/rd-max-error-overview.svg) connect measured settings with straight segments. They draw no fitted curve or ideal-mixture interpolation and promise no intermediate archive. RMS pools observation-weighted normalized MSE, then takes its square root. Maximum error takes the worst per-field normalized Euclidean maximum. These are different objectives; source-relative tolerance, visibility and complete bytes remain explicit in the tables.

The report retains MSE-, RMS- and maximum-error hull memberships as distinct calculations. Figure rings use linear RMS or maximum-error coordinates; the displayed axes are logarithmic, so the rings need not appear convex after that transform. Lossless video preserves the quantized geometry samples, rather than the original floating-point positions. Native8 exploratory points may exceed the earlier maximum-error caps even when their RMS is useful.

The following tables and timing curves retain their original numerical and source identities. They describe those earlier cohorts; the current refresh is linked above.

### Preserved matched datasets

The preserved matched cohort compares twelve mesh policies on six complete cloth fields and six complete DeformingThings4D fields, at three common maximum-error ratios. GrowFields compares thirteen candidates on one complete bake with 236,045 observed positions and visibility/organ identity. Those inputs are development-known. The table below selects representative rows at the middle mesh ceiling and the GrowFields half-unit ceiling; it is generated from the original aggregate JSON, not newly measured.

<!-- generated:table:matched:start -->

| Cohort | Method | MB | RMS (% D0) | E (s) | D (s) |
| --- | --- | --- | --- | --- | --- |
| GrowFields | Native temporal | 0.153 | 0.2626 | 0.653 | 0.090 |
| GrowFields | HRTC | 0.141 | 0.2455 | 0.490 | 0.118 |
| Cloth | Shipped MDZ selector | 3.348 | 0.0285 | 22.538 | 0.845 |
| Cloth | MDZ | 4.400 | 0.0286 | 8.586 | 0.699 |
| DT4D | Shipped MDZ selector | 2.360 | 0.0281 | 17.732 | 0.640 |
| DT4D | MDZ | 2.539 | 0.0281 | 6.928 | 0.629 |

<!-- generated:table:matched:end -->

For this matched cohort, E sums per-field medians of three verified encodes. D sums three-replay source-free decode medians. Public search, complete packet formation, fresh decode and source acceptance belong in verified E. Setup, input loading, imports, common warmup and identity hashing are recorded outside those timers. MDZ decoding includes authored process launch and temporary I/O. These are current adapter/format costs, not intrinsic author-kernel speeds.

The native packet contexts and author whole-field contexts differ. Original clocks, coverage and maximum-L2 ceilings are matched, but actual RMS, search effort and format grammar are not identical. A larger archive can attain lower RMS. This table supports scoped practical choices, not universal SOTA or an isolated proof that knot allocation caused a mesh win.

### Rate versus actual distortion

The historical RD extension covers a finite five-ceiling grid for every declared method: 12 mesh policies and 13 GrowFields candidates. The three main comparison figures use plain complete archives throughout. GrowFields compares the shipped ten-candidate observed-field selector with current native temporal and HRTC encoders; cloth and DT4D retain their original measured curves. The RD x-axis uses observation-weighted actual RMS normalized by each field's initial diagonal; the rate uses complete bits per observed XYZ vector:

```math
D_{\mathrm{RMS}}=100\sqrt{\frac{\sum_i n_i(\mathrm{RMS}_i/D_{0,i})^2}{\sum_i n_i}}.
```

<!-- generated:figure:rd:start -->

![Measured rate versus actual distortion for plain archives. Hollow stars mark shipped selectors, including coincident baseline points. Each curve joins five measured error ceilings; cloth and DT4D retain their original measurements.](assets/rd-overview.svg)

<!-- generated:figure:rd:end -->

The GrowFields panel shows five maximum-error ceilings: 0.125, 0.25, 0.5, 1 and 2 source units. Hollow stars mark the actual shipped selector. A star can overlap a comparator when the selector chooses that candidate; coincident points remain visibly marked. Selection minimizes complete bytes among accepted candidates at the requested ceiling. It does not minimize rate at a fixed attained RMS, so the selected curve need not form the lower envelope on this actual-RMS axis.

The GrowFields points use the current native representation and original signed labels. Missing standalone native/HRTC timing measurements are supplied by a bounded extension at the four non-anchor ceilings. The two half-unit standalone witnesses and five already measured plain-selector results are reused only after exact source, input, binary and archive checks. Each plotted rate, distortion and time is bound to its accepted archive; no older representation's timings are attached to a newer packet. See [the matched rate/time points](../benchmarks/rate-time/points.csv), [timing provenance and decisions](../benchmarks/rate-time/summary.json) and [portable receipts and measured source](../benchmarks/rate-time/metadata-evidence.zip). The earlier [complete plain/compact RD evidence](../benchmarks/observed-field-rd/summary.json) remains preserved separately; compact panels are omitted from the main figures.

On this bake, plain selection chooses native temporal at 0.125, 0.25 and 0.5 units, then HRTC at 1 and 2 units. These are actual finite-portfolio decisions, including all ten complete candidates per request. The preceding selector study and the new standalone timing extension retain their own timing identities and unchanged process/work limits.

The current figure omits the historical GrowFields MDZ curve. That observed transport used full-mode adaptive selection on a 13-frame visibility group, which exposes the pinned author's short-run probe issue. Its reconstruction audits passed, but those encoder results are retained as diagnostics rather than current performance evidence. Original CSV, source snapshots and archives are preserved. The new selector uses the guarded MDZ policy. The whole-field cloth and DT4D curves use longer complete fields and retain their original measured points.

The overview selects a few named families for readability; the [historical full RD CSV](../benchmarks/rd-three/rd-points.csv) preserves all 250 aggregate points, including the older GrowFields envelope comparison. The new GrowFields timing CSV is separate. Straight segments join measured points in ceiling order. They do not invent intermediate outputs or a continuous optimal frontier. Zero-error lossless points stay at zero. Missing complete-field cases cannot contribute partial winning rates.

The three mesh anchors retain their original timing cohort; two added mesh ceilings and historical GrowFields extensions have one encode per case. Do not pool those timings into a new speed claim. Historical thirteen-member GrowFields catalogue minima remain post-hoc comparisons; the new starred curves measure the shipped ten-member selector. The mesh selector's most frequent branch is Morton+MDZ in 28/60 field/bound choices, a plurality; these branches contain no temporal-knot DP.

### Rate versus encoding and decoding cost

These two figures use the same plain-archive points and rate axis as the RD figure, replacing distortion on the horizontal axis with measured seconds. Lower left means a smaller archive and less execution time. Each panel measures its own workload: one GrowFields bake or the sum of six complete cloth/DT4D fields. Compare methods within a panel. Numbers 1-5 beside shipped-selector stars identify the strictest through loosest ceilings: 0.125, 0.25, 0.5, 1 and 2 source units for GrowFields; `epsilon/D0 = 0.0001, 0.0002, 0.0005, 0.00075, 0.001` for the meshes.

<!-- generated:figure:rate-encoding:start -->

![Rate versus verified encoding time for plain archives. Lower left means less storage and faster encoding. Numbers 1 through 5 identify shipped-selector points from the strictest to the loosest error ceiling. Open circles mark reused GrowFields half-unit standalone timings; each panel has its own workload.](assets/rate-encoding-overview.svg)

<!-- generated:figure:rate-encoding:end -->

Verified encoding includes the public encoder or full selector search, complete packet formation, fresh common decoding and original-source acceptance. A baseline's standalone encoding time is distinct from the selector's full search cost. The five points change the error ceiling; they are not a fixed-quality speed frontier. Lines join points in ceiling order, even if time is nonmonotonic. Open circles distinguish the reused GrowFields half-unit standalone timing anchors. Setup, imports, input loading, common warmup and external identity hashing remain outside the recorded timers and inside resource budgets. These are recorded verified calls with the declared tiny warmup and reused timing anchors, not a controlled steady-state scaling experiment. Nonmonotonic points retain their original cohort context; identical compilation or cache state is not established for every full input.

<!-- generated:figure:rate-decoding:start -->

![Rate versus source-free decoding time for plain archives. Lower left means less storage and faster decoding. Numbers 1 through 5 identify shipped-selector points from the strictest to the loosest error ceiling. Open circles mark reused GrowFields half-unit standalone timings; identical archives share one decode witness.](assets/rate-decoding-overview.svg)

<!-- generated:figure:rate-decoding:end -->

Decoding is source-free, after one warm decode, using the median of three timed replays. When a GrowFields baseline and selector have exactly the same archive SHA-256, both curves use the same accepted decode timing witness; the original independent replay records remain preserved. Choosing an encoder does not create a different decoder for identical bytes. The MDZ-based timings include authored subprocess launch and temporary I/O. Small timing differences and nonmonotonic curves can reflect measurement noise. Mesh timing cohorts remain the recorded three-repeat anchors and single-encode extensions, rather than a newly rerun timing campaign.

### Matched PLAS plus HEVC check

<!-- generated:table:hevc:start -->

| Cohort | Method | MB | RMS (% D0) | E (s) | D (s) |
| --- | --- | --- | --- | --- | --- |
| GrowFields | Native temporal | 0.139 | 0.2626 | 3.092 | 0.101 |
| GrowFields | HRTC | 0.141 | 0.2455 | 0.671 | 0.121 |
| GrowFields | Shipped observed selector | 0.139 | 0.2626 | 9.698 | 0.101 |
| GrowFields | PLAS CUDA + HEVC | 0.236 | 0.2824 | 4.763 | 0.279 |
| Cloth | MDZ | 4.400 | 0.0286 | 8.586 | 0.699 |
| Cloth | Shipped mesh selector | 3.348 | 0.0285 | 22.538 | 0.845 |
| Cloth | PLAS CUDA + HEVC | 4.716 | 0.0286 | 42.344 | 2.928 |
| DT4D | MDZ | 2.539 | 0.0281 | 6.928 | 0.629 |
| DT4D | Shipped mesh selector | 2.360 | 0.0281 | 17.732 | 0.640 |
| DT4D | PLAS CUDA + HEVC | 4.169 | 0.0277 | 35.714 | 2.420 |

<!-- generated:table:hevc:end -->

This adds one middle-ceiling measurement, not a five-point HEVC RD curve. GrowFields uses the complete signed-label bake at 0.5 source units; the mesh datasets each sum six complete fields at `epsilon/D0 = 0.0005`. Every original observation and exact clock, visibility, identity or topology remains in scope. RMS is observation-weighted after per-field normalization, as above. Decimal MB includes every side packet, row map, anchor and video stream. Retained baseline values and timing cohorts are unchanged.

All thirteen standalone fields pass, as does the separate eleven-candidate observed-field selector run. The XYZ video adaptation uses 69.75% more complete bytes than the shipped GrowFields selector, 40.86% more on cloth and 76.61% more on DT4D. Its RMS is also different, so this is a matched-ceiling comparison rather than an equal-distortion claim. The new `with-video-cuda` selector still chooses native temporal at 138,915 B; its verified encoding takes 16.224 s and fresh decoding 0.101 s. The ten-member baseline retains its original 9.698 s timing. Additional tools increase selection cost even when the accepted packet stays the same. These results support keeping this composition optional for the tested XYZ fields.

The new branch uses upstream PLAS on an RTX A6000 and CPU libx265. E includes external Python/Torch startup, GPU sorting, quantization, lossless video encoding, per-plane byte verification, complete packet reconstruction and the extra independent original-source audit. It is one measured encode without an encoder warmup. D is the median of three source-free common decodes after one warmup; original arrays are loaded only afterward and no GPU or sorter is imported. Baseline warmups and repetitions retain their recorded cohorts. This comparison measures practical complete paths, not equal-hardware kernel speed or matched attained RMS.

The study declares one CPU/thread, 256 MiB auxiliary work, a 768 MiB soft worker address-space limit, an explicit 8 GiB hard ceiling inherited by the CUDA helper, a 512 MiB PyTorch allocator cap excluding context/driver allocations, and separate 768 MiB FFmpeg children. Each phase has 120 CPU/wall seconds; the study has 1,200 wall seconds and a monitored 2 GiB disk cap. Source/input/dependency identities are frozen before numerical execution. Failures have no accepted partial bytes. See [all table points](../benchmarks/plas-hevc/points.csv), [decisions and GPU telemetry](../benchmarks/plas-hevc/summary.json), and [frozen source and raw metadata](../benchmarks/plas-hevc/metadata-evidence.zip).

The complete corrected study takes 156.94 wall seconds and records 141.13 CPU seconds across its phases. Maximum measured individual process RSS is 1,137.01 MiB; that is not a simultaneous process-tree sum. The highest reported PyTorch allocation is 33.55 MiB, with 34 MiB reserved, separately from CUDA context/driver memory and the 8 GiB address-space ceiling. No phase fails its resource or acceptance limits. The rejected predecessor and the insufficient no-B-frame attempt remain in the diagnostic evidence; none of their timings is substituted into this table.

<a id="hevc-crf"></a>
### Whole-sample video: CRF and the measured envelope

Lossy video should operate on whole coordinate samples rather than independently compressed high and low bytes. If an integer is `q = low + 256 * high`, changing the high byte by one changes the reconstructed integer by 256. Giving both byte planes the same CRF therefore does not give them comparable geometric precision.

The experimental `trajectory_codec.video.reference_hevc_native` representation instead maps each axis of the anchor-relative residual field into a native 12-bit video sample. Here *native12* names the video sample depth; this remains an FFmpeg/libx265 backend. Find the minimum `low` and maximum `high` over original visible residuals, then use `step = (high - low) / 4095`:

```math
q=\operatorname{round}\left(\frac{r-\mathrm{low}}{\mathrm{step}}\right),\qquad \widehat r=\mathrm{low}+\mathrm{step}\,\widetilde q.
```

The encoder submits `q` as gray12 images; the decoder obtains video-reconstructed integers `q_tilde`. A constant axis needs no video stream. Exact first-observed anchors restore the first observations directly; subsequent observations use the decoded residual samples. The exact clock, visibility, IDs, optional labels or topology and row map remain charged side information. Ghost and hidden image pixels may change during lossy video decoding, but never become observations. Stored plane hashes describe the actual decoded video samples, not the pre-video integers.

Twelve-bit quantization alone contributes up to half a step per axis before floating-point effects. CRF adds another error term with no position-space maximum guarantee. The encoder therefore freshly decodes and checks every original visible XYZ vector after casting to the original dtype. It rejects a tolerance violation with diagnostics and no accepted archive. It never clips source geometry or retries a different quality automatically. The separate native10 control is tested but is not swept here.

The predeclared experiment uses all thirteen original fields and six fixed settings: lossless video, then CRF 0, 8, 16, 24 and 32. All share the same 12-bit mapping. Lossless video still includes the geometry quantization; CRF 0 is a separate coding setting, not a synonym for the lossless control. Each point must pass the existing RD grid's loosest maximum-error ceiling: 2 source units on GrowFields, or `0.001 * D0` on every mesh field. Actual RMS and maximum errors are reported. A mesh aggregate requires all six fields; failed settings cannot borrow the successful subset.

<!-- generated:table:crf:start -->

| Cohort | Video mode | MB | RMS (% D0) | Max (% D0) | MSE hull |
| --- | --- | --- | --- | --- | --- |
| GrowFields | lossless | 0.385 | 0.024928 | 0.043066 | extension |
| GrowFields | crf0 | failed (0/1) | - | - | excluded |
| GrowFields | crf8 | failed (0/1) | - | - | excluded |
| GrowFields | crf16 | failed (0/1) | - | - | excluded |
| GrowFields | crf24 | failed (0/1) | - | - | excluded |
| GrowFields | crf32 | failed (0/1) | - | - | excluded |
| Cloth | lossless | 5.408 | 0.016394 | 0.044952 | no |
| Cloth | crf0 | failed (0/6) | - | - | excluded |
| Cloth | crf8 | failed (0/6) | - | - | excluded |
| Cloth | crf16 | failed (0/6) | - | - | excluded |
| Cloth | crf24 | failed (0/6) | - | - | excluded |
| Cloth | crf32 | failed (0/6) | - | - | excluded |
| DT4D | lossless | 5.239 | 0.0081415 | 0.020642 | no |
| DT4D | crf0 | failed (0/6) | - | - | excluded |
| DT4D | crf8 | failed (0/6) | - | - | excluded |
| DT4D | crf16 | failed (0/6) | - | - | excluded |
| DT4D | crf24 | failed (0/6) | - | - | excluded |
| DT4D | crf32 | failed (0/6) | - | - | excluded |

<!-- generated:table:crf:end -->

The predeclared comparison contains the 55 previously plotted points and three lossless byte-plane HEVC controls. A separate metadata-only audit broadens this to **138 reference points**: all twelve complete mesh policies at five ceilings on both datasets, the fifteen current signed-label GrowFields points, and three byte-plane controls. It uses the same pinned historical RD data, preserves the original 58-point analysis, and recomputes every mesh aggregate from its six field witnesses. This broader pool matters: SPERR+lattice enters the finer-error mesh envelope. Old unsafe or differently labelled GrowFields cohorts remain excluded.

A feasible Pareto point has no measured point with both lower rate and lower distortion. A point can be Pareto-optimal yet lie above a line connecting two other points. For a mathematical convex envelope, use normalized mean squared error `D`, not RMS:

```math
(D,R)=\lambda(D_a,R_a)+(1-\lambda)(D_b,R_b),\qquad 0\leq\lambda\leq1.
```

These segments represent ideal statistical time-sharing of complete coding choices. They do not provide an intermediate archive or certify compression of an individual field at an interpolated quality. The figure maps `D` back to the familiar RMS axis, so a straight segment in MSE need not be straight in RMS. Tied points retain all method labels and shipped-selector markers. The table marks an envelope point outside the prior envelope's measured distortion support as **extension**, not evidence of an overlapping quality gain. **Pareto** means feasible and undominated but above the convex envelope.

<!-- generated:figure:hevc-crf:start -->

![Whole-sample 12-bit HEVC CRF sweep against the retained methods. L denotes lossless video on the same quantized geometry grid. Dashed envelopes are computed in normalized MSE and mapped to the displayed RMS axis; connecting segments denote ideal statistical mixtures, not available archives.](assets/hevc-crf-frontier.svg)

<!-- generated:figure:hevc-crf:end -->

**Result.** All thirteen lossless-video controls pass. All sixty-five lossy CRF cases fail their hard maximum-error ceiling, including CRF 0. Consequently only three new dataset aggregates enter the accepted-point plot. The GrowFields lossless control adds a finer-distortion range endpoint; neither mesh control lies on the broader envelope. No tested lossy CRF supplies an accepted hull improvement within the prior distortion range.

To answer the RMS-only question separately, the diagnostic plot below uses complete packet sizes and actual full-source errors measured before rejection. Every field must still have a complete produced packet and a source audit; no passing subset is used. These rejected packets were discarded and have no accepted archive identity. Their coordinates are diagnostic measurements, not available compressed outputs or successful maximum-error results. Some become mathematical RMS-only hull endpoints only after extending far outside the prior distortion range. None improves the broader envelope within its retained support.

<!-- generated:figure:hevc-crf-diagnostic:start -->

![RMS-only diagnostic sweep on a logarithmic RMS axis. Red crosses are complete produced candidates that violate the maximum-error contract and were discarded. Their apparent hull additions extend beyond the prior distortion range. Shading marks the measured reference RMS span; dashed curves describe ideal MSE mixtures only.](assets/hevc-crf-diagnostic.svg)

<!-- generated:figure:hevc-crf-diagnostic:end -->

For example, GrowFields CRF 0 produces 136,706 diagnostic bytes at RMS 0.434835 source units, but its maximum error is 6.904544 against a 2-unit ceiling. It lies 17.28% above the old ideal envelope at that MSE. The lossy mesh settings' worst-error/cap ratios range from 41.6 to 1,811.5 on cloth and 29.1 to 422.2 on DT4D. A lower byte count at these losses does not demonstrate a useful matched-fidelity improvement.

A small follow-up replays the accepted GrowFields lossless packet without original-array loading or a GPU refit. CRF 0 with default tuning, CRF 0 with PSNR tuning, and constant-QP0 with PSNR tuning all remain outside the 2-unit cap. Triangle inequalities with the already source-audited lossless witness give original-source maximum-error lower bounds of 6.883, 6.575 and 2.698 units respectively. QP CSVs confirm that CRF 0 varies frame QP up to 14, whereas the QP0 control uses zero on every frame. CRF and even QP0 are lossy modes, not a numerical lossless promise. These three diagnostic controls take 1.96 s, peak at 88.9 MiB, and justify stopping this round without another full sweep.

The CRF study uses one CPU/thread, 256 MiB auxiliary work, a soft 768 MiB/hard 8 GiB worker address-space limit, a separate 8 GiB CUDA helper with a 512 MiB PyTorch allocator cap excluding driver/context memory, and 768 MiB FFmpeg children. Each complete encode/decode case shares a 180-second wall budget; the 78-case study has 3,600 wall seconds and a monitored 2 GiB disk cap. Every measured encode includes its own GPU helper startup/sort and fresh verification; grid work is not silently amortized across quality settings. A separate cold source-free decode verifies each accepted packet. These D measurements have no warmup and are separate from the earlier median-of-three timing cohort.

The [complete sweep and exclusions](../benchmarks/hevc-crf/points.csv), [raw decisions and error diagnostics](../benchmarks/hevc-crf/summary.json), [broader accepted envelope](../benchmarks/hevc-crf/frontier.json), [original 58-point analysis](../benchmarks/hevc-crf/frontier-primary.json), [RMS-only diagnostics](../benchmarks/hevc-crf/frontier-diagnostic.json), [frozen measured source](../benchmarks/hevc-crf/metadata-evidence.zip) and [postprocessing source and reviews](../benchmarks/hevc-crf/postprocessing-source.zip) retain the distinction between layout changes, CRF changes, source acceptance and mathematical interpolation. This is a finite cookbook comparison on development-known fields, not a proof of universal optimality.

For a bounded field, call `trajectory_codec.video.reference_hevc_native.encode(X, times, valid, epsilon, binary=ffmpeg, plas_python=cuda_python, bit_depth=12, crf=16, max_work_bytes=256 << 20, wall_seconds=178)`. It returns a complete accepted archive and metrics or raises on failure. Pass exact IDs/labels for observed fields, or `triangles=faces` for fully observed meshes. The common registered decoder uses `decoder_binaries={"hevc": ffmpeg}` and needs the matching executable hash, no GPU and no original source. This experimental API is not added to ordinary selector profiles automatically.

### What the controlled allocation studies show

On six eight-track/64-frame cloth windows, mixed byte DP uses 10,301 complete bytes at the middle ceiling, versus 10,651 for mixed greedy and 12,155 for mixed uniform. This is a clean same-grammar allocation ablation, not a full-field result. Linear DP can still lose after entropy coding even when its additive objective is no larger. The SplineOP representation attains different RMS/continuity/parameter storage; its larger hard-ceiling packets do not establish an inferior same-family allocator.

The LP follow-up saves five total bytes at the middle ceiling, about 0.0485%, at roughly 73 times the verified encoding cost. A real proposal limitation can exist without being the dominant storage opportunity. These negative results justify keeping additional search optional. Preserved JSON/CSV evidence is linked through the [evidence index](../evidence.md).

### Four newly held-out subjects: shared knots

Four subject-disjoint DT4D animations, selected using source identities/headers before coordinate decoding or compression, contain 1,168,635 original XYZ observations. All 72 method/field/bound cases pass. Fixed original-row groups of 32 were tested; they were not chosen by a learned coherence grouping, and these four humanoid sequences do not establish rigid-motion behavior generally.

<!-- generated:table:shared:start -->

| Method (middle ceiling) | MB | RMS (% D0) | E (s) | D (s) |
| --- | --- | --- | --- | --- |
| Independent greedy | 5.178 | 0.02320 | 4.395 | 0.351 |
| Independent byte DP | 4.959 | 0.02523 | 14.422 | 0.349 |
| Shared additive | 5.008 | 0.02060 | 4.323 | 0.112 |
| Shared entropy | 5.001 | 0.02062 | 6.052 | 0.111 |
| MDZ | 1.380 | 0.02887 | 3.603 | 0.370 |
| Shipped MDZ selector | 1.312 | 0.02886 | 10.016 | 0.376 |

Both scorecards use decimal MB (1,000,000 bytes). The held-out table is at `epsilon / D0 = 0.0005`; its E is one verified encode per field and D is the sum of three-replay medians. Its timing cohort is separate from the matched table.

<!-- generated:table:shared:end -->

The predeclared gate was at least 5% fewer aggregate complete bytes than the live selector, at no more than twice its verified encoding time, under unchanged error, coverage and resource requirements. It is missed at all three ceilings. Entropy reranking saves only 0.064-0.160% versus shared-additive, despite selecting a nonzero rank in 787/1,065 groups. Its complete archives use 3.65-3.81 times the selector's bytes at the same hard ceilings.

The shared decoder is faster in these end-to-end adapters, while its attained RMS also differs. Native layout/decoder loops and authored process/I/O costs contribute, so this is not isolated shared-knot causality. Neither raw breakpoint overhead alone nor fewer controls explains the compressed size gap. Keep the successful mechanism and the negative evidence visible without promoting it into default portfolios.

For scale, the middle-ceiling shared-entropy packets represent 14,023,620 raw float32 coordinate bytes using 8,800,032 raw control/seed bytes plus 331,847 raw end/degree bytes before their other metadata and entropy coding. The end/degree cost is only 6.35% of the raw coordinate saving. That accounting does not explain the final roughly 5.00 MB versus 1.31 MB compressed gap by itself; a joint entropy/layout attribution would require another ablation.

<a id="extension"></a>
## Extend a codec without tangling the pipeline

Start with a declared observation scope, versioned packet and source-free decoder. Add selection only after independent acceptance/evidence exists. Do not create another resource launcher, method catalogue or archive-named import mechanism inside a numerical module.

### Add a native backend

The usual numerical interface returns plain arrays and decoder details. The shared API owns clock/mask arrays and common source acceptance:

```python
def encode(X, times, valid, epsilon, *, method,
           max_work_bytes, threads=1, **options):
    # Validate options; preflight allocations; fit all decoder state.
    return arrays, {"shape": list(X.shape)}  # plus decoder-specific details

def decode(arrays, details, times, valid, *,
           max_work_bytes, threads=1):
    # Reconstruct only from serialized state, never original X.
    return positions
```

This is an interface sketch, not executable plugin registration. Put the module in `trajectory_codec.native` and add one `NATIVE_METHODS` entry in `trajectory_codec.api`; its flags state which shared budgets the backend receives. Backend array names must not begin with `_`. Validate source dtype, shapes, finite visible values, clocks, gaps, options and declared workspace before large allocations. Quantize all transmitted state before forming dependent residuals. Reject a malformed/truncated packet, unsupported version, unreasonable decompression extent or nonfinite reconstructed observation.

### Add an archive or authored adapter

Put the product implementation in `trajectory_codec`, keeping the author core/pin/driver and transport ownership explicit. Reuse `trajectory_common.reference_runtime` for bounded trusted execution and shared transport helpers for integrity/acceptance. Preserve an engine's narrower dtype, sample and deadline limits. The benchmark package owns measured plans, not another production implementation.

Add a fixed `DecoderRoute` descriptor in `trajectory_common.archive_registry` only after its decoder is valid. The registry's `decoder_route(metadata, scope=...)` recognizes the archive, MDZ-portfolio and mesh-sequence-block scopes. It is stdlib-only and reuses one explicit whitelist; it does not dynamically register arbitrary modules. Capability descriptions in `trajectory_common.capabilities` advertise compatibility and maturity separately. A card does not make a route executable.

The public bounded entry remains `trajectory_agent.archive.decode_archive`. Preserve its record scope: points, explicit observed identities and meshes return different fields. Never invent IDs/topology or quietly allow gaps into a full-visibility mesh adapter. Update source/format fingerprints for incompatible changes and regenerate artifacts under new identities. Original measured witnesses and source snapshots remain untouched.

Meaningful extension checks include decoder round trips after source-dtype casting, every original observed position, exact clocks/identities/visibility, boundaries and singleton runs, malformed offsets/kinds/lengths/checksums, dependency mismatch and resource preflight. Compare full packets, retain failures and show the actual effort ledger. A successful pilot or a smaller residual norm alone does not establish a full-field compression improvement.

<a id="resources"></a>
## Keep CPU, memory and failure behavior bounded

An array-work estimate and a process limit solve different problems. `max_work_bytes` reserves declared numerical buffers, framing copies, output and bounded caches. Interpreter, JIT, native libraries and caller-owned arrays still consume process address space. Install hard limits before numerical imports; a Python deadline cannot interrupt an already running native call. A supervisor enforces whole-process-group wall deadlines. The refreshed retained-packet study accounts for sealed outputs and the active phase/cache separately, with complete per-case disk reconciliation. This avoids repeatedly walking every earlier trial at each poll while preserving the declared disk and entry caps. Its coordinator has its own recorded CPU budget.

Use one CPU/thread unless the application explicitly budgets more. Track batches and temporal blocks bound numerical work. Avoid a whole-field pairwise matrix, unbounded candidate catalogue or a cache that outlives its request. The sequence path reads bounded source windows; large-file and format limits still need preflight. More parallel workers can multiply memory and external child processes even when each worker is bounded.

A study's declared child allowance is now propagated to the shared reference launcher. The effective host address-space limit is the minimum of the adapter policy, the trusted caller's scope-specific allowance and the ancestor hard cap. CPU author/video children and the explicitly selected CUDA helper have separate scopes; configuring a larger GPU-helper allowance cannot enlarge a CPU author allowance. The actual pre-exec kernel limits are recorded. Legacy protocol declarations remain unchanged, and their recorded actual-limit receipts are authoritative.

Address space is not measured resident RAM. Parent, worker and an optional serial authored child have distinct ceilings; a maximum individual RSS is not their sum. On abnormal exit or timeout, final resource totals may be unknown. Preserve any earlier producer snapshots as partial diagnostics and leave final measurements null. A cap is not a measured peak, and a stopped process does not prove how much memory it would have needed.

Each action has a finite plan, work/search limits and a whole-action budget. A limit hit is evidence. If the application chooses a different configuration, use a new run and identity; do not silently raise budgets to rescue a candidate or rerun completed scientific cases until a preferred result appears. Publication should create new outputs only after all required source audits succeed. Keep failure records and incomplete traces visible.

For millions of trajectory rows, begin with the streaming contract and realistic packet sizes. Fixed per-packet work can make total time scale roughly with the number of packets, but this does not prove throughput on untested huge fields. Whole-field mesh/author experiments have smaller scope. Benchmark bounded parallelism separately before claiming scalable speedup.

<a id="reproduction"></a>
## Reproduce and review a result

An application run should retain its source hashes, canonical clock/mask/identity scope, chosen profile/options, complete archive identity, decoder dependencies, fresh audit and resource outcome. A scientific comparison additionally needs a predeclared case grid, same accepted semantic scope/error ceiling, timing boundary and source snapshot. Keep encoder search cost rather than reporting only the last successful numerical subtrial.

The repository retains machine-readable JSON/CSV evidence, source ZIPs, attributions, binary/build identities and validation records at their original paths. Historical human-readable narratives are archived in [one exact-byte snapshot](../history/narrative-snapshot.zip); use the current cookbook for active product instructions. The [evidence index](../evidence.md) explains each retained cohort and its scope.

Metadata-only report generation is different from recompression. The cookbook builder reads the canonical Markdown source, preserved aggregate JSON and reusable vector figures. It invokes no encoder/decoder or original-array loading. It records every source/asset hash, generates HTML/LaTeX/PDF from the same prose, and checks stable anchors and local links. Its PDF build is bounded and its pages are rendered for visual review.

```bash
python -m pip install -e '.[reports]'
python scripts/build_cookbook.py --output-dir docs/cookbook
```

Use the normal report dependencies and a working `pdflatex`; the command records missing dependencies explicitly. It needs no network access. The generated HTML embeds its assets and math without remote scripts. `report.md` is the one authored narrative; `report.html`, `report.tex` and `report.pdf` are generated deliverables. Rebuild after changing source or preserved values rather than hand-editing a rendered copy.

The practical review is straightforward: establish which observations must remain, choose a compatible finite workflow, audit every accepted reconstruction, compare complete bytes at the requested fidelity, then consider cost. This project provides that usable implementation and evidence. Established DP, predictive coding, entropy coding and author compressors retain their attribution; the current measurements do not establish a new universal compression principle.

<a id="references"></a>
## References and evidence

<a id="ref-mdz"></a>
### MDZ: authored spatial and temporal compression

K. Zhao, S. Di, D. Perez, X. Liang, Z. Chen and F. Cappello. *MDZ: An Efficient Error-Bounded Lossy Compressor for Molecular Dynamics*. ICDE 2022, pp. 27-40. [Published record](https://scholarsmine.mst.edu/comsci_facwork/1253/); [DOI](https://doi.org/10.1109/ICDE53745.2022.00007). The numerical core, our self-contained transport, spatial wrappers and selector are distinct responsibilities.

<a id="ref-hrtc"></a>
### HRTC: existing temporal sparsification

J. Huwald, S. Richter and P. Dittrich. *Compressing molecular dynamics trajectories: breaking the one-bit-per-sample barrier*. 2016. [Author manuscript](https://arxiv.org/html/1601.02687); [DOI 10.1002/jcc.24405](https://doi.org/10.1002/jcc.24405). Temporal support vectors, durations and approximation/quantization budget splitting are established trajectory-compression ideas.

<a id="ref-spop"></a>
### SPOP and SplineOP: a close allocation comparator

N. E. Cecchi, V. Runge, C. Truong and L. Oudre. *SPOP: Time Series Compression With Quadratic Splines*. EUSIPCO 2025, pp. 2687-2691. [Conference paper](https://eurasip.org/Proceedings/Eusipco/Eusipco2025/pdfs/0002687.pdf); [SplineOP author code](https://github.com/nicolascecchi/SplineOP). Its C1 quadratic/state and squared-error formulation differ from the native quantized hard-max-error grammar. The preserved comparison pins its independently validated author revision; it is not three unrelated scalar fits advertised as joint XYZ.

<a id="ref-classical"></a>
### Classical free-knot and curve approximation

M. G. Cox. *Curve Fitting with Piecewise Polynomials*. IMA Journal of Applied Mathematics 8(1), 36-52, 1971. [DOI 10.1093/imamat/8.1.36](https://doi.org/10.1093/imamat/8.1.36). H. Imai and M. Iri. *Computational-geometric methods for polygonal approximations of a curve*. CVGIP 36(1), 31-41, 1986. [DOI 10.1016/S0734-189X(86)80027-5](https://doi.org/10.1016/S0734-189X(86)80027-5). Choosing breakpoints by discrete optimization has substantial prior art; fidelity, continuity and state restrictions still matter.

<a id="ref-segments"></a>
### Segment sharing and authored coding alternatives

Kitsios and collaborators, *Mix-Piece*, VLDB Journal, 2024, [DOI 10.1007/s00778-024-00862-z](https://doi.org/10.1007/s00778-024-00862-z); [author implementation](https://xkitsios.github.io/Mix-Piece_Sim-Piece/). Related segment storage motivates measuring complete size beyond segment counts; this project's K-best/shared-boundary heuristic is not a renamed implementation of that grouping algorithm.

SPERR: [NCAR author implementation](https://github.com/NCAR/SPERR), [IPDPS 2023 paper](https://vast.ucar.edu/pdfs/SPERR_IPDPS.pdf), [DOI 10.1109/IPDPS54959.2023.00104](https://doi.org/10.1109/IPDPS54959.2023.00104). PFPL: [author implementation](https://github.com/burtscher/PFPL) and [IPDPS 2025 paper](https://userweb.cs.txstate.edu/~burtscher/papers/ipdps25a.pdf). Their numerical/transform/layout ideas remain attributed when used as references or inspiration.

PLAS: [Fraunhofer HHI author implementation](https://github.com/fraunhoferhhi/PLAS), *Compact 3D Scene Representation via Self-Organizing Gaussian Grids*. The GPU branch executes the Apache-2.0 upstream core pinned to commit `4f1109c94f29a5a6de62bdf8f20cb3ce1ff0e680`, SHA-256 `dc9329fe30a09b3caf1b244ab51a87f225b696a46bdbdbc2c675aa111a21fc95`; the CPU port is separately labelled. [License and adaptation notice](../../LICENSES/PLAS-NOTICE.md). HEVC transport uses FFmpeg/libx265; see the [x265 lossless and thread controls](https://x265.readthedocs.io/en/master/cli.html). These references credit the spatial organization and video coding; this project contributes the trajectory framing, quantization, contract checks and optional selector integration.

Primary measurements: [matched three-dataset aggregates](../benchmarks/matched-three-dataset/summary.json), [complete RD points](../benchmarks/rd-three/rd-points.csv), [shared-knot aggregates/cases](../benchmarks/shared-temporal-knots/summary.json), and the [evidence index](../evidence.md). These machine artifacts, their exact source snapshots and independent validations govern every numerical claim in the cookbook.
