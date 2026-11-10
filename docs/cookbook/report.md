# Trajectory Encoder Agent: a practical cookbook

<a id="conclusions"></a>
## Decisions and recommendations

This project compresses dense 2D/3D trajectory fields by comparing a finite set of compatible encoders, decoding their complete output, and accepting only results that meet an explicit observation contract. It is a practical CPU tool with bounded execution. No training, GPU, hosted language model or API key is required for its ordinary encoders.

For a first use, choose the workflow from the data rather than from a codec name:

| Your input or goal | Start here | Main distinction |
| --- | --- | --- |
| Bounded XYZ points with births, retirement or gaps | Observed-field portfolio | Complete native and optional MDZ/HRTC candidates retain exact visibility and identity. |
| Larger point fields or 2D data | Generic streaming workflow | A bounded pilot proposes a method; final batches receive full audits. |
| A complete small fixed-topology mesh | Native mesh workflow | Every original vertex/frame and the triangles remain in scope. |
| Complete float32 meshes and an installed MDZ binary | Optional four-member MDZ selector | Direct MDZ, lattice, Morton and combined archives compete. |
| A long fixed-topology sequence or random frame access | Indexed sequence workflow | Independent temporal blocks preserve the original global clock. |
| Read an existing supported bounded archive | Common archive decoder | It reconstructs stored data without refitting or original positions. |

**Current recommendation.** Use the bounded observed-field portfolio when births, retirement or gaps must be supported across native codecs and optional MDZ/HRTC candidates. Keep the generic native streaming profiles for larger point fields and 2D data. For the tested complete mesh fields, the optional MDZ compositions give the strongest measured storage results. Keep the new shared-temporal-knot method experimental: its held-out test missed the predeclared practical size/cost target at all three error ceilings. A smaller knot count is not the objective; complete decodable bytes are.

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
| `trajectory_codec` | Native representations, containers, explicit author adapters and compositions, source-free reconstruction. |
| `trajectory_agent` | Inspect/select/compress workflows, supervised CLIs, archive facade, streaming and sequence application. |
| `trajectory_common` | Static capabilities, fixed decoder route registry, observation/result contracts and bounded runtime helpers. |
| `benchmarks` | Study plans, measurement boundaries, historical compatibility names and evidence generation. |

Author implementations and their product adapters live under `trajectory_codec.reference_*`. Historical `benchmarks.*` adapter imports are module-identity compatibility aliases; they are not another numerical implementation. The author numerical core remains credited to its authors. The external transport drivers and build pins remain explicit dependencies.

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
trajectory-codec decode example.trc -o restored.npy \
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

Use `method="dp-mixed"` in the native packet call for the additive byte-DAG allocator. The optional `trajectory_codec.temporal_refinement.encode` accepts only 1-8 tracks, 1-64 frames and 2/3 coordinates, with at most 64 MiB declared work; it returns `(packet, evidence)` and uses the ordinary native decoder. Its `lp_strategy`, candidate/solver-call budgets and LP deadlines belong in the evidence. It is a small-window research API, not the generic streaming profile.

The separate `trajectory_codec.shared_temporal.encode(X, times, epsilon, policy="entropy", group_size=32, max_work_bytes=256 << 20, threads=1)` returns `(field_blob, evidence)`. Use `policy="additive"` for its retained K-best seed control; `decode(field_blob, ...)` returns the typed native record. This experimental API accepts fully observed XYZ float32/64 arrays only, up to 8,192 rows and 512 frames, with groups at most 32 and K at most 8. Defaults use `max_span=16`, `quantization_ratio=0.5`, `k_paths=8`, a library wall deadline of 88 seconds, 20 million candidate fits and one billion conservative sample visits. The frozen held-out protocol raises the declared sample-visit cap to two billion before measurement; it keeps all other fixed search settings and the hard process supervisor. These caps include reconstruction refits. Shape admission does not guarantee a request fits work, fit-count or wall limits. `pack_mesh(field_blob, faces, ...)` and `decode_mesh(...)` provide the explicit topology wrapper. It is not automatically added to native or MDZ default searches.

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
trajectory-archive decode observed.run/archive.trc \
  --decoder mdz=/absolute/path/to/mdz_transport \
  --decoder hrtc=/absolute/path/to/hrtc_binary_io \
  --output-dir decoded-observed
```

`trajectory-field compress` is the installed equivalent. Omit optional files and decoder flags when absent. Missing IDs are explicitly defined as the original row indices; missing labels remain absent. Supplied native-endian signed/unsigned integer IDs and labels retain their widths and values, including uint64 IDs beyond exact float precision. Duplicate IDs, Boolean/float identity arrays and unsupported byte orders are rejected. The native transport retains its original version-1 identity bytes for uint32 IDs plus uint32 labels; a version-2 identity sidepacket represents absent labels and other integer dtypes.

Publication creates one fresh directory containing the complete archive, decision and summary only after acceptance and input-identity checks. Decoding uses the registered bounded archive interface. The native streaming file decoder and browser bundle parsers remain separate interfaces.

The default objective counts each complete plain archive. Explicit `--objective compact` compares every complete candidate after the same lossless envelope, including all framing. It does not wrap only the plain winner or reuse inner-byte dominance bounds. Stable byte ties keep the earlier configured candidate. Candidate encoding, fresh decoding, full original-source acceptance and the retained incumbent share one workspace and cumulative deadline.

The portfolio's logical MDZ policy is `adp-safe`. It selects the existing `adp-batch10` mode for the whole field when any author-eligible visibility run has 11-18 frames, and otherwise retains `adp-full`. Exact raw fallback groups are excluded from this decision. Both requested and effective profiles are recorded. This avoids an out-of-range adaptive probe in the pinned author implementation without changing its executable or numerical kernels. Explicit full-mode encoding requests on affected inputs reject before invoking the author program; old recorded archives remain decodable. Spatial archives use an explicit version-2 kind that stores the effective inner profile and policy.

MDZ spatial candidates group rows by identical contiguous observed intervals. Within each fully observed group they may apply Morton ordering, a serialized-and-decoded lattice predictor, or both; corrections are coded by the unchanged author core. A row can have different local permutations in separate runs. Exact small/singleton-group fallbacks remain in scope. Models, permutations, routes, masks, labels and fallback samples all count in storage. Models are never fitted by filling missing source coordinates, and no triangle topology is fabricated. Every accepted output still faces the original-time source-dtype Euclidean audit.

This interface deliberately bounds a complete XYZ field to at most 8,192 rows, 4,096 frames and 1,048,576 track-time slots, with at most 256 MiB declared work. Optional author transports additionally bound visibility groups and routes. Those are admission ceilings, not a promise that every shape/profile fits the budget. Use the generic native streaming workflow for larger fields; whole-field selection does not establish million-trajectory throughput.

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

<a id="archive-decoding"></a>
## Recipes: decode, compact and preserve identity

The common bounded archive facade reconstructs registered formats without original coordinates. Successful source-free decoding verifies structure and stored identity; it cannot independently certify source distortion. Decoder software is selected through a fixed product whitelist and trusted caller-supplied dependency paths, never through an arbitrary archive-named module or program.

```bash
trajectory-archive decode accepted.trc --output-dir decoded-example \
  --memory-mib 768 --work-mib 256 --disk-mib 128 \
  --cpu-seconds 90 --wall-seconds 90
trajectory-archive decode hrtc-example.trc --output-dir decoded-hrtc \
  --decoder hrtc=/absolute/path/to/hrtc_binary_io
```

`python -m trajectory_agent.archive_cli` is equivalent. The caller may provide the `mdz`, `hrtc`, `pfpl`, `sperr` and `mixpiece` families once each. The adapter checks pinned executable/dependency identities. Native-only archives need no authored executable. Optional binaries are not bundled simply because their capability cards are listed.

Every successful file decode writes `X.npy`, `times.npy` and `metadata.json`. Depending on the actual format, it also exports visibility, explicit IDs, labels, triangles or coverage flags. It does not fabricate missing fields. The manifest lists output shapes/dtypes/hashes, installed limits and `original_source_error_reaudited=false`.

```python
from trajectory_agent.archive import decode_archive
record = decode_archive(
    archive_bytes, decoder_binaries={"mdz": binary},
    max_work_bytes=256 << 20, wall_seconds=88, threads=1,
)
```

The in-memory inner record is at most 64 MiB. This route is distinct from native file streams, indexed sequences and browser bundles. In particular, `trajectory-codec decode` handles a native stream. There is no `python -m trajectory_codec` entry point to substitute for that command.

### Optional lossless compaction

```bash
trajectory-archive compact accepted.trc -o compact.trc
trajectory-archive decode compact.trc --output-dir decoded-compact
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
from trajectory_codec import reference_mdz_pipeline

blob, evidence = reference_mdz_pipeline.encode_candidate(
    X, times, faces, epsilon=epsilon, binary=binary,
    model_profile="lattice", ordering_profile="morton",
    combined_profile="morton-lattice", model_storage="auto-bitplanes",
    max_work_bytes=256 << 20, wall_seconds=88,
)
record = reference_mdz_pipeline.decode_archive(blob, binary=binary)
```

This is the four-member selector marked as shipped in the mesh tables. Count the returned complete archive and the entire measured search. Inspect its candidate ledger rather than inferring the chosen branch from separately timed component sizes. The [MDZ attribution](../demos/cloth/mdz-hybrids/attribution.md) distinguishes author prediction/quantization/coding from our wrappers and transport.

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

### Three matched datasets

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

This is an interface sketch, not executable plugin registration. Integrate encode and decode explicitly in `trajectory_codec.api`; argument forwarding differs by family. Backend array names must not begin with `_`. Validate source dtype, shapes, finite visible values, clocks, gaps, options and declared workspace before large allocations. Quantize all transmitted state before forming dependent residuals. Reject a malformed/truncated packet, unsupported version, unreasonable decompression extent or nonfinite reconstructed observation.

### Add an archive or authored adapter

Put the product implementation in `trajectory_codec`, keeping the author core/pin/driver and transport ownership explicit. Reuse `trajectory_common.reference_runtime` for bounded trusted execution and shared transport helpers for integrity/acceptance. Preserve an engine's narrower dtype, sample and deadline limits. The benchmark package owns measured plans and historical aliases, not another production implementation.

Add a fixed `DecoderRoute` descriptor in `trajectory_common.archive_registry` only after its decoder is valid. The registry's `decoder_route(metadata, scope=...)` recognizes the archive, MDZ-portfolio and mesh-sequence-block scopes. It is stdlib-only and reuses one explicit whitelist; it does not dynamically register arbitrary modules. Capability descriptions in `trajectory_common.capabilities` advertise compatibility and maturity separately. A card does not make a route executable.

The public bounded entry remains `trajectory_agent.archive.decode_archive`. Preserve its record scope: points, explicit observed identities and meshes return different fields. Never invent IDs/topology or quietly allow gaps into a full-visibility mesh adapter. Update source/format fingerprints for incompatible changes and regenerate artifacts under new identities. Original measured witnesses and source snapshots remain untouched.

Meaningful extension checks include decoder round trips after source-dtype casting, every original observed position, exact clocks/identities/visibility, boundaries and singleton runs, malformed offsets/kinds/lengths/checksums, dependency mismatch and resource preflight. Compare full packets, retain failures and show the actual effort ledger. A successful pilot or a smaller residual norm alone does not establish a full-field compression improvement.

<a id="resources"></a>
## Keep CPU, memory and failure behavior bounded

An array-work estimate and a process limit solve different problems. `max_work_bytes` reserves declared numerical buffers, framing copies, output and bounded caches. Interpreter, JIT, native libraries and caller-owned arrays still consume process address space. Install hard limits before numerical imports; a Python deadline cannot interrupt an already running native call. A supervisor enforces whole-process-group wall deadlines.

Use one CPU/thread unless the application explicitly budgets more. Track batches and temporal blocks bound numerical work. Avoid a whole-field pairwise matrix, unbounded candidate catalogue or a cache that outlives its request. The sequence path reads bounded source windows; large-file and format limits still need preflight. More parallel workers can multiply memory and external child processes even when each worker is bounded.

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

<!-- pagebreak -->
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

Primary measurements: [matched three-dataset aggregates](../benchmarks/matched-three-dataset/summary.json), [complete RD points](../benchmarks/rd-three/rd-points.csv), [shared-knot aggregates/cases](../benchmarks/shared-temporal-knots/summary.json), and the [evidence index](../evidence.md). These machine artifacts, their exact source snapshots and independent validations govern every numerical claim in the cookbook.
