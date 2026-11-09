# Extending the compressor

A new compressor is useful when it can decode its own complete output, preserve the declared observations, and meet the requested error and resource bounds. Implement that boundary first; add it to a selector only after it has independent evidence. The existing [contracts](../contracts.md) define acceptance, and `trajectory_common/capabilities.py` remains the single descriptive capability catalogue.

```mermaid
flowchart LR
    F[Source field + contract + budget] --> C[Compatible finite candidates]
    C --> E[Encoder]
    E --> P[Complete versioned packet]
    P --> D[Whitelisted decoder dispatch]
    D --> R[Reconstructed field]
    F --> A[Identity + coverage + error audit]
    R --> A
    A --> S[Accepted size and cost comparison]
```

Decoding needs the packet and its declared decoder dependencies. Certifying distortion also needs the original field. A shared filename suffix does not remove either distinction.

For practical file commands, use the [bounded archive decoding and compaction
guide](archive-decoding.md): `trajectory-archive decode INPUT --output-dir NEW`
and `trajectory-archive compact INPUT -o NEW.trc`. The Python interface and
extension responsibilities follow below.

## One entry point for supported bounded archives

The product API is:

```python
from trajectory_agent.archive import decode_archive

record = decode_archive(
    archive_bytes,
    decoder_binaries=None,
    max_work_bytes=256 << 20,
    wall_seconds=88,
    threads=1,
)
```

It accepts complete in-memory archives with an inner record of at most 64 MiB,
identifies their magic/schema/kind, and
dispatches through a fixed whitelist. It returns the existing backend record;
it does not refit trajectories or need original source positions. A bare native
packet returns `TrajectoryRecord`, retaining optional coverage fields. An
observed native archive returns `ObservedRecord`, including explicit original
IDs and organ labels. Mesh decoders retain their triangles and mesh record.
The function does not manufacture fields absent from the chosen format: bare
native packets preserve local row order but do not acquire global IDs.

| Supported input | Dispatch and dependencies |
| --- | --- |
| Native `TRCODEC1` point packets, including supported coverage packets | Existing `trajectory_codec.api.decode` method whitelist; ordinary native dependencies |
| Fixed-topology mesh and mesh-graph archives | Existing `trajectory_codec.mesh_archive.unpack_mesh` |
| `observed-native` field archives | `trajectory_codec.observed_archive.decode_archive` |
| Experimental `grouped-temporal-field` / `grouped-temporal-mesh` | Fixed `trajectory_codec.shared_temporal` field/mesh decoders; fully observed XYZ and optional lossless faces |
| Authored MDZ, HRTC, PFPL, SPERR and Mix-Piece reference archives | Existing pinned author adapters and caller-supplied decoder paths |
| Existing MDZ ordering/model/ordering+model compositions, SPERR model composition, and observed author transport | Existing composition/transport validators and the corresponding trusted author decoder |
| A compact `TRCENV01` envelope around one supported archive | Strict envelope validation followed by the same inner whitelist |

For example, an HRTC reference archive needs an installed matching decoder:

```python
record = decode_archive(
    archive_bytes,
    decoder_binaries={"hrtc": "/absolute/path/to/hrtc_binary_io"},
)
```

The only current dependency keys are `mdz`, `hrtc`, `pfpl`, `sperr`, and
`mixpiece`. The caller supplies these trusted paths; the author adapter checks
the saved executable/dependency identities. Archive metadata cannot choose an
import or executable path. Missing or mismatched dependencies fail explicitly.
Native-only archives require no author binaries.

This API uses exactly one numerical thread and at most 256 MiB of declared
workspace. It subtracts retained archive/envelope buffers before forwarding the
remaining budget to an inner decoder. `wall_seconds` is cumulative through
framing and author dispatch. Native in-process calls cannot be forcibly
preempted; library callers must install process CPU/address-space limits for a
hard bound, as the existing CLI and study workers do.

This is a unified Python entry point for **registered bounded formats**, not a
universal decoder. Native file streams, indexed `.mseq` files and browser
playback bundles retain separate entry points. Other experimental/author kinds
are not supported merely because another module can write them. The function
receives bytes and does not infer a format from a filename suffix. A shared
application suffix can be a naming convention; the versioned header remains the
source of truth. Python author support does not add a browser decoder or make
an existing WebGL player understand those archives.

## Optional lossless archive compaction

`trajectory_codec.archive_envelope` wraps one complete checksummed `TRCODEC1`
record without changing any inner byte:

```python
from trajectory_codec.archive_envelope import compact

# accepted_archive_bytes already passed its original source audit.
compact_bytes = compact(accepted_archive_bytes, max_work_bytes=256 << 20)
record = decode_archive(compact_bytes, max_work_bytes=256 << 20)
```

`compact` always creates an envelope, even when the result is larger. Compare
the two complete lengths if the application wants a storage choice. This is an
explicit postprocessing step; existing encoders and selectors do not silently
change their output or candidate rankings.

Version 1 has a fixed 68-byte `TRCENV01` header and one dictionary-free,
checksummed Zstd frame. The inner archive is at most 64 MiB and the frame window
at most 1 MiB. Exact lengths, header/frame CRCs and the inner SHA-256 are
validated. Trailing bytes, concatenated frames, recursive envelopes, native
streams and `.mseq` inputs are rejected. Zstd is imported only when needed.
The envelope checks opaque framing; the inner decoder owns semantic validation.

`unpack(blob, max_work_bytes=...)` returns
`EnvelopeRecord(inner, metadata, workspace_bytes)`. A dispatcher must reserve
that workspace receipt while both envelope and inner bytes remain live, then
give only the remaining budget to numerical decoding. `unwrap` is a byte-only
convenience and `is_envelope` recognizes the magic; neither certifies source
distortion. Compaction neither performs a source audit nor introduces geometry
loss. A regenerated wrapped artifact has a new byte identity and must be
reported separately from the original benchmark witness.

An inner selector still optimizes its original byte domain. In particular, its
known uncompressed model/permutation/stream sizes are not lower bounds on a
Zstd-compressed envelope. Wrapping the inner winner does not establish the
smallest enveloped candidate. A future compact-byte selection policy must
compare that final objective and rederive or disable incompatible pruning.

## Choose the observation scope

| Input | Contract and public boundary | What must remain exact |
| --- | --- | --- |
| A bounded packet of points, including births or gaps | `points-observed-euclidean-v1`; `trajectory_codec.api.encode` / `decode` | Source dtype, original row order, canonical float64 clock, visibility; hidden decoded positions are NaN |
| A bounded complete mesh with fixed triangles | `mesh-full-euclidean-v1`; `trajectory_agent.mesh.encode_candidate` and its archive decoder | Every vertex and frame, original row order, clock and static triangles |
| A long fixed-topology sequence | Same mesh contract; `trajectory_agent.mesh_sequence` | Every original frame/vertex, disjoint complete frame ownership, one absolute epsilon across all blocks, global clock and topology |
| Native observed XYZ with explicit IDs and labels | `trajectory_codec.observed_archive.encode_candidate` / `decode_archive` | Source dtype, clock and visibility, explicit uint32 track IDs and organ labels |
| An optional author implementation | A named adapter under `benchmarks/`, explicitly scoped to points or meshes | Its declared input identities, plus all transport metadata and the pinned external decoder requirements |

Point packets preserve row order within a packet; they do not store arbitrary global IDs, organ labels or mesh faces automatically. A field wrapper owns those additional identities. `trajectory_codec.observed_archive` now owns the native observed wrapper previously local to the GrowFields study. It supports bounded 3D float32/float64 fields with at most 4,096 frames and 1,048,576 track/time slots, strict full observation coverage, and explicit uint32 IDs and labels. `benchmarks/growfields_study.py` delegates to that implementation; version-1 unwrapped bytes retain their established format. `benchmarks/observed_reference.py` separately adapts author codecs to exact visibility intervals. Neither wrapper invents triangle connectivity. A fully visible mesh adapter cannot silently accept missing positions by filling or dropping them.

Epsilon is a maximum Euclidean position error in **source units**, after decoding and casting to the source dtype, at every original observed timestamp. A benchmark can derive that value from a bounding-box ratio, but the encoder receives the resulting absolute epsilon. RMS error, interpolation quality and derivative smoothness are separate measurements.

## Keep the responsibilities small

| Owner | Responsibility |
| --- | --- |
| `trajectory_codec/<backend>.py` | Fit a representation; serialize its numerical arrays; reconstruct from serialized state |
| `trajectory_codec/api.py` | Native method dispatch, common input/workspace validation, mask/clock framing, native decode and requested source audit |
| `trajectory_codec/container.py` | Checksummed numerical array storage and bounded decompression |
| `trajectory_codec/observed_archive.py` | Native field framing with exact explicit row/organ identity; original clock, visibility and strict source audit |
| `trajectory_codec/archive_envelope.py` | Optional opaque lossless compaction and strict bounded unwrapping; no numerical method registry or source audit |
| `trajectory_agent/archive.py` | One bounded in-memory decoder facade over existing native dispatch and explicit author-kind whitelist; trusted caller dependency map |
| `trajectory_agent/archive_cli.py` | Supervised bounded file I/O, optional field export, resource receipts and new-output publication; no numerical codec implementation |
| `trajectory_common/capabilities.py` | Static compatibility, entry points, options, dependencies and profile descriptions; no numerical imports or executable plugin registration |
| `trajectory_agent/selection.py` and the mesh selectors | A finite candidate plan, complete-byte comparison, acceptance evidence, deterministic ties and whole-action deadlines |
| `trajectory_codec/search.py` | Bounded request-local exact reuse and executed-work ledger; no reuse based on approximate similarity |
| `trajectory_common/reference_runtime.py` | Explicit author execution policy, subprocess/deadline control, actual resource-cap receipts and dependency identity |
| `trajectory_common/reference_transport.py` / `reference_encoding.py` | Shared mesh transport/acceptance and explicitly private unverified composition work |
| `trajectory_common/experiment_runtime.py` | Isolated study workers, whole process-group supervision, source fingerprints and normalized trial records |
| `benchmarks/` | Author format adapters, fixed study plans, measurement boundaries and evidence; these do not become native defaults automatically |

An algorithm module should not implement a second selector, resource launcher or capability catalogue. An experiment-specific container can remain local until another consumer needs it. Reuse the common runtime, while retaining an engine's narrower format and resource requirements.

## Add a native packet backend

The numerical backend normally has this shape. This is an interface sketch, not a new runtime registration mechanism:

```python
def encode(X, times, valid, epsilon, *, method,
           max_work_bytes, threads=1, **options):
    # Validate backend-specific options and preflight bounded allocations.
    # Fit, then serialize all state needed by decode.
    arrays = {...}             # Plain numerical arrays; no names starting "_".
    details = {"shape": list(X.shape), ...}
    return arrays, details

def decode(arrays, details, times, valid, *,
           max_work_bytes, threads=1):
    # Reconstruct only from serialized arrays, details, clock and mask.
    return positions
```

The authoritative entry point is `trajectory_codec.api.encode(X, times, valid, epsilon, method=..., threads=1, max_work_bytes=..., verify=True, **options) -> bytes`. Its decoder returns `TrajectoryRecord(positions, times, valid, metadata, ...)`. The common API owns `_times` and `_valid`; a backend owns its representation arrays and `details`. The dispatcher forwards resource arguments according to the backend family, so integrate both encode and decode paths explicitly rather than assuming every backend signature is identical.

For a new native method:

1. Implement its bounded encoder/decoder and a conservative workspace preflight. Reject unsupported shape, dtype or options before large allocations.
2. Add the method to the appropriate family and `_backend` dispatch in `trajectory_codec/api.py`, including encode/decode resource forwarding and workspace accounting. Preserve existing method names and default profile membership.
3. Add its descriptive card in `trajectory_common/capabilities.py`. Keep public-method parity with `api.METHODS`; mark research-only methods as library-only when appropriate. Document the actual inner search, rather than calling one outer profile one numerical trial.
4. Exercise the explicit API first. Adding it to a named selector profile is a separate policy change with its own bounded candidate plan and benchmark evidence.

If the representation predicts a motion field and compresses residuals, serialize and decode the predictor **before forming the residual**. Residuals against an unquantized in-memory model certify a different reconstruction. Count model parameters, weights, permutations, knots, residuals and all framing. A good control count alone does not establish a smaller archive.

`verify=False` is private assembly support: it transfers the source-audit obligation to the caller. Such a packet cannot become an accepted selector witness until it is freshly decoded and audited. Use `SearchSession` for exact request-local reuse; keep cache bytes, work counters and the original deadline bounded. The final public acceptance remains necessary even when inner work is reused or byte bounds prove a candidate dominated.

## Add an optional author adapter

Do not route an external executable through the native packet dispatcher merely because it compresses positions. Keep its input scope explicit. Current complete-mesh adapters, such as `benchmarks/mdz_reference.py`, expose:

```python
encode_candidate(X, times, triangles, epsilon, *, binary, profile,
                 author_commit=..., max_work_bytes=..., wall_seconds=...)
# -> (complete_archive_bytes, metrics)

decode_archive(blob, *, binary, max_work_bytes=..., wall_seconds=...)
# -> record with positions, times, triangles and metadata
```

The observed-point adapter `benchmarks/observed_reference.py` instead accepts `valid`, a named author `method`, explicit `track_ids` and optional `organ_labels`; its decoded record retains those fields. It groups exact contiguous visibility intervals, stores the original routing, and counts any declared tiny-group raw fallback. This adapter does not turn the underlying author algorithm into a generic missing-data codec. State such coding-context differences in a comparison.

For native fields that need explicit IDs and organ labels, use the shared
product wrapper rather than copying benchmark framing:

```python
from trajectory_codec.observed_archive import encode_candidate

archive_bytes, metrics = encode_candidate(
    X, times, valid, epsilon,
    method="greedy-mixed",
    track_ids=original_uint32_ids,
    organ_labels=original_uint32_labels,
    options={"storage_layout": "auto-bitplanes"},
    batch_tracks=128,
    max_work_bytes=256 << 20,
    threads=1,
)
```

The wrapper owns strict acceptance and disallows caller overrides of `verify`,
`drop_fraction`, threads or workspace inside `options`. Labels and IDs are
explicit; do not invent them to imply provenance that the source does not have.
It stores every declared observation, freshly decodes the complete archive,
and checks identity and source error before returning passing metrics.

Return positive `metrics["complete_bytes"] == len(blob)` only for an accepted public result, together with `audit_passed` and `full_coverage`. Keep failed or partial results' winning bytes null. Public acceptance must decode the complete archive, check its declared identities and source dtype, and audit original observed positions. Private payload builders can omit that acceptance only when clearly marked unverified and enclosed by a public acceptance boundary.

Use `ReferencePolicy`, `ReferenceRuntime` and `Budget` for bounded execution. Record the author repository/commit, driver changes, executable hash, required shared-library hashes, license and citation. Installed decoder software may be outside per-archive storage; a decoder-specific dictionary or per-sequence side file is part of the archive cost. A missing optional dependency must produce a clear failure for that capability, without breaking capability discovery or unrelated native methods.

**A format extension is not a decoder dispatch extension.** Metadata may select only known, explicitly whitelisted formats or methods. Never import a Python module, load a library or execute a program named by archive-controlled metadata. The application supplies any external binary through a trusted explicit API argument. Version incompatible format changes and give regenerated assets new identities; retain old measured packets and source snapshots as historical evidence.

A new native packet method enters the common decoder through `api.decode`'s
existing whitelist; do not add a second native-method registry to the facade.
A new outer archive or author family needs an explicit facade case, validated
dependency contract and round-trip/resource tests. A capability card describes
the supported interface but cannot register executable behavior. Preserve the
typed record's optional coverage, identity and topology fields when dispatching.

For the next research integrations, [PILOT-C's published
paper](https://www.vldb.org/pvldb/vol19/p536-wu.pdf) and [author
artifact](https://github.com/wukefei1/PILOT-C) are a concrete recent
trajectory-codec baseline, and [SPOP/SplineOP's author
implementation](https://github.com/nicolascecchi/splineop) is a close spline
allocation comparator. Their input, dependency and error contracts need adapters
before selector promotion. SPOP's squared-error/continuity objective does not
automatically satisfy our maximum-L2 bound. See the [contribution and related-work
audit](../research/temporal-contribution-audit.md) for priorities and attribution.
Shared framing, a common decoder and lossless envelope compaction are practical
integration work; they do not establish a new numerical compression algorithm.

## Acceptance tests and promotion

Use tiny deterministic fields for contracts, then run a separate bounded measurement. Useful tests cover behavior rather than a duplicate of the implementation:

- Float32/float64 reconstruction and rounding near the requested error ceiling; maximum Euclidean error rather than a per-coordinate substitution.
- Births, internal gaps, empty visible runs and hidden NaNs where supported; exact clock, original IDs, labels and topology for the declared scope. Unsupported input must fail explicitly.
- Complete container round trips, malformed lengths/metadata, bounded decompression, and missing dependencies. No source array may be required for decoding.
- Hard resource failures: workspace exhaustion, subprocess deadline/abnormal exit and partial results. A cap is not a measured peak, and failed output cannot win.
- Predictor reconstruction from its stored model, exact cache identity, deterministic ties and bounded search. If pruning is added, compare retained winning packets against an eager control.
- Capability discovery in a process where numerical modules are unavailable, and native method/profile parity. See `tests/test_capabilities.py`, `test_shared_contracts.py`, `test_trajectory_api.py`, `test_search_dedup.py` and the relevant adapter tests.

For benchmark promotion, freeze the candidate options, data, coverage, epsilon, decoder identities, source tree, candidate order, repetitions and resource caps **before** the final cases. Store a new source snapshot and output directory. Include complete bytes, actual maximum/RMS error, verified public encoding time and source-free decoding time. The matched studies use three accepted encodes and a separate decoder worker with one untimed full decode followed by three timed full decodes; original source arrays are loaded only after those timers. Startup and warmup remain visible separately.

A capability card is a compatibility description, a passing test is local validation, and a benchmark result is evidence for its declared corpus. Promotion to a selector default needs a measured benefit under that selector's complete-byte and cost objective. Neither listing a method nor selecting it from a finite menu establishes a universal compression optimum.

[Shared contracts](../contracts.md) · [Selection workflow](../encoder-selection.md) · [Native codec guide](../codec-guide/README.md) · [Author driver sources and citations](../../benchmarks/reference_drivers/README.md)
