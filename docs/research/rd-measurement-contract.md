# Contract for the three-dataset rate-distortion extension

This extension asks how complete archive size changes with **actual decoded
error**, and which configured pipeline the measured selector chooses most
often. It retains the existing GrowFields bake and the same six complete cloth
and six complete DeformingThings4D fields. These are development-known inputs,
not a new holdout. The original
[matched comparison](../benchmarks/matched-three-dataset/README.md) and all of
its packet witnesses, source snapshots and repetition records remain intact.

## A finite RD grid, rather than an unknown continuous optimum

The mesh grid is `epsilon / D0 = (0.0001, 0.0002, 0.0005, 0.00075, 0.001)`.
The old `0.0001`, `0.0005` and `0.001` operating points retain their original
accepted archives. The two new ceilings cover all six original fields and all
twelve fixed mesh policies in each corpus. No favorable field or codec is
substituted. GrowFields is freshly measured at absolute source-unit ceilings
`(0.125, 0.25, 0.5, 1, 2)` for all thirteen existing native/author candidates.

Each plotted marker denotes a measured, accepted, complete packet or a sum of
such packets. Connecting markers is descriptive. No intervening error/size is
fabricated, no continuous optimum is established, and an unattained convex
combination is not presented as another codec output. A raw-storage reference
is not a measured lossless-compressor point. GrowFields' explicitly measured
lossless candidate may have a zero-error marker; the common twelve-method mesh
catalogue contains no corresponding lossless candidate.

The old mesh RD anchors and new points are different **timing cohorts**.
Historical encoding values are medians of three verified encodes. Every new
case has one verified encode, plus one warmup and three isolated source-free
decodes per reported transport. New single measurements are not called timing
medians or distributions, nor are old/new values joined into a claimed
matched speedup. A source/RD join does not establish contemporary timing parity.

## Source parity is narrower than “all code is unchanged”

The read-only preflight script and its pinned receipt distinguish these facts:

1. All **61 original source/dependency files** in the combined data and author
   manifests match their recorded SHA-256 values. This includes positions,
   original clocks, applicable visibility/labels, mesh topology, the five
   pinned author executables and their recorded runtime dependencies.
2. The methods configuration matches its original hash, and its seven original
   calibration-evidence files match their hashes. No calibration setting is
   retuned from the new RD outcomes.
3. Of the 84 pre-existing top-level numerical/study modules in the original
   common source inventory, 81 remain byte-identical. The receipt enumerates
   every equality, every changed module and the explicit public codec,
   transport, predictor, ordering, selector, reference and runtime owners used
   by the mesh paths.
4. The three changed old modules are not hand-waved away. Experimental
   `trajectory_codec.temporal_lp` is absent from the fixed main-catalogue
   numerical paths. `trajectory_common.capabilities` is descriptive metadata;
   it does not alter those configured encoder/decoder calls. The GrowFields
   study's native transport functions now delegate to
   `trajectory_codec.observed_archive`; this is a real extraction that needs
   its own analysis and anchor check.

The ordinary temporal kernels, API, quantizer, polynomial decoding, control
layouts, mesh framing, shared-motion fitting, MDZ compositions, shipped
four-member selector, other five author adapters and their shared execution
owners have exact source equality in the participating witness list. New
orchestration code receives a new source snapshot. Newly added experimental
modules are listed separately; their mere presence is not evidence that they
participated in a configured encoder.

The separately pinned runtime receipt checks the **recorded** identity:
Python 3.11.5, Linux/kernel/glibc and CPU model, the single CPU affinity,
one-thread environment, NumPy 1.24.3, SciPy 1.11.1, Numba 0.64.0,
Zstandard 0.23.0 and threadpoolctl 3.5.0. These fields match all three original
main protocols. Historic hashes of every Python-package or BLAS shared-library
binary were not recorded, so that stronger claim is unavailable. The five
external authored decoder executables and their recorded dependencies do have
the exact SHA checks stated above. The new protocol must retain its own
runtime identity; if it differs, a source-only match cannot silently stand in
for runtime parity.

### GrowFields transport extraction

Every top-level GrowFields-study function other than the extracted native
encode/decode entry points has the same AST as in the original source. The
profile definitions, source loading, identity audit, digest, authored calls and
source-unit contract therefore have explicit source-level equality records.

For the native encoder, the receipt separately checks the normalized ASTs of
five packing expressions: remaining packet workspace, the list of native API
packets, the native trajectory stream, the compressed identity sidepacket and
the uncompressed outer packet. With the original 128-track context and 256 MiB
work budget, the expressions agree after declared variable renaming and
replacement of the fixed batch literal by its equal parameter. The same API,
container and mesh-stream source files remain byte-identical. The original
already-valid float32 positions, float64 clock, boolean mask and uint32
identities meet the new preflight requirements.

The extracted decoder adds structural checks and returns a typed record
instead of a `SimpleNamespace`; that is not claimed to be textual decoder
equality. Its numerical packets still use the same native decoder. Source-level
packing agreement is a useful preflight, not a substitute for full execution.
The fresh `epsilon=0.5` native anchor must compare complete plain bytes/hashes,
decoded content hashes and original-source error/identity/coverage against the
old accepted witness. Those results belong in a **separate** post-run receipt;
the pinned preflight receipt must not be rewritten while a study uses it.

The authored cores can legally produce different accepted packets across
repetitions. Their fresh anchor keeps exact pinned binaries/profiles and
original-source audits, and reports the old accepted byte/error ranges and
observed new values. Valid nondeterminism is recorded rather than mislabeled as
failure. Neither a close byte count nor a matching RMS alone establishes a
matching decoder witness.

The completed fresh GrowFields anchor satisfies the stronger native check:
all eight native `epsilon=0.5` packets match their original complete bytes and
SHA, decoded-content SHA, and max/RMS/p99 source-error values exactly. All
thirteen fresh compact transports preserve their accepted inner bytes and
decoded fields. Four authored anchor packets also match their old first
witness. MDZ yields a different accepted packet: 149,565 bytes versus the old
first 147,453 bytes and old three-encode range 147,453-148,781 bytes. Its fresh
maximum error is 0.496242 source units, within the 0.5 ceiling. This variation
is recorded; it does not replace the old witness or fail an otherwise valid
fresh RD result. The fresh five-point GrowFields curve uses only the new
cohort, so no historical GrowFields point is spliced into it.

## Observation and byte accounting

Every case retains all original observed positions and their source dtype,
exact original clocks and identities. Meshes retain original vertex order,
all original frames and lossless fixed triangle connectivity. GrowFields
retains its exact visibility, births, row identities and organ labels, with
unobserved positions reconstructed as NaN. The epsilon test concerns Euclidean
position error at every original observed time after source-dtype decoding.
It does not certify tangent accuracy or unknown continuous motion between
samples.

All decoder side information counts: clocks, masks, topology, identities,
permutations, models, predictor seeds, routing, authored streams and outer
headers. Unsupported/partial/failed outputs have no winning byte count.
Installed shared decoder software is outside per-archive storage and its
optional dependency identities are pinned.

GrowFields reports both the plain archive and the **same compact envelope for
every one of the thirteen methods**. Unwrapping must recover the exact inner
bytes; both transports must reconstruct equal source-dtype fields and pass
fresh full-source audits. Compaction is lossless framing, not another knot fit.
There is no mesh compaction in this study. Plain and compact candidate minima
are therefore distinct byte-domain results, not extra independent datasets.
Wrapper-only packaging time is not whole encoder time and must not be added to
an earlier timing median to invent one. If an implementation times a coupled
fit-and-two-transports operation, it must name that boundary explicitly.

## Comparable RD axes

Use complete bits per observed 3D position on the rate axis:

```text
rate = 8 * sum(complete_archive_bytes_i) / sum(observed_positions_i).
```

Topology and all other side information remain in the numerator. The
denominator counts observed XYZ positions, not scalar coordinates and not the
unobserved GrowFields slots. This avoids making a larger corpus appear worse
merely because its complete archives are larger. It is still a descriptive
cross-corpus normalization, not evidence that the sources have equal intrinsic
complexity.

Let `RMS_i` be the decoded Euclidean RMS over field `i`, `n_i` its observed
position count and `D0_i` its original initial-frame bounding-box diagonal.
The distortion coordinate is

```text
RMS_percent_D0 = 100 * sqrt(sum(n_i * (RMS_i / D0_i)^2) / sum(n_i)).
```

Normalize each field **before** pooling; do not average RMS values or divide
pooled source-unit RMS by an invented corpus-wide diagonal. For GrowFields,
also show absolute source-unit RMS in tables/hover details. Its observed-first-
frame `D0` is `101.59707538909203` source units. The GrowFields limits remain
absolute source-unit values; the ratio exists only for descriptive plotting
and supervisor compatibility. Equal epsilon ceilings can yield unequal actual
RMS, so a matched-ceiling winner is not automatically a matched-RMS winner.

## What “most often chosen pipeline” means

The shipped mesh selector chooses a whole-field pipeline independently for
each field and error ceiling. Count the first accepted selection once per
field/bound; repeated timing encodes are not independent data cases. Keep
counts per corpus and per ceiling, and report the pooled count with its exact
denominator. The four labels map to:

| Stored selection label | Pipeline |
| --- | --- |
| `MDZ` | Original-order authored MDZ |
| `model` | Decoded lattice prediction, then authored MDZ residuals |
| `ordering` | Lossless Morton permutation, then authored MDZ |
| `combined` | Morton permutation, decoded lattice prediction, then MDZ residuals |

The old mesh grid has 36 field/bound decisions: Morton+MDZ wins 17 (47.2%),
Morton+lattice+MDZ seven, lattice+MDZ six, and direct MDZ six. New points must
update those counts from actual accepted selector records; this historical
distribution is not a prediction of the extended grid.

These selector branches do **not** perform temporal knot allocation. Their
selection frequencies cannot establish a DP or temporal-sparsification
contribution. The separate allocation and contribution studies retain their
own scopes. GrowFields has thirteen measured candidates but no shipped
thirteen-way selector. Its per-ceiling catalogue minimum is explicitly
post-hoc; the existing browser bundle is a separate deployed format. Do not
pool mesh selector decisions, GrowFields catalogue minima, plain/compact
transports and timing repetitions into one misleading frequency.

## Execution and evidence

Heavy phases run serially under the shared benchmark lock, one CPU and one
numerical-library thread, with the predeclared numerical workspace, per-process
address-space, CPU, wall and disk limits. A budget hit remains evidence; no
completed scientific case is rerun to improve its ranking and no failed output
can win selection. New phases use their own immutable source snapshot and
fresh output paths while ordinary product/documentation work may continue.

A separate source-free decoder process reads accepted packets, performs one
warmup and three timed decodes for each reported transport, and loads original
arrays only **after all timers**. Fresh original-source audits then establish
coverage, identities, dtype and distortion. Source-free integrity checks alone
do not re-establish source error.

The preflight receipt contains source and data hashes, original study paths,
calibration proof, packing-expression hashes, the fixed plan and historical
selection counts. It is appropriate to pin that receipt before fitting while
leaving its fresh-anchor status explicitly pending. Later anchor/measurement
receipts add evidence without rewriting historical facts or that pinned file.

[Encoder contracts](../contracts.md) ·
[Prior matched measurement and reproduction](../benchmarks/matched-three-dataset/reproduce.md) ·
[Temporal contribution scope](temporal-contribution-audit.md)
