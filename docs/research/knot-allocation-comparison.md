# What is different about the knot-allocation problems?

This note compares the native temporal allocator with SPOP/SplineOP. It is a
comparison of mathematical problems and the inspected implementation, rather
than a claim that either method is universally superior. The accompanying
benchmark must identify its exact author commit and any separately labelled
correction; the two methods do not solve the same optimization problem.

The closest primary references are [SPOP, EUSIPCO 2025](https://eurasip.org/Proceedings/Eusipco/Eusipco2025/pdfs/0002687.pdf),
the [published SplineOP record](https://doi.org/10.1016/j.sigpro.2026.110801),
and the author implementation, inspected at
[`197b5fbe`](https://github.com/nicolascecchi/SplineOP/tree/197b5fbe98277722761244173d9ba0b1c0d51f8a)
and the earlier
[`45f91dec`](https://github.com/nicolascecchi/SplineOP/tree/45f91dec5b2b98e16b2c2974a45fac7365d7a0e6).
The publisher lists the journal article in the January 2027 issue. Its abstract
describes an L0-penalized formulation. The full conference paper and the pinned
public source are the basis for the algorithmic details below; the journal
abstract alone does not establish a stronger optimality theorem.

## First separate fitting, allocation and coding

A trajectory gives observed pairs `(t_j, X_j)`, with `X_j` in two or three
dimensions. A fitted model `g` produces decoded positions

```text
Xhat_j = cast_to_source_dtype(g(t_j)).
```

Three decisions remain distinct:

1. **Fitting:** which polynomial coefficients or knot values are possible?
2. **Allocation:** where do pieces start and stop, and how many are used?
3. **Coding:** how many complete bytes encode the selected model and its identities?

A globally best allocation in a restricted fitting family need not be the
best curve in a larger family. A smaller model before entropy coding need not
produce a smaller compressed archive. Neither implication should be inferred
from the word “global”.

## The native allocator's finite problem

The implementation is in [the temporal kernels](../../trajectory_codec/_temporal_kernels.py),
[the bounded pilot](../../benchmarks/knot_allocation.py), and
[the K-best catalogue](../../trajectory_codec/temporal_paths.py).

For one visible run, fix an origin `o`, a step `q`, an integer width `w`, and a
canonical quantized position at every observed time:

```text
P_j = round((X_j - o) / q).
```

The pilot uses `q = epsilon / (2 sqrt(D))`. These values are fixed before the
partition is chosen. An arc `(a,b)` therefore always has the same decoded start
and end positions, independently of the prefix that reaches `a`.

For each proposed interval, the fitter tries degrees 0, 1, 2 and 3. Degree 0
requires equal canonical endpoints. Degrees 2 and 3 use endpoint-constrained
least squares for their interior Bézier handles, then round those handles to
the same integer lattice. Admission checks every original sample in the arc
after the source-dtype cast:

```text
max over a <= j <= b of ||Xhat_j - X_j||_2 <= epsilon.
```

The lowest accepted degree is retained. With `D` coordinates and `w` bytes per
integer, its additive arc cost is

```text
c(a,b) = 4 bytes for the end index + 1 degree byte + d(a,b) D w.
C[0] = 0
C[b] = min over admitted arcs (a,b) of C[a] + c(a,b).
```

The initial control and fixed run information are independent of the chosen
path. This proves shortest-path optimality for **these admitted arcs and this
additive cost**. The proof uses a useful simplification: joining arcs imposes
position continuity, but no constraint on the incoming or outgoing velocity.
The future is independent of how the canonical position at `a` was reached.

Keeping only the lowest admitted degree on a fixed arc is safe for this
objective: it has the same endpoints and one span, but fewer stored controls.
That dominance argument does not apply to final entropy-coded size.

Runs of at most 64 samples test all intervals. Longer runs use the explicitly
bounded interval family in the implementation. Greedy visits that family from
the farthest endpoint backward and accepts its first feasible arc; it is a
different allocation policy. The K-best implementation retains several exact
additive paths, followed by bounded whole-packet reranking. That reranking is
heuristic with respect to final compressed bytes.

### The bounds used inside a DP iteration

The current best feasible prefix at `b` is an upper bound for that prefix's
additive objective. Before fitting `(a,b)`, the code obtains a lower bound:

```text
d_min = 0 if P_a == P_b, otherwise 1
L(a,b) = C[a] + 5 + d_min D w.
```

Different endpoint positions cannot be connected by a constant span. A
nonconstant proposal costs at least one new control. If this lower bound
cannot improve the incumbent, including the implementation's span-count tie
rule, fitting that arc is unnecessary. Otherwise the coefficients are proposed
and audited. The `dp-count` variant reverses the lexicographic priority: span
count first, additive bytes second.

This is a bound on a finite prefix/path problem. It is not a lower bound on the
number of knots required by arbitrary continuous coefficients, on a C1 spline,
or on the final Zstd archive. Given arc costs, the path recurrence is quadratic
in the number of times; computing all arc proposals by scanning their samples
can take cubic work in the run length. Bounded runs and evaluation budgets are
important to the practical implementation.

## What SPOP and the inspected SplineOP code optimize

The conference formulation (§II and §III, exact recurrence (6) and practical
recurrence (7)) minimizes squared reconstruction error at a fixed
number of quadratic pieces, with continuous value and first derivative. Its
exact recurrence includes both endpoint position and velocity. The practical
algorithm discretizes values and initial velocities and propagates a selected
velocity history. The paper describes this as an approximation, with practical
complexity `O(K n^2 T^2)` for its scalar state count `n`.

The inspected public release is more general than a scalar-only reading of
that paper. Its [C++ implementation](https://github.com/nicolascecchi/SplineOP/blob/197b5fbe98277722761244173d9ba0b1c0d51f8a/src/SplineOP.cpp)
accepts a joint `dimensions × observations` matrix. Each state is a complete
position vector; coordinates share knot times and state choices. Its
[segment cost](https://github.com/nicolascecchi/SplineOP/blob/197b5fbe98277722761244173d9ba0b1c0d51f8a/src/QuadraticCost.cpp)
sums squared errors across dimensions. It should not be described as three
independent scalar fits.

The release offers penalized and fixed-count classes. In the penalized
`predict(beta)` path, the first segment contributes its reconstruction cost and
each subsequent segment adds `beta`: this is a penalty per change. In the
[fixed-count class](https://github.com/nicolascecchi/SplineOP/blob/197b5fbe98277722761244173d9ba0b1c0d51f8a/src/SplineOP_constrained.cpp),
the input `K` counts interior changes and the loop fits `K+1` pieces. That differs
from the conference notation, where `K` denotes pieces. Reports must use the
actual resulting count rather than equating the two parameter names.

The current state generator includes the observed vector as state zero and
adds seeded Gaussian vector perturbations. This differs from the conference
paper's uniformly spaced scalar candidates. Its initial velocity candidates
come from per-coordinate quadratic regressions on specified prefix lengths,
implemented by [SpeedEstimator.cpp](https://github.com/nicolascecchi/SplineOP/blob/197b5fbe98277722761244173d9ba0b1c0d51f8a/src/SpeedEstimator.cpp).
A pinned-release comparison must record these actual settings.

The inspected C++ costs use integer observation indices as time. On a regular
clock, an affine time conversion preserves the fitted positions and only
rescales velocities. The native fitter accepts strictly increasing irregular
clocks; a matched comparison with unchanged author code must therefore use
regular-clock windows or explicitly disclose a time-model extension.

The exact C1 state matters. For a segment of length `h`, start value `p`, end
value `r`, and incoming velocity `v`, the quadratic is

```text
g(s) = p + v s + ((r-p-v h)/h^2) s^2,   0 <= s <= h,
v_out = 2(r-p)/h - v.
```

Thus two prefixes reaching the same position with different velocities have
different possible continuation costs. The practical release stores one
selected velocity per `(time, position-state)` in the penalized case and per
`(piece-count, time, position-state)` in the fixed-count case. It does not retain
every velocity history. Consequently, one should not transfer the native
position-only shortest-path proof to this C1 recursion.

For example, consider two prefixes on `[0,1]`, both ending at value zero. A
constant prefix has outgoing velocity zero; `t(t-1)` has outgoing velocity one.
The constant prefix fits zero-valued prefix observations better. On a later
interval `[1,3]` whose observations follow `t-1`, the second prefix permits an
exact linear continuation, whereas the first requires a curved quadratic.
With enough later observations the initially worse prefix can win overall.
This constructed continuation argument shows why prefix cost alone does not
establish velocity-state dominance. It is not a claimed empirical failure of
every SplineOP run.

## The model classes are not nested

| Choice | Native admitted catalogue | SPOP/SplineOP family |
| --- | --- | --- |
| Knot locations | Original time indices; all intervals only in the bounded short-run case | Observed time-grid changes in the inspected release |
| Values at knots | One fixed canonical quantized source position per time | Selected candidate positions, which may move away from the observation |
| Degree | Mixed 0–3 | Quadratic pieces, including degenerate lines/constants |
| Join constraint | C0; corners are permitted | C1 model; velocity propagates across a join |
| Distortion criterion | Hard decoded maximum vector error | Squared-error objective, fixed count or change penalty |
| Primary allocation objective | Additive quantized-record bytes, or span count | Reconstruction SSE with count/penalty settings |
| Exactness statement | Exact finite admitted-DAG additive optimum | Practical reduced-state recursion; do not infer a continuous global optimum |

A corner gives one direction of the distinction. For samples

```text
t = [0, 0.5, 1, 1.5, 2]
x = [1, 0.5, 0, 0.5, 1],   y = z = 0,
```

two line segments represent `abs(t-1)`, with a velocity jump. With two C1
quadratic pieces and a knot on this sample grid, the maximum coordinate error
cannot be less than `1/8`. At the middle knot, equality of the left/right
quadratic derivatives requires the five fitted values to satisfy

```text
z0 - 4 z1 + 6 z2 - 4 z3 + z4 = 0.
```

The observations give `-2`; perturbing each by at most `epsilon` can change
that expression by at most `16 epsilon`. At either other interior knot, one
piece covers four values whose third difference is nonzero; its corresponding
bound is also `1/8`. This is a small fixed-count statement, not a claim that a
C1 model with sufficiently many pieces cannot approximate the corner.

The reverse distinction is endpoint freedom. On four times `0,1,2,3` with
values `[0,0,0,1]`, the unrestricted least-squares quadratic has values
`[0.05,-0.15,0.15,0.95]` and SSE `1/20`. A quadratic pinned to the original two
endpoint values has its best interior values `[-1/6,1/6]` and SSE `1/18`.
Canonical-endpoint fitting excludes the first curve. A finite author state
cloud need not contain that exact optimum; the example explains the freedoms
in the underlying model families, rather than predicting a particular seeded
release output.

### An admitted proposal is not a feasibility oracle

There is also a limitation inside the native family. Set times to
`[0,1/4,1/2,3/4,1]`, positions to `[(0,0,0),(0,0,0),(1,0,0),(0,0,0),(0,0,0)]`,
and `epsilon=0.47`. The pilot step is `q=epsilon/(2 sqrt(3))`.

The endpoint-pinned least-squares quadratic has its only interior handle at
`16/17` on the active coordinate. It rounds to `7q`; its middle error is
`1-3.5q`, about `0.52513`, so admission rejects it. The cubic least-squares
handles both round to `5q`; its middle error is about `0.49121`, also too large.
Constant and linear proposals fail as well.

Yet the same-endpoint, same-step quadratic with interior handle **`8q`** has
middle error about `0.45729` and quarter-point errors about `0.40703`. It passes
the bound. The implementation's catalogue can therefore omit a feasible
quantized quadratic even when it examines every interval. This derived example
explains the exact boundary of the native optimality claim; it is not a reason
to call a successful source-audited packet invalid.

## Count, error and bytes answer different questions

For `S` C1 quadratic pieces in `D` dimensions, knot values plus one velocity
contain `D(S+2)` real-valued parameters. A native mixed-degree run stores
`D(1 + sum d_s)` integer controls. The latter can be much cheaper for mostly
linear spans, while a smooth quadratic representation shares derivatives and
does not need separate cubic handles. Parameter precision, end indices, degree
tags, clocks, IDs, framing and entropy coding all affect complete storage.
Equal segment counts are not equal parameter counts or equal byte budgets.

For `T` vector observations,

```text
RMSE <= max_j ||error_j||_2 <= sqrt(T) RMSE.
```

A low mean error cannot certify a maximum-error ceiling. An exact raw-model
SSE at most `epsilon^2` would suffice before rounding, but is much more
restrictive than the necessary `SSE <= T epsilon^2`; serialized/source-dtype
reconstruction still needs checking. Conversely, satisfying the native maximum
bound does not make its curve an SSE optimum.

An exact penalized optimizer selects supported points of an error/complexity
trade-off. A penalty sweep need not recover every fixed-count optimum. A small
tested penalty grid that has no eligible source-error candidate establishes
only a result for that grid, not impossibility for the spline family.

For a concrete example, suppose the best available `(pieces, SSE)` pairs are
`(1,9)`, `(2,5)` and `(3,0)`. The middle pair is Pareto optimal: fewer pieces
mean more error, and less error needs more pieces. Yet for it to minimize
`SSE + beta * pieces`, comparison with the first pair requires `beta <= 4`,
while comparison with the third requires `beta >= 5`. No penalty can satisfy
both. Under the constraint `SSE <= 5`, two pieces are nevertheless the minimum
feasible count. Penalizing interior changes gives the same result, since
`beta * (pieces-1)` subtracts the same constant from every objective. Thus even
an arbitrarily dense penalty sweep of an exact solver need not solve the
error-constrained allocation problem. A maximum-L2 constraint introduces the
additional mismatch between peak error and SSE; the practical reduced-state
search adds its own approximation. This is a general objective distinction,
not a measured claim about a particular SplineOP signal.

## What a fair benchmark can conclude

Use the same original vector tracks, sample times, visibility scope and source
dtype. Keep original IDs. Count all necessary decoder parameters and complete
containers, with a common lossless storage policy where representations permit
it. Preserve the different model families rather than quietly making one
algorithm solve the other's problem.

Report three views:

1. **Hard-error eligibility:** every decoded original sample must satisfy the
   same maximum-L2 bound. Choose the smallest eligible complete packet among
   each explicitly bounded profile set; retain ineligible and failed trials.
2. **Allocation/rate–distortion:** retain all tested counts, parameter counts,
   maximum error, RMSE and bytes. An SSE-oriented method may offer useful
   curves even when one of its outputs is ineligible for a particular hard cap.
3. **Cost and scope:** count all settings tried, fitting/verification time,
   source-free decoding time and budget failures. Small original-track windows
   do not certify a complete mesh or million-trajectory throughput.

The clean within-native comparison remains uniform versus greedy versus DP in
the *same* quantized proposal grammar. The external comparison tests practical
representations under a shared acceptance contract. These are complementary
experiments, not interchangeable proofs of algorithmic dominance.

For every author build, independently test interval costs against direct SSE
and reconstruct simple constant, linear and quadratic inputs before real data.
Source-inspection suspicions, proved release discrepancies, and a corrected
control must be distinct. A numerical correction must never be presented as
the untouched author implementation.

### Author-version integrity check

The first check compiled the unchanged numerical files at both author pins,
using the same first-party transport and direct-SSE probe. On 144 joint-XYZ
intervals drawn from constant, linear, quadratic and smooth perturbed inputs,
the newer `197b5fbe` build disagreed with directly evaluated half-open SSE on
116 cases. For the constant vector `(1,1,1)`, interval `[0,1)`, equal unit
endpoints and zero starting velocity, the model matches the observation
exactly: direct SSE is zero, while that build reports three.

Source inspection isolates a prefix-sum indexing discrepancy: its cumulative
array at column `r` sums observations with indices less than `r`, while its
interval accessor uses columns `t-1` and `s-1`. The constant nonterminal probe
does not depend on any disputed final-endpoint convention.

The genuine earlier author commit `45f91dec5b2b98e16b2c2974a45fac7365d7a0e6`,
dated 2025-12-01, uses the consistent prefix differences. It passed all 144
probes, with a largest absolute discrepancy of `2.84e-14`. It already supports
joint vector inputs and propagated velocities. Using this untouched earlier
version, clearly labelled, is preferable to attributing the newer build's
discrepancy to the underlying spline method or silently repairing the author
source.

The benchmark's selected-path certificate reconstructs the first incoming
velocity from the first selected segment's stored outgoing velocity, then
propagates the C1 recurrence through every selected knot. It independently
checks the reported half-open SSE plus change penalties, initial-velocity
membership and intermediate velocities. The final observation's residual is
recorded separately and included in the source-error audit. This distinction
matters when candidate endpoint values may move away from observations.

These checks establish specific arithmetic and reconstruction agreements on
the tested builds; they do not prove that reduced-velocity-history search is
globally optimal. The machine-readable probe cases and exact build provenance
must accompany the benchmark evidence.

## What is established prior art, and what remains worth developing?

Dynamic programming for free-knot approximation is established: Cox's
[1971 paper](https://doi.org/10.1093/imamat/8.1.36) discusses global DP solutions
for discontinuous free-knot piecewise polynomials. Imai and Iri's
[October 1986 paper, *Computational-geometric methods for polygonal approximations of a curve*](https://doi.org/10.1016/S0734-189X(86)80027-5)
addresses optimal polygonal approximation with vertices restricted to the
input; their
[1988 chapter, *Polygonal Approximations of a Curve — Formulations and Algorithms*](https://doi.org/10.1016/B978-0-444-70467-2.50011-4) explicitly
distinguishes error-constrained and complexity-constrained formulations.
These are precedents, not implementations of our exact decoded XYZ contract.

The existing [coordinate-minimax LP pilot](../../trajectory_codec/temporal_lp.py)
already enlarges the native LS catalogue within strict call/time limits. It
quantizes and audits each proposal, retaining the LS union, but is not a
complete quantized Euclidean-feasibility oracle. The present matched allocation
ablation deliberately excludes this fitting change. Useful directions include
advancing beyond that pilot, an explicit finite position/velocity state graph for a C1 option,
and better links between additive records and final bytes. A graph with a
finite *complete* state and prefix-independent edge costs admits the usual
shortest-path proof; choosing that state and its manageable size is the hard
part. Real entropy coding introduces history beyond a time index, so bounded
reranking remains a heuristic unless that coding state is explicitly modeled.

The defensible present distinction is a practical, bounded, quantization-aware
allocation implementation with a clear hard-error contract and a scoped
finite-DAG guarantee. The benchmark can establish its usefulness. It cannot
establish that DP knot selection, temporal sparsity or spline compression were
invented here.

[Earlier contribution audit](temporal-contribution-audit.md) ·
[Observation contracts](../contracts.md) ·
[Codec extension guide](../guides/extending-codecs.md)
