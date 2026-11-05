# Minimax proposals for practical temporal compression

The temporal encoder has two distinct decisions: **which curves to offer** and
**which offered curves to join**. The existing shortest-path allocator can make
the second decision exactly for its additive byte objective, while its usual
least-squares (LS) coefficient proposal can miss a curve that satisfies the
maximum-error ceiling. This follow-up studies better proposals under the same
quantization, decoding, observation and storage contracts.

The implementation is in [temporal_lp.py](../../trajectory_codec/temporal_lp.py).
It is a bounded opt-in experiment for short runs, not the high-throughput
default for a million-trajectory field. The preceding
[allocation comparison](knot-allocation-comparison.md) gives the native DAG
model, an actual LS-admission counterexample, and the distinction from the
C1 quadratic SPOP/SplineOP formulation.

## What the LP fits

Fix an interval with original times `t_a,...,t_b`, its degree `p` (2 or 3),
origin `o`, quantization step `q` and canonical quantized endpoint values.
Normalize time by `u_j = (t_j-t_a)/(t_b-t_a)`. A Bezier curve is linear in its
control vectors:

```text
g(u) = sum(k=0..p) B_k^p(u) C_k,
B_k^p(u) = binomial(p,k) (1-u)^(p-k) u^k.
```

The endpoints `C_0,C_p` are fixed. Use the endpoint-interpolating line as the
base for the interior controls, and optimize corrections `z_k`. This changes
conditioning, not the real-valued curve family. After subtracting the fixed
and base contributions, each coordinate gives a small linear fitting problem
`W z ≈ r`. Its Chebyshev or minimax form is

```text
minimize rho
subject to -rho <= W z - r <= rho,
           rho >= 0.
```

For a quadratic there is one free handle coordinate plus `rho`; a cubic has
two plus `rho`. The constraints are at the original interior timestamps.
Endpoint residuals are fixed and checked separately by the eventual full
audit. This LP formulation is standard: see Boyd and Vandenberghe,
[*Convex Optimization*](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf),
§1.2.2, equations (1.6)-(1.7), and §6.1.1, printed pages 293-294. Earlier
Chebyshev-fitting references include Stiefel's
[1960 paper](https://doi.org/10.1007/BF01386203) and Barrodale and Phillips's
[Algorithm 495 (1975)](https://doi.org/10.1145/355644.355651), whose
[author-institution record](https://eprints.ncl.ac.uk/157917) gives the original
bibliographic details. These establish prior art; the project does not claim
to have invented minimax fitting or its LP reduction.

The implementation calls SciPy `linprog(method="highs-ds")`. The
[SciPy 1.11.1 documentation](https://docs.scipy.org/doc/scipy-1.11.1/reference/optimize.linprog-highs-ds.html)
describes the matching interface, numerical feasibility tolerances and solver
time limit. The underlying dual revised simplex implementation belongs to
HiGHS. The project's requested reference is Huangfu and Hall,
[*Parallelizing the dual revised simplex method*](https://doi.org/10.1007/s12532-017-0130-5),
*Mathematical Programming Computation* 10(1), 119-142 (2018); see the
[HiGHS attribution](https://highs.dev/). We use its serial solving path within
the enclosing process's CPU and memory limits.

## Why LP success is only a proposal

The stored handles must lie on the existing integer lattice. The encoder
therefore rounds the continuous controls, reconstructs the proposed curve
using the same numerical path as the decoder, casts to the source dtype, and
checks every original sample:

```text
max(j=a..b) ||cast_source_dtype(g(t_j)) - X_j||_2 <= epsilon.
```

That audit decides admission. An LP status flag does not replace it. A finite
nonoptimal incumbent returned at a time limit can still offer a valid curve;
conversely, a reported continuous optimum can fail after rounding or casting.
Failure to admit this proposal does not prove that no feasible quantized
curve exists.

Solving each coordinate independently minimizes a coordinatewise maximum
residual. It does **not** minimize the maximum Euclidean residual: the worst
x, y and z residuals can occur at different samples. For coordinate ceilings
`rho_1,...,rho_D`, `sqrt(sum rho_k^2)` bounds the real-valued Euclidean
residual, but may be conservative. The project's acceptance contract always
uses the actual vector residual, not a coordinate surrogate.

### A useful rounding bound, with a precise scope

Bernstein basis functions are nonnegative and sum to one on `[0,1]`; hence a
Bezier value is a convex combination of its controls. Farouki's
[author-hosted notes](https://faculty.engineering.ucdavis.edu/farouki/wp-content/uploads/sites/51/2021/07/Bernstein-polynomial-basis.pdf),
slides 23-24, state these properties; his
[publication record](https://faculty.engineering.ucdavis.edu/farouki/publications/)
identifies *The Bernstein polynomial basis: a centennial retrospective*,
*Computer Aided Geometric Design* 29, 379-419 (2012),
[DOI 10.1016/j.cagd.2012.03.001](https://doi.org/10.1016/j.cagd.2012.03.001).

The following is a direct application to this codec, in real arithmetic.
Rounding a handle to a step-`q` coordinate lattice perturbs its vector by at
most `sqrt(D) q/2`. The endpoints used by the LP are already fixed on that
lattice, so only interior controls change. For a quadratic their total basis
weight is `2u(1-u) <= 1/2`; for a cubic it is
`3u(1-u) <= 3/4`. Consequently,

```text
||g_rounded(u) - g_continuous(u)||_2
    <= sqrt(D) q/4         (quadratic),
    <= 3 sqrt(D) q/8       (cubic).
```

At the pilot's `q = epsilon/(2 sqrt(D))`, those bounds are `epsilon/8` and
`3 epsilon/16`. They explain why reserving a fitting margin can help. They
exclude floating-point evaluation error and the final source-dtype cast, and
do not make the continuous LP an exact lattice search. The actual decoder
audit remains authoritative. These bounds also do not bound the unknown true
trajectory between observed timestamps.

## Spending a limited proposal budget

The original LP pilot scans runs and intervals in a fixed endpoint order.
This is deterministic, but a finite LP budget can be consumed by early
intervals before considering another track or a more valuable merge.
The opt-in guided policy changes **which LP requests are made first**. It
does not change the scalar LP objective, canonical endpoints, quantization or
decoder.

First recover each run's exact retained LS path and additive cost `C_LS`.
Every newly proposed LP arc has degree at least 2 and therefore costs at
least `c_min_LP = 5 + 2 D w`. Every additional arc costs a positive number of
bytes. If `C_LS <= c_min_LP`, no path containing any new LP arc can strictly
improve this run's additive cost, even if several new arcs cooperate. The
guided policy retains the exact baseline path and skips both the full LS
cache and LP requests for that run. The `skipped_low_cost_runs` and
`skipped_low_cost_tracks` counters expose this safe prefilter. It is a
strict-additive-improvement bound, not a proof about alternative equal-cost
entropy-coded packets.

For the remaining runs, build the full LS arc graph before making LP
requests. Every originally admitted feasible interval is retained, although
a cheaper audited same-endpoint curve can replace its LS coefficient record.
At each guided iteration, let `F(a)` and `R(b)` be shortest additive costs to
`a` and from `b` in the current graph, and let `C` be the current complete-run cost. For a
not-yet-tested proposed degree `p` on `(a,b)`, its record cost is known before
fitting:

```text
c_p = 5 + p D w,
potential_gain = C - (F(a) + c_p + R(b)).
```

The proposal must lower the degree of an existing same-endpoint arc or add a
previously absent arc. The guided policy requests only strictly positive
single-arc gains, largest first, followed by longer spans and stable
run/end/begin/degree ties. After admitting an LP arc, it updates that run's
distances and reprioritizes the bounded catalogue. A rejected quadratic can
be followed by a cubic when that request still has positive potential.

If the proposed curve passes, its LS/current-graph prefix and suffix give an
actual feasible complete path at that stated additive cost. This is a useful
acquisition heuristic. It is **not a lower bound for the graph containing
all future LP arcs**: current graph distances are upper bounds on distances
after adding arcs. Two new arcs might help together even if neither gives an
improving one-arc witness. Nonpositive opportunities are therefore
heuristically unsearched, rather than certified irrelevant. Exhausting this
queue is distinct from exhausting a time, call or candidate budget.

The unchanged endpoint-order policy remains available as a control. Both
use the same finite proposal/call/solve/deadline caps in the matched study.
Uniform scan and guided scan explore different bounded catalogues; there is
no theorem that the latter always wins. Report actual LP requests, calls,
accepted and selected arcs, budget termination and attempted time, including
work that does not improve the final packet.

## What is guaranteed after adding proposals

For refined runs, the final DP solves the additive shortest-path problem over
the retained LS intervals and admitted LP replacements/new intervals. Same
endpoints make the future independent of the incoming path under the native
C0 model. Replacing a same-endpoint LS arc by a cheaper audited curve preserves
an equal-or-cheaper representative of every original additive path; it need
not retain the literal old coefficients. Thus the best additive objective
cannot exceed the LS baseline. Certified low-cost runs retain only the exact
baseline path and do not require a full interval catalogue. The engine also
keeps the original complete baseline arrays separately for the final packet
comparison.

Complete Zstd packet size is nonadditive. A union path with fewer pre-entropy
bytes can still produce a larger packet. A practical finite wrapper therefore
compares the complete, freshly audited LS and augmented packets and retains
the smaller witness, with stable baseline ties. This gives a **no-larger
complete-byte result relative to the included LS witness**, while charging
all proposal, packing and validation work. It is not an entropy-global
optimum or a guarantee of a faster encoder. This guarantee applies to a
normally returned accepted packet. If the optional attempt fails or exhausts
its outer budget, only an independently accepted baseline can remain eligible
and the failed attempt must remain explicit evidence; an interrupted fitting
call is not promised to return a fallback.

The [explicit refinement helper](../../trajectory_codec/temporal_refinement.py)
performs this two-packet comparison and returns the existing native point
schema with the `dp-mixed` decoder. Search provenance stays in the separate
receipt; this is an encoder recipe, not a new decoder format or a changed
streaming default. Point-packet row identities are the original input-array
order. Applications needing global IDs or labels must retain their
application mapping or use the observed-field transport. Both float32/64
sources and visibility gaps are supported within the helper's short-window
shape/work limits, with the same fresh source-dtype Euclidean audit.

The current experiments are small original-track windows. Their code and
resource contracts make the behavior reviewable; they do not establish a
full-field compression gain or throughput on millions of trajectories.

## What a joint Euclidean formulation would change

For a fixed interval, degree and endpoints, stack all free real control
coordinates into `c`. Each vector residual is affine, `A_j c - b_j`. The
continuous joint minimax problem is

```text
minimize r
subject to ||A_j c - b_j||_2 <= r for every original sample j,
           r >= 0.
```

This is an SOCP, a standard convex formulation; see Lobo, Vandenberghe, Boyd
and Lebret, [*Applications of Second-Order Cone Programming*](https://web.stanford.edu/~boyd/papers/socp.html),
*Linear Algebra and its Applications* 284, 193-228 (1998). It would align the
continuous fitting objective with the vector norm in the contract. It would
still require rounding and decoder auditing. Requiring integer control
coordinates gives a mixed-integer conic problem; an ordinary continuous SOCP
is not a certificate of lattice feasibility. Floating-point casting is
another implementation constraint, not silently included in that convex
model.

A joint solver is worth integrating only if the measured limitation is the
coordinate surrogate rather than proposal scheduling or solver overhead.
The immediate practical question is whether a bounded guided use of the
existing small LPs produces enough final-byte reduction to justify its
all-in encoding cost. Better scalar fitting, improved allocation and changed
coding must retain separate ablations and references.

## Measured decision: keep ordinary DP as the practical recommendation

The [matched follow-up](../benchmarks/minimax-proposals/README.md) evaluates
three fixed policies on the same six development-known cloth windows, eight
original tracks and 64 original frames per window, at the three existing
error ceilings. All **54/54 policy cases** pass the original-source maximum
Euclidean error, exact clock/ID and full-coverage audits. The study takes
115.72 seconds and records 326.39 MiB peak individual-process RSS, within its
declared resource caps.

At the middle ceiling, `epsilon = 0.0005 D0`, the sums over six windows are:

| Policy | Selected complete bytes | Verified encoding time |
| --- | ---: | ---: |
| Ordinary LS-proposal DP | 10,301 B | 0.047 s |
| Endpoint-order LP scan, with complete-packet incumbent | 10,296 B | 3.396 s |
| Guided LP, with complete-packet incumbent | 10,301 B | 11.666 s |

Each encoding time sums six single verified searches, rather than repeated
timing medians. The optional recipes charge their attempted LP search and
complete-packet acceptance work even when the retained baseline wins. These
are measured recipe costs, not an intrinsic comparison of LP solver speed.

Across the three ceilings, the endpoint-order scan saves only **10, 5 and
3 bytes**, respectively, each in the sum of six complete packets. Only one
clip per ceiling contributes those savings. It admits 35, 54 and 76 LP
proposals, but most do not affect the selected packet. The guided search
admits no LP proposals in these 18 input/bound cases and saves no bytes.
Its positive one-arc priority rule is not a feasibility oracle; this result
does not prove that every untested curve or cooperating set of arcs is
useless.

The practical conclusion is negative: within this model, catalogue and
budget, extra minimax proposals are **not a useful compression-cost tradeoff
on these windows**. The five-byte middle-bound gain is about 0.05%, while the
scan costs much more encoding time. Ordinary DP therefore remains the
recommended option. The explicit refinement recipe defaults to the better
tested LP policy, `scan`, for callers who deliberately request the optional
experiment; it is not added to the ordinary streaming selector or silently
enabled in production profiles.

The analytical LS-miss example still establishes a real limitation of the
proposal rule, but does not establish that the limitation dominates practical
storage on this cohort. Likewise, the available SOCP formulation is not by
itself a reason to add another expensive default. More joint-norm fitting
would need a case showing worthwhile final-byte gains after all acceptance
costs, and scaling evidence beyond these already-known small windows.

[Shared contracts](../contracts.md) ·
[Temporal contribution audit](temporal-contribution-audit.md) ·
[Earlier matched allocation results](../benchmarks/knot-allocation/README.md)
