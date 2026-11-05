# Do better coefficient proposals improve practical compression?

**On these cloth windows, additional LP search is not worth enabling by default.**
The ordinary LS-based DP already captures nearly all of the measured storage
benefit. The bounded LP scan saves 10/5/3 total bytes at the three error ceilings;
the new guided policy saves none. This is useful negative evidence: enlarging
the tool portfolio should not automatically enlarge the selector's default
search. Existing large-field greedy/mesh defaults remain unchanged.

![Complete bytes, tiny LP savings and the much larger verified encoding cost.](comparison.png)

At the middle ceiling, `epsilon = 0.0005 × D0`:

| Policy | Six complete packets | Verified encoding | Isolated decoding | Actual RMS / D0 |
| --- | ---: | ---: | ---: | ---: |
| LS DP | **10,301 B** | **0.047 s** | 3.88 ms | 0.00022504 |
| LP scan | 10,296 B | 3.396 s | 3.78 ms | 0.00022574 |
| LP guided | 10,301 B | 11.666 s | 3.56 ms | 0.00022504 |

LP scan saves **0.0485%** here at about **73×** the verified encoding cost.
Both LS and scan use 227 pieces, 510 stored control vectors and 6,679 additive
arc bytes. The five-byte final-size change does not establish fewer knots or
controls. The attained RMS also changes slightly. Small decoding differences
are descriptive local measurements, not a demonstrated speed improvement.

Read the [full table at all three ceilings](table.md),
[machine-readable summary](summary.json),
[mathematical method and primary references](../../research/minimax-proposals.md)
and [explicit library recipe](../../guides/temporal-refinement.md).

## Matched question and data

The [previous allocation study](../knot-allocation/README.md) showed that DP
beats uniform allocation and modestly improves greedy in the same grammar.
It also proved that an LS coefficient proposal can miss a feasible curve.
This follow-up asks whether addressing that limitation pays in complete bytes.

Reuse exactly the same six **development-known** cloth windows: eight original
hash-selected tracks and 64 consecutive frames each, at
`epsilon / D0 = (0.0001, 0.0005, 0.001)`. All original float32 XYZ samples remain
in reconstruction/audit scope. Exact float64 clocks, original uint32 IDs and
full coverage are retained. These 18 input/bound cases are small allocation
windows, not complete-field compression or a newly unseen test set.

All three arms use the same endpoints, `q = epsilon / (2 sqrt(3))`, integer
controls, degree 0-3 polynomial grammar, additive-byte DP, minimal `dp-mixed`
decoder metadata and complete Zstd3 framing. Every LS witness in every arm
matches the corresponding packet from the preceding study byte-for-byte.
This isolates the admitted coefficient proposals without a profile-label or
metadata-size advantage.

## Three finite policies

- **LS DP:** the existing quantized endpoint-constrained LS proposals.
- **LP scan:** the existing coordinate-minimax LP proposal order, scanning
  intervals by their endpoints.
- **LP guided:** an opt-in ordering across all runs, prioritizing strictly
  positive single-edge additive saving opportunities. Its prefix/suffix costs
  are feasible-path estimates, not global infeasibility bounds. It can miss
  cooperating arcs and spend its budget on infeasible long intervals.

Both LP arms receive 256 proposal attempts, 768 coordinate-solver calls,
0.1 seconds per HiGHS solve and a 10-second proposal-dispatch budget per case.
Controls are rounded and independently checked against every original sample;
the LP status alone never establishes Euclidean feasibility. The LS witness is
retained. Certified low-cost runs in guided search keep their exact LS path:
no path containing a new quadratic-or-higher LP edge can beat a run already
costing at most `5 + 2 D w` bytes.

The raw LP-union packet and the accepted LS packet are both freshly audited.
The final policy returns raw LP only when it is strictly smaller in complete
bytes; ties retain the exact LS packet. Raw sizes, parameter counts, attempted
work, accepted-proposal counts and stopping reasons remain visible. No raw
entropy regression occurred in these 36 LP cases, although the fallback rule
has a separate contract test. Aggregate effort receipts are retained; this is
not a full transcript of every internal solver iteration.

## What happened

All **54/54 policy cases** pass the full-source error, identity and coverage
audits. Independent review verifies all 162 accepted/baseline/raw packet
witnesses and 216 source-free replay identities. The study takes **115.72 s**
wall time; peak recorded individual-process RSS is **326.39 MiB**.

The scan accepts 35/54/76 additional proposals across the three ceilings, but
only one clip's selected packet improves at each ceiling: the **same**
`garment_anim_all__sim_00023` window, saving 10/5/3 bytes. These are not three
independent successful clips. Guided accepts zero LP proposals and saves zero
bytes. Its ordering is sound as a bounded heuristic, but gives poor return on
this cohort. Five of six cases per bound exhaust the proposal cap in each LP
arm; the stationary case needs no solver calls. Limits were not increased to
rescue a result, and no completed scientific case was retried.

The analytical LS-admission limitation remains real. It simply is not the
main measured storage opportunity here. This does not establish that LP or
joint-L2 fitting cannot help other signals, budgets or curve families.

## Practical product behavior

`trajectory_codec.temporal_lp` retains its original `scan` default and offers
`lp_strategy="incumbent"` explicitly. `encode_with_baseline` exposes the exact
LS arrays without a second fit. The new
`trajectory_codec.temporal_refinement.encode` recipe compares two complete
standard native point packets and returns separate search evidence. It uses
scan as the explicit refinement default because scan was the better tested LP
policy; ordinary LS DP remains recommended for these windows.

The recipe is limited to eight tracks and 64 frames, supports source float32/64
and visibility gaps, and decodes through the existing unified native decoder.
It adds no format or default portfolio member. A successful return cannot be
larger than its identically framed LS incumbent. Fitting/resource exceptions
can still fail the call; this is not an unconditional availability guarantee.
Its point framing stores original row order, clock and mask, while explicit
global IDs require their own identity transport. Its byte totals therefore
differ from this study's explicit-ID pilot framing.

## Timing, limits and reproduction

Each arm computes and pays for its own LS fit. LP arms reuse that exact witness
internally, rather than receiving a free baseline from another arm. Verified
encoding includes proposal search, both packet formation/audits and one final
common decode/source audit. Identical tiny native JIT warmup is excluded from
policy latency but charged to worker CPU/wall/RSS. First-use SciPy import stays
in LP latency. There is one encoding measurement per policy/case, not an
encoding-time distribution.

Separate decoder workers perform one warmup and three timed replays for each
accepted packet, loading originals only after **all** timers end. E above sums
six verified searches; D sums six three-replay medians. RMS is the root-mean-
square of the six normalized per-window RMS values, with equal sample counts.

The finite plan has 72 workers: three encoders and one decoder for each case.
Bounds are one CPU/thread, 64 MiB declared work, 768 MiB worker address space,
384 MiB controller, 60-second encode-worker CPU/wall ceilings, a 30-second
decoder wall ceiling, 900-second study deadline and 1 GiB study disk cap.
Conservative controller-plus-worker address-space ceilings total 1,152 MiB;
RSS is measured separately. In-process solver dispatch is not a hard Python
interruption, so supervised workers enforce the outer limit.

Rebuild tables and figures without fitting or loading source arrays:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/build_minimax_report.py \
  --report docs/benchmarks/minimax-proposals/evidence/report.json.gz \
  --output-dir docs/benchmarks/minimax-proposals
```

For a new measurement, provide the unchanged historical prepared inputs and
run from an isolated source copy into a fresh directory:

```sh
python -m benchmarks.minimax_allocation \
  --pilot-recipe docs/demos/cloth/round2/protocol/knot-pilot.json \
  --output-dir /fresh/minimax-study
```

[Evidence](evidence/report.json.gz), [protocol](evidence/protocol.json.gz) and
[measured source](evidence/measured-source.zip) preserve the exact run. The
post-study preference for scan changes only the new recipe/capability default;
the measured fitter and harness remain unchanged. Historical reports and
archives are intact. [Validation](../../development/validation/minimax-proposals/review.json)
retains original test/preflight diagnostics and successful isolated checks.

## Attribution

Coordinate-minimax fitting by LP is established Chebyshev approximation;
the scalar reduction is described by
[Boyd and Vandenberghe, *Convex Optimization*, §§1.2.2 and 6.1.1](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf).
The numerical implementation uses
[SciPy `highs-ds`](https://docs.scipy.org/doc/scipy-1.11.1/reference/optimize.linprog-highs-ds.html)
and the HiGHS dual revised simplex solver, attributed to
[Huangfu and Hall (2018)](https://doi.org/10.1007/s12532-017-0130-5).
The [method note](../../research/minimax-proposals.md) also cites historical
Chebyshev algorithms, Bernstein-basis properties and the joint-Euclidean SOCP
alternative. Our additions are bounded proposal scheduling, witness reuse,
complete-packet acceptance and measured integration; no new LP or universal
free-knot solver is claimed.
