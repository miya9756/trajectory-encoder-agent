# Bounded temporal refinement

Use this explicit library recipe when a **small trajectory window** deserves
more encoding effort. It keeps a least-squares DP packet, proposes additional
curves with coordinate-minimax LPs, audits both complete packets, and returns
the smaller accepted packet. A tie keeps the original LS witness. It is an
opt-in tool, with at most eight tracks, 64 frames and two or three coordinates;
the large-field streaming defaults stay unchanged.

```python
from trajectory_codec.temporal_refinement import encode
from trajectory_agent.archive import decode_archive

# X: float32/64 ndarray (tracks, frames, 2 or 3).
# times: shared increasing float64 clock; valid: boolean visibility mask.
packet, evidence = encode(
    X, times, valid, epsilon=0.01,
    lp_strategy="scan",  # Better of the two LP policies in the saved cloth study.
    lp_candidate_budget=256, lp_solver_call_budget=768,
    lp_time_limit=0.1, lp_wall_time=10.0,
    max_work_bytes=64 << 20,
)
restored = decode_archive(packet, max_work_bytes=64 << 20)
print(evidence["selected"], evidence["savings_bytes"], evidence["lp"])
```

Install hard CPU, memory and wall limits around library calls, as with the
other encoders. The study uses a fresh one-CPU, one-thread process with 768 MiB
address space and a 60-second worker ceiling. `max_work_bytes` accounts for
declared arrays/caches, not interpreter or JIT allocations. An in-process
deadline cannot interrupt a running native call. `wall_seconds` rejects a
completed action that overran its budget; a supervising process supplies the
hard interruption. Original input arrays, imported dependencies and search
cost must all fit the process limits.

## What changes, and what the decoder needs

The guided strategy spends the proposal budget across all runs, prioritizing
positive estimated one-edge additive savings. It skips a run when even the
cheapest possible new LP edge cannot beat its retained LS cost. The older
endpoint-order policy remains available as `lp_strategy="scan"`. Both retain
the original LS solution and obey the same proposal/call/solve/deadline caps.
Zero proposal budget returns the unchanged LS model without invoking an LP.

The recipe emits the existing native point schema and polynomial decoder,
using minimal, shared decoder metadata for both candidates. It introduces no
new format or external decoder dependency. Search settings, LP counts,
stopping reasons, rejected proposal diagnostics and measured savings are in
the returned evidence, not hidden decoder state. Complete bytes cannot exceed
the recipe's identically framed LS incumbent **when the function returns
successfully**. An LP fitting/resource exception can still fail the call; the
recipe does not promise recovery from arbitrary failures.

The point packet preserves source dtype, original row order, canonical
float64 timestamps and visibility, including NaNs at unobserved samples.
Global uint32 IDs or application labels require an explicit identity mapping
or the corresponding observed-field transport. It does not contain mesh
topology. The isolated study's pilot transport stores explicit global IDs and
has different framing; its exact byte totals are not this API's packet sizes.

## Choosing effort

Start with ordinary DP for latency-sensitive work. Use refinement explicitly
for storage-oriented short windows and inspect `savings_bytes` together with
elapsed time and LP counts. A successful fallback can mean the search was
correct but did not pay for itself. Do not infer throughput for millions of
trajectories from an eight-track pilot.

On the saved cloth windows, LP scan saves only 10/5/3 total bytes at the three
ceilings; guided search saves zero. This does not justify a default extra
search. The recipe uses scan as its explicit refinement default because it
was the better of the two measured LP policies, while guided remains an
experimental choice. Both remain outside production selector defaults.

`temporal_lp.encode` remains the lower-level array API, with the original
`scan` default; `encode_with_baseline` exposes its retained witness without a
second fit. These array APIs minimize additive record cost and do not promise
nonincreasing final entropy bytes. The complete-packet recipe adds that final
comparison. Capability discovery lists it without importing numerical code:

```sh
python -m trajectory_agent capabilities --describe pilot/temporal-refinement
```

The [matched study](../benchmarks/minimax-proposals/README.md) measures the
three policies on the same historical windows and error ceilings. The
[method and attribution note](../research/minimax-proposals.md) derives the
LP, quantization bounds and guided priorities, citing Chebyshev approximation,
Boyd and Vandenberghe, Bernstein-basis results, SciPy and HiGHS. Coordinatewise
minimax followed by rounding is an audited proposal heuristic, not a complete
joint Euclidean or integer-feasibility oracle.
