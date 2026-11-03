# Unified benchmark validation

[Benchmark report](../../../demos/cloth/unified/README.md) and [reproduction](../../../demos/cloth/unified/reproduce.md).

The final record contains 216 passing method/clip/bound cases, three verified
encoding repetitions and three isolated decoding repetitions per case. The
original coordinator stopped at its conservative cumulative-deadline reserve
after 213 completed cases. A separately bounded continuation completed only
pending phases; it reused the normally exited PFPL encoding phase and did not
retry any completed failure. The two segment protocols, original reports and
driver identity remain in the benchmark's bundled evidence.

`validation.json` records the resource limits and independent checks.
`independent-summary.json` independently recomputes all 36 pooled points from
raw repetition records. Complete bytes, source-sample-weighted normalized RMS
and summed per-clip median times agree with the report. The measured selector
matches its four-branch storage envelope in all 18 clip/bound cases. Decoded
geometry, exact clocks and original topology have identical digests across all
18 paired legacy/bit-plane native layouts.

`python-tests.log` and its usage record preserve the 35 passing measurement,
reporting and continuation contract tests. Numerical codec modules were not
changed in this round; their exact frozen source is preserved with the study.

`runtime-diagnostics.zip` preserves the earlier bounded harness checks. The
initial same-process native warmup followed by author subprocesses produced
numerically accepted producer records for MDZ and the selector, but those
workers did not exit before their supervisor deadlines. They remain failures.
The faulthandler diagnostic added a thread, encountered an address-space
allocation failure and subsequently stalled in C teardown; its trace and
55-second termination record are retained. The actual native threading backend
reported TBB. Its exact responsibility for the shutdown interaction has not
been established.

Moving the common native warmup to a separate bounded helper resolved the
observed benchmark path. All three replacement smoke cases and all final
numerical cases exited normally. No numerical algorithm or format changed;
the final per-phase wall cap decreased from 120 to 90 seconds. The optional
five-way native-witness composition was not tested by the final four-way study.

The largest observed individual-process RSS was 323.18 MiB, including setup.
That is not a simultaneous aggregate-memory measurement. The declared combined
address-space ceiling is 1,920 MiB, numerical workspace 256 MiB, and CPU affinity
one core with one numerical-library thread. Three repetitions describe local
timing variation; these already-seen clips do not establish generalization.
