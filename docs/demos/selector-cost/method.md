# Exact byte bounds for the finite MDZ portfolio

The selector still considers the same ordered list: direct MDZ, a shared model with MDZ corrections, ordered MDZ, and an ordered shared model with MDZ corrections. Each candidate uses its original profile, predictor arithmetic, scalar tolerances and packet format. This change reduces execution work inside that finite comparison.

## Objective and an accepted incumbent

For a complete candidate packet `p`, let `S(p)` be its complete stored byte count. A feasible packet must freshly decode to every original vertex and timestamp, preserve the clock and topology, and satisfy the maximum source-position error ceiling `epsilon`. Selection minimizes `S(p)` over feasible candidates. Equal sizes retain the earlier candidate in the fixed list.

An **incumbent** is a complete packet that has already passed this fresh acceptance check. Its size is `B`. An unverified packet, small residual, predicted size, or caller-provided metrics cannot establish `B`.

Initially there is no incumbent, unless an optional native witness has passed its own complete-source audit. Without an incumbent, the next candidate receives its ordinary complete construction and acceptance. An invalid small candidate cannot exclude a later valid packet.

## A lower bound requiring no compression prediction

These MDZ composition formats use uncompressed **outer** payloads. Their model and topology packets may be internally compressed, but their actual serialized bytes are embedded unchanged. Already completed author streams are also embedded unchanged.

Consequently, the following partial byte sums are lower bounds on final size:

| Candidate stage | Bytes guaranteed to remain in the final packet |
| --- | --- |
| Direct MDZ after some scalar axes | Exact clock bytes + serialized topology packet + completed native streams |
| Shared model plus correction | Serialized model + correction packet's lower bound |
| Ordered candidate | Exact int32 permutation + inner packet's lower bound |
| Ordered model plus correction | Exact permutation + serialized model + correction lower bound |

Unknown streams, headers, descriptors and checksums contribute **zero** to the lower bound. Their actual nonnegative cost can only make the completed archive larger. The algorithm does not estimate an unencoded stream's compression ratio.

Let `L` denote this sum. Then `S(p) >= L` for every valid completion of the current branch. If `L >= B`, the candidate cannot improve the incumbent: a larger packet loses, and an equal packet appears later and loses the tie. Construction may stop immediately.

This is specific to the stated packet layouts. A future format that compresses the complete outer payload cannot reuse these raw-byte sums without another proof. No such bound is enabled for unrelated generic trajectory codecs.

## Nested wrappers

Suppose an outer wrapper must store `P` bytes unchanged. Its child can win only if its size is below `B - P`. The wrapper first checks whether `P >= B`; if so, it stops without building the child. Otherwise it passes the positive ceiling `B - P` to the child.

If the child proves `L_child >= B - P`, the outer certificate is

```
L_outer = P + L_child >= B.
```

The implementation translates both the lower bound and ceiling back through each wrapper. The saved ledger therefore records a bound in the complete candidate packet's byte domain, even when construction stops deep inside a residual stream. Translation does not increment the stop counter again.

## Execution

```
best = freshly accepted optional native witness, or none
for candidate in the original fixed order:
    B = size(best), if best exists
    construct candidate privately with byte ceiling B
    if a mandatory-byte lower bound reaches B:
        record unverified dominated work; continue
    if the complete packet size reaches B:
        record unverified dominated work; continue
    freshly decode and audit the complete original-source packet
    if acceptance passes:
        best = this strictly smaller packet
perform the existing final diagnostic audit when enabled
return best and the complete decision ledger
```

Potential winners always retain the full-source check. The existing final fresh winner decode/audit for normal diagnostics also remains. No audited reconstruction is retained across candidates, and no cross-request cache is added.

By induction, every incumbent is feasible. Each skipped branch provably cannot improve it, while every branch that might improve it is still fully checked. Thus the size objective and stable tie winner match eager evaluation when the same candidate encodings complete successfully under the declared resources. This proof is separate from runtime: resource limits still apply, and failures remain visible.

## Evidence, budgets and interpretation

A `dominated` row has null winning bytes and no passing distortion result. It records `lower_bound`, `byte_limit`, `accepted_incumbent_bytes` and `stage`. It is distinct from a failed codec and cannot become a winning partial archive. A stop after the third scalar axis may avoid packing and acceptance without avoiding an author encode; the report uses actual `author_encode_streams` counters rather than inferring stream savings from stop counts.

The original workspace reservations, incumbent packet accounting, cache-evicting memory retry, CPU budget and absolute deadline remain. Dominance exceptions leave only scalar certificates in the ledger; private arrays, temporary files and exception tracebacks are released. `prune_dominated=False` retains the eager public-member route for controlled comparisons.

The paired study runs frozen old and optimized source in separate workers, balances arm order within each corpus/error-bound group, and checks every repeated winning packet against both the other arm and the original saved witness. Isolated source-free decoder hashes, quality metrics, selected modes and indexed frame hashes must also agree. All compared data is now development-known; no profile removal or threshold tuning uses these results.

[Measured results](README.md) · [Reproduction](reproduce.md) · [Acceptance contracts](../../contracts.md) · [MDZ attribution](../cloth/mdz-hybrids/attribution.md)
