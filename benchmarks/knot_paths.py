"""Bounded complete-Zstd reranking of native K-best temporal path candidates.

This experiment retains the exact existing DP, greedy and count-DP packets.
Alternative paths use their shared decoder grammar and the original dp-mixed
algorithm_id6 framing; encoder provenance belongs in the external metrics.
No wrapper, layout or quantization change is introduced. The result is best
among a finite visited packet set, not an entropy-global optimum.
"""

from __future__ import annotations
import hashlib
import math
import time
from trajectory_common.reference_runtime import Budget
from benchmarks import knot_allocation as pilot

PROFILES = ('entropy-rerank',)
K_PATHS = (1, 4, 8)
DEFAULT_WORK_BYTES = 64 << 20
RESERVE_BYTES = 8 << 20
MAX_PACKET_TRIALS = 128
BASELINES = ('dp-mixed', 'greedy-mixed', 'dp-count')
decode_archive = pilot.decode_archive


def _signature(arrays, metadata):
    """Same payload/quantizer identity; one-digit algorithm_id is provenance."""
    import json
    import numpy as np

    h = hashlib.sha256()
    m = {k: v for k, v in metadata.items() if k != 'algorithm_id'}
    h.update(json.dumps(m, sort_keys=True, separators=(',', ':')).encode())
    for name in sorted(arrays):
        a = np.asarray(arrays[name])
        h.update(name.encode())
        h.update(a.dtype.str.encode())
        h.update(str(a.shape).encode())
        view = memoryview(a).cast('B')
        for first in range(0, len(view), 65536):
            h.update(view[first : first + 65536])
    return h.digest()


def _audit(blob, X, clock, ids, epsilon, max_work_bytes):
    import numpy as np
    from trajectory_codec import api

    started = time.monotonic()
    record = decode_archive(blob, max_work_bytes=max_work_bytes)
    decode_seconds = time.monotonic() - started
    started = time.monotonic()
    if (
        record.positions.shape != X.shape
        or record.positions.dtype != np.float32
        or record.times.dtype != np.float64
        or record.times.shape != clock.shape
        or record.times.tobytes() != clock.tobytes()
        or record.track_ids.dtype != np.uint32
        or record.track_ids.shape != ids.shape
        or record.track_ids.tobytes() != ids.tobytes()
    ):
        raise ValueError('Knot-path packet changed source dtype, exact original clock or IDs')
    quality = api.audit(X, record.positions, np.ones(X.shape[:2], bool), epsilon)
    if not quality['passed']:
        raise ValueError('Knot-path decoded original-sample Euclidean audit failed')
    return quality, decode_seconds, time.monotonic() - started


def encode_candidate(
    X,
    times,
    original_track_ids,
    epsilon,
    *,
    profile='entropy-rerank',
    k_paths=8,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88.0,
    max_packet_trials=MAX_PACKET_TRIALS,
):
    """Measure at most128 same-grammar packets; retain exact seed witnesses.

    Two deterministic coordinate passes start from the DP-rank state regardless
    of which baseline wins globally. A pass visits every run/rank; it stops
    early only when a complete pass makes no strict byte improvement. Before
    work begins, the caller must fund the full upper bound3+2*N*(K-1). Budget
    failures raise rather than publishing a partial winner. Complete packet
    comparisons include the original common metadata, clocks, IDs and Zstd3.
    """
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.native import temporal_paths

    if profile not in PROFILES:
        raise ValueError('Unknown bounded knot-path profile')
    if type(k_paths) is not int or k_paths not in K_PATHS:
        raise ValueError('k_paths must be1,4or8')
    if type(max_packet_trials) is not int or not 3 <= max_packet_trials <= MAX_PACKET_TRIALS:
        raise ValueError('max_packet_trials must be an integer in [3,128]')
    if (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not math.isfinite(wall_seconds)
        or not 0 < wall_seconds <= 88
    ):
        raise ValueError('wall_seconds must be finite in (0,88]')
    whole_started = time.monotonic()
    budget = Budget(wall_seconds, label='Knot-path whole candidate', cpu_seconds=90)
    clock, ids = pilot._inputs(X, times, original_track_ids, epsilon, max_work_bytes)
    if max_work_bytes < 12 << 20:
        raise MemoryError('Knot-path catalogue and packet search require at least12MiB workspace')
    planned = 3 + 2 * len(X) * (k_paths - 1)
    if planned > max_packet_trials:
        raise ValueError('max_packet_trials does not fund the complete declared coordinate plan')
    epsilon = float(epsilon)
    began = time.monotonic()
    seen = {}
    rows = []
    seeds = []
    best_blob = None
    best_witness = None
    best_ranks = None
    best_trial = None
    trial_count = 0
    duplicate_count = 0
    requests = 0
    candidate_audits = 0
    seed_dp_signature = None
    seed_dp_size = None
    seed_dp_metadata = None
    # Only the current global-best packet is retained after each seed. Seen
    # records contain bounded digests/sizes, never every packet or source data.
    for name in BASELINES:
        remaining, _ = budget.remaining()
        blob, metrics = pilot.encode_candidate(
            X,
            clock,
            ids,
            epsilon,
            profile=name,
            max_work_bytes=max_work_bytes,
            wall_seconds=min(88.0, remaining),
        )
        trial_count += 1
        _audit(blob, X, clock, ids, epsilon, max_work_bytes)
        candidate_audits += 1
        arrays, metadata = container.unpack(blob, max_bytes=pilot._raw_limit(X.shape))
        signature = _signature(arrays, metadata)
        seen.setdefault(signature, dict(bytes=len(blob), trial=trial_count))
        seeds.append(
            dict(
                profile=name,
                complete_bytes=len(blob),
                archive_sha256=hashlib.sha256(blob).hexdigest(),
                preentropy_bytes=metrics['preentropy_bytes'],
                segments=metrics['segments'],
                stored_control_vectors=metrics['stored_control_vectors'],
                max_error=metrics['max_error'],
                rms_error=metrics['rms_error'],
            )
        )
        rows.append(
            dict(trial=trial_count, kind='baseline', witness=name, complete_bytes=len(blob))
        )
        if best_blob is None or len(blob) < len(best_blob):
            best_blob = blob
            best_witness = name
            best_ranks = None
            best_trial = trial_count
        if name == 'dp-mixed':
            seed_dp_signature = signature
            seed_dp_size = len(blob)
            seed_dp_metadata = metadata
        del arrays, metadata
        budget.remaining()
    remaining, _ = budget.remaining()
    catalogue = temporal_paths.build_catalogue(
        X,
        clock,
        np.ones(X.shape[:2], bool),
        epsilon,
        k_paths=k_paths,
        quantization_ratio=pilot.QUANTIZATION_RATIO,
        max_work_bytes=max_work_bytes - RESERVE_BYTES,
        wall_seconds=min(90.0, remaining),
    )
    base_arrays, _ = catalogue.payload()
    base_arrays.update(times=clock, track_ids=ids)
    metadata = pilot._metadata(X.shape, catalogue.origin, catalogue.q, 'dp-mixed')
    if _signature(base_arrays, metadata) != seed_dp_signature or metadata != seed_dp_metadata:
        raise ValueError('K-best rank0 differs from the exact native DP witness')
    del base_arrays
    local_ranks = [0] * len(catalogue.runs)
    local_size = seed_dp_size
    if best_witness == 'dp-mixed':
        best_ranks = list(local_ranks)

    def evaluate(ranks):
        nonlocal \
            trial_count, \
            duplicate_count, \
            requests, \
            best_blob, \
            best_witness, \
            best_ranks, \
            best_trial, \
            candidate_audits
        budget.remaining()
        requests += 1
        arrays, _ = catalogue.payload(ranks)
        arrays.update(times=clock, track_ids=ids)
        signature = _signature(arrays, metadata)
        if signature in seen:
            duplicate_count += 1
            record = seen[signature]
            rows.append(
                dict(
                    kind='duplicate',
                    source_trial=record['trial'],
                    path_ranks=list(ranks),
                    complete_bytes=record['bytes'],
                )
            )
            return record['bytes']
        if trial_count >= max_packet_trials:
            raise RuntimeError('Declared packet plan exceeded its strict preflight bound')
        blob = container.pack(arrays, metadata, compression='zstd', level=3)
        if len(blob) > pilot.MAX_PACKET_BYTES:
            raise MemoryError('Knot-path complete packet exceeds existing grammar cap')
        trial_count += 1
        _audit(blob, X, clock, ids, epsilon, max_work_bytes)
        candidate_audits += 1
        seen[signature] = dict(bytes=len(blob), trial=trial_count)
        rows.append(
            dict(
                trial=trial_count,
                kind='path-candidate',
                path_ranks=list(ranks),
                complete_bytes=len(blob),
            )
        )
        if len(blob) < len(best_blob):
            best_blob = blob
            best_witness = 'k-path-catalogue'
            best_ranks = list(ranks)
            best_trial = trial_count
        budget.remaining()
        return len(blob)

    completed = 0
    converged = False
    for _ in range(2):
        changed = False
        for run_index, run in enumerate(catalogue.runs):
            chosen = list(local_ranks)
            chosen_size = local_size
            for rank in range(len(run.paths)):
                if rank == local_ranks[run_index]:
                    continue
                proposal = list(local_ranks)
                proposal[run_index] = rank
                size = evaluate(proposal)
                if size < chosen_size:
                    chosen, chosen_size = proposal, size
            if chosen != local_ranks:
                changed = True
                local_ranks = chosen
                local_size = chosen_size
        completed += 1
        if not changed:
            converged = True
            break
    budget.remaining()
    encode_seconds = time.monotonic() - began
    quality, decode_seconds, audit_seconds = _audit(
        best_blob, X, clock, ids, epsilon, max_work_bytes
    )
    arrays, selected_metadata = container.unpack(best_blob, max_bytes=pilot._raw_limit(X.shape))
    segments = len(arrays['ends'])
    controls = len(arrays['controls'])
    dtype = arrays['controls'].dtype
    preentropy = sum(a.nbytes for a in arrays.values())
    payload = sum(arrays[n].nbytes for n in pilot.PAYLOAD_NAMES)
    info = container.packet_info(best_blob)
    budget.remaining()
    metrics = dict(
        method='bounded native K-best path complete-packet reranking',
        profile=profile,
        algorithm_id=selected_metadata['algorithm_id'],
        complete_bytes=len(best_blob),
        preentropy_bytes=int(preentropy),
        temporal_payload_bytes=int(payload),
        additive_arc_bytes=int(5 * segments + (controls - len(X)) * 3 * dtype.itemsize),
        segment_payload_bytes=int(5 * segments + arrays['controls'].nbytes),
        segments=int(segments),
        stored_control_vectors=int(controls),
        dense_position_vectors=int(X.shape[0] * X.shape[1]),
        degree_histogram={str(i): int(np.count_nonzero(arrays['degrees'] == i)) for i in range(4)},
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        visible_samples=int(X.shape[0] * X.shape[1]),
        raw_coordinate_bytes=int(X.nbytes),
        exact_identity_bytes=int(clock.nbytes + ids.nbytes),
        full_coverage=True,
        audit_passed=True,
        epsilon=epsilon,
        max_error=quality['max_error'],
        rms_error=quality['rms_error'],
        encode_seconds=encode_seconds,
        decode_seconds=decode_seconds,
        audit_seconds=audit_seconds,
        elapsed_seconds=time.monotonic() - whole_started,
        cpu_seconds=budget.cpu() - budget.start_cpu,
        header_bytes=info['header_bytes'],
        compressed_payload_bytes=info['payload_bytes'],
        options=dict(
            quantization_ratio=pilot.QUANTIZATION_RATIO,
            storage_layout='absolute',
            compression='zstd',
            level=3,
            threads=1,
            k_paths=k_paths,
            max_packet_trials=max_packet_trials,
            coordinate_pass_limit=2,
        ),
        chosen_uniform_steps=None,
        raw_fallback=False,
        error_scope='all selected original float32 tracks at every original timestamp in the window',
        count_scope='polynomial control vectors including shared initial endpoints and interior handles; not original position knots',
        objective='complete-packet bytes over the bounded visited candidates, including unchanged baseline witnesses',
        optimality_scope='finite visited packet set only; K-best DP uses additive costs, coordinate passes are not entropy-global',
        chosen_witness=best_witness,
        chosen_path_ranks=best_ranks,
        chosen_trial=best_trial,
        baseline_witnesses=seeds,
        search=dict(
            schema=1,
            planned_packet_upper_bound=planned,
            packet_trial_cap=max_packet_trials,
            executed_packet_trials=trial_count,
            requested_path_proposals=requests,
            duplicate_path_proposals=duplicate_count,
            unique_payloads=len(seen),
            fresh_trial_packet_audits=candidate_audits,
            final_winner_fresh_audit=True,
            coordinate_passes_completed=completed,
            converged_no_strict_byte_improvement=converged,
            final_local_path_ranks=local_ranks,
            final_local_packet_bytes=local_size,
            all_declared_search_completed=True,
            workspace_reserve_bytes=RESERVE_BYTES,
            catalogue=catalogue.evidence,
            rows=rows,
        ),
    )
    return best_blob, metrics
