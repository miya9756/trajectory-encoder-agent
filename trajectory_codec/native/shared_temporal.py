"""Experimental shared temporal partitions with bounded packet-byte reranking.

Each original-row group shares breakpoints, while each trajectory/span keeps
its own lowest admitted degree (0--3). Admission reuses the native quantized
LS proposals and decoded source-sample Euclidean test. K-best additive paths
are a finite proposal catalogue; complete Zstd packets decide the entropy
reranking. There is no global entropy-coded-byte or coefficient optimum.

All four temporal comparison arms use :func:`pack_groups` and :func:`pack_mesh`.
Allocator names and search diagnostics are returned to the caller, never
serialized into competing decoder headers. This module does not alter any
default portfolio or any existing temporal packet.
"""

from __future__ import annotations

import hashlib
import math
import time

import numpy as np

from trajectory_common.validation import bounded_int as _integer

from trajectory_codec.native import _temporal_kernels as kernels
from trajectory_codec import container

MAX_TRACKS = 8192
MAX_FRAMES = 512
MAX_GROUP_SIZE = 32
MAX_K_PATHS = 8
MAX_WORK_BYTES = 256 << 20
MAX_ARCHIVE_BYTES = 64 << 20
FIELD_KIND = 'grouped-temporal-field'
GROUP_KIND = 'shared-temporal-group'
MESH_KIND = 'grouped-temporal-mesh'
_INF = 2**60


def _budget(value):
    return _integer(value, 1 << 20, MAX_WORK_BYTES, 'max_work_bytes')


def _threads(threads):
    if type(threads) is not int or threads != 1:
        raise ValueError('shared temporal operations require exactly one thread')
    from trajectory_codec.native.temporal import _threads as native_threads

    native_threads(1)


def _identity(shape, dtype):
    if (
        not isinstance(shape, (tuple, list))
        or len(shape) != 3
        or any(type(v) is not int for v in shape)
        or not 1 <= shape[0] <= MAX_TRACKS
        or not 1 <= shape[1] <= MAX_FRAMES
        or shape[2] != 3
    ):
        raise ValueError('Expected bounded nonempty (<=8192 tracks,<=512 frames,3)')
    try:
        dtype = np.dtype(dtype)
    except (TypeError, ValueError) as error:
        raise ValueError('Invalid source dtype') from error
    if dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('Shared temporal source dtype must be float32 or float64')
    return tuple(shape), dtype


def _group_workspace(group, frames):
    # Two live arc/degree tables, canonical coordinates, K states and packet
    # assembly headroom. Caller input and native JIT caches are excluded.
    return 4 * (group + 8) * frames**2 + group * frames * 256 + (8 << 20)


def _field_workspace(shape, group_size):
    tracks, frames, dimensions = shape
    groups = (tracks + group_size - 1) // group_size
    # Every admitted degree is <= its span length, so total controls per track
    # never exceed T including the seed, even for mixed-degree partitions.
    uncompressed_bound = tracks * frames * (dimensions * 8 + 8) + groups * (frames * 16 + 4096)
    return (
        6 * uncompressed_bound
        + math.prod(shape) * 8
        + _group_workspace(min(group_size, tracks), frames)
    )


def _inputs(X, times, epsilon, group_size, max_work_bytes):
    budget = _budget(max_work_bytes)
    if not isinstance(X, np.ndarray):
        raise ValueError('Positions must be a float32/float64 ndarray')
    shape, dtype = _identity(list(X.shape), X.dtype)
    _integer(group_size, 1, MAX_GROUP_SIZE, 'group_size')
    if _field_workspace(shape, group_size) > budget:
        raise MemoryError('Shared temporal field workspace exceeds max_work_bytes')
    if (
        not isinstance(times, np.ndarray)
        or times.dtype != np.dtype('float64')
        or times.shape != (shape[1],)
        or not np.all(np.isfinite(times))
        or not np.all(times[1:] > times[:-1])
    ):
        raise ValueError('Need exact finite strictly increasing float64 timestamps')
    if (
        isinstance(epsilon, (bool, np.bool_))
        or not isinstance(epsilon, (int, float, np.integer, np.floating))
        or not math.isfinite(float(epsilon))
        or epsilon <= 0
    ):
        raise ValueError('epsilon must be positive and finite')
    # Check tiles after the allocation preflight, without whole-field gathers.
    for start in range(0, shape[0], group_size):
        if not np.all(np.isfinite(X[start : start + group_size])):
            raise ValueError('Shared temporal input must be fully observed and finite')
    return shape, dtype, budget


def _options(
    policy,
    max_span,
    quantization_ratio,
    k_paths,
    wall_seconds,
    max_candidate_evaluations,
    max_sample_evaluations,
):
    if policy not in ('additive', 'entropy'):
        raise ValueError('policy must be additive or entropy')
    _integer(max_span, 1, 64, 'max_span')
    _integer(k_paths, 1, MAX_K_PATHS, 'k_paths')
    _integer(max_candidate_evaluations, 1, 20_000_000, 'max_candidate_evaluations')
    _integer(max_sample_evaluations, 1, 4_000_000_000, 'max_sample_evaluations')
    if (
        type(quantization_ratio) not in (int, float)
        or not math.isfinite(quantization_ratio)
        or not 0 < quantization_ratio <= 1
    ):
        raise ValueError('quantization_ratio must be finite in (0,1]')
    if (
        type(wall_seconds) not in (int, float)
        or not math.isfinite(wall_seconds)
        or not 0 < wall_seconds <= 90
    ):
        raise ValueError('wall_seconds must be finite in (0,90]')


@kernels.njit(cache=True)
def _arcs(
    x,
    times,
    endpoints,
    origin,
    q,
    qmax,
    cast32,
    epsilon,
    max_span,
    qbytes,
    max_candidates,
    max_samples,
):
    tracks, frames, _ = x.shape
    weights = np.full((frames, frames), np.int64(_INF), np.int64)
    degrees = np.full((frames, frames, tracks), -1, np.int8)
    temporary = np.zeros((4, 3), np.int64)
    chosen = np.zeros((4, 3), np.int64)
    probes = 0
    charged_samples = 0
    for b in range(1, frames):
        for a in kernels._candidate_starts(b, frames, max_span):
            cost = 4 + tracks
            admitted = True
            for track in range(tracks):
                charge = 8 * (b - a + 1)
                if probes >= max_candidates or charged_samples + charge > max_samples:
                    return weights, degrees, probes, charged_samples, True
                probes += 1
                charged_samples += charge
                degree = kernels._best_candidate(
                    x[track],
                    times,
                    endpoints[track],
                    origin,
                    q,
                    qmax,
                    cast32,
                    epsilon,
                    a,
                    b,
                    True,
                    temporary,
                    chosen,
                )
                if degree < 0:
                    admitted = False
                    break
                degrees[a, b, track] = degree
                cost += degree * 3 * qbytes
            if admitted:
                weights[a, b] = cost
    return weights, degrees, probes, charged_samples, False


@kernels.njit(cache=True)
def _k_best(weights, k):
    """Exact K-best additive paths, stable ties by count/predecessor/rank."""
    frames = weights.shape[0]
    cost = np.full((frames, k), np.int64(_INF), np.int64)
    count = np.full((frames, k), np.int64(_INF), np.int64)
    previous = np.full((frames, k), -1, np.int32)
    previous_rank = np.full((frames, k), -1, np.int32)
    cost[0, 0] = 0
    count[0, 0] = 0
    for b in range(1, frames):
        for a in range(b):
            weight = weights[a, b]
            if weight >= _INF:
                continue
            for rank in range(k):
                if cost[a, rank] >= _INF:
                    continue
                c = cost[a, rank] + weight
                n = count[a, rank] + 1
                at = k
                for slot in range(k):
                    if (
                        c < cost[b, slot]
                        or (c == cost[b, slot] and n < count[b, slot])
                        or (c == cost[b, slot] and n == count[b, slot] and a < previous[b, slot])
                        or (
                            c == cost[b, slot]
                            and n == count[b, slot]
                            and a == previous[b, slot]
                            and rank < previous_rank[b, slot]
                        )
                    ):
                        at = slot
                        break
                if at == k:
                    continue
                for slot in range(k - 1, at, -1):
                    cost[b, slot] = cost[b, slot - 1]
                    count[b, slot] = count[b, slot - 1]
                    previous[b, slot] = previous[b, slot - 1]
                    previous_rank[b, slot] = previous_rank[b, slot - 1]
                cost[b, at] = c
                count[b, at] = n
                previous[b, at] = a
                previous_rank[b, at] = rank
    return cost, previous, previous_rank


def _path(previous, previous_rank, rank):
    arcs = []
    b = len(previous) - 1
    while b:
        a = int(previous[b, rank])
        if not 0 <= a < b:
            raise ValueError('No admitted shared temporal partition')
        arcs.append((a, b))
        rank = int(previous_rank[b, rank])
        b = a
    return tuple(reversed(arcs))


@kernels.njit(cache=True)
def _path_controls(
    x, times, endpoints, origin, q, qmax, cast32, epsilon, starts, ends, expected_degrees
):
    tracks = x.shape[0]
    size = int(np.sum(expected_degrees))
    controls = np.empty((size, 3), np.int64)
    temporary = np.zeros((4, 3), np.int64)
    chosen = np.zeros((4, 3), np.int64)
    at = 0
    for segment in range(len(ends)):
        for track in range(tracks):
            degree = kernels._best_candidate(
                x[track],
                times,
                endpoints[track],
                origin,
                q,
                qmax,
                cast32,
                epsilon,
                starts[segment],
                ends[segment],
                True,
                temporary,
                chosen,
            )
            if degree != expected_degrees[segment, track]:
                raise ValueError('Shared arc proposal changed during reconstruction')
            for handle in range(1, degree + 1):
                controls[at] = chosen[handle]
                at += 1
    return controls


def _group_packet(
    x,
    times,
    endpoints,
    origin,
    q,
    qmax,
    cast32,
    epsilon,
    arcs,
    arc_degrees,
    integer_dtype,
    source_dtype,
):
    starts = np.asarray([a for a, _ in arcs], np.int32)
    ends = np.asarray([b for _, b in arcs], np.int32)
    degrees = np.asarray([arc_degrees[a, b] for a, b in arcs], np.uint8)
    if not arcs:
        degrees = np.empty((0, len(x)), np.uint8)
    controls = _path_controls(
        x, times, endpoints, origin, q, qmax, cast32, epsilon, starts, ends, degrees
    ).astype(integer_dtype)
    arrays = dict(
        ends=ends,
        degrees=degrees,
        controls=controls,
        seeds=endpoints[:, 0].astype(integer_dtype),
        _times=times,
        _valid=np.packbits(np.ones(x.shape[:2], bool).ravel(), bitorder='little'),
    )
    details = dict(
        v=1, shape=list(x.shape), format='shared-polynomial-group', q=q, origin=origin.tolist()
    )
    metadata = dict(
        schema=1,
        kind=GROUP_KIND,
        shape=list(x.shape),
        dtype=source_dtype.str,
        epsilon=epsilon,
        details=details,
    )
    return container.pack(arrays, metadata, compression='zstd', level=3)


def _encode_group_impl(
    X,
    times,
    epsilon,
    *,
    policy='entropy',
    group_size=32,
    max_work_bytes=MAX_WORK_BYTES,
    threads=1,
    max_span=16,
    quantization_ratio=0.5,
    k_paths=8,
    wall_seconds=88.0,
    max_candidate_evaluations=20_000_000,
    max_sample_evaluations=1_000_000_000,
):
    """Return one complete group packet and encoder-only diagnostics.

    Groups contain at most32 original rows; no permutation or sample removal.
    The same canonical endpoint lattice as native temporal fitting is used.
    The entropy arm always keeps its exact additive rank-zero witness.
    """
    began = time.monotonic()
    _options(
        policy,
        max_span,
        quantization_ratio,
        k_paths,
        wall_seconds,
        max_candidate_evaluations,
        max_sample_evaluations,
    )
    shape, dtype, budget = _inputs(X, times, epsilon, group_size, max_work_bytes)
    if shape[0] > group_size:
        raise ValueError('encode_group accepts at most group_size rows')
    if _group_workspace(shape[0], shape[1]) > budget:
        raise MemoryError('Shared temporal arc workspace exceeds budget')
    _threads(threads)
    epsilon = float(epsilon)
    q = epsilon * float(quantization_ratio) / math.sqrt(3)
    if q == 0 or not math.isfinite(q):
        raise ValueError('Unrepresentable quantization step')
    x = np.ascontiguousarray(X, np.float64)
    origin = X[0, 0].astype(np.float64)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        scaled = (x - origin) / q
    if not np.all(np.isfinite(scaled)) or np.max(np.abs(scaled)) > 2**62:
        raise ValueError('Unrepresentable quantized group coordinates')
    integer_dtype = np.dtype('int32') if np.max(np.abs(scaled)) < 2**28 else np.dtype('int64')
    endpoints = np.rint(scaled).astype(np.int64)
    qmax = np.iinfo(integer_dtype).max if integer_dtype.itemsize == 4 else 2**62
    canonical = (endpoints.astype(np.float64) * q + origin).astype(dtype)
    endpoint_error = np.linalg.norm(canonical.astype(np.float64) - x, axis=2)
    if not np.all(np.isfinite(endpoint_error)) or np.any(endpoint_error > epsilon):
        raise ValueError('Canonical endpoint rounding exceeds epsilon')
    weights, degrees, probes, charged_samples, exhausted = _arcs(
        x,
        times,
        endpoints,
        origin,
        q,
        qmax,
        dtype == np.float32,
        epsilon,
        max_span,
        integer_dtype.itemsize,
        max_candidate_evaluations,
        max_sample_evaluations,
    )
    if exhausted:
        raise ValueError('Shared temporal candidate/sample resource cap exhausted')
    if time.monotonic() - began >= wall_seconds:
        raise TimeoutError('Shared temporal group wall budget exhausted')
    count = k_paths if policy == 'entropy' else 1
    costs, previous, previous_rank = _k_best(weights, count)
    seed = best = None
    chosen_rank = 0
    candidates = []
    regenerated_probes = regenerated_samples = 0
    for rank in range(count):
        if costs[-1, rank] >= _INF:
            break
        if time.monotonic() - began >= wall_seconds:
            raise TimeoutError('Shared temporal packet search wall budget exhausted')
        arcs = _path(previous, previous_rank, rank)
        extra_probes = len(arcs) * shape[0]
        extra_samples = 8 * sum(b - a + 1 for a, b in arcs) * shape[0]
        if (
            probes + regenerated_probes + extra_probes > max_candidate_evaluations
            or charged_samples + regenerated_samples + extra_samples > max_sample_evaluations
        ):
            raise ValueError('Shared temporal path-regeneration resource cap exhausted')
        regenerated_probes += extra_probes
        regenerated_samples += extra_samples
        packet = _group_packet(
            x,
            times,
            endpoints,
            origin,
            q,
            qmax,
            dtype == np.float32,
            epsilon,
            arcs,
            degrees,
            integer_dtype,
            dtype,
        )
        candidates.append(
            dict(
                rank=rank,
                additive_bytes=int(costs[-1, rank]),
                complete_bytes=len(packet),
                shared_spans=len(arcs),
                archive_sha256=hashlib.sha256(packet).hexdigest(),
            )
        )
        if best is None:
            seed = best = packet
        elif len(packet) < len(best):
            best = packet
            chosen_rank = rank
    if seed is None:
        raise ValueError('No admissible shared temporal path')
    return (
        best,
        dict(
            policy=policy,
            selected_rank=chosen_rank,
            seed_complete_bytes=len(seed),
            complete_bytes=len(best),
            seed_packet_sha256=hashlib.sha256(seed).hexdigest(),
            selected_packet_sha256=hashlib.sha256(best).hexdigest(),
            selected_spans=candidates[chosen_rank]['shared_spans'],
            selected_additive_bytes=candidates[chosen_rank]['additive_bytes'],
            candidates=candidates,
            admission_track_intervals=int(probes),
            admission_fit_error_sample_visits=int(charged_samples),
            path_regeneration_track_intervals=regenerated_probes,
            path_regeneration_fit_error_sample_visits=regenerated_samples,
            fitted_track_intervals=int(probes) + regenerated_probes,
            conservative_fit_error_sample_visits=int(charged_samples) + regenerated_samples,
            workspace_bound_bytes=_group_workspace(shape[0], shape[1]),
            quantization_step=q,
            origin=origin.tolist(),
            integer_dtype=integer_dtype.str,
            elapsed_seconds=time.monotonic() - began,
        ),
        seed,
    )


def encode_group(
    X,
    times,
    epsilon,
    *,
    policy='entropy',
    group_size=32,
    max_work_bytes=MAX_WORK_BYTES,
    threads=1,
    max_span=16,
    quantization_ratio=0.5,
    k_paths=8,
    wall_seconds=88.0,
    max_candidate_evaluations=20_000_000,
    max_sample_evaluations=1_000_000_000,
):
    """Return (complete group packet, bounded encoder-only diagnostics)."""
    packet, stats, _ = _encode_group_impl(
        X,
        times,
        epsilon,
        policy=policy,
        group_size=group_size,
        max_work_bytes=max_work_bytes,
        threads=threads,
        max_span=max_span,
        quantization_ratio=quantization_ratio,
        k_paths=k_paths,
        wall_seconds=wall_seconds,
        max_candidate_evaluations=max_candidate_evaluations,
        max_sample_evaluations=max_sample_evaluations,
    )
    return packet, stats


def _group_meta(blob):
    if not isinstance(blob, (bytes, bytearray)) or len(blob) > MAX_ARCHIVE_BYTES:
        raise ValueError('Need a bounded complete group packet')
    meta = _info(blob)['metadata']
    if (
        not isinstance(meta, dict)
        or meta.get('schema') != 1
        or not isinstance(meta.get('dtype'), str)
    ):
        raise ValueError('Invalid group schema')
    shape, dtype = _identity(meta.get('shape'), meta.get('dtype'))
    if shape[0] > MAX_GROUP_SIZE:
        raise ValueError('Group row count exceeds32')
    if meta.get('kind') != GROUP_KIND and (
        meta.get('kind') is not None or meta.get('method') != 'dp-mixed'
    ):
        raise ValueError('Unsupported grouped temporal inner codec')
    return meta, shape, dtype


def _info(blob):
    """Validate bounded raw extent before any arithmetic/decompression."""
    try:
        info = container.packet_info(blob)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError('Malformed grouped temporal packet header') from error
    raw = info.get('uncompressed_payload_bytes')
    if type(raw) is not int or not 0 <= raw <= MAX_ARCHIVE_BYTES:
        raise ValueError('Invalid grouped temporal decompression extent')
    return info


def pack_groups(group_blobs, shape, dtype, *, group_size=32, max_work_bytes=MAX_WORK_BYTES):
    """Frame native/shared groups identically; clocks remain inside each group."""
    budget = _budget(max_work_bytes)
    shape, dtype = _identity(list(shape), dtype)
    _integer(group_size, 1, MAX_GROUP_SIZE, 'group_size')
    if (
        not isinstance(group_blobs, (tuple, list))
        or len(group_blobs) != (shape[0] + group_size - 1) // group_size
    ):
        raise ValueError('Group count differs from original-row partition')
    total = 0
    offsets = [0]
    for index, packet in enumerate(group_blobs):
        _, group_shape, group_dtype = _group_meta(packet)
        expected = (min(group_size, shape[0] - index * group_size), shape[1], 3)
        if group_shape != expected or group_dtype != dtype:
            raise ValueError('Group source identity differs from field')
        total += len(packet)
        offsets.append(total)
    if total > MAX_ARCHIVE_BYTES or 5 * total + (2 << 20) > budget:
        raise MemoryError('Grouped temporal packet framing exceeds workspace')
    arrays = dict(
        group_bytes=np.frombuffer(b''.join(group_blobs), np.uint8),
        group_offsets=np.asarray(offsets, '<u8'),
    )
    metadata = dict(
        schema=1,
        kind=FIELD_KIND,
        shape=list(shape),
        dtype=dtype.str,
        group_size=group_size,
        full_coverage=True,
        row_order='original',
    )
    packet = container.pack(arrays, metadata, compression='none')
    if len(packet) > MAX_ARCHIVE_BYTES:
        raise MemoryError('Complete grouped temporal field exceeds64MiB')
    return packet


def encode(
    X,
    times,
    epsilon,
    *,
    policy='entropy',
    group_size=32,
    max_work_bytes=MAX_WORK_BYTES,
    threads=1,
    max_span=16,
    quantization_ratio=0.5,
    k_paths=8,
    wall_seconds=88.0,
    max_candidate_evaluations=20_000_000,
    max_sample_evaluations=1_000_000_000,
):
    """Encode all original rows; return (complete field bytes, diagnostics)."""
    began = time.monotonic()
    _options(
        policy,
        max_span,
        quantization_ratio,
        k_paths,
        wall_seconds,
        max_candidate_evaluations,
        max_sample_evaluations,
    )
    shape, dtype, budget = _inputs(X, times, epsilon, group_size, max_work_bytes)
    _threads(threads)
    packets = []
    seeds = []
    rows = []
    probes = samples = 0
    for start in range(0, shape[0], group_size):
        remaining = wall_seconds - (time.monotonic() - began)
        if remaining <= 0:
            raise TimeoutError('Shared temporal field wall budget exhausted')
        if probes >= max_candidate_evaluations or samples >= max_sample_evaluations:
            raise ValueError('Shared temporal field candidate/sample cap exhausted')
        packet, stats, seed = _encode_group_impl(
            X[start : start + group_size],
            times,
            epsilon,
            policy=policy,
            group_size=group_size,
            max_work_bytes=budget,
            threads=threads,
            max_span=max_span,
            quantization_ratio=quantization_ratio,
            k_paths=k_paths,
            wall_seconds=remaining,
            max_candidate_evaluations=max_candidate_evaluations - probes,
            max_sample_evaluations=max_sample_evaluations - samples,
        )
        packets.append(packet)
        # Keep the exact rank-zero packet, without another fit. Compare complete
        # field framing too rather than relying only on groupwise monotonicity.
        seeds.append(seed)
        probes += stats['fitted_track_intervals']
        samples += stats['conservative_fit_error_sample_visits']
        rows.append(stats)
    blob = pack_groups(packets, shape, dtype, group_size=group_size, max_work_bytes=budget)
    additive_blob = (
        blob
        if policy == 'additive'
        else pack_groups(seeds, shape, dtype, group_size=group_size, max_work_bytes=budget)
    )
    fallback = len(blob) > len(additive_blob)
    if fallback:
        blob = additive_blob
    if time.monotonic() - began >= wall_seconds:
        raise TimeoutError('Shared temporal field framing wall budget exhausted')
    return blob, dict(
        schema=1,
        policy=policy,
        group_size=group_size,
        groups=rows,
        complete_bytes=len(blob),
        group_packet_bytes=sum(map(len, packets)),
        additive_group_packet_bytes=sum(map(len, seeds)),
        additive_complete_bytes=len(additive_blob),
        field_fallback=fallback,
        additive_field_sha256=hashlib.sha256(additive_blob).hexdigest(),
        field_sha256=hashlib.sha256(blob).hexdigest(),
        fitted_track_intervals=probes,
        conservative_fit_error_sample_visits=samples,
        workspace_bound_bytes=_field_workspace(shape, group_size),
        max_work_bytes=budget,
        elapsed_seconds=time.monotonic() - began,
        objective='finite K-best additive catalogue; complete group-packet reranking',
        global_entropy_optimality=False,
    )


def encode_independent(
    X,
    times,
    epsilon,
    *,
    method='greedy-mixed',
    group_size=32,
    max_work_bytes=MAX_WORK_BYTES,
    threads=1,
    max_span=16,
    quantization_ratio=0.5,
    wall_seconds=88.0,
):
    """Unchanged native fitting with the same group/mesh framing and q lattice.

    Greedy/DP names and objectives are encoder-only. Both serialize the same
    minimal native ``dp-mixed`` decoder identity and absolute/Zstd3 layout.
    """
    began = time.monotonic()
    if method not in ('greedy-mixed', 'dp-mixed'):
        raise ValueError('Independent control must be greedy-mixed or dp-mixed')
    _options('additive', max_span, quantization_ratio, 1, wall_seconds, 20_000_000, 1_000_000_000)
    shape, dtype, budget = _inputs(X, times, epsilon, group_size, max_work_bytes)
    _threads(threads)
    from trajectory_codec.native import temporal

    packets = []
    stats = []
    for start in range(0, shape[0], group_size):
        if time.monotonic() - began >= wall_seconds:
            raise TimeoutError('Independent temporal field wall budget exhausted')
        block = X[start : start + group_size]
        valid = np.ones(block.shape[:2], bool)
        arrays, details = temporal.encode(
            block,
            times,
            valid,
            epsilon,
            method=method,
            threads=1,
            max_span=max_span,
            quantization_ratio=quantization_ratio,
            max_work_bytes=budget,
        )
        keep = ('v', 'shape', 'format', 'q', 'origin')
        minimal = {key: details[key] for key in keep if key in details}
        if details.get('format') == 'raw-fallback':
            minimal['reason'] = 'native-raw-fallback'
        payload = dict(arrays, _times=times, _valid=np.packbits(valid.ravel(), bitorder='little'))
        metadata = dict(
            schema=1,
            method='dp-mixed',
            shape=list(block.shape),
            dtype=dtype.str,
            epsilon=float(epsilon),
            details=minimal,
        )
        packet = container.pack(payload, metadata, compression='zstd', level=3)
        packets.append(packet)
        stats.append(
            dict(
                complete_bytes=len(packet),
                pieces=len(arrays.get('ends', ())),
                control_vectors=len(arrays.get('controls', ())),
                native_format=minimal['format'],
            )
        )
    blob = pack_groups(packets, shape, dtype, group_size=group_size, max_work_bytes=budget)
    if time.monotonic() - began >= wall_seconds:
        raise TimeoutError('Independent temporal framing wall budget exhausted')
    return blob, dict(
        schema=1,
        method=method,
        group_size=group_size,
        groups=stats,
        complete_bytes=len(blob),
        workspace_bound_bytes=_field_workspace(shape, group_size),
        field_sha256=hashlib.sha256(blob).hexdigest(),
        elapsed_seconds=time.monotonic() - began,
        decoder_method='dp-mixed',
        storage_layout='absolute',
        quantization_ratio=quantization_ratio,
        max_span=max_span,
    )


@kernels.njit(cache=True)
def _restore_group(seeds, ends, degrees, controls, times, origin, q):
    tracks = len(seeds)
    result = np.empty((tracks, len(times), 3), np.float64)
    current = seeds.copy()
    for track in range(tracks):
        for d in range(3):
            result[track, 0, d] = current[track, d] * q + origin[d]
    at = 0
    start = 0
    qc = np.zeros((4, 3), np.int64)
    for segment in range(len(ends)):
        stop = ends[segment]
        for track in range(tracks):
            degree = degrees[segment, track]
            qc[0] = current[track]
            for handle in range(1, degree + 1):
                qc[handle] = controls[at]
                at += 1
            for frame in range(start, stop + 1):
                u = (times[frame] - times[start]) / (times[stop] - times[start])
                for d in range(3):
                    result[track, frame, d] = kernels._prediction(qc, degree, u, d, q, origin)
            current[track] = qc[degree]
        start = stop
    return result


def decode_group(blob, *, max_work_bytes=MAX_WORK_BYTES, threads=1):
    """Decode shared/native group packets through a fixed codec whitelist."""
    budget = _budget(max_work_bytes)
    _threads(threads)
    meta, shape, dtype = _group_meta(blob)
    if _group_workspace(shape[0], shape[1]) + len(blob) * 4 > budget:
        raise MemoryError('Group decoding exceeds workspace')
    if meta.get('kind') != GROUP_KIND:
        from trajectory_codec import api

        record = api.decode(blob, max_work_bytes=budget, threads=1)
        if not np.all(record.valid):
            raise ValueError('Independent group must retain full visibility')
        return record
    if (
        not isinstance(meta.get('details'), dict)
        or meta['details'].get('v') != 1
        or meta['details'].get('format') != 'shared-polynomial-group'
        or meta['details'].get('shape') != list(shape)
    ):
        raise ValueError('Malformed shared polynomial identity')
    details = meta['details']
    q = details.get('q')
    if type(q) not in (int, float) or not math.isfinite(q) or q <= 0:
        raise ValueError('Invalid shared quantization step')
    origin = np.asarray(details.get('origin'), np.float64)
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        raise ValueError('Invalid shared origin')
    info = _info(blob)
    if info['uncompressed_payload_bytes'] * 4 + _group_workspace(shape[0], shape[1]) > budget:
        raise MemoryError('Shared group decompression exceeds workspace')
    arrays, _ = container.unpack(blob, max_bytes=budget // 4)
    if set(arrays) != {'ends', 'degrees', 'controls', 'seeds', '_times', '_valid'}:
        raise ValueError('Unexpected shared group arrays')
    ends, degrees, controls, seeds = (arrays[k] for k in ('ends', 'degrees', 'controls', 'seeds'))
    clock = arrays['_times']
    packed = arrays['_valid']
    tracks, frames, _ = shape
    if (
        ends.dtype != np.dtype('int32')
        or ends.ndim != 1
        or len(ends) > frames - 1
        or np.any(ends <= 0)
        or np.any(ends >= frames)
        or not np.all(ends[1:] > ends[:-1])
        or (frames > 1 and (not len(ends) or ends[-1] != frames - 1))
        or (frames == 1 and len(ends))
    ):
        raise ValueError('Shared segments do not partition original timestamps')
    if degrees.dtype != np.uint8 or degrees.shape != (len(ends), tracks) or np.any(degrees > 3):
        raise ValueError('Invalid shared segment degree array')
    starts = np.r_[0, ends[:-1]]
    if len(ends) and np.any(degrees > (ends - starts)[:, None]):
        raise ValueError('Polynomial degree exceeds span sample length')
    if (
        seeds.dtype not in (np.dtype('int32'), np.dtype('int64'))
        or seeds.shape != (tracks, 3)
        or controls.dtype != seeds.dtype
        or controls.shape != (int(degrees.sum()), 3)
    ):
        raise ValueError('Invalid shared control records')
    if (
        clock.dtype != np.float64
        or clock.shape != (frames,)
        or not np.all(np.isfinite(clock))
        or not np.all(clock[1:] > clock[:-1])
    ):
        raise ValueError('Invalid shared timestamps')
    if packed.dtype != np.uint8 or packed.shape != ((tracks * frames + 7) // 8,):
        raise ValueError('Invalid shared visibility payload')
    valid = (
        np.unpackbits(packed, bitorder='little', count=tracks * frames)
        .reshape(tracks, frames)
        .astype(bool)
    )
    if not np.all(valid):
        raise ValueError('Shared group requires every original observation')
    if seeds.dtype == np.int64 and (
        np.any(seeds > 2**62)
        or np.any(seeds < -(2**62))
        or np.any(controls > 2**62)
        or np.any(controls < -(2**62))
    ):
        raise ValueError('Shared integer controls exceed supported range')
    result = _restore_group(
        seeds.astype(np.int64), ends, degrees, controls.astype(np.int64), clock, origin, float(q)
    ).astype(dtype)
    if not np.all(np.isfinite(result)):
        raise ValueError('Nonfinite reconstructed shared coordinates')
    from trajectory_codec.field import Field

    return Field(result, clock, valid, metadata=meta)


def _field_meta(blob):
    if not isinstance(blob, (bytes, bytearray)) or len(blob) > MAX_ARCHIVE_BYTES:
        raise ValueError('Need a bounded grouped temporal field')
    info = _info(blob)
    meta = info['metadata']
    if (
        not isinstance(meta, dict)
        or meta.get('schema') != 1
        or meta.get('kind') != FIELD_KIND
        or meta.get('full_coverage') is not True
        or meta.get('row_order') != 'original'
        or not isinstance(meta.get('dtype'), str)
    ):
        raise ValueError('Unsupported grouped temporal field identity')
    shape, dtype = _identity(meta.get('shape'), meta.get('dtype'))
    group = _integer(meta.get('group_size'), 1, MAX_GROUP_SIZE, 'group_size')
    return info, meta, shape, dtype, group


def decode(blob, *, max_work_bytes=MAX_WORK_BYTES, threads=1):
    """Decode all original rows and exact clock; malformed groups cannot pass."""
    budget = _budget(max_work_bytes)
    _threads(threads)
    info, meta, shape, dtype, group = _field_meta(blob)
    raw = info['uncompressed_payload_bytes']
    need = (
        math.prod(shape) * dtype.itemsize * 2
        + max(raw, len(blob)) * 4
        + _group_workspace(min(group, shape[0]), shape[1])
    )
    if need > budget:
        raise MemoryError('Grouped temporal dense decoding exceeds workspace')
    arrays, _ = container.unpack(blob, max_bytes=budget // 4)
    if set(arrays) != {'group_offsets', 'group_bytes'}:
        raise ValueError('Unexpected grouped temporal arrays')
    offsets, packed = arrays['group_offsets'], arrays['group_bytes']
    count = (shape[0] + group - 1) // group
    if (
        offsets.dtype != np.dtype('uint64')
        or offsets.shape != (count + 1,)
        or offsets[0] != 0
        or packed.dtype != np.uint8
        or packed.ndim != 1
        or offsets[-1] != len(packed)
        or np.any(offsets[1:] <= offsets[:-1])
    ):
        raise ValueError('Invalid grouped temporal byte offsets')
    result = np.empty(shape, dtype)
    times = None
    for index in range(count):
        packet = packed[int(offsets[index]) : int(offsets[index + 1])].tobytes()
        record = decode_group(
            packet,
            max_work_bytes=budget - math.prod(shape) * dtype.itemsize - max(raw, len(blob)) * 3,
            threads=1,
        )
        start = index * group
        expected = (min(group, shape[0] - start), shape[1], 3)
        if (
            record.positions.shape != expected
            or record.positions.dtype != dtype
            or not np.all(record.valid)
        ):
            raise ValueError('Decoded group differs from original field identity')
        if times is None:
            times = record.times.copy()
        elif (
            times.dtype != record.times.dtype
            or times.shape != record.times.shape
            or times.tobytes() != record.times.tobytes()
        ):
            raise ValueError('Group timestamps do not agree exactly')
        result[start : start + expected[0]] = record.positions
    from trajectory_codec.field import Field

    return Field(result, times, np.ones(shape[:2], bool), metadata=meta)


def pack_mesh(field_blob, triangles, *, max_work_bytes=MAX_WORK_BYTES):
    """Product-owned identical topology wrapper for all grouped temporal arms."""
    budget = _budget(max_work_bytes)
    _, _, shape, dtype, _ = _field_meta(field_blob)
    from trajectory_codec.mesh.mesh_identity import capture_faces

    original_faces = capture_faces(triangles, shape[0], max_work_bytes=budget)
    from trajectory_codec.mesh.mesh_archive import _triangles

    faces = _triangles(triangles, shape[0], budget)
    if 5 * len(field_blob) + 8 * faces.nbytes + (2 << 20) > budget:
        raise MemoryError('Grouped temporal mesh framing exceeds workspace')
    topology = container.pack(
        {'triangles': faces}, dict(schema=1, vertices=shape[0]), compression='zstd', level=3
    )
    blob = container.pack(
        dict(
            topology=np.frombuffer(topology, np.uint8),
            trajectories=np.frombuffer(field_blob, np.uint8),
        ),
        dict(
            schema=1,
            kind=MESH_KIND,
            shape=list(shape),
            dtype=dtype.str,
            full_coverage=True,
            topology='lossless-original-vertex-indices',
        ),
        compression='none',
    )
    from trajectory_codec.mesh.mesh_topology_envelope import wrap

    return wrap(blob, original_faces, max_work_bytes=budget)


def decode_mesh(blob, *, max_work_bytes=MAX_WORK_BYTES, threads=1):
    """Fresh source-free mesh decoding, including exact original connectivity."""
    budget = _budget(max_work_bytes)
    _threads(threads)
    if not isinstance(blob, (bytes, bytearray)) or len(blob) > MAX_ARCHIVE_BYTES:
        raise ValueError('Need a bounded grouped temporal mesh archive')
    info = _info(blob)
    meta = info['metadata']
    if isinstance(meta, dict) and meta.get('kind') == 'mesh-topology-dtype-envelope-v1':
        from trajectory_codec.mesh.mesh_topology_envelope import decode_archive

        return decode_archive(
            blob, max_work_bytes=budget, threads=1, allowed_inner_kinds=(MESH_KIND,)
        )
    if (
        not isinstance(meta, dict)
        or meta.get('schema') != 1
        or meta.get('kind') != MESH_KIND
        or meta.get('full_coverage') is not True
        or meta.get('topology') != 'lossless-original-vertex-indices'
        or not isinstance(meta.get('dtype'), str)
    ):
        raise ValueError('Unsupported grouped temporal mesh identity')
    shape, dtype = _identity(meta.get('shape'), meta.get('dtype'))
    raw = info['uncompressed_payload_bytes']
    if max(raw, len(blob)) * 4 + math.prod(shape) * dtype.itemsize * 3 + (8 << 20) > budget:
        raise MemoryError('Grouped temporal mesh decoding exceeds workspace')
    arrays, _ = container.unpack(blob, max_bytes=budget // 4)
    if set(arrays) != {'topology', 'trajectories'} or any(
        a.ndim != 1 or a.dtype != np.uint8 for a in arrays.values()
    ):
        raise ValueError('Invalid grouped temporal mesh arrays')
    remaining = budget - max(raw, len(blob)) * 3 - (2 << 20)
    record = decode(arrays['trajectories'].tobytes(), max_work_bytes=remaining, threads=1)
    if record.positions.shape != shape or record.positions.dtype != dtype:
        raise ValueError('Mesh and grouped trajectory identities disagree')
    topology, tm = container.unpack(arrays['topology'].tobytes(), max_bytes=remaining // 4)
    if tm != dict(schema=1, vertices=shape[0]) or set(topology) != {'triangles'}:
        raise ValueError('Invalid grouped temporal topology identity')
    from trajectory_codec.mesh.mesh_archive import _triangles
    from trajectory_codec.field import Field

    faces = _triangles(topology['triangles'], shape[0], remaining)
    return Field(record.positions, record.times, triangles=faces, metadata=meta)
