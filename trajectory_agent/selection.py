"""Bounded, measured encoder selection on deterministic whole-track pilots.

This module never downsamples time, changes visibility, or treats a geometric
descriptor as a quality certificate. Each candidate encodes the same local
track tiles, then a fresh decode is audited at retained original sample times.
The default contract retains all tracks. An explicitly requested coverage loss
is reported separately and must satisfy the same track-drop budget for every
candidate. The smallest complete passing packet sum wins; this is a pilot
measurement, not a claim of full-field or global compression optimality.

The caller must enforce process CPU/address-space limits. NumPy pilot copies,
descriptors and codec workspace are conservatively budgeted here; interpreter,
JIT/native runtime and caller-owned input mappings are outside that estimate.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

MAX_PILOT_TRACKS = 512
MAX_TILE_TRACKS = 256
MAX_PILOT_SAMPLES = 262144
MAX_FRAMES = 4096
MAX_CANDIDATES = 12
DEFAULT_WORK_BYTES = 256 << 20


class SelectionFailure(ValueError):
    """A failed measured search, preserving reviewable JSON-compatible evidence."""

    def __init__(self, message, plan):
        super().__init__(message)
        self.plan = plan
        self.evidence = plan


def _source_fingerprints():
    from trajectory_common.source_inventory import source_fingerprints

    return source_fingerprints(Path(__file__).resolve().parents[1])


def _integer(value, name, low, high):
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or not low <= value <= high
    ):
        raise ValueError(f'{name} must be an integer in [{low},{high}]')
    return int(value)


def _shape(shape):
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 3
        or any(
            not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)) or n < 1
            for n in shape
        )
        or shape[1] > MAX_FRAMES
        or shape[2] not in (2, 3)
    ):
        raise ValueError('expected nonempty (tracks, frames <= 4096, 2 or 3) positions')
    return tuple(int(n) for n in shape)


def track_tiles(shape, *, pilot_tracks=128, tile_tracks=32, max_pilot_samples=65536):
    """Return deterministic nonoverlapping local slices across the track axis.

    End tiles include the first/last tracks when at least two tiles fit. With
    only one tile, use the center. Every selected track keeps all original
    frames; the sample ceiling reduces track count and never drops timestamps.
    """
    tracks, frames, _ = _shape(shape)
    pilot_tracks = _integer(pilot_tracks, 'pilot_tracks', 1, MAX_PILOT_TRACKS)
    tile_tracks = _integer(tile_tracks, 'tile_tracks', 1, MAX_TILE_TRACKS)
    max_pilot_samples = _integer(max_pilot_samples, 'max_pilot_samples', 1, MAX_PILOT_SAMPLES)
    count = min(tracks, pilot_tracks, max_pilot_samples // frames)
    if not count:
        raise ValueError('max_pilot_samples cannot hold one complete trajectory')
    length = min(count, tile_tracks)
    tiles = (count + length - 1) // length
    slack = tracks - count
    result, consumed = [], 0
    for i in range(tiles):
        size = min(length, count - consumed)
        gap = slack // 2 if tiles == 1 else i * slack // (tiles - 1)
        start = consumed + gap
        result.append((start, start + size))
        consumed += size
    return result


def _prepare(X, times, valid, pilot_tracks, tile_tracks, max_pilot_samples, max_work_bytes):
    if not isinstance(X, np.ndarray):
        raise ValueError('positions must be a NumPy ndarray or mmap array')
    shape = _shape(X.shape)
    if X.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('positions must be float32 or float64')
    max_work_bytes = _integer(max_work_bytes, 'max_work_bytes', 1 << 20, 8 << 30)
    tiles = track_tiles(
        shape,
        pilot_tracks=pilot_tracks,
        tile_tracks=tile_tracks,
        max_pilot_samples=max_pilot_samples,
    )
    selected_tracks = sum(stop - start for start, stop in tiles)
    samples = selected_tracks * shape[1]
    # Fixed pilot copies, masks, scaled descriptor temporaries and fingerprint
    # buffers. The remaining budget is passed to the actual codec APIs.
    own_workspace = samples * (shape[2] * 32 + 8) + selected_tracks * 256 + (1 << 20)
    if own_workspace + (1 << 20) > max_work_bytes:
        raise MemoryError('pilot arrays exceed max_work_bytes; reduce pilot tracks/samples')
    frames = shape[1]
    times = np.arange(frames, dtype=np.float64) if times is None else np.asarray(times)
    if (
        times.shape != (frames,)
        or times.dtype.kind not in 'iuf'
        or not np.all(np.isfinite(times))
        or not np.all(times[1:] > times[:-1])
    ):
        raise ValueError('times must be finite, strictly increasing and match frames')
    with np.errstate(over='ignore', invalid='ignore'):
        times = np.ascontiguousarray(times, dtype=np.float64)
    # Conversion can collapse adjacent large integer timestamps to one float.
    if not np.all(np.isfinite(times)) or not np.all(times[1:] > times[:-1]):
        raise ValueError('timestamps must remain finite and distinct in float64')
    if valid is not None and (
        not isinstance(valid, np.ndarray) or valid.dtype != bool or valid.shape != shape[:2]
    ):
        raise ValueError('validity must be a boolean ndarray matching tracks and frames')
    blocks = []
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            dict(shape=list(shape), dtype=X.dtype.str, tiles=tiles),
            sort_keys=True,
            separators=(',', ':'),
        ).encode()
    )
    digest.update(memoryview(times).cast('B'))
    for first, last in tiles:
        # Freeze a bounded sampled snapshot so all trials see identical bytes,
        # even if the caller supplied a mutable/memory-mapped source.
        x = np.array(X[first:last], copy=True, order='C')
        finite = np.all(np.isfinite(x), axis=2)
        v = finite if valid is None else np.array(valid[first:last], copy=True, order='C')
        if np.any(v & ~finite):
            raise ValueError('a sampled visible source position is nonfinite')
        digest.update(memoryview(x).cast('B'))
        digest.update(memoryview(np.packbits(v.ravel(), bitorder='little')))
        blocks.append((first, last, x, v))
    limits = dict(
        requested_pilot_tracks=int(pilot_tracks),
        sampled_tracks=selected_tracks,
        requested_tile_tracks=int(tile_tracks),
        sampled_positions=samples,
        max_pilot_samples=int(max_pilot_samples),
        max_frames=MAX_FRAMES,
        max_work_bytes=max_work_bytes,
        estimated_pilot_workspace_bytes=own_workspace,
        codec_max_work_bytes=max_work_bytes - own_workspace,
        hard_process_limits='caller must enforce CPU, affinity and address-space caps',
    )
    return shape, times, blocks, limits, digest.hexdigest()


def _profile(shape, times, blocks, limits, fingerprint):
    dims = shape[2]
    scale = np.ones(dims, dtype=np.float64)
    visible = nonempty = runs = 0
    for _, _, x, v in blocks:
        values = x[v]
        if values.size:
            scale = np.maximum(scale, np.max(np.abs(values.astype(np.float64)), axis=0))
        visible += int(np.count_nonzero(v))
        nonempty += int(np.count_nonzero(v.any(axis=1)))
        runs += int(np.count_nonzero(v[:, :1])) + int(np.count_nonzero(v[:, 1:] & ~v[:, :-1]))
    displacements, step_total, bending_total = [], 0.0, 0.0
    for _, _, x, v in blocks:
        for row, seen in zip(x, v):
            ids = np.flatnonzero(seen)
            if not len(ids):
                continue
            normalized = row[ids].astype(np.float64) / scale
            displacements.append(normalized[-1] - normalized[0])
            if len(ids) > 1:
                steps = np.diff(normalized, axis=0)
                consecutive = np.diff(ids) == 1
                step_total += float(np.linalg.norm(steps[consecutive], axis=1).sum())
                if len(ids) > 2:
                    adjacent = consecutive[1:] & consecutive[:-1]
                    bending_total += float(
                        np.linalg.norm(np.diff(steps, axis=0)[adjacent], axis=1).sum()
                    )
    displacement = np.asarray(displacements, dtype=np.float64).reshape(-1, dims)
    path = float(np.linalg.norm(displacement, axis=1).sum())
    coherence = float(np.linalg.norm(displacement.sum(axis=0)) / path) if path else 1.0
    coherence = min(1.0, max(0.0, coherence))
    sampled = limits['sampled_tracks']
    return dict(
        shape=list(shape),
        dtype=blocks[0][2].dtype.str,
        validation_scope='sampled whole-track tiles only; full field has not been scanned',
        tiles=[dict(start=int(first), stop=int(last)) for first, last, _, _ in blocks],
        sampled_track_ids=[i for first, last, _, _ in blocks for i in range(first, last)],
        sampled_tracks=sampled,
        sampled_positions=limits['sampled_positions'],
        visible_samples=visible,
        nonempty_tracks=nonempty,
        valid_runs=runs,
        visible_fraction=visible / limits['sampled_positions'],
        mean_runs_per_nonempty_track=runs / nonempty if nonempty else 0.0,
        net_displacement_coherence=coherence,
        adjacent_step_bending_ratio=bending_total / step_total if step_total else 0.0,
        descriptor_scope='dimensionless, per-axis normalized; no rigid-motion or quality certificate',
        timestamp_range=[float(times[0]), float(times[-1])],
        pilot_fingerprint_sha256=fingerprint,
        limits=limits,
    )


def profile_field(
    X,
    times=None,
    valid=None,
    *,
    pilot_tracks=128,
    tile_tracks=32,
    max_pilot_samples=65536,
    max_work_bytes=DEFAULT_WORK_BYTES,
):
    """Describe bounded representative whole-track tiles without a global scan."""
    prepared = _prepare(
        X, times, valid, pilot_tracks, tile_tracks, max_pilot_samples, max_work_bytes
    )
    return _profile(*prepared)


def recommend_candidates(summary, profile='balanced'):
    """Propose a bounded family; recommendations never replace measured audits."""
    if not isinstance(summary, dict) or profile not in ('quick', 'balanced', 'thorough'):
        raise ValueError('profile must be quick, balanced or thorough')
    candidates = [
        dict(label='delta', method='delta', options={}),
        dict(label='temporal', method='greedy-mixed', options={'storage_layout': 'auto-bitplanes'}),
        dict(
            label='grouped-motion',
            method='grouped-sparse',
            options={'storage_layout': 'auto-bitplanes', 'ordering_mode': 'motion'},
        ),
    ]
    if profile in ('balanced', 'thorough'):
        shared = [
            dict(label='affine', method='affine-field', options={}),
            dict(label='rigid-motion', method='rigid-groups', options={'ordering': 'motion'}),
        ]
        # This changes trial priority only. All recommended candidates are run.
        if summary.get('net_displacement_coherence', 0.0) >= 0.75:
            candidates[1:1] = shared
        else:
            candidates.extend(shared)
    if profile == 'thorough':
        candidates += [
            dict(
                label='grouped-plas',
                method='grouped-sparse',
                options={'storage_layout': 'auto-bitplanes', 'ordering_mode': 'plas'},
            ),
            dict(label='rigid-plas', method='rigid-groups', options={'ordering': 'plas'}),
            dict(label='old-auto', method='auto-spatiotemporal', options={}),
            dict(label='new-auto', method='auto-grouped', options={}),
        ]
    return candidates


def _candidates(candidates, summary, profile, drop_fraction):
    from trajectory_codec import api

    if candidates is None:
        candidates = recommend_candidates(summary, profile)
    if not isinstance(candidates, (list, tuple)) or not 1 <= len(candidates) <= MAX_CANDIDATES:
        raise ValueError('candidates must contain 1 to 12 explicit profiles')
    result, labels, identities = [], set(), set()
    reserved = {
        'X',
        'times',
        'valid',
        'epsilon',
        'method',
        'threads',
        'max_work_bytes',
        'verify',
        'drop_fraction',
    }
    for raw in candidates:
        candidate = dict(label=raw, method=raw, options={}) if isinstance(raw, str) else raw
        if (
            not isinstance(candidate, dict)
            or set(candidate) - {'label', 'method', 'options'}
            or not isinstance(candidate.get('method'), str)
            or candidate['method'] not in api.METHODS
        ):
            raise ValueError('unknown or malformed candidate method')
        label = candidate.get('label', candidate['method'])
        options = candidate.get('options', {})
        if (
            not isinstance(label, str)
            or not 1 <= len(label) <= 80
            or label in labels
            or not isinstance(options, dict)
            or any(not isinstance(k, str) for k in options)
            or reserved.intersection(options)
        ):
            raise ValueError(
                'candidate labels/options must be unique and cannot override quality/resource arguments'
            )
        try:
            identity = json.dumps([candidate['method'], options], sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError('candidate options must be finite JSON values') from exc
        if len(identity) > 16384 or identity in identities:
            raise ValueError('candidate options are duplicated or oversized')
        options = json.loads(json.dumps(options, allow_nan=False))
        if drop_fraction:
            options['drop_fraction'] = drop_fraction
        result.append(dict(label=label, method=candidate['method'], options=options))
        labels.add(label)
        identities.add(identity)
    if not any(
        c['method'] == 'delta' and not set(c['options']) - {'drop_fraction'} for c in result
    ):
        if len(result) >= MAX_CANDIDATES:
            raise ValueError('leave one candidate slot for the mandatory delta baseline')
        label = 'delta-baseline'
        if label in labels:
            raise ValueError('delta-baseline label is reserved when baseline insertion is required')
        result.insert(
            0,
            dict(
                label=label,
                method='delta',
                options={'drop_fraction': drop_fraction} if drop_fraction else {},
            ),
        )
    return result


def _select_encoder(
    X,
    times=None,
    valid=None,
    epsilon=0.5,
    *,
    profile='balanced',
    pilot_tracks=128,
    tile_tracks=32,
    max_pilot_samples=65536,
    max_work_bytes=DEFAULT_WORK_BYTES,
    threads=1,
    drop_fraction=0.0,
    candidates=None,
    data_id=None,
):
    """Measure candidates and return a JSON-serializable selection/evidence plan.

    All trials use independent packets for exactly the same pilot tiles. Failed
    or incomplete trials cannot win. Ties retain the earlier candidate. The
    selected encoder still requires fresh audits on every final full-field
    batch; a sampled result cannot certify unseen tracks or future byte counts.
    """
    from trajectory_codec import api

    threads = _integer(threads, 'threads', 1, 8)
    if profile not in ('quick', 'balanced', 'thorough'):
        raise ValueError('profile must be quick, balanced or thorough')
    if (
        not isinstance(epsilon, (int, float, np.integer, np.floating))
        or isinstance(epsilon, (bool, np.bool_))
        or not 0 < epsilon <= np.finfo(float).max
    ):
        raise ValueError('epsilon must be positive and finite in source coordinate units')
    if (
        not isinstance(drop_fraction, (int, float, np.integer, np.floating))
        or isinstance(drop_fraction, (bool, np.bool_))
        or not 0 <= drop_fraction <= 0.25
    ):
        raise ValueError('drop_fraction must be finite and in [0,0.25]')
    epsilon, drop_fraction = float(epsilon), float(drop_fraction)
    if not epsilon:
        raise ValueError('epsilon must remain positive in float64')
    try:
        serialized_identity = json.dumps(data_id, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError('data_id must be finite JSON metadata') from exc
    if len(serialized_identity) > 65536:
        raise ValueError('data_id exceeds metadata size limit')
    prepared = _prepare(
        X, times, valid, pilot_tracks, tile_tracks, max_pilot_samples, max_work_bytes
    )
    shape, times, blocks, limits, fingerprint = prepared
    summary = _profile(*prepared)
    proposed = _candidates(candidates, summary, profile, drop_fraction)
    code_start = _source_fingerprints()
    results = []
    for candidate in proposed:
        result = dict(
            candidate,
            passed=True,
            complete_packet_bytes=0,
            partial_packet_bytes=0,
            encode_seconds=0.0,
            decode_seconds=0.0,
            audit_seconds=0.0,
            full_coverage=True,
            source_visible_samples=summary['visible_samples'],
            source_nonempty_tracks=summary['nonempty_tracks'],
            retained_visible_samples=0,
            retained_nonempty_tracks=0,
            max_error=0.0,
            rms_error=0.0,
            tiles=[],
            error_scope='retained-original-samples'
            if drop_fraction
            else 'all-original-visible-samples',
        )
        squared_error = 0.0
        for first, last, x, v in blocks:
            stage = None
            try:
                options = dict(candidate['options'])
                if not np.any(v):
                    options.pop('drop_fraction', None)
                stage = 'encode'
                start = time.perf_counter()
                blob = api.encode(
                    x,
                    times,
                    v,
                    epsilon,
                    method=candidate['method'],
                    threads=threads,
                    max_work_bytes=limits['codec_max_work_bytes'],
                    verify=False,
                    **options,
                )
                result['encode_seconds'] += time.perf_counter() - start
                stage = None
                result['partial_packet_bytes'] += len(blob)
                stage = 'decode'
                start = time.perf_counter()
                decoded = api.decode(
                    blob, threads=threads, max_work_bytes=limits['codec_max_work_bytes']
                )
                result['decode_seconds'] += time.perf_counter() - start
                stage = 'audit'
                start = time.perf_counter()
                kept = decoded.retained_tracks
                kept = np.ones(len(x), bool) if kept is None else np.asarray(kept)
                if kept.dtype != bool or kept.shape != (len(x),):
                    raise ValueError('decoded retained identities are malformed')
                expected = v & kept[:, None]
                nonempty = v.any(axis=1)
                source_count = int(np.count_nonzero(nonempty))
                if (
                    int(np.count_nonzero(~kept)) > math.floor(drop_fraction * source_count)
                    or np.any(~kept & ~nonempty)
                    or (not drop_fraction and not np.all(kept))
                    or not np.array_equal(decoded.times, times)
                    or decoded.positions.shape != x.shape
                    or decoded.positions.dtype != x.dtype
                    or not np.array_equal(decoded.valid, expected)
                    or not np.all(np.isnan(decoded.positions[~expected]))
                ):
                    raise ValueError(
                        'decoded timestamps, coverage, shape, dtype or hidden coordinates changed'
                    )
                if decoded.source_valid is not None and not np.array_equal(decoded.source_valid, v):
                    raise ValueError('decoded original visibility differs from pilot source')
                measured = api.audit(x, decoded.positions, expected, epsilon)
                if not measured['passed']:
                    raise ValueError('decoded source-sample error exceeds epsilon')
                result['audit_seconds'] += time.perf_counter() - start
                from trajectory_codec.search import current_session

                session = current_session()
                if session is not None:
                    session.accept_packet(blob)
                stage = None
                n = int(measured['visible_samples'])
                result['retained_visible_samples'] += n
                result['retained_nonempty_tracks'] += int(np.count_nonzero(expected.any(axis=1)))
                result['full_coverage'] &= bool(np.all(kept))
                result['max_error'] = max(result['max_error'], measured['max_error'])
                squared_error += measured['rms_error'] ** 2 * n
                result['tiles'].append(
                    dict(
                        start=first,
                        stop=last,
                        complete_packet_bytes=len(blob),
                        selected_packet_method=decoded.metadata['method'],
                        retained_tracks=int(np.count_nonzero(kept & nonempty)),
                        source_nonempty_tracks=source_count,
                        retained_visible_samples=n,
                        source_visible_samples=int(np.count_nonzero(v)),
                        max_error=measured['max_error'],
                        passed=True,
                    )
                )
            except TimeoutError as exc:
                # CLI wall-deadline signals use TimeoutError. It must abort the
                # run, rather than consume a one-shot timer as a trial failure.
                if stage is not None:
                    result[stage + '_seconds'] += time.perf_counter() - start
                result.update(
                    passed=False,
                    complete_packet_bytes=None,
                    rms_error=None,
                    track_coverage=None,
                    sample_coverage=None,
                    failure=dict(
                        type=type(exc).__name__,
                        message=str(exc)[:400],
                        stage=stage,
                        tile_start=first,
                        tile_stop=last,
                    ),
                )
                exc.plan = dict(
                    schema=1,
                    status='timed-out',
                    selected=None,
                    profile=profile,
                    epsilon=epsilon,
                    requested_max_drop_fraction=drop_fraction,
                    coordinate_units='source coordinate units; caller must supply the physical meaning',
                    coverage_contract=(
                        'all original visible samples'
                        if not drop_fraction
                        else 'bounded track loss; error on retained original samples'
                    ),
                    selection_basis='incomplete pilot search; no encoder was selected',
                    summary=summary,
                    limits=dict(limits, threads=threads, max_candidates=MAX_CANDIDATES),
                    data_identity=dict(
                        provided=json.loads(serialized_identity),
                        pilot_fingerprint_sha256=fingerprint,
                        full_field_content_hash_computed=False,
                    ),
                    source_code_sha256=code_start,
                    source_code_end_sha256=None,
                    source_code_unchanged=None,
                    proposed_candidates=proposed,
                    candidates=results + [result],
                    requires_full_field_audit=True,
                    failure=str(exc)[:400],
                    caveats=[
                        'The wall deadline interrupted a candidate; partial bytes cannot win.',
                        'End-of-search source fingerprints were not verified after interruption.',
                        'Pilot evidence covers sampled whole tracks only, not the full field.',
                    ],
                )
                exc.evidence = exc.plan
                raise
            except Exception as exc:
                # Failure is evidence, never a zero-byte winning result. Process
                # interruption and hard resource kills still propagate normally.
                result['passed'] = False
                if stage is not None:
                    result[stage + '_seconds'] += time.perf_counter() - start
                result['failure'] = dict(
                    type=type(exc).__name__,
                    message=str(exc)[:400],
                    stage=stage,
                    tile_start=first,
                    tile_stop=last,
                )
                break
        if result['passed']:
            result['complete_packet_bytes'] = result['partial_packet_bytes']
            result['rms_error'] = math.sqrt(
                squared_error / max(1, result['retained_visible_samples'])
            )
            result['track_coverage'] = (
                result['retained_nonempty_tracks'] / result['source_nonempty_tracks']
                if result['source_nonempty_tracks']
                else 1.0
            )
            result['sample_coverage'] = (
                result['retained_visible_samples'] / result['source_visible_samples']
                if result['source_visible_samples']
                else 1.0
            )
        else:
            result['complete_packet_bytes'] = None
            result['rms_error'] = result['track_coverage'] = result['sample_coverage'] = None
        results.append(result)
    eligible = [r for r in results if r['passed']]
    code_end = _source_fingerprints()
    winner = min(eligible, key=lambda r: r['complete_packet_bytes']) if eligible else None
    plan = dict(
        schema=1,
        status='selected' if winner and code_start == code_end else 'failed',
        profile=profile,
        epsilon=epsilon,
        coordinate_units='source coordinate units; caller must supply the physical meaning',
        selection_basis='smallest complete passing packet sum on fixed pilot tiles; stable candidate-order ties',
        selected=dict(
            label=winner['label'],
            method=winner['method'],
            options=winner['options'],
            complete_packet_bytes=winner['complete_packet_bytes'],
            full_coverage=winner['full_coverage'],
        )
        if winner and code_start == code_end
        else None,
        requested_max_drop_fraction=drop_fraction,
        coverage_contract='all original visible samples'
        if not drop_fraction
        else 'bounded track loss; error on retained original samples',
        data_identity=dict(
            provided=json.loads(serialized_identity),
            pilot_fingerprint_sha256=fingerprint,
            full_field_content_hash_computed=False,
        ),
        source_code_sha256=code_start,
        source_code_end_sha256=code_end,
        source_code_unchanged=code_start == code_end,
        summary=summary,
        limits=dict(limits, threads=threads, max_candidates=MAX_CANDIDATES),
        candidates=results,
        requires_full_field_audit=True,
        caveats=[
            'Pilot tiles retain complete original timelines; no temporal subsampling.',
            'Pilot validation and fingerprints cover sampled tracks, not the entire source field.',
            'Final stream batches may differ from pilot tiles; re-encode, decode and audit every batch.',
            'Single measured pass; encode times include configured candidate searches and packing.',
            'Optional loss caps nonempty tracks, not visible samples or task-level coverage error.',
            'No global compression optimum or universal codec winner is claimed.',
        ],
    )
    if plan['status'] == 'failed':
        message = (
            'local source code changed during selection'
            if code_start != code_end
            else 'all measured candidates failed; use smaller tiles or inspect source/resource limits'
        )
        plan['failure'] = message
        raise SelectionFailure(message, plan)
    return plan


def select_encoder(
    X,
    times=None,
    valid=None,
    epsilon=0.5,
    *,
    profile='balanced',
    pilot_tracks=128,
    tile_tracks=32,
    max_pilot_samples=65536,
    max_work_bytes=DEFAULT_WORK_BYTES,
    threads=1,
    drop_fraction=0.0,
    candidates=None,
    data_id=None,
    search_cache_bytes=None,
    search_max_nodes=256,
    search_max_leaf_trials=None,
):
    """Existing candidate/outer audits plus a bounded request-local trial DAG.

    Search detail is explicitly truncated when its node/workspace allowance is
    full; exact aggregate request/execution/cache/failure counters remain. The
    optional leaf limit counts executions, not cache hits or hidden fit/layout
    subtrials, and aborts the complete selection rather than choosing partial data.
    """
    from trajectory_codec.search import SearchSession, SearchLimitExceeded

    session_work = _integer(max_work_bytes, 'max_work_bytes', 1 << 20, 8 << 30)
    session = SearchSession(
        max_work_bytes=session_work,
        cache_bytes=search_cache_bytes,
        max_nodes=search_max_nodes,
        max_leaf_trials=search_max_leaf_trials,
    )
    plan = None
    try:
        with session:
            try:
                plan = _select_encoder(
                    X,
                    times,
                    valid,
                    epsilon,
                    profile=profile,
                    pilot_tracks=pilot_tracks,
                    tile_tracks=tile_tracks,
                    max_pilot_samples=max_pilot_samples,
                    max_work_bytes=max_work_bytes,
                    threads=threads,
                    drop_fraction=drop_fraction,
                    candidates=candidates,
                    data_id=data_id,
                )
            except Exception as error:
                plan = getattr(error, 'plan', None)
                if plan is not None:
                    plan['search'] = session.report()
                    if isinstance(error, SearchLimitExceeded):
                        plan['status'] = 'budget-exhausted'
                raise
            plan['search'] = session.report()
    finally:
        if plan is not None and 'search' in plan:
            from trajectory_common.contracts import POINTS_CONTRACT, attach_trial_result

            plan['candidates'] = [
                attach_trial_result(
                    row,
                    contract_id=POINTS_CONTRACT,
                    origin='pilot-selector',
                    phase=row.get('failure', {}).get('stage') or 'candidate',
                )
                for row in plan['candidates']
            ]
            plan['search']['released'] = session.closed
            plan['search']['cache_live_bytes_after_release'] = session.cache_bytes
    return plan
