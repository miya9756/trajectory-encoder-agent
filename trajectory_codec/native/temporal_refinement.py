"""Explicit small-window temporal refinement with complete-packet acceptance.

This recipe returns the existing native point format, decoded by ``api.decode``.
It keeps search diagnostics out of decoding metadata and compares two complete
packets under identical framing. It is not a streaming-field selector default.
Callers must install process CPU/address-space/wall limits as for other library
encoders; in-process Python deadlines cannot interrupt a running native call.
"""

from __future__ import annotations

import hashlib
import math
import time

DEFAULT_WORK_BYTES = 64 << 20
MAX_PACKET_BYTES = 1 << 20


def _details(details):
    keys = ('v', 'shape', 'format')
    if details['format'] == 'polynomial-runs':
        keys += ('origin', 'q')
    return {k: details[k] for k in keys}


def _packet(arrays, details, X, clock, valid):
    import numpy as np
    from trajectory_codec import container

    metadata = dict(
        schema=1,
        method='dp-mixed',
        shape=list(X.shape),
        dtype=X.dtype.str,
        epsilon=float(details['epsilon']),
        details=_details(details),
    )
    data = dict(arrays, _times=clock, _valid=np.packbits(valid.ravel(), bitorder='little'))
    blob = container.pack(data, metadata, compression='zstd', level=3)
    if len(blob) > MAX_PACKET_BYTES:
        raise MemoryError('Refined point packet exceeds 1 MiB cap')
    return blob


def _audit(blob, X, clock, valid, epsilon, work):
    import numpy as np
    from trajectory_codec import api

    restored = api.decode(blob, max_work_bytes=work, threads=1)
    if (
        restored.positions.dtype != X.dtype
        or restored.positions.shape != X.shape
        or restored.times.dtype != np.float64
        or restored.times.tobytes() != clock.tobytes()
        or not np.array_equal(restored.valid, valid)
        or not np.all(np.isnan(restored.positions[~valid]))
    ):
        raise ValueError('Refinement changed dtype, original clock, row order or visibility')
    quality = api.audit(X, restored.positions, valid, epsilon)
    if not quality['passed']:
        raise ValueError('Refined point packet exceeds original-source error bound')
    return quality


def encode(
    X,
    times=None,
    valid=None,
    epsilon=0.5,
    *,
    lp_strategy='scan',
    lp_candidate_budget=256,
    lp_solver_call_budget=768,
    lp_time_limit=0.1,
    lp_wall_time=10.0,
    quantization_ratio=0.5,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
):
    """Return ``(standard_point_packet, search_evidence)`` for at most 8x64.

    The baseline and proposal use the same compact decoder-only metadata and
    Zstd3 framing. Ties retain the accepted baseline. A full proposal search is
    charged even when the final baseline wins. Row identities are implicit
    original array indices, as in ordinary point packets. Explicit global IDs
    require an application-level identity mapping or observed-field transport.
    """
    import numpy as np
    from trajectory_codec import api
    from trajectory_codec.native import temporal_lp

    if (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not math.isfinite(wall_seconds)
        or not 0 < wall_seconds <= 90
    ):
        raise ValueError('wall_seconds must be in (0,90]')
    if type(max_work_bytes) is not int or not 16 << 20 <= max_work_bytes <= DEFAULT_WORK_BYTES:
        raise ValueError('Refinement workspace must be from 16 to 64 MiB')
    # Bound shape before conversion/mask allocation. No whole-field mapping.
    if not isinstance(X, np.ndarray) or X.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('Refinement source must be a float32/64 ndarray')
    shape = X.shape
    if (
        len(shape) != 3
        or not 1 <= shape[0] <= 8
        or not 1 <= shape[1] <= 64
        or shape[2] not in (2, 3)
    ):
        raise ValueError('Refinement requires 1..8 tracks, 1..64 frames and 2/3 coordinates')
    if (
        isinstance(epsilon, (bool, np.bool_))
        or not isinstance(epsilon, (int, float, np.number))
        or not math.isfinite(float(epsilon))
        or epsilon <= 0
    ):
        raise ValueError('epsilon must be finite and positive')
    if (
        isinstance(lp_wall_time, (bool, np.bool_))
        or not isinstance(lp_wall_time, (int, float, np.number))
        or not math.isfinite(float(lp_wall_time))
        or not 0 < lp_wall_time <= 30
    ):
        raise ValueError('lp_wall_time must be in (0,30]')
    began = time.monotonic()
    X, clock, mask = api._inputs(X, times, valid)
    clock = np.ascontiguousarray(clock, dtype=np.float64)
    remaining = min(float(lp_wall_time), float(wall_seconds))
    # The fitter retains its original LS witness; no second LS fit is needed.
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        proposal, details, baseline = temporal_lp.encode_with_baseline(
            X,
            clock,
            mask,
            float(epsilon),
            lp_strategy=lp_strategy,
            lp_candidate_budget=lp_candidate_budget,
            lp_solver_call_budget=lp_solver_call_budget,
            lp_time_limit=lp_time_limit,
            lp_wall_time=remaining,
            quantization_ratio=quantization_ratio,
            max_work_bytes=max_work_bytes - (4 << 20),
            max_span=64,
            max_run_samples=64,
            chunk_tracks=8,
            threads=1,
            max_candidate_evaluations=16128,
            max_sample_evaluations=365568,
        )
    details = dict(details, epsilon=float(epsilon))
    baseline_packet = _packet(baseline, details, X, clock, mask)
    baseline_quality = _audit(baseline_packet, X, clock, mask, float(epsilon), max_work_bytes)
    selected = baseline_packet
    selected_quality = baseline_quality
    evidence = dict(
        schema=1,
        recipe='temporal-refinement',
        lp_strategy=lp_strategy,
        baseline_complete_bytes=len(baseline_packet),
        proposed_complete_bytes=None,
        selected='ls-baseline',
        proposal_status='not-audited',
        proposal_error=None,
        lp=details.get('lp', {}),
        baseline_audit=baseline_quality,
        packet_format='native point schema1/dp-mixed',
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        exact_clock=True,
        exact_visibility=True,
        row_identity='original input array order',
        full_coverage=True,
        framing='minimal shared decoder metadata; Zstd3',
        options=dict(
            lp_candidate_budget=lp_candidate_budget,
            lp_solver_call_budget=lp_solver_call_budget,
            lp_time_limit=lp_time_limit,
            lp_wall_time=remaining,
            quantization_ratio=quantization_ratio,
            max_work_bytes=max_work_bytes,
            wall_seconds=wall_seconds,
        ),
        baseline_sha256=hashlib.sha256(baseline_packet).hexdigest(),
    )
    try:
        candidate = _packet(proposal, details, X, clock, mask)
        quality = _audit(candidate, X, clock, mask, float(epsilon), max_work_bytes)
        evidence.update(
            proposed_complete_bytes=len(candidate),
            proposal_status='pass',
            proposal_audit=quality,
            proposed_sha256=hashlib.sha256(candidate).hexdigest(),
        )
        if len(candidate) < len(selected):
            selected = candidate
            selected_quality = quality
            evidence['selected'] = 'lp-proposal'
    except (ValueError, MemoryError, OverflowError, FloatingPointError) as error:
        evidence.update(
            proposal_status='rejected', proposal_error=type(error).__name__ + ': ' + str(error)
        )
    if time.monotonic() - began >= wall_seconds:
        raise TimeoutError('Complete refinement exceeded caller wall_seconds')
    evidence.update(
        complete_bytes=len(selected),
        audit_passed=True,
        selected_audit=selected_quality,
        selected_sha256=hashlib.sha256(selected).hexdigest(),
        elapsed_seconds=time.monotonic() - began,
        savings_bytes=len(baseline_packet) - len(selected),
    )
    return selected, evidence
