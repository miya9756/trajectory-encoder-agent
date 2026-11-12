"""Bounded, decoded-error-adaptive ZFP experiments beside fixed-accuracy ZFP.

These methods try five frozen tolerance multipliers and validate every native
reconstruction after original-dtype casting.  Their guarantee is the audited
sample-time Euclidean error, not the conservative native component tolerance.
"""

from __future__ import annotations
import math
import numpy as np
from trajectory_codec import container
from trajectory_codec.native import transforms

METHODS = ('zfp-auto', 'zfp-delta-auto')
FACTORS = (0.8, 1.6, 3.2, 6.4, 12.8)
DEFAULT_MAX_WORK_BYTES = 256 << 20


def _score(arrays, details):
    # Proxy includes complete candidate array descriptors/metadata and the same
    # entropy codec, but common timestamps/visibility are added by the outer API.
    return len(container.pack(arrays, details, compression='zstd', level=3))


def encode(
    X, times, valid, epsilon, method='zfp-auto', max_work_bytes=DEFAULT_MAX_WORK_BYTES, **options
):
    if options:
        raise TypeError(f'Unexpected adaptive ZFP options: {sorted(options)}')
    if method not in METHODS:
        raise ValueError(f'Unknown adaptive ZFP method {method!r}')
    X, times, valid = transforms._checked_inputs(X, times, valid, epsilon)
    max_work_bytes = transforms._budget(max_work_bytes)
    required = X.size * 112 + valid.size * 4 + X.shape[0] * X.shape[2] * 16
    transforms._guard(required, max_work_bytes, 'Adaptive ZFP trials and decoded audits')
    zfpy = transforms._zfpy()
    M, T, D = X.shape
    delta = method == 'zfp-delta-auto'
    anchors = np.zeros((M, D), dtype=X.dtype)
    if delta:
        nonempty = np.flatnonzero(valid.any(axis=1))
        if len(nonempty):
            first = np.argmax(valid[nonempty], axis=1)
            anchors[nonempty] = X[nonempty, first]
    with np.errstate(over='ignore', invalid='ignore'):
        source = np.asarray(X, dtype=np.float64) - anchors[:, None, :] if delta else X
        source = np.ascontiguousarray(np.where(valid[..., None], source, 0))
    base = dict(
        method=method,
        shape=list(X.shape),
        dtype=X.dtype.str,
        version=1,
        zfpy_version=transforms._zfp_version(zfpy),
        invalid_fill='zero-centered' if delta else 'zero',
        selection='zstd3-candidate-packet-proxy-excluding-common-time-and-validity',
    )
    raw_arrays = {'raw_values': X[valid].ravel().copy()}
    raw_details = dict(base, raw=True, selected_factor=None, zfp_tolerance=None)
    best = (_score(raw_arrays, raw_details), raw_arrays, raw_details)
    native_trials = passing_trials = 0
    if np.all(np.isfinite(source)):
        for factor in FACTORS:
            tolerance = epsilon / math.sqrt(D) * factor
            if not np.isfinite(tolerance) or tolerance <= 0:
                continue
            native_trials += 1
            try:
                encoded = zfpy.compress_numpy(source, tolerance=tolerance)
                decoded = (
                    np.asarray(zfpy.decompress_numpy(encoded), dtype=np.float64)
                    + anchors[:, None, :]
                )
            except (ValueError, RuntimeError, OverflowError):
                continue
            if not transforms._ok(X, decoded, X.dtype, epsilon, valid):
                continue
            passing_trials += 1
            arrays = {'payload': np.frombuffer(encoded, dtype=np.uint8).copy()}
            if delta:
                arrays['anchors'] = anchors
            details = dict(
                base, raw=False, selected_factor=float(factor), zfp_tolerance=float(tolerance)
            )
            candidate = (_score(arrays, details), arrays, details)
            if candidate[0] < best[0]:
                best = candidate
    _, arrays, details = best
    details = dict(
        details,
        trials=native_trials,
        passing_trials=passing_trials,
        trial_factors=list(FACTORS),
        max_work_bytes=max_work_bytes,
    )
    return arrays, details


def decode(arrays, details, times, valid):
    if details.get('method') not in METHODS:
        raise ValueError('Unknown adaptive ZFP method')
    # Reuse the fixed wrapper's inner-header shape/dtype validation before native
    # allocation. The only differing decoder state is the selected native blob.
    mapped = dict(details, method='zfp-delta' if details['method'] == 'zfp-delta-auto' else 'zfp')
    return transforms.decode(arrays, mapped, times, valid)
