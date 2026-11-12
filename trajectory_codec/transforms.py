"""Audited transform baselines for sampled, possibly incomplete trajectories.

Every reconstruction parameter is in the returned arrays.  The original visibility
mask and exact timestamps belong to the common container.  Guarantees here concern
positions at original sample times, not motion between samples.
"""

from __future__ import annotations

import importlib
from importlib import metadata as importlib_metadata
import math
import numpy as np
from scipy.fft import dct, idct

METHODS = ("dct", "pca", "zfp", "zfp-delta")
DEFAULT_MAX_WORK_BYTES = 256 * 1024**2


def _budget(max_work_bytes):
    if not isinstance(max_work_bytes, (int, np.integer)) or max_work_bytes < 1:
        raise ValueError('max_work_bytes must be a positive integer')
    return int(max_work_bytes)


def _guard(required, limit, operation):
    if required > limit:
        raise MemoryError(
            f'{operation} estimated scratch/output workspace {required} bytes exceeds max_work_bytes={limit}; stream smaller track chunks or reduce block_size'
        )


def _runs(valid):
    padded = np.pad(np.asarray(valid, dtype=bool), ((0, 0), (1, 1)))
    changes = np.diff(padded.astype(np.int8), axis=1)
    tracks, starts = np.nonzero(changes == 1)
    end_tracks, ends = np.nonzero(changes == -1)
    if not np.array_equal(tracks, end_tracks):
        raise ValueError("Malformed validity runs")
    return tracks, starts, ends


def _checked_inputs(X, times, valid, epsilon):
    X = np.asarray(X)
    valid = np.asarray(valid, dtype=bool)
    times = np.asarray(times, dtype=np.float64)
    if X.ndim != 3 or X.shape[2] < 1 or X.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError("X must be a float32/float64 (tracks,times,dimensions) array")
    if valid.shape != X.shape[:2] or times.shape != (X.shape[1],):
        raise ValueError("Shape mismatch")
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("Times must be finite and strictly increasing")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if not np.all(np.isfinite(X[valid])):
        raise ValueError("Valid samples must be finite")
    return X, times, valid


def _ok(source, decoded, dtype, epsilon, valid=None):
    with np.errstate(over='ignore', invalid='ignore'):
        difference = np.asarray(decoded).astype(dtype).astype(np.float64) - np.asarray(
            source, dtype=np.float64
        )
        if valid is not None:
            difference = difference[valid]
        # hypot avoids overflow on large coordinates and small residuals.
        norm = np.hypot.reduce(difference, axis=-1)
    return bool(np.all(np.isfinite(norm)) and np.all(norm <= epsilon))


def _quantize(values, step):
    if not np.isfinite(step) or step <= 0:
        return None
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        scaled = np.rint(np.asarray(values, dtype=np.float64) / step)
    if not np.all(np.isfinite(scaled)) or np.any(np.abs(scaled) >= float(2**62)):
        return None
    return scaled.astype(np.int64)


def _common_details(X, method):
    return {"method": method, "shape": list(X.shape), "dtype": X.dtype.str, "version": 1}


def _dct_encode(
    X, times, valid, epsilon, max_prefix_trials=256, max_work_bytes=DEFAULT_MAX_WORK_BYTES
):
    """Prefix selection is exhaustive through 256, then powers of two plus full.

    DCT is in sample-index space.  Actual times remain in the common header and
    samples are recovered at those times; no uniform-time-motion claim is made.
    Each contiguous valid run is encoded separately, including its exact anchor.
    """
    M, T, D = X.shape
    max_work_bytes = _budget(max_work_bytes)
    persistent_estimate = X.size * 16 + valid.size * 32 + M * D * 16
    _guard(persistent_estimate, max_work_bytes, 'DCT accumulated payload')
    if not isinstance(max_prefix_trials, int) or not 1 <= max_prefix_trials <= 4096:
        raise ValueError('max_prefix_trials must be an integer in [1,4096]')
    tracks, starts, ends = _runs(valid)
    lengths = ends - starts
    count = len(tracks)
    anchors = X[tracks, starts].copy() if count else np.empty((0, D), dtype=X.dtype)
    endpoints = X[tracks, ends - 1].copy() if count else np.empty((0, D), dtype=X.dtype)
    prefixes = np.zeros(count, dtype=np.uint32)
    raw_mode = np.zeros(count, dtype=np.uint8)
    streams = [None] * count
    raw_streams = [None] * count
    quantization_factor = 1.6
    trials = 0
    for n_value in np.unique(lengths):
        n = int(n_value)
        group = np.flatnonzero(lengths == n)
        # Bound memory for very large matrices while retaining vectorized transforms.
        basis_bytes = n * n * 8 if n <= max_prefix_trials else 0
        per_track_bytes = n * D * 96 + n * 32 + 4096
        _guard(persistent_estimate + basis_bytes + per_track_bytes, max_work_bytes, 'DCT transform')
        group_size = max(
            1,
            min(
                1_000_000 // max(1, n * D),
                (max_work_bytes - persistent_estimate - basis_bytes) // per_track_bytes,
            ),
        )
        for offset in range(0, len(group), group_size):
            ids = group[offset : offset + group_size]
            samples = np.asarray(
                X[tracks[ids, None], starts[ids, None] + np.arange(n)], dtype=np.float64
            )
            anchor = np.asarray(anchors[ids], dtype=np.float64)
            endpoint = np.asarray(endpoints[ids], dtype=np.float64)
            if n == 1:
                fraction = np.zeros((len(ids), 1))
            else:
                local_times = times[starts[ids, None] + np.arange(n)]
                fraction = (local_times - local_times[:, :1]) / (
                    local_times[:, -1:] - local_times[:, :1]
                )
            with np.errstate(over='ignore', invalid='ignore'):
                base = (
                    anchor[:, None, :] * (1 - fraction[..., None])
                    + endpoint[:, None, :] * fraction[..., None]
                )
                relative = samples - base
            step = epsilon * quantization_factor / math.sqrt(D * n)
            coefficients = dct(relative, type=2, norm='ortho', axis=1)
            quantized = _quantize(coefficients, step)
            if quantized is None:
                for rid, sample in zip(ids, samples):
                    raw_mode[rid] = 1
                    raw_streams[rid] = sample.astype(X.dtype).ravel()
                continue
            if n <= max_prefix_trials:
                candidates = list(range(n + 1))
            else:
                candidates = sorted(
                    set([0, 1, n] + [2**k for k in range(1, n.bit_length()) if 2**k < n])
                )
            # Explicit matrix is the orthonormal inverse-DCT basis. Incremental
            # prefix evaluation avoids repeatedly transforming the same samples.
            basis = (
                idct(np.eye(n), type=2, norm='ortho', axis=0) if n <= max_prefix_trials else None
            )
            predicted = base.copy()
            unresolved = np.ones(len(ids), dtype=bool)
            chosen = np.full(len(ids), n, dtype=np.uint32)
            previous = 0
            for k in candidates:
                if k > previous:
                    if basis is not None:
                        predicted += np.einsum(
                            'tk,bkd->btd',
                            basis[:, previous:k],
                            quantized[:, previous:k].astype(np.float64) * step,
                            optimize=True,
                        )
                    else:
                        full = np.zeros_like(coefficients)
                        full[:, :k] = quantized[:, :k].astype(np.float64) * step
                        predicted = idct(full, type=2, norm='ortho', axis=1) + base
                previous = k
                with np.errstate(over='ignore', invalid='ignore'):
                    error = np.hypot.reduce(
                        predicted.astype(X.dtype).astype(np.float64) - samples, axis=2
                    ).max(axis=1)
                accepted = unresolved & np.isfinite(error) & (error <= epsilon)
                chosen[accepted] = k
                unresolved[accepted] = False
                trials += len(ids)
                if not np.any(unresolved):
                    break
            # Decoder uses a single IDCT, whose floating-point summation differs
            # from prefix accumulation. Validate precisely that decoded result.
            for local, rid in enumerate(ids):
                k = int(chosen[local])
                encoded = quantized[local, :k].copy()
                full = np.zeros((n, D), dtype=np.float64)
                full[:k] = encoded * step
                decoded = idct(full, type=2, norm='ortho', axis=0) + base[local]
                if unresolved[local] or not _ok(samples[local], decoded, X.dtype, epsilon):
                    # Full quantized coefficients are the bounded safe fallback;
                    # if arithmetic or final dtype still fails, preserve raw data.
                    k = n
                    encoded = quantized[local].copy()
                    decoded = (
                        idct(encoded.astype(np.float64) * step, type=2, norm='ortho', axis=0)
                        + base[local]
                    )
                if not _ok(samples[local], decoded, X.dtype, epsilon):
                    raw_mode[rid] = 1
                    raw_streams[rid] = samples[local].astype(X.dtype).ravel()
                else:
                    prefixes[rid] = k
                    streams[rid] = encoded.ravel() if k else None
    arrays = {
        'anchors': anchors,
        'endpoints': endpoints,
        'prefixes': prefixes,
        'raw_mode': raw_mode,
        'coefficients': np.concatenate([x for x in streams if x is not None])
        if any(x is not None for x in streams)
        else np.empty(0, dtype=np.int64),
        'raw_values': np.concatenate([x for x in raw_streams if x is not None])
        if any(x is not None for x in raw_streams)
        else np.empty(0, dtype=X.dtype),
    }
    details = _common_details(X, 'dct')
    details.update(
        {
            'epsilon': float(epsilon),
            'q_factor': quantization_factor,
            'prefix_trials_limit': int(max_prefix_trials),
            'prefix_trials': int(trials),
            'max_work_bytes': max_work_bytes,
            'raw_runs': int(raw_mode.sum()),
            'trend': 'time-linear-endpoints',
            'invalid_fill': 'separate-valid-runs',
        }
    )
    return arrays, details


def _dct_decode(arrays, details, times, valid):
    shape = tuple(map(int, details['shape']))
    if tuple(valid.shape) != shape[:2] or len(times) != shape[1]:
        raise ValueError('DCT decoder shape mismatch')
    M, T, D = shape
    tracks, starts, ends = _runs(valid)
    count = len(tracks)
    anchors = np.asarray(arrays['anchors'])
    endpoints = np.asarray(arrays['endpoints'])
    prefixes = np.asarray(arrays['prefixes'])
    modes = np.asarray(arrays['raw_mode'])
    coefficients = np.asarray(arrays['coefficients'])
    raw = np.asarray(arrays['raw_values'])
    if (
        anchors.shape != (count, D)
        or endpoints.shape != (count, D)
        or prefixes.shape != (count,)
        or modes.shape != (count,)
    ):
        raise ValueError('Malformed DCT run descriptors')
    if (
        np.any((modes != 0) & (modes != 1))
        or not np.all(np.isfinite(anchors))
        or not np.all(np.isfinite(endpoints))
    ):
        raise ValueError('Malformed DCT mode or anchor')
    output = np.full(shape, np.nan, dtype=np.float64)
    coefficient_offset = 0
    raw_offset = 0
    for rid, (track, start, end) in enumerate(zip(tracks, starts, ends)):
        n = int(end - start)
        k = int(prefixes[rid])
        if k < 0 or k > n:
            raise ValueError('DCT prefix exceeds valid run')
        if modes[rid]:
            size = n * D
            if raw_offset + size > raw.size or k != 0:
                raise ValueError('Malformed raw DCT run')
            output[track, start:end] = raw[raw_offset : raw_offset + size].reshape(n, D)
            raw_offset += size
        else:
            size = k * D
            if coefficient_offset + size > coefficients.size:
                raise ValueError('Truncated DCT coefficients')
            step = float(details['epsilon']) * float(details['q_factor']) / math.sqrt(D * n)
            full = np.zeros((n, D), dtype=np.float64)
            full[:k] = (
                coefficients[coefficient_offset : coefficient_offset + size].reshape(k, D) * step
            )
            coefficient_offset += size
            fraction = (
                np.zeros(n)
                if n == 1
                else (times[start:end] - times[start]) / (times[end - 1] - times[start])
            )
            base = (
                anchors[rid].astype(np.float64) * (1 - fraction[:, None])
                + endpoints[rid].astype(np.float64) * fraction[:, None]
            )
            output[track, start:end] = idct(full, type=2, norm='ortho', axis=0) + base
    if coefficient_offset != coefficients.size or raw_offset != raw.size:
        raise ValueError('Unexpected DCT payload tail')
    if not np.all(np.isfinite(output[valid])):
        raise ValueError('Nonfinite DCT reconstruction')
    return output


def _compressed_size(*arrays):
    # Selection uses the same frozen entropy level as the common container.
    # This is a payload proxy, not a claim of globally minimal final-file bytes.
    try:
        import zstandard

        compressor = zstandard.ZstdCompressor(level=3)
        return len(compressor.compress(b''.join(np.ascontiguousarray(x).tobytes() for x in arrays)))
    except ImportError:
        return sum(np.asarray(x).nbytes for x in arrays)


def _pca_encode(
    X, valid, epsilon, block_size=256, ranks=(0, 1, 2, 4, 8), max_work_bytes=DEFAULT_MAX_WORK_BYTES
):
    M, T, D = X.shape
    max_work_bytes = _budget(max_work_bytes)
    if not isinstance(block_size, int) or not 1 <= block_size <= 4096:
        raise ValueError('block_size must be an integer in [1,4096]')
    B, F = min(M, block_size), T * D
    minor = min(B, F)
    # Conservative LAPACK SVD workspace estimate plus accumulated output streams
    # and reconstructed residual candidates. Input storage belongs to the caller.
    persistent_estimate = X.size * 16 + valid.size * 4 + M * D * 16
    workspace_estimate = persistent_estimate + 48 * B * F + 16 * (B + F) * minor + 32 * minor**2
    _guard(workspace_estimate, max_work_bytes, 'PCA bounded SVD')
    if minor > 4096:
        raise MemoryError('PCA factor dimension exceeds hard cap 4096')
    ranks = tuple(sorted(set(int(r) for r in ranks)))
    if not ranks or ranks[0] < 0 or ranks[-1] > 254:
        raise ValueError('ranks must be nonnegative and <=254')
    anchors = np.zeros((M, D), dtype=X.dtype)
    for track in range(M):
        indices = np.flatnonzero(valid[track])
        if len(indices):
            anchors[track] = X[track, indices[0]]
    modes = []
    factor_parts = []
    residual_parts = []
    raw_parts = []
    step = float(epsilon) * 1.6 / math.sqrt(D)
    quantization_available = bool(np.isfinite(step) and step > 0)
    trials = 0
    selected_histogram = {}
    for start in range(0, M, block_size):
        end = min(M, start + block_size)
        B = end - start
        mask = valid[start:end]
        source = np.asarray(X[start:end], dtype=np.float64)
        with np.errstate(over='ignore', invalid='ignore'):
            centered = np.where(mask[..., None], source - anchors[start:end, None, :], 0).reshape(
                B, T * D
            )
        available = [r for r in ranks if r <= min(B, T * D)] if quantization_available else []
        best = None
        if np.all(np.isfinite(centered)):
            # One factorization serves all candidate ranks; its complete runtime
            # and all trial encodes belong to the reported encoding time.
            if any(r > 0 for r in available):
                try:
                    U, singular, V = np.linalg.svd(centered, full_matrices=False)
                except np.linalg.LinAlgError:
                    available = [r for r in available if r == 0]
            for rank in available:
                trials += 1
                if rank:
                    with np.errstate(over='ignore', invalid='ignore'):
                        left = (U[:, :rank] * singular[:rank]).astype(np.float32)
                        right = V[:rank].astype(np.float32)
                        predictor = np.asarray(left, dtype=np.float64) @ np.asarray(
                            right, dtype=np.float64
                        )
                    factors = np.concatenate((left.ravel(), right.ravel()))
                else:
                    predictor = np.zeros_like(centered)
                    factors = np.empty(0, dtype=np.float32)
                predictor = predictor.reshape(B, T, D) + np.asarray(
                    anchors[start:end, None, :], dtype=np.float64
                )
                residual = _quantize((source - predictor)[mask], step)
                if residual is None:
                    continue
                decoded = predictor.copy()
                decoded[mask] += residual.astype(np.float64) * step
                if not _ok(source, decoded, X.dtype, epsilon, mask):
                    continue
                cost = _compressed_size(factors, residual)
                candidate = (cost, rank, factors, residual.ravel())
                if best is None or candidate[:2] < best[:2]:
                    best = candidate
        raw = X[start:end][mask].ravel().copy()
        # Raw is an explicit competing payload, not hidden source metadata.
        raw_cost = _compressed_size(raw)
        if best is None or raw_cost < best[0]:
            modes.append(255)
            raw_parts.append(raw)
            key = 'raw'
        else:
            _, rank, factors, residual = best
            modes.append(rank)
            factor_parts.append(factors)
            residual_parts.append(residual)
            key = str(rank)
        selected_histogram[key] = selected_histogram.get(key, 0) + 1
    arrays = {
        'anchors': anchors,
        'ranks': np.asarray(modes, dtype=np.uint8),
        'factors': np.concatenate(factor_parts) if factor_parts else np.empty(0, dtype=np.float32),
        'residuals': np.concatenate(residual_parts)
        if residual_parts
        else np.empty(0, dtype=np.int64),
        'raw_values': np.concatenate(raw_parts) if raw_parts else np.empty(0, dtype=X.dtype),
    }
    details = _common_details(X, 'pca')
    details.update(
        {
            'block_size': int(block_size),
            'ranks_tried': list(ranks),
            'rank_trials': trials,
            'q': float(step) if quantization_available else 1.0,
            'selected_ranks': selected_histogram,
            'quantization_disabled': not quantization_available,
            'max_work_bytes': max_work_bytes,
            'invalid_fill': 'zero-centered-for-spatial-prediction',
            'selection': 'zstd3-payload-proxy-including-raw',
        }
    )
    return arrays, details


def _pca_decode(arrays, details, times, valid):
    shape = tuple(map(int, details['shape']))
    M, T, D = shape
    if tuple(valid.shape) != shape[:2] or len(times) != T:
        raise ValueError('PCA decoder shape mismatch')
    block_size = int(details['block_size'])
    if block_size < 1 or not np.isfinite(details['q']) or details['q'] <= 0:
        raise ValueError('Malformed PCA parameters')
    anchors = np.asarray(arrays['anchors'])
    ranks = np.asarray(arrays['ranks'])
    factors = np.asarray(arrays['factors'])
    residuals = np.asarray(arrays['residuals'])
    raw = np.asarray(arrays['raw_values'])
    if anchors.shape != (M, D) or len(ranks) != (M + block_size - 1) // block_size:
        raise ValueError('Malformed PCA block descriptors')
    output = np.full(shape, np.nan, dtype=np.float64)
    factor_offset = residual_offset = raw_offset = 0
    for block, start in enumerate(range(0, M, block_size)):
        end = min(M, start + block_size)
        B = end - start
        mask = valid[start:end]
        size = int(mask.sum()) * D
        rank = int(ranks[block])
        if rank == 255:
            if raw_offset + size > raw.size:
                raise ValueError('Truncated raw PCA block')
            output[start:end][mask] = raw[raw_offset : raw_offset + size].reshape(-1, D)
            raw_offset += size
            continue
        if rank > min(B, T * D):
            raise ValueError('PCA rank exceeds block dimensions')
        factor_size = rank * (B + T * D)
        if factor_offset + factor_size > factors.size or residual_offset + size > residuals.size:
            raise ValueError('Truncated PCA payload')
        block_factors = factors[factor_offset : factor_offset + factor_size]
        factor_offset += factor_size
        if rank:
            left = block_factors[: B * rank].reshape(B, rank).astype(np.float64)
            right = block_factors[B * rank :].reshape(rank, T * D).astype(np.float64)
            predictor = (left @ right).reshape(B, T, D)
        else:
            predictor = np.zeros((B, T, D), dtype=np.float64)
        predictor += np.asarray(anchors[start:end, None, :], dtype=np.float64)
        predictor[mask] += residuals[residual_offset : residual_offset + size].reshape(
            -1, D
        ) * float(details['q'])
        residual_offset += size
        output[start:end][mask] = predictor[mask]
    if (factor_offset, residual_offset, raw_offset) != (factors.size, residuals.size, raw.size):
        raise ValueError('Unexpected PCA payload tail')
    if not np.all(np.isfinite(output[valid])):
        raise ValueError('Nonfinite PCA reconstruction')
    return output


def _zfpy():
    try:
        return importlib.import_module('zfpy')
    except ImportError as exc:
        raise ImportError(
            'ZFP methods require optional zfpy; run python -m pip install zfpy or add its isolated installation to PYTHONPATH'
        ) from exc


def _zfp_version(zfpy):
    try:
        return importlib_metadata.version('zfpy')
    except importlib_metadata.PackageNotFoundError:
        return str(getattr(zfpy, '__version__', 'unknown'))


def _zfp_encode(X, valid, epsilon, delta=False, max_work_bytes=DEFAULT_MAX_WORK_BYTES):
    max_work_bytes = _budget(max_work_bytes)
    required = X.size * (80 if delta else 64) + valid.size * 4 + X.shape[0] * X.shape[2] * 16
    _guard(required, max_work_bytes, 'ZFP transform and audit')
    zfpy = _zfpy()
    M, T, D = X.shape
    anchors = np.zeros((M, D), dtype=X.dtype)
    if delta:
        for track in range(M):
            indices = np.flatnonzero(valid[track])
            if len(indices):
                anchors[track] = X[track, indices[0]]
    with np.errstate(over='ignore', invalid='ignore'):
        transformed = (
            np.where(valid[..., None], np.asarray(X, dtype=np.float64) - anchors[:, None, :], 0)
            if delta
            else np.where(valid[..., None], X, 0)
        )
    # Delta subtraction intentionally uses float64 to avoid an additional float32
    # rounding before ZFP. Its bytes and slower throughput are included honestly.
    transformed = np.ascontiguousarray(transformed)
    tolerance = epsilon * 0.8 / math.sqrt(D)
    encoded = None
    trials = 0
    if np.all(np.isfinite(transformed)):
        for attempt in range(3):
            trials += 1
            try:
                blob = zfpy.compress_numpy(transformed, tolerance=tolerance)
                restored = (
                    np.asarray(zfpy.decompress_numpy(blob), dtype=np.float64) + anchors[:, None, :]
                )
            except (ValueError, RuntimeError, OverflowError):
                break
            if _ok(X, restored, X.dtype, epsilon, valid):
                encoded = np.frombuffer(blob, dtype=np.uint8).copy()
                break
            tolerance *= 0.5
    method = 'zfp-delta' if delta else 'zfp'
    details = _common_details(X, method)
    details.update(
        {
            'zfp_tolerance': float(tolerance),
            'attempts': trials,
            'zfpy_version': _zfp_version(zfpy),
            'invalid_fill': 'zero-centered' if delta else 'zero',
            'raw': encoded is None,
            'max_work_bytes': max_work_bytes,
        }
    )
    if encoded is None:
        return {'raw_values': X[valid].ravel().copy()}, details
    arrays = {'payload': encoded}
    if delta:
        arrays['anchors'] = anchors
    return arrays, details


def _zfp_decode(arrays, details, times, valid):
    shape = tuple(map(int, details['shape']))
    if tuple(valid.shape) != shape[:2] or len(times) != shape[1]:
        raise ValueError('ZFP decoder shape mismatch')
    if details.get('raw'):
        output = np.full(shape, np.nan, dtype=np.float64)
        raw = np.asarray(arrays['raw_values'])
        if raw.size != int(valid.sum()) * shape[2]:
            raise ValueError('Malformed raw ZFP fallback')
        output[valid] = raw.reshape(-1, shape[2])
    else:
        payload = np.asarray(arrays['payload'])
        if payload.ndim != 1 or payload.dtype != np.uint8 or not payload.size:
            raise ValueError('Malformed ZFP payload')
        try:
            zfpy = _zfpy()
            encoded = payload.tobytes()
            header = zfpy.header(encoded)
            # The native decoder allocates from its own embedded dimensions.
            # Validate those before allowing any reconstruction allocation.
            embedded_shape = (int(header['nz']), int(header['ny']), int(header['nx']))
            expected_dtype = (
                np.dtype('float64')
                if details['method'] == 'zfp-delta'
                else np.dtype(details['dtype'])
            )
            if (
                int(header['nw']) != 0
                or embedded_shape != shape
                or np.dtype(header['type']) != expected_dtype
            ):
                raise ValueError('ZFP embedded dimensions or dtype differ from outer packet')
            output = np.asarray(zfpy.decompress_numpy(encoded), dtype=np.float64)
        except Exception as exc:
            raise ValueError('Invalid ZFP stream') from exc
        if output.shape != shape:
            raise ValueError('ZFP decoded shape mismatch')
        if details['method'] == 'zfp-delta':
            anchors = np.asarray(arrays['anchors'])
            if anchors.shape != (shape[0], shape[2]):
                raise ValueError('Malformed ZFP anchors')
            output += anchors[:, None, :]
        output[~valid] = np.nan
    if not np.all(np.isfinite(output[valid])):
        raise ValueError('Nonfinite ZFP reconstruction')
    return output


def encode(X, times, valid, epsilon, method='dct', **options):
    X, times, valid = _checked_inputs(X, times, valid, epsilon)
    if method == 'dct':
        return _dct_encode(X, times, valid, epsilon, **options)
    if method == 'pca':
        return _pca_encode(X, valid, epsilon, **options)
    if method in ('zfp', 'zfp-delta'):
        return _zfp_encode(X, valid, epsilon, delta=method == 'zfp-delta', **options)
    raise ValueError(f'Unknown transform method {method!r}')


def decode(arrays, details, times, valid):
    method = details.get('method')
    valid = np.asarray(valid, dtype=bool)
    if method == 'dct':
        return _dct_decode(arrays, details, times, valid)
    if method == 'pca':
        return _pca_decode(arrays, details, times, valid)
    if method in ('zfp', 'zfp-delta'):
        return _zfp_decode(arrays, details, times, valid)
    raise ValueError(f'Unknown transform method {method!r}')
