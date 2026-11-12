"""Bounded local rigid motion groups with decoder-referenced corrections.

This is a predictor search, not a global segmentation optimum.  Within each
small tile a fixed-pass descriptor clustering proposes at most four motion
groups.  One additional distance-invariant clique proposal checks at most8
original sample frames within the tile.  Translation and proper Kabsch models compete by
counted compressed component size, including seeds, labels and residuals.
Dense coefficients compete with temporally sparse shared parameter curves.
Decoded rotations are projected to SO(D) before correcting source positions;
the parameter tolerance is a search setting, not a position-error guarantee.

Every model is serialized and decoded before its residual is encoded.  Thus
rounded model coefficients and interpolated auxiliary reference positions do
not consume an assumed error allowance: the final source-dtype sample audit
is the certificate.  Visibility and original track order are never changed.
"""

from __future__ import annotations

import math
import numpy as np
from threadpoolctl import threadpool_limits

from trajectory_codec.native import hybrid_common as c, temporal
from trajectory_codec.native import ordering as track_order

METHODS = ('rigid-groups',)
_MODEL = 'local-rigid-groups'
_MAX_MODEL_TRIALS = 21  # seed + (four descriptor counts + invariant) * two modes * two storages


def _pair_workspace(tracks, dimensions):
    # One bounded pair-distance scratch, min/max/count and compatibility.  No
    # pair-by-frame array is formed; this is at most4MiB for a256-track tile.
    return tracks * tracks * (8 * dimensions + 40)


def _blob(arrays, name):
    value = np.asarray(arrays.get(name))
    if value.dtype != np.uint8 or value.ndim != 1:
        raise ValueError('Invalid rigid group component: ' + name)
    return value


def _checked(X, times, valid, epsilon, threads, max_work_bytes, block_size):
    X = np.asarray(X)
    valid = np.asarray(valid)
    times = np.asarray(times, np.float64)
    required = c.guard(X.shape, max_work_bytes, multiplier=208)
    if type(threads) is not int or not 1 <= threads <= 8:
        raise ValueError('Rigid groups requires 1 to 8 threads')
    if type(block_size) is not int or not 1 <= block_size <= 256:
        raise ValueError('Rigid groups requires 1 to 256 tracks per tile')
    if (
        required
        + ((len(X) + block_size - 1) // block_size) * 32768
        + _pair_workspace(min(len(X), block_size), X.shape[2])
        > max_work_bytes
    ):
        raise MemoryError('Rigid group packet headers/copies exceed workspace budget')
    if (
        X.dtype not in (np.dtype('float32'), np.dtype('float64'))
        or valid.dtype != bool
        or valid.shape != X.shape[:2]
        or times.shape != (X.shape[1],)
        or not np.all(np.isfinite(times))
        or np.any(times[1:] <= times[:-1])
        or not math.isfinite(float(epsilon))
        or epsilon <= 0
    ):
        raise ValueError('Invalid rigid group input')
    if X.shape[1] > 4096:
        raise ValueError('Rigid groups accepts at most 4096 frames per packet')
    for first in range(0, len(X), block_size):
        if not np.all(
            np.isfinite(X[first : first + block_size][valid[first : first + block_size]])
        ):
            raise ValueError('Visible rigid group positions must be finite')
    return X, times, valid


def _filled_positions(X, times, valid):
    """Finite auxiliary data only; decoded visibility remains the input mask."""
    filled = np.zeros(X.shape, np.float64)
    # Normalize interpolation values before arithmetic, including extreme finite
    # coordinates.  Use normalized timestamps to avoid overflowing time spans.
    tscale = max(float(np.max(np.abs(times))), 1.0)
    t = times / tscale
    for row in range(len(X)):
        ids = np.flatnonzero(valid[row])
        if not len(ids):
            continue
        for axis in range(X.shape[2]):
            values = X[row, ids, axis].astype(np.float64)
            scale = max(float(np.max(np.abs(values))), 1.0)
            filled[row, :, axis] = np.interp(t, t[ids], values / scale) * scale
    return filled


def _descriptors(filled, reference):
    """O(B T D) auxiliary data and O(B K) distances, never global N by N."""
    sample = np.unique(np.linspace(0, filled.shape[1] - 1, min(5, filled.shape[1]), dtype=int))
    scale = np.maximum(np.max(np.abs(filled), axis=(0, 1)), 1.0)
    normalized = filled / scale
    seed = normalized[:, reference]
    motion = normalized[:, sample] - seed[:, None]
    features = np.column_stack((seed, motion.reshape(len(filled), -1)))
    features -= features.mean(axis=0)
    # Normalize each descriptor coordinate, without an unbounded distance matrix.
    features /= np.maximum(np.max(np.abs(features), axis=0), 1e-12)
    features[:, : filled.shape[2]] *= 0.25
    return features


def _groups(features, nonempty, count):
    rows = np.flatnonzero(nonempty)
    labels = np.zeros(len(features), np.uint8)
    if count == 1 or len(rows) < 2:
        return labels, 1
    values = features[rows]
    count = min(count, len(rows))
    centroid = values.mean(axis=0)
    first = int(np.argmax(np.sum((values - centroid) ** 2, axis=1)))
    centers = [values[first].copy()]
    nearest = np.sum((values - centers[0]) ** 2, axis=1)
    for _ in range(1, count):
        farthest = int(np.argmax(nearest))
        if nearest[farthest] <= 1e-24:
            break
        centers.append(values[farthest].copy())
        nearest = np.minimum(nearest, np.sum((values - centers[-1]) ** 2, axis=1))
    centers = np.asarray(centers)
    assignment = np.zeros(len(values), np.int64)
    for _ in range(6):
        distance = np.sum((values[:, None] - centers[None]) ** 2, axis=2)
        new = np.argmin(distance, axis=1)
        for group in range(len(centers)):
            members = values[new == group]
            if len(members):
                centers[group] = members.mean(axis=0)
        if np.array_equal(new, assignment):
            assignment = new
            break
        assignment = new
    _, assignment = np.unique(assignment, return_inverse=True)
    labels[rows] = assignment.astype(np.uint8)
    return labels, int(assignment.max(initial=0)) + 1


def _partition_key(labels):
    """Group renaming is not a different partition proposal."""
    mapping = {}
    canonical = np.empty_like(labels)
    for index, label in enumerate(labels):
        canonical[index] = mapping.setdefault(int(label), len(mapping))
    return canonical.tobytes()


def _distance_groups(X, valid, epsilon, features):
    """One deterministic rigid-distance clique proposal inside a small tile.

    Pair distances are invariant to a common proper rigid transform.  Testing
    at at most8 original sample frames proposes groups; it does not establish
    full-time rigidity or an error certificate.  Corrections audit every sample.
    """
    B, T, D = X.shape
    if B > 256:
        raise ValueError('Invariant grouping requires at most256 tracks')
    nonempty = valid.any(axis=1)
    if T < 3 or np.count_nonzero(nonempty) < max(D, 2):
        return None
    probes = np.unique(np.linspace(0, T - 1, min(T, 8), dtype=int))
    required = max(2, (2 * len(probes) + 2) // 3)
    scale = max(float(np.max(np.abs(X[valid]))), 1.0)
    # Normalize BEFORE subtracting extreme coordinates.  Float32 source
    # rounding is already part of epsilon; only float64 arithmetic roundoff is
    # added here explicitly.  The ratio clamp also handles enormous epsilon.
    roundoff = 64 * np.finfo(np.float64).eps
    tolerance = 4 * min(float(epsilon) / scale, 2 * math.sqrt(D)) + roundoff
    low = np.full((B, B), np.inf)
    high = np.full((B, B), -np.inf)
    counts = np.zeros((B, B), np.uint8)
    for frame in probes:
        ids = np.flatnonzero(valid[:, frame])
        if not len(ids):
            continue
        points = X[ids, frame].astype(np.float64) / scale
        distance = np.hypot.reduce(points[:, None] - points[None], axis=2)
        ij = np.ix_(ids, ids)
        low[ij] = np.minimum(low[ij], distance)
        high[ij] = np.maximum(high[ij], distance)
        counts[ij] += 1
    enough = counts >= required
    spread = np.full((B, B), np.inf)
    np.subtract(high, low, out=spread, where=enough)
    compatible = enough & (spread <= tolerance)
    np.fill_diagonal(compatible, False)
    available = nonempty.copy()
    labels = np.full(B, -1, np.int16)
    sizes = []
    for group in range(4):
        degree = np.count_nonzero(compatible & available[None], axis=1)
        degree[~available] = -1
        seed = int(np.argmax(degree))
        if degree[seed] < max(D, 2) - 1:
            break
        members = [seed]
        candidates = available & compatible[seed]
        candidates[seed] = False
        # Every extension intersects all selected neighborhoods, yielding a
        # clique rather than a transitive connected-component assumption.
        for _ in range(B - 1):
            ids = np.flatnonzero(candidates)
            if not len(ids):
                break
            local_degree = np.count_nonzero(compatible[ids] & candidates[None], axis=1)
            chosen = int(ids[np.argmax(local_degree)])
            members.append(chosen)
            candidates &= compatible[chosen]
            candidates[chosen] = False
        if len(members) < max(D, 2):
            break
        labels[members] = group
        available[members] = False
        sizes.append(len(members))
        if not np.any(available):
            break
    if len(sizes) < 2:
        return None
    # Rare unmatched tracks are still represented, with ordinary audited
    # residuals.  Attaching them is not a claim that they belong to a clique.
    unmatched = np.flatnonzero(labels < 0)
    centers = np.asarray([features[labels == group].mean(axis=0) for group in range(len(sizes))])
    if len(unmatched):
        distance = np.sum((features[unmatched, None] - centers[None]) ** 2, axis=2)
        labels[unmatched] = np.argmin(distance, axis=1)
    return (
        labels.astype(np.uint8),
        len(sizes),
        dict(
            probes=probes.tolist(),
            required_common_probes=required,
            coordinate_scale=scale,
            epsilon_multiplier=4.0,
            relative_tolerance=tolerance,
            float64_roundoff_allowance=roundoff,
            clique_sizes=sizes,
            unmatched_tracks=int(np.count_nonzero(available)),
            method='bounded-distance-cliques',
        ),
    )


def _fit_motion(X, valid, seed, labels, count, rotation):
    T, D = X.shape[1:]
    matrices = np.broadcast_to(np.eye(D), (count, T, D, D)).copy()
    translations = np.zeros((count, T, D), np.float64)
    for group in range(count):
        members = np.flatnonzero(labels == group)
        for frame in range(T):
            ids = members[valid[members, frame]]
            if not len(ids):
                continue
            a, b = seed[ids], X[ids, frame].astype(np.float64)
            magnitude = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1.0)
            a, b = a / magnitude, b / magnitude
            ac, bc = a.mean(axis=0), b.mean(axis=0)
            R = np.eye(D)
            if rotation and len(ids) >= D:
                try:
                    U, _, Vt = np.linalg.svd((a - ac).T @ (b - bc), full_matrices=False)
                except np.linalg.LinAlgError:
                    return None
                R = Vt.T @ U.T
                if np.linalg.det(R) < 0:
                    Vt[-1] *= -1
                    R = Vt.T @ U.T
            with np.errstate(over='ignore', invalid='ignore'):
                translations[group, frame] = (bc - R @ ac) * magnitude
            matrices[group, frame] = R
    if not np.all(np.isfinite(translations)):
        return None
    # Coefficient rounding is intentional; the residual sees these exact values.
    with np.errstate(over='ignore', invalid='ignore'):
        packed_translation = translations.astype(np.float32)
    if not np.all(np.isfinite(packed_translation)):
        packed_translation = translations
    arrays = {'translation': packed_translation}
    if rotation:
        arrays['rotation'] = matrices.astype(np.float32)
    return arrays


def _parameter_guard(shape, count, width, max_work_bytes):
    # Source/predictor copies coexist with the small temporal parameter codec.
    # The latter has up to12 coordinates, even though positions have only2/3.
    required = math.prod(shape) * 64 + count * shape[1] * (width * 256 + 128) + (4 << 20)
    if required > max_work_bytes:
        raise MemoryError('Rigid temporal parameters exceed workspace budget')


def _temporal_model(
    motion, seed, labels, count, shape, times, epsilon, mode, threads, max_work_bytes, model_factor
):
    width = shape[2] if mode == 'translation' else shape[2] ** 2 + shape[2]
    try:
        _parameter_guard(shape, count, width, max_work_bytes)
    except MemoryError:
        return None
    parameter_epsilon = float(epsilon) * model_factor
    if not math.isfinite(parameter_epsilon) or parameter_epsilon <= 0:
        return None
    radii = np.ones(count, np.float64)
    if mode == 'rigid':
        for group in range(count):
            norms = np.hypot.reduce(seed[labels == group], axis=1)
            radii[group] = max(float(np.max(norms, initial=0.0)), float(epsilon))
        if not np.all(np.isfinite(radii)) or np.any(radii <= 0):
            return None
        with np.errstate(over='ignore', invalid='ignore'):
            rotations = motion['rotation'].astype(np.float64) * radii[:, None, None, None]
        curves = np.concatenate(
            (rotations.reshape(count, shape[1], -1), motion['translation'].astype(np.float64)),
            axis=2,
        )
    else:
        curves = motion['translation'].astype(np.float64)
    if not np.all(np.isfinite(curves)):
        return None
    try:
        pa, pd = temporal.encode(
            curves,
            times,
            np.ones((count, shape[1]), bool),
            parameter_epsilon,
            method='greedy-mixed',
            threads=threads,
            max_work_bytes=max_work_bytes,
            quantization_ratio=1.0,
            max_span=64,
        )
    except (ValueError, MemoryError, OverflowError, FloatingPointError):
        return None
    return dict(
        parameter_blob=np.frombuffer(c.serialize_component(pa, pd), np.uint8), model_radii=radii
    ), dict(
        model_storage='temporal',
        parameter_width=width,
        parameter_epsilon=parameter_epsilon,
        model_factor=model_factor,
        rotation_projection='proper-svd' if mode == 'rigid' else 'none',
    )


def _decoded_motion(arrays, details, times, shape, count, max_work_bytes):
    mode = details['mode']
    D = shape[2]
    storage = details.get('model_storage', 'dense')
    if storage == 'dense':
        return np.asarray(arrays.get('translation')), np.asarray(arrays.get('rotation'))
    if storage != 'temporal':
        raise ValueError('Unknown rigid model storage')
    width = D if mode == 'translation' else D**2 + D
    radius = np.asarray(arrays.get('model_radii'))
    factor, error = details.get('model_factor'), details.get('parameter_epsilon')
    if (
        details.get('parameter_width') != width
        or type(details.get('parameter_width')) is not int
        or not isinstance(factor, (int, float))
        or isinstance(factor, bool)
        or not 0 < factor <= 1
        or not isinstance(error, (int, float))
        or isinstance(error, bool)
        or not math.isfinite(float(error))
        or error <= 0
        or radius.shape != (count,)
        or radius.dtype != np.dtype('float64')
        or not np.all(np.isfinite(radius))
        or np.any(radius <= 0)
        or details.get('rotation_projection') != ('proper-svd' if mode == 'rigid' else 'none')
    ):
        raise ValueError('Invalid compressed rigid parameter metadata')
    _parameter_guard(shape, count, width, max_work_bytes)
    pa, pd = c.deserialize_component(_blob(arrays, 'parameter_blob'), max_work_bytes)
    if pd.get('shape') != [count, shape[1], width]:
        raise ValueError('Compressed rigid parameter dimensions differ')
    if pd.get('format') == 'polynomial-runs':
        q = pd.get('q')
        if (
            not isinstance(q, (int, float))
            or isinstance(q, bool)
            or not math.isfinite(float(q))
            or q <= 0
        ):
            raise ValueError('Invalid compressed rigid parameter quantization')
    curves = temporal.decode(
        pa, pd, times, np.ones((count, shape[1]), bool), threads=1, max_work_bytes=max_work_bytes
    )
    if not np.all(np.isfinite(curves)):
        raise ValueError('Nonfinite compressed rigid parameters')
    if mode == 'translation':
        return curves, None
    translation = curves[:, :, -D:]
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        R = curves[:, :, : D * D].reshape(count, shape[1], D, D) / radius[:, None, None, None]
    if not np.all(np.isfinite(R)) or np.any(np.abs(R) > 2.0):
        raise ValueError('Decoded rotation parameters exceed normalized range')
    # Projection is part of the decoder, BEFORE residual construction.  The
    # parameter epsilon is a search heuristic, never a position-error theorem.
    with threadpool_limits(limits=1):
        try:
            U, _, Vt = np.linalg.svd(R, full_matrices=False)
        except np.linalg.LinAlgError as exc:
            raise ValueError('Could not project compressed rigid rotation') from exc
        projected = U @ Vt
        reflected = np.linalg.det(projected) < 0
        U[reflected, :, -1] *= -1
        R = U @ Vt
    return translation, R


def _model_predict(arrays, details, times, valid, max_work_bytes):
    shape = details.get('shape')
    if (
        details.get('v') != 1
        or details.get('model') != _MODEL
        or not isinstance(shape, list)
        or len(shape) != 3
        or any(type(n) is not int or n < 1 for n in shape)
        or shape[2] not in (2, 3)
    ):
        raise ValueError('Invalid rigid group model dimensions')
    if valid.shape != tuple(shape[:2]):
        raise ValueError('Rigid group visibility dimensions differ')
    sa, sd = c.deserialize_component(_blob(arrays, 'seed_blob'), max_work_bytes)
    if sd.get('shape') != [shape[0], shape[2]]:
        raise ValueError('Rigid reference seed dimensions differ')
    seed = c.decode_seeds(sa, sd)
    mode = details.get('mode')
    if mode == 'seed':
        return np.broadcast_to(seed[:, None], tuple(shape)).copy()
    if mode not in ('translation', 'rigid'):
        raise ValueError('Invalid rigid group model mode')
    count = details.get('groups')
    labels = np.asarray(arrays.get('labels'))
    if (
        type(count) is not int
        or not 1 <= count <= 4
        or labels.dtype != np.uint8
        or labels.shape != (shape[0],)
        or np.any(labels >= count)
    ):
        raise ValueError('Invalid rigid group assignments')
    translation, R = _decoded_motion(arrays, details, times, shape, count, max_work_bytes)
    if (
        translation.shape != (count, shape[1], shape[2])
        or translation.dtype not in (np.dtype('float32'), np.dtype('float64'))
        or not np.all(np.isfinite(translation))
    ):
        raise ValueError('Invalid rigid group translations')
    if mode == 'rigid':
        if (
            R.shape != (count, shape[1], shape[2], shape[2])
            or R.dtype not in (np.dtype('float32'), np.dtype('float64'))
            or not np.all(np.isfinite(R))
        ):
            raise ValueError('Invalid rigid group rotations')
        with threadpool_limits(limits=1):
            product = np.matmul(R.swapaxes(-1, -2).astype(np.float64), R.astype(np.float64))
            determinants = np.linalg.det(R.astype(np.float64))
        if np.max(np.abs(product - np.eye(shape[2])), initial=0) > 2e-5 or np.any(
            np.abs(determinants - 1.0) > 2e-5
        ):
            raise ValueError('Rigid matrices must be proper rotations')
        with np.errstate(over='ignore', invalid='ignore'):
            predictor = np.einsum('mtab,mb->mta', R[labels].astype(np.float64), seed, optimize=True)
            predictor += translation[labels].astype(np.float64)
    else:
        with np.errstate(over='ignore', invalid='ignore'):
            predictor = seed[:, None] + translation[labels].astype(np.float64)
    if not np.all(np.isfinite(predictor[valid])):
        raise ValueError('Rigid group predictor overflow')
    return predictor


def _audit(X, predictor, valid, epsilon):
    errors = c._cast_errors(X, predictor, valid)
    return bool(np.all(np.isfinite(errors)) and np.all(errors <= epsilon))


def _candidate(X, times, valid, epsilon, arrays, details, threads, budget, residual_methods):
    # Explicit packet round trip ensures the predictor is what the decoder sees.
    a, d = c.deserialize_component(c.serialize_component(arrays, details), budget)
    try:
        predictor = _model_predict(a, d, times, valid, budget)
    except (ValueError, FloatingPointError, OverflowError):
        return None
    ra, rd = c.encode_residual(
        X,
        predictor,
        times,
        valid,
        epsilon,
        threads=threads,
        max_work_bytes=budget,
        methods=residual_methods,
    )
    decoded = c.decode_residual(
        ra, rd, predictor, times, valid, threads=threads, max_work_bytes=budget
    )
    if not _audit(X, decoded, valid, epsilon):
        return None
    a['residual_blob'] = np.frombuffer(c.serialize_component(ra, rd), np.uint8)
    d.update(
        active_tracks=rd['active_tracks'], zero_tracks=rd['zero_tracks'], residual_mode=rd['mode']
    )
    return a, d


def encode(
    X,
    times,
    valid,
    epsilon,
    method='rigid-groups',
    *,
    threads=1,
    max_work_bytes=256 << 20,
    block_size=128,
    group_counts=(1, 2, 4),
    modes=('translation', 'rigid'),
    seed_quantization_ratio=1.0,
    residual_methods=('delta', 'grouped-sparse'),
    order=None,
    ordering='motion',
    model_storage='auto',
    model_factor=0.1,
    **options,
):
    if options:
        raise TypeError('Unknown rigid group options: ' + ','.join(sorted(options)))
    if method not in METHODS:
        raise ValueError('Unknown rigid group method')
    X, times, valid = _checked(X, times, valid, epsilon, threads, max_work_bytes, block_size)
    group_counts = tuple(dict.fromkeys(group_counts))
    modes = tuple(dict.fromkeys(modes))
    if (
        not group_counts
        or len(group_counts) > 4
        or any(type(k) is not int or not 1 <= k <= 4 for k in group_counts)
    ):
        raise ValueError('Rigid group counts must contain one to four values in [1,4]')
    if not modes or len(modes) > 2 or any(mode not in ('translation', 'rigid') for mode in modes):
        raise ValueError('Rigid group modes must be translation and/or rigid')
    if ordering not in ('morton', 'motion', 'plas'):
        raise ValueError('Rigid group ordering must be morton, motion or plas')
    if model_storage not in ('auto', 'dense', 'temporal'):
        raise ValueError('Rigid model storage must be auto, dense or temporal')
    if (
        not isinstance(model_factor, (int, float))
        or isinstance(model_factor, bool)
        or not math.isfinite(float(model_factor))
        or not 0 < model_factor <= 1
    ):
        raise ValueError('Rigid parameter error factor must be in (0,1]')
    if order is None:
        order, order_stats = track_order.order(
            X, times, valid, mode=ordering, tile_size=block_size, max_work_bytes=max_work_bytes
        )
    else:
        order = np.asarray(order)
        if (
            order.dtype.kind not in 'iu'
            or order.shape != (len(X),)
            or not np.array_equal(np.sort(order), np.arange(len(X)))
        ):
            raise ValueError('Rigid group order must be a track permutation')
        order_stats = dict(mode='external', tracks=len(X), kept_tracks=len(X), dropped_tracks=0)
    storage_trials = 2 if model_storage == 'auto' else 1
    trial_cap = min(_MAX_MODEL_TRIALS, 1 + (len(group_counts) + 1) * len(modes) * storage_trials)
    blocks = []
    histogram = {}
    storage_histogram = {}
    grouping_histogram = {}
    active = zero = trials = 0
    with threadpool_limits(limits=1):
        for first in range(0, len(X), block_size):
            ids = order[first : first + block_size]
            source, mask = X[ids], valid[ids]
            filled = _filled_positions(source, times, mask)
            reference = int(np.argmax(mask.sum(axis=0)))
            reference_positions = filled[:, reference].astype(X.dtype)
            sa, sd, seed = c.encode_seeds(
                reference_positions[:, None],
                np.ones((len(ids), 1), bool),
                epsilon,
                seed_quantization_ratio,
            )
            seed_blob = np.frombuffer(c.serialize_component(sa, sd), np.uint8)
            base = dict(v=1, model=_MODEL, shape=list(source.shape), reference_frame=reference)
            arrays = dict(seed_blob=seed_blob)
            candidate = _candidate(
                source,
                times,
                mask,
                epsilon,
                arrays,
                dict(base, mode='seed', model_storage='dense', grouping='seed'),
                threads,
                max_work_bytes,
                residual_methods,
            )
            if candidate is None:
                raise ValueError('Could not construct audited rigid seed fallback')
            a, d = candidate
            best = (c.score(a, d), a, d)
            trials += 1
            block_trials = 1
            features = _descriptors(filled, reference)
            proposals = []
            for requested_count in group_counts:
                labels, count = _groups(features, mask.any(axis=1), requested_count)
                proposals.append(
                    (labels, count, 'descriptor', dict(requested_groups=requested_count))
                )
            invariant = _distance_groups(source, mask, float(epsilon), features)
            if invariant is not None:
                labels, count, record = invariant
                proposals.append((labels, count, 'distance-invariant', record))
            seen = set()
            for labels, count, grouping, group_details in proposals:
                label_key = _partition_key(labels)
                if label_key in seen:
                    continue
                seen.add(label_key)
                for mode in modes:
                    if block_trials >= trial_cap:
                        break
                    motion = _fit_motion(source, mask, seed, labels, count, mode == 'rigid')
                    if motion is None:
                        continue
                    storage_candidates = []
                    if model_storage in ('auto', 'dense'):
                        storage_candidates.append((motion, dict(model_storage='dense')))
                    if model_storage in ('auto', 'temporal'):
                        compressed = _temporal_model(
                            motion,
                            seed,
                            labels,
                            count,
                            source.shape,
                            times,
                            epsilon,
                            mode,
                            threads,
                            max_work_bytes,
                            float(model_factor),
                        )
                        if compressed is not None:
                            storage_candidates.append(compressed)
                    for stored_arrays, storage_details in storage_candidates:
                        if block_trials >= trial_cap:
                            break
                        block_trials += 1
                        model_arrays = dict(seed_blob=seed_blob, labels=labels, **stored_arrays)
                        model_details = dict(
                            base,
                            mode=mode,
                            groups=count,
                            grouping=grouping,
                            grouping_details=group_details,
                            **storage_details,
                        )
                        candidate = _candidate(
                            source,
                            times,
                            mask,
                            epsilon,
                            model_arrays,
                            model_details,
                            threads,
                            max_work_bytes,
                            residual_methods,
                        )
                        if candidate is None:
                            continue
                        a, d = candidate
                        cost = c.score(a, d)
                        trials += 1
                        if cost < best[0]:
                            best = (cost, a, d)
            _, a, d = best
            blocks.append(c.serialize_component(a, d))
            key = d['mode'] + '-' + str(d.get('groups', 0))
            histogram[key] = histogram.get(key, 0) + 1
            storage_key = d.get('model_storage', 'dense')
            storage_histogram[storage_key] = storage_histogram.get(storage_key, 0) + 1
            grouping_key = d.get('grouping', 'seed')
            grouping_histogram[grouping_key] = grouping_histogram.get(grouping_key, 0) + 1
            active += d['active_tracks']
            zero += d['zero_tracks']
    return c.pack_blocks(
        blocks,
        order,
        X.shape,
        method,
        block_size=block_size,
        stats=dict(
            selected=histogram,
            trials=trials,
            active_tracks=active,
            zero_tracks=zero,
            ordering=order_stats,
            selected_storage=storage_histogram,
            selected_grouping=grouping_histogram,
            max_model_trials_per_block=trial_cap,
        ),
    )


def decode(arrays, details, times, valid, *, threads=1, max_work_bytes=256 << 20):
    if details.get('method') not in METHODS:
        raise ValueError('Unknown rigid group stream')
    shape = details.get('shape')
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or any(type(n) is not int or n < 1 for n in shape)
        or shape[2] not in (2, 3)
        or shape[1] > 4096
    ):
        raise ValueError('Invalid rigid group packet dimensions')
    required = c.guard(shape, max_work_bytes, multiplier=208)
    block_size = details.get('block_size')
    if type(block_size) is not int or not 1 <= block_size <= 256:
        raise ValueError('Invalid rigid group block size')
    if (
        required
        + ((shape[0] + block_size - 1) // block_size) * 32768
        + _pair_workspace(min(shape[0], block_size), shape[2])
        > max_work_bytes
    ):
        raise MemoryError('Rigid group packet headers/copies exceed workspace budget')
    times = np.asarray(times, np.float64)
    valid = np.asarray(valid)
    if (
        type(threads) is not int
        or not 1 <= threads <= 8
        or valid.dtype != bool
        or valid.shape != tuple(shape[:2])
        or times.shape != (shape[1],)
        or not np.all(np.isfinite(times))
        or np.any(times[1:] <= times[:-1])
    ):
        raise ValueError('Invalid rigid group decode input')
    order, blocks = c.unpack_blocks(arrays, details, max_work_bytes)
    result = np.full(tuple(shape), np.nan, np.float64)
    with threadpool_limits(limits=1):
        for index, blob in enumerate(blocks):
            first = index * block_size
            ids = order[first : first + block_size]
            mask = valid[ids]
            a, d = c.deserialize_component(blob, max_work_bytes)
            if d.get('shape') != [len(ids), shape[1], shape[2]]:
                raise ValueError('Rigid group tile dimensions differ')
            predictor = _model_predict(a, d, times, mask, max_work_bytes)
            ra, rd = c.deserialize_component(_blob(a, 'residual_blob'), max_work_bytes)
            if rd.get('shape') != d['shape']:
                raise ValueError('Rigid group residual dimensions differ')
            result[ids] = c.decode_residual(
                ra, rd, predictor, times, mask, threads=threads, max_work_bytes=max_work_bytes
            )
    return result
