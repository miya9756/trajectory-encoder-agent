"""Visibility-preserving spatial compositions around the unchanged MDZ core.

Morton ordering and a serialized predictor (the lossless lattice model, or an
exact integer linear base or fitted rig) apply separately inside equal
contiguous observed intervals. A row can have several intervals,
with a different LOCAL permutation in each. The one existing observed-reference
residual transport retains the exact original clock, mask, IDs and labels. No
missing value is imputed and no mesh topology is invented. Final source-float32
Euclidean acceptance is mandatory; a residual error bound alone is insufficient.

V2 chooses the existing batch10 author profile for the entire field if any
authored interval has11..18frames; otherwise it uses full batches. This avoids
the pinned full-profile adaptive probe's invalid short-input range without a
vendor patch. V1 diagnostic witnesses retain their source-free decoder.

MDZ: Zhao et al., ICDE 2022, DOI 10.1109/ICDE53745.2022.00007. The author
predictor/quantizer/coder is unchanged. Group-local order/model compositions and
complete framing are this project's existing first-party mechanisms.
"""

from __future__ import annotations

import math
import time

from trajectory_codec.author import reference_observed as base
from trajectory_codec.author import reference_mdz as mdz
from trajectory_common.reference_transport import hexadecimal, row_permutation
from trajectory_common.mdz_policy import FULL_PROFILE, SAFE_PROFILE, LOGICAL_SAFE_PROFILE
from trajectory_codec.field import Field
from trajectory_common.budget import DEFAULT_WORK_BYTES

KIND = 'observed-mdz-spatial-reference-v2'
# Every exact integer base: linear ranks, rigs, and rigs under the linear base.
BASES = (
    ('basis64', 'rig64-basis64', 'basis16', 'basis32')
    + ('rig16', 'rig32', 'rig64', 'rig128')
    + ('rig16-basis64', 'rig32-basis64', 'rig128-basis64')
)
PROFILES = ('morton', 'lattice', 'morton-lattice') + BASES + tuple('morton-' + b for b in BASES)
AUTHOR_COMMIT = mdz.AUTHOR_COMMIT
ADAPTIVE_POLICY = 'fieldwide-safe-adaptive-mdz-v1'

MAX_ARCHIVE_BYTES = 64 << 20
MAX_MODELS_BYTES = 8 << 20
MAX_MODEL_RAW_BYTES = 16 << 20
MAX_ORDER_BYTES = 1 << 20
RESERVE_RULE = 'float32-formation-plus-output-spacing-v1'
ORDER_DIRECTION = 'interval-local-stored-row-to-original-route-index'


def _parts(profile):
    """Whether interval rows are reordered, and the predictor under the correction."""
    ordered = profile.startswith('morton')
    model = profile[7:] if profile.startswith('morton-') else None if ordered else profile
    return ordered, model


def _model_codec(model):
    from trajectory_codec.native import integer_basis, layered_base, motion_model

    if model == 'lattice':
        return motion_model
    return integer_basis if model in integer_basis.PROFILES else layered_base


def _held(arrays):
    """Bytes of a decoded model: arrays, possibly one level of named parts."""
    if isinstance(arrays, dict):
        return sum(_held(value) for value in arrays.values())
    return int(getattr(arrays, 'nbytes', 0))


def _options(profile, work, wall, storage=None):
    if not isinstance(profile, str) or profile not in PROFILES:
        raise ValueError('Expected a frozen observed MDZ spatial profile')
    base._runtime.work(work)
    effective_wall = _wall(wall)
    if storage is not None and (
        not isinstance(storage, str) or storage not in ('legacy', 'auto-bitplanes')
    ):
        raise ValueError('Unknown lossless lattice model storage policy')
    return effective_wall


def _wall(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError('Observed MDZ spatial wall_seconds must be finite and positive')
    # A facade may pass its larger whole-action allowance. Never enlarge the
    # spatial codec's own88-second candidate cap to match that outer deadline.
    return min(float(value), 88.0)


def _reserve(shape, packet_bytes=0, model_raw=0, source_live=0):
    # Original/input-output copies, group-local float64 predictions/sums and
    # reversible model-layout scratch coexist with the base transport. The
    # caller's retained incumbent is reserved by its own enclosing selector.
    n, t, _ = base._runtime.shape(list(shape))
    return (
        n * t * 48
        + model_raw * 16
        + packet_bytes * 3
        + source_live
        + base.MAX_ROUTES * 8
        + (8 << 20)
    )


def _guard(shape, work, packet_bytes=0, model_raw=0, source_live=0):
    if model_raw > MAX_MODEL_RAW_BYTES:
        raise MemoryError('Observed MDZ total decoded model extent exceeds cap')
    reserve = _reserve(shape, packet_bytes, model_raw, source_live)
    nested = work - reserve
    if nested < 1 << 20:
        raise MemoryError('Observed MDZ wrapper exhausts nested workspace')
    base._workspace(shape, 0, nested)
    return nested


def _residual_epsilon(epsilon, reserve, modeled):
    if not modeled:
        if reserve != 0.0:
            raise ValueError('An ordering-only archive cannot reserve model error')
        return epsilon
    value = min(epsilon * 0.999, math.nextafter(epsilon - reserve, 0.0))
    if not math.isfinite(value) or value <= 0:
        raise ValueError('Float32 predictor/correction formation exhausts error budget')
    return value


def _formation_reserve(X, predictor, residual, epsilon):
    """Conservative margin; final fresh source-cast audit remains authoritative.

    The decoded residual may differ by up to epsilon. Therefore its uncast
    predictor sum is near SOURCE +/-epsilon +/-formation, not merely near the
    original source's current float32 binade. Reserve a full ULP at an upward
    rounded bound across that neighborhood, plus float64 arithmetic slack.
    """
    import numpy as np
    from trajectory_codec.native import hybrid_common

    valid = np.ones(X.shape[:2], bool)
    with np.errstate(over='ignore', invalid='ignore'):
        summed = predictor + residual.astype(np.float64)
        delta = np.hypot.reduce(X.astype(np.float64) - summed, axis=2)
    cast_errors = hybrid_common._cast_errors(X, summed, valid)
    if not np.all(np.isfinite(delta)) or not np.all(np.isfinite(cast_errors)):
        raise ValueError('Nonfinite float32 model/correction formation')
    formation = float(np.max(delta, initial=0.0))
    peak_source = float(np.max(np.abs(X.astype(np.float64)), initial=0.0))
    bound = math.nextafter(peak_source + epsilon + formation, math.inf)
    with np.errstate(over='ignore', invalid='ignore'):
        upper = np.nextafter(np.float32(bound), np.float32(np.inf))
        spacing = float(np.spacing(upper))
    arithmetic = (
        8
        * np.finfo(np.float64).eps
        * math.sqrt(3)
        * (
            peak_source
            + epsilon
            + float(np.max(np.abs(predictor), initial=0.0))
            + float(np.max(np.abs(residual.astype(np.float64)), initial=0.0))
        )
    )
    reserve = math.nextafter(formation + math.sqrt(3) * spacing + arithmetic, math.inf)
    if not math.isfinite(reserve) or reserve >= epsilon:
        raise ValueError('Float32 predictor/correction formation exhausts error budget')
    return reserve


def _metadata(shape, profile, epsilon, residual_epsilon, reserve, digest, inner_profile):
    return dict(
        schema=1,
        kind=KIND,
        shape=list(shape),
        dtype='<f4',
        profile=profile,
        epsilon=epsilon,
        residual_epsilon=residual_epsilon,
        formation_reserve=reserve,
        reserve_rule=RESERVE_RULE,
        author_commit=AUTHOR_COMMIT,
        binary_sha256=digest,
        full_coverage=True,
        external_decoder_required=True,
        transport='group-local-spatial+observed-reference-v2',
        permutation_direction=ORDER_DIRECTION,
        small_group_fallback=base.EXACT_FALLBACK,
        adaptive_policy=ADAPTIVE_POLICY,
        inner_profile=inner_profile,
    )


def _inner_packet(
    residual,
    clock,
    mask,
    ids,
    labels,
    groups,
    routes,
    epsilon,
    binary,
    digest,
    work,
    budget,
    inner_profile,
    identity_storage='legacy',
):
    """Assemble the EXISTING observed transport using its unchanged helpers.

    The same Budget instance is passed to every author command and final decode;
    there is no public nested encoder that can reset CPU accounting.
    """
    import numpy as np
    from trajectory_codec import container

    side = dict(times=clock, valid=mask, track_ids=ids, routes=routes)
    if labels is not None:
        side['organ_labels'] = labels
    identity = base.observed_identity.pack(side, storage=identity_storage)
    if len(identity) > base.MAX_IDENTITY_BYTES:
        raise MemoryError('Exact observed identity side information exceeds cap')
    arrays = dict(identity=np.frombuffer(identity, np.uint8))
    stream_bytes = raw_samples = 0
    module = base._method('mdz', inner_profile)
    base._guard_mdz_profile('mdz', inner_profile, groups)
    for index, group in enumerate(groups):
        budget.remaining()
        rows = routes[group['route_start'] : group['route_start'] + group['rows']]
        part = np.ascontiguousarray(residual[rows, group['start'] : group['stop']], dtype='<f4')
        if group['storage'] == 'raw':
            arrays[f'g{index:04d}_raw'] = part
            group['parameters'] = {}
            raw_samples += group['rows'] * (group['stop'] - group['start'])
        else:
            streams, parameters = base._native_group(
                part,
                'mdz',
                inner_profile,
                epsilon,
                module,
                binary,
                budget,
                base.MAX_STREAM_BYTES - stream_bytes,
            )
            group['parameters'] = parameters
            for axis, payload in enumerate(streams):
                arrays[f'g{index:04d}_s{axis}'] = np.frombuffer(payload, np.uint8)
                stream_bytes += len(payload)
        base._workspace(residual.shape, sum(a.nbytes for a in arrays.values()), work)
    metadata = dict(
        schema=1,
        kind='observed-author-reference',
        dtype='<f4',
        shape=list(residual.shape),
        full_coverage=True,
        transport='equal-contiguous-visibility-runs-v1',
        method='mdz',
        profile=inner_profile,
        epsilon=epsilon,
        author_commit=AUTHOR_COMMIT,
        binary_sha256=digest,
        external_decoder_required=True,
        groups=groups,
        small_group_fallback=base.EXACT_FALLBACK,
    )
    blob = container.pack(arrays, metadata, compression='none')
    if len(blob) > MAX_ARCHIVE_BYTES:
        raise MemoryError('Observed MDZ inner packet exceeds complete archive cap')
    return blob, dict(
        author_stream_bytes=stream_bytes,
        exact_fallback_observations=raw_samples,
        exact_fallback_coordinate_bytes=raw_samples * 12,
        identity_packet_bytes=len(identity),
    )


def _permutation(value, rows):
    return row_permutation(value, rows, 'Malformed interval-local row permutation')


def _unpack(blob, work, *, source_live=0):
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.native import motion_model

    info, descriptors, compression = base._layout(blob, MAX_ARCHIVE_BYTES, base.MAX_GROUPS + 2)
    meta = info['metadata']
    # The requested spatial operation is unused on an all-exact field. Preserve
    # the direct witness bytes, and accept only that narrow base-format fallback.
    if isinstance(meta, dict) and meta.get('kind') == 'observed-author-reference':
        prepared = base._unpack(blob, work)
        if (
            meta.get('method') != 'mdz'
            or meta.get('profile') != FULL_PROFILE
            or any(g['storage'] != 'raw' for g in meta['groups'])
        ):
            raise ValueError('Only all-exact direct packets are spatial fallbacks')
        return dict(direct=True, prepared=prepared, metadata=meta)
    if not isinstance(meta, dict) or type(meta.get('schema')) is not int or meta.get('schema') != 1:
        raise ValueError('Malformed observed MDZ spatial archive identity')
    shape = base._runtime.shape(meta.get('shape'))
    profile, epsilon, reserve = (
        meta.get('profile'),
        meta.get('epsilon'),
        meta.get('formation_reserve'),
    )
    if (
        profile not in PROFILES
        or compression != 'none'
        or isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not math.isfinite(epsilon)
        or epsilon <= 0
        or isinstance(reserve, bool)
        or not isinstance(reserve, (int, float))
        or not math.isfinite(reserve)
        or not 0 <= reserve < epsilon
        or not hexadecimal(meta.get('binary_sha256'), 64)
    ):
        raise ValueError('Unsupported observed MDZ spatial method/quality identity')
    ordered, model = _parts(profile)
    residual_epsilon = _residual_epsilon(epsilon, reserve, model is not None)
    inner_profile = meta.get('inner_profile')
    if inner_profile not in (FULL_PROFILE, SAFE_PROFILE):
        raise ValueError('Unsupported observed MDZ physical inner profile')
    expected_metadata = _metadata(
        shape, profile, epsilon, residual_epsilon, reserve, meta['binary_sha256'], inner_profile
    )
    if meta != expected_metadata:
        raise ValueError('Changed observed MDZ spatial profile/quality identity')
    if info['uncompressed_payload_bytes'] != info['payload_bytes']:
        raise ValueError('Observed MDZ outer payload must be uncompressed')
    if 'inner' not in descriptors:
        raise ValueError('Missing observed MDZ residual field')
    for name, (dims, dtype, extent) in descriptors.items():
        cap = (
            MAX_ARCHIVE_BYTES
            if name == 'inner'
            else MAX_ORDER_BYTES
            if name == 'orders'
            else motion_model.MAX_MODEL_BYTES
        )
        if len(dims) != 1 or dtype != np.uint8 or not 0 < extent <= cap:
            raise ValueError('Malformed observed MDZ bounded byte component')
    nested = _guard(shape, work, len(blob), source_live=source_live)
    arrays, _ = container.unpack(blob, max_bytes=info['payload_bytes'])
    inner = arrays['inner'].tobytes()
    prepared = base._unpack(inner, nested)
    _, im, identity, _ = prepared
    if (
        im['method'] != 'mdz'
        or im['profile'] != inner_profile
        or im['shape'] != list(shape)
        or im['epsilon'] != residual_epsilon
        or im['author_commit'] != AUTHOR_COMMIT
        or im['binary_sha256'] != meta['binary_sha256']
    ):
        raise ValueError('Observed MDZ residual identity differs from wrapper')
    if inner_profile != base.safe_mdz_profile(identity['valid']):
        raise ValueError('Observed MDZ inner profile differs from canonical safe field policy')
    eligible = [(i, g) for i, g in enumerate(im['groups']) if g['storage'] == 'author']
    if not eligible:
        raise ValueError('All-exact fields must retain the direct packet witness')
    expected = {'inner'}
    order = None
    if ordered:
        expected.add('orders')
        if 'orders' not in arrays:
            raise ValueError('Missing interval-local ordering component')
        packed = arrays['orders'].tobytes()
        oi, od, _ = base._layout(packed, MAX_ORDER_BYTES, 1)
        count = len(identity['routes'])
        if oi['metadata'] != dict(
            schema=1, kind='observed-mdz-interval-orders', direction=ORDER_DIRECTION
        ) or od != {'permutation': ((count,), np.dtype('<i4'), count * 4)}:
            raise ValueError('Malformed interval-local ordering extent')
        order = container.unpack(packed, max_bytes=count * 4)[0]['permutation']
        for g in im['groups']:
            start = g['route_start']
            part = _permutation(order[start : start + g['rows']], g['rows'])
            if g['storage'] == 'raw' and not np.array_equal(part, np.arange(g['rows'])):
                raise ValueError('Exact fallback rows cannot be reordered')
    models = {}
    model_bytes = raw_model = held = 0
    if model is not None:
        codec = _model_codec(model)
        for index, g in eligible:
            name = f'g{index:04d}_model'
            expected.add(name)
            if name not in arrays:
                raise ValueError('Missing interval-local model')
            payload = arrays[name].tobytes()
            model_bytes += len(payload)
            group_shape = (g['rows'], g['stop'] - g['start'], 3)
            if model == 'lattice':
                raw_model += motion_model._raw_bound(group_shape, 'lattice')
            if model_bytes > MAX_MODELS_BYTES:
                raise MemoryError('Observed MDZ complete model bytes exceed cap')
            # Decoded integer bases stay alive until their interval is formed.
            nested = _guard(shape, work, len(blob), raw_model, source_live + held)
            models[index] = codec.decode_model(payload, group_shape, model, nested)
            if model != 'lattice':
                held += _held(models[index][0])
    if set(arrays) != expected:
        raise ValueError('Unexpected observed MDZ spatial components')
    nested = _guard(shape, work, len(blob), raw_model, source_live + held)
    # Recheck base live framing against the remaining budget including models.
    base._workspace(shape, container.packet_info(inner)['uncompressed_payload_bytes'], nested)
    return dict(
        direct=False,
        prepared=prepared,
        metadata=meta,
        inner=inner,
        models=models,
        order=order,
        nested=nested,
    )


def _decode(blob, binary, digest, work, budget, *, source_live=0, prepared=None):
    import numpy as np

    state = _unpack(blob, work, source_live=source_live) if prepared is None else prepared
    meta = state['metadata']
    if meta['binary_sha256'] != digest:
        raise ValueError('Observed MDZ spatial decoder binary differs from archived identity')
    if state['direct']:
        return base._decode(blob, binary, digest, None, work, budget, prepared=state['prepared'])
    correction = base._decode(
        state['inner'], binary, digest, None, state['nested'], budget, prepared=state['prepared']
    )
    positions = correction.positions
    identity = state['prepared'][2]
    for index, group in enumerate(state['prepared'][1]['groups']):
        budget.remaining()
        if group['storage'] == 'raw':
            continue
        start, stop = group['start'], group['stop']
        rows = identity['routes'][group['route_start'] : group['route_start'] + group['rows']]
        part = positions[rows, start:stop]
        if index in state['models']:
            arrays, features = state['models'][index]
            predictor = _model_codec(_parts(meta['profile'])[1]).predict(arrays, features)
            with np.errstate(over='ignore', invalid='ignore'):
                part = (predictor + part.astype(np.float64)).astype(np.float32)
            del predictor
        if not np.all(np.isfinite(part)):
            raise ValueError('Observed MDZ model/correction reconstructed nonfinite samples')
        if state['order'] is None:
            positions[rows, start:stop] = part
        else:
            order = state['order'][group['route_start'] : group['route_start'] + group['rows']]
            positions[rows[order], start:stop] = part
    if base._runtime.binary(binary)[1] != digest:
        raise ValueError('Observed MDZ decoder binary changed during reconstruction')
    budget.remaining()
    return Field(
        positions,
        correction.times,
        correction.valid,
        track_ids=correction.track_ids,
        labels=correction.labels,
        metadata=meta,
    )


def decode_archive(blob, *, binary, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=88):
    """Restore original identities/visibility from the archive and pinned MDZ only."""
    # Decode does not need the requested encoder profile; archived identity is
    # validated before any external command, through the fixed format route.
    effective_wall = _wall(wall_seconds)
    work = base._runtime.work(max_work_bytes)
    budget = base._runtime.budget(effective_wall)
    prepared = _unpack(blob, work)
    binary, digest = base._runtime.binary(binary)
    return _decode(blob, binary, digest, work, budget, prepared=prepared)


def encode_candidate(
    X,
    times,
    valid,
    epsilon,
    *,
    binary,
    profile,
    track_ids=None,
    organ_labels=None,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
    model_storage='auto-bitplanes',
    identity_storage='legacy',
):
    """Encode a finite spatial composition, freshly decode and audit the source."""
    import numpy as np
    from trajectory_codec import api, container
    from trajectory_codec.native import motion_model, ordering

    effective_wall = _options(profile, max_work_bytes, wall_seconds, model_storage)
    ordered, model = _parts(profile)
    budget = base._runtime.budget(effective_wall)
    work = base._runtime.work(max_work_bytes)
    clock, mask, ids, labels = base._inputs(X, times, valid, epsilon, track_ids, organ_labels, work)
    groups, routes = base._groups(mask)
    epsilon = float(epsilon)
    inner_profile = base.safe_mdz_profile(mask)
    eligible = any(g['storage'] == 'author' for g in groups)
    _guard(X.shape, work, source_live=X.nbytes)
    binary, digest = base._runtime.binary(binary)
    began = time.monotonic()
    models = {}
    model_bytes = raw_model = 0
    reserve = 0.0
    residual = np.full(X.shape, np.nan, np.float32)
    permutation = np.empty(len(routes), dtype='<i4') if eligible and ordered else None
    for index, group in enumerate(groups):
        budget.remaining()
        offset = group['route_start']
        rows = routes[offset : offset + group['rows']]
        start, stop = group['start'], group['stop']
        part = np.ascontiguousarray(X[rows, start:stop], dtype='<f4')
        if group['storage'] == 'raw':
            residual[rows, start:stop] = part
            if permutation is not None:
                permutation[offset : offset + group['rows']] = np.arange(group['rows'])
            continue
        if permutation is not None:
            order, _ = ordering.order(
                part,
                clock[start:stop],
                np.ones(part.shape[:2], bool),
                mode='morton',
                max_work_bytes=work,
            )
            order = _permutation(order, group['rows'])
            permutation[offset : offset + group['rows']] = order
            part = np.ascontiguousarray(part[order])
        if model is not None:
            codec = _model_codec(model)
            if model == 'lattice':
                raw_model += motion_model._raw_bound(part.shape, 'lattice')
            _guard(X.shape, work, model_bytes, raw_model, X.nbytes)
            model_work = work - X.nbytes - residual.nbytes - model_bytes * 4 - (8 << 20)
            if model == 'lattice':
                payload = codec.fit_model(
                    part, 'lattice', max_work_bytes=model_work, storage=model_storage
                )
            else:
                # An exact integer base: its precision follows the tolerance.
                payload = codec.fit_model(part, model, epsilon, max_work_bytes=model_work)
            model_bytes += len(payload)
            if model_bytes > MAX_MODELS_BYTES:
                raise MemoryError('Observed MDZ complete model bytes exceed cap')
            models[f'g{index:04d}_model'] = np.frombuffer(payload, np.uint8)
            arrays, features = codec.decode_model(payload, part.shape, model, model_work)
            predictor = codec.predict(arrays, features)
            with np.errstate(over='ignore', invalid='ignore'):
                correction = (part.astype(np.float64) - predictor).astype(np.float32)
            if not np.all(np.isfinite(correction)):
                raise ValueError('Nonfinite observed MDZ float32 corrections')
            reserve = max(reserve, _formation_reserve(part, predictor, correction, epsilon))
            residual[rows, start:stop] = correction
            del arrays, features, predictor, correction
        else:
            residual[rows, start:stop] = part
    residual_epsilon = _residual_epsilon(epsilon, reserve, eligible and model is not None)
    order_blob = None
    if permutation is not None:
        order_blob = container.pack(
            dict(permutation=permutation),
            dict(schema=1, kind='observed-mdz-interval-orders', direction=ORDER_DIRECTION),
            compression='zstd',
        )
        if len(order_blob) > MAX_ORDER_BYTES:
            raise MemoryError('Observed MDZ ordering packet exceeds cap')
    nested = _guard(
        X.shape, work, model_bytes + (len(order_blob) if order_blob else 0), raw_model, X.nbytes
    )
    inner, counts = _inner_packet(
        residual,
        clock,
        mask,
        ids,
        labels,
        groups,
        routes,
        residual_epsilon,
        binary,
        digest,
        nested,
        budget,
        inner_profile,
        identity_storage,
    )
    del residual
    if not eligible:
        blob = inner
    else:
        arrays = dict(inner=np.frombuffer(inner, np.uint8), **models)
        if order_blob is not None:
            arrays['orders'] = np.frombuffer(order_blob, np.uint8)
        blob = container.pack(
            arrays,
            _metadata(X.shape, profile, epsilon, residual_epsilon, reserve, digest, inner_profile),
            compression='none',
        )
    if len(blob) > MAX_ARCHIVE_BYTES:
        raise MemoryError('Complete observed MDZ spatial archive exceeds64MiB')
    if base._runtime.binary(binary)[1] != digest:
        raise ValueError('Observed MDZ binary changed during encoding')
    encode_seconds = time.monotonic() - began
    began = time.monotonic()
    restored = _decode(blob, binary, digest, work, budget, source_live=X.nbytes)
    decode_seconds = time.monotonic() - began
    began = time.monotonic()
    if (
        restored.positions.shape != X.shape
        or restored.positions.dtype != X.dtype
        or restored.times.dtype != clock.dtype
        or restored.times.tobytes() != clock.tobytes()
        or not np.array_equal(restored.valid, mask)
        or restored.track_ids.dtype != ids.dtype
        or restored.track_ids.tobytes() != ids.tobytes()
        or (labels is None) != (restored.labels is None)
        or labels is not None
        and (restored.labels.dtype != labels.dtype or restored.labels.tobytes() != labels.tobytes())
        or not np.all(np.isnan(restored.positions[~mask]))
    ):
        raise ValueError('Observed MDZ changed original clock/visibility/row identity')
    quality = api.audit(X, restored.positions, mask, epsilon)
    if not quality['passed']:
        raise ValueError('Observed MDZ fresh original-source float32 Euclidean audit failed')
    budget.remaining()
    return blob, dict(
        method='Observed MDZ spatial composition',
        profile=profile,
        requested_profile=profile,
        effective_profile=profile if eligible else 'direct-exact-observed',
        fallback_reason=None if eligible else 'no-author-sized-contiguous-visibility-groups',
        requested_inner_profile=LOGICAL_SAFE_PROFILE,
        effective_inner_profile=inner_profile,
        adaptive_policy=ADAPTIVE_POLICY,
        **counts,
        complete_bytes=len(blob),
        inner_packet_bytes=len(inner),
        model_bytes=model_bytes,
        order_packet_bytes=len(order_blob) if order_blob else 0,
        outer_framing_bytes=len(blob)
        - len(inner)
        - model_bytes
        - (len(order_blob) if order_blob else 0),
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        visible_samples=int(mask.sum()),
        raw_coordinate_bytes=int(X.nbytes),
        full_coverage=True,
        track_coverage=1.0,
        sample_coverage=1.0,
        audit_passed=True,
        epsilon=epsilon,
        residual_epsilon=residual_epsilon,
        formation_reserve=reserve,
        max_error=quality['max_error'],
        rms_error=quality['rms_error'],
        p99_error=quality['p99_error'],
        encode_seconds=encode_seconds,
        decode_seconds=decode_seconds,
        audit_seconds=time.monotonic() - began,
        model_storage_requested=model_storage,
        visibility_groups=len(groups),
        row_routes=len(routes),
        author_commit=AUTHOR_COMMIT,
        binary_sha256=digest,
        author_core_unchanged=True,
        author_command_count=len(budget.commands),
        author_child_limits_verified=all(x['known'] for x in budget.child_limits),
        total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu,
        byte_scope='Complete interval models/permutations, observed residual packet, exact clocks/masks/IDs/labels/routing and all framing',
        error_scope='Every original observed float32 XYZ sample after decoded prediction plus correction and source cast; hidden samples NaN',
        prediction_context='Independent original contiguous-visibility groups; group-local stored-to-original route permutations; no imputation or topology',
        resource_limits=dict(
            max_work_bytes=work,
            child_address_space_bytes=768 << 20,
            max_groups=base.MAX_GROUPS,
            max_routes=base.MAX_ROUTES,
            max_model_bytes=MAX_MODELS_BYTES,
            max_model_raw_bytes=MAX_MODEL_RAW_BYTES,
            max_archive_bytes=MAX_ARCHIVE_BYTES,
            candidate_cpu_seconds=90,
            candidate_wall_seconds=effective_wall,
            requested_wall_seconds=wall_seconds,
        ),
    )
