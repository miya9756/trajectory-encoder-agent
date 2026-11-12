"""First-party decoded lattice prediction + authored SPERR corrections.

SPERR's wavelet/SPECK/error-repair engine is unchanged. The shared motion
predictor and optional original-position Morton order are first-party additions.
Every complete archive is replayed and audited at the original float32 samples.
"""

from __future__ import annotations
import json, math, time
from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime
from trajectory_codec import reference_sperr as sperr
from trajectory_codec import motion_model

AUTHOR_COMMIT = sperr.AUTHOR_COMMIT
PROFILES = ('lattice',)
ORDERINGS = ('none', 'morton')
KIND = 'sperr-shared-model-reference'
DEFAULT_WORK_BYTES = 256 << 20
MAX_ARCHIVE_BYTES = 40 << 20
RESIDUAL_FRACTION = 0.999
RESIDUAL_PROFILE = 'planes-tn'
_runtime = ReferenceRuntime(ReferencePolicy('SPERR shared motion'))


def _work(value):
    value = _runtime.work(value)
    if value > DEFAULT_WORK_BYTES:
        raise ValueError('SPERR model workspace is capped at256 MiB')
    return value


def _guard(shape, work, faces=0, packet_bytes=0):
    n, t, _ = _runtime.shape(list(shape))
    need = (
        motion_model.workspace_bound(list(shape))
        + faces * t * 16
        + n * 64
        + (16 << 20)
        + packet_bytes * 4
    )
    if need > work:
        raise MemoryError('SPERR model/order/packet/audit workspace exceeds budget')
    return need


def _metadata(shape, epsilon, digest, ordering_profile):
    return dict(
        schema=1,
        kind=KIND,
        shape=list(shape),
        dtype='<f4',
        profile='lattice',
        full_coverage=True,
        epsilon=epsilon,
        author_commit=AUTHOR_COMMIT,
        binary_sha256=digest,
        residual_profile=RESIDUAL_PROFILE,
        residual_fraction=RESIDUAL_FRACTION,
        residual_epsilon=epsilon * RESIDUAL_FRACTION,
        ordering_profile=ordering_profile,
        permutation_direction='stored-row-to-original-vertex',
        external_decoder_required=True,
    )


def _permutation(a, n):
    import numpy as np

    if (
        not isinstance(a, np.ndarray)
        or a.dtype != np.dtype('<i4')
        or a.shape != (n,)
        or not np.array_equal(np.sort(a), np.arange(n))
    ):
        raise ValueError('SPERR model permutation must preserve every original vertex')
    return a


def _unpack(blob, work):
    import numpy as np
    from trajectory_codec import container, mesh_archive

    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_ARCHIVE_BYTES:
        raise ValueError('Expected a bounded SPERR model archive')
    info, desc = mesh_archive._layout(blob)
    m = info['metadata']
    _, size, _ = container.PREFIX.unpack_from(blob)
    header = json.loads(blob[container.PREFIX.size : container.PREFIX.size + size])
    if (
        header.get('compression') != 'none'
        or not isinstance(m, dict)
        or type(m.get('schema')) is not int
        or m.get('ordering_profile') not in ORDERINGS
        or m.get('full_coverage') is not True
        or m.get('external_decoder_required') is not True
    ):
        raise ValueError('Malformed SPERR model framing/settings')
    shape = _runtime.shape(m.get('shape'))
    eps = m.get('epsilon')
    digest = m.get('binary_sha256')
    if (
        type(eps) not in (int, float)
        or not math.isfinite(eps)
        or eps <= 0
        or eps * RESIDUAL_FRACTION <= 0
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in '0123456789abcdef' for c in digest)
        or m != _metadata(shape, eps, digest, m['ordering_profile'])
    ):
        raise ValueError('Malformed SPERR model identity/quality')
    names = {'model', 'residual'} | ({'order'} if m['ordering_profile'] == 'morton' else set())
    if set(desc) != names:
        raise ValueError('SPERR model nested array names differ')
    if 'order' in names and desc['order'] != ((shape[0],), np.dtype('<i4'), shape[0] * 4):
        raise ValueError('Malformed SPERR permutation descriptor')
    for name, cap in (('model', motion_model.MAX_MODEL_BYTES), ('residual', 34 << 20)):
        dims, dtype, length = desc[name]
        if len(dims) != 1 or dtype != np.uint8 or not 0 < length <= cap:
            raise ValueError('Malformed SPERR nested byte descriptor')
    if info['uncompressed_payload_bytes'] != info['payload_bytes']:
        raise ValueError('SPERR model outer payload must be uncompressed')
    _guard(shape, work, packet_bytes=len(blob))
    a, _ = container.unpack(blob, max_bytes=info['payload_bytes'])
    model = a['model'].tobytes()
    inner = a['residual'].tobytes()
    inner_info, _ = mesh_archive._layout(inner)
    im = inner_info['metadata']
    if (
        not isinstance(im, dict)
        or im.get('kind') != 'sperr-mesh-reference'
        or im.get('shape') != list(shape)
        or im.get('profile') != RESIDUAL_PROFILE
        or im.get('epsilon') != m['residual_epsilon']
        or im.get('author_commit') != AUTHOR_COMMIT
        or im.get('binary_sha256') != digest
    ):
        raise ValueError('SPERR correction identity differs from model wrapper')
    arrays, features = motion_model.decode_model(model, shape, 'lattice', work)
    order = _permutation(a['order'], shape[0]) if 'order' in a else None
    return m, inner, arrays, features, order


def _decode(blob, binary, digest, work, budget, source_live_bytes=0):
    import numpy as np
    from trajectory_codec.mesh_archive import MeshRecord

    m, inner, arrays, features, order = _unpack(blob, work)
    if m['binary_sha256'] != digest:
        raise ValueError('SPERR model decoder differs from archived binary')
    remaining = (
        work - len(blob) * 3 - motion_model.MAX_MODEL_BYTES * 4 - source_live_bytes - (4 << 20)
    )
    if remaining < 1 << 20:
        raise MemoryError('SPERR nested decoder workspace exhausted')
    correction = sperr.decode_archive(
        inner, binary=binary, max_work_bytes=remaining, wall_seconds=budget.remaining()[0]
    )
    shape = tuple(m['shape'])
    if correction.positions.shape != shape or correction.positions.dtype != np.float32:
        raise ValueError('SPERR correction changed source shape/dtype')
    _guard(shape, work, len(correction.triangles), len(blob))
    if order is not None:
        residual = np.empty_like(correction.positions)
        residual[order] = correction.positions
        faces = np.ascontiguousarray(order[correction.triangles], dtype='<u4')
    else:
        residual = correction.positions
        faces = correction.triangles
    predictor = motion_model.predict(arrays, features)
    result = np.empty(shape, np.float32)
    with np.errstate(over='ignore', invalid='ignore'):
        for first in range(0, shape[0], 128):
            result[first : first + 128] = (
                predictor[first : first + 128] + residual[first : first + 128].astype(np.float64)
            ).astype(np.float32)
    if not np.all(np.isfinite(result)):
        raise ValueError('Decoded SPERR model plus correction is nonfinite')
    if _runtime.binary(binary)[1] != digest:
        raise ValueError('SPERR binary changed during model decode')
    budget.remaining()
    return MeshRecord(result, correction.times, faces, m)


def decode_archive(blob, *, binary, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=88):
    from trajectory_codec import container, mesh_topology_envelope as topology_transport

    metadata = container.packet_info(blob)['metadata']
    if isinstance(metadata, dict) and metadata.get('kind') == topology_transport.KIND:
        return topology_transport.decode_archive(
            blob,
            binary=binary,
            max_work_bytes=max_work_bytes,
            wall_seconds=wall_seconds,
            allowed_inner_kinds=('sperr-shared-model-reference',),
        )
    budget = _runtime.budget(wall_seconds)
    binary, digest = _runtime.binary(binary)
    return _decode(blob, binary, digest, _work(max_work_bytes), budget)


def _encode_payload(
    X,
    times,
    triangles,
    epsilon,
    *,
    binary,
    profile='lattice',
    ordering_profile='none',
    author_commit=AUTHOR_COMMIT,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
):
    import numpy as np
    from trajectory_codec import api, container, mesh_metrics, ordering

    budget = _runtime.budget(wall_seconds)
    work = _work(max_work_bytes)
    clock, faces, _ = _runtime.inputs(X, times, triangles, epsilon, work)
    if (
        profile not in PROFILES
        or ordering_profile not in ORDERINGS
        or author_commit != AUTHOR_COMMIT
    ):
        raise ValueError('Expected a declared SPERR model/order and pinned author')
    epsilon = float(epsilon)
    residual_eps = epsilon * RESIDUAL_FRACTION
    if not math.isfinite(residual_eps) or residual_eps <= 0:
        raise ValueError('SPERR residual epsilon is unrepresentable')
    _guard(X.shape, work, len(faces))
    binary, digest = _runtime.binary(binary)
    started = time.monotonic()
    model = motion_model.fit_model(X, profile, max_work_bytes=work)
    arrays, features = motion_model.decode_model(model, X.shape, profile, work)
    predictor = motion_model.predict(arrays, features)
    residual = np.empty(X.shape, np.float32)
    with np.errstate(over='ignore', invalid='ignore'):
        for first in range(0, len(X), 128):
            residual[first : first + 128] = (
                X[first : first + 128].astype(np.float64) - predictor[first : first + 128]
            ).astype(np.float32)
    if not np.all(np.isfinite(residual)):
        raise ValueError('SPERR model correction is nonfinite')
    del predictor, arrays, features
    model_seconds = time.monotonic() - started
    order = None
    inner_faces = faces
    if ordering_profile == 'morton':
        order, _ = ordering.order(
            X, clock, np.ones(X.shape[:2], bool), mode='morton', max_work_bytes=work
        )
        order = _permutation(np.ascontiguousarray(order, dtype='<i4'), len(X))
        inverse = np.empty(len(X), np.int32)
        inverse[order] = np.arange(len(X), dtype=np.int32)
        residual = np.ascontiguousarray(residual[order])
        inner_faces = np.ascontiguousarray(inverse[faces], dtype='<u4')
    inner_budget = work - X.nbytes - len(model) * 4 - (8 << 20)
    if inner_budget < 1 << 20:
        raise MemoryError('SPERR model nested encoder workspace exhausted')
    inner, inner_metrics = sperr._encode_payload(
        residual,
        clock,
        inner_faces,
        residual_eps,
        binary=binary,
        profile=RESIDUAL_PROFILE,
        author_commit=AUTHOR_COMMIT,
        max_work_bytes=inner_budget,
        wall_seconds=budget.remaining()[0],
    )
    del residual
    payload = dict(model=np.frombuffer(model, np.uint8), residual=np.frombuffer(inner, np.uint8))
    if order is not None:
        payload['order'] = order
    metadata = _metadata(X.shape, epsilon, digest, ordering_profile)
    _guard(X.shape, work, len(faces), len(model) + len(inner) + (1 << 20))
    blob = container.pack(payload, metadata, compression='none')
    if len(blob) > MAX_ARCHIVE_BYTES:
        raise MemoryError('SPERR model complete archive exceeds cap')
    encoded = time.monotonic() - started
    budget.remaining()
    metrics = dict(
        method='First-party shared lattice predictor + authored SPERR corrections',
        profile=profile,
        ordering_profile=ordering_profile,
        complete_bytes=len(blob),
        model_bytes=len(model),
        residual_geometry_bytes=len(inner),
        permutation_bytes=0 if order is None else order.nbytes,
        outer_header_bytes=len(blob)
        - len(model)
        - len(inner)
        - (0 if order is None else order.nbytes),
        author_stream_bytes=inner_metrics['author_stream_bytes'],
        raw_coordinate_bytes=int(X.nbytes),
        raw_geometry_bytes=int(X.nbytes + clock.nbytes + faces.nbytes),
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        visible_samples=int(X.shape[0] * X.shape[1]),
        full_coverage=True,
        audit_passed=False,
        audit_status="unverified-private-payload",
        epsilon=epsilon,
        max_error=None,
        rms_error=None,
        encode_seconds=encoded,
        decode_seconds=0.0,
        audit_seconds=0.0,
        model_fit_seconds=model_seconds,
        author_commit=AUTHOR_COMMIT,
        binary_sha256=digest,
        residual_profile=RESIDUAL_PROFILE,
        residual_epsilon=residual_eps,
        byte_scope='Complete decoded model, SPERR correction geometry packet, optional lossless permutation and outer framing',
        error_scope='Every original float32 sample after decoded predictor plus correction and source-dtype cast',
        total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu,
    )
    return blob, metrics


def encode_candidate(
    X,
    times,
    triangles,
    epsilon,
    *,
    binary,
    profile='lattice',
    ordering_profile='none',
    author_commit=AUTHOR_COMMIT,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
):
    """Return a complete public packet preserving the exact source face dtype."""
    from trajectory_codec import mesh_identity

    budget = _runtime.budget(wall_seconds)
    work = _work(max_work_bytes)
    original_faces = mesh_identity.capture_faces(
        triangles, X.shape[0] if getattr(X, 'ndim', 0) == 3 else 0, max_work_bytes=work
    )
    clock, canonical_faces, *_ = _runtime.inputs(X, times, original_faces, epsilon, work)
    payload_work = work - original_faces.nbytes - canonical_faces.nbytes - clock.nbytes
    if payload_work < 1 << 20:
        raise MemoryError('Original topology snapshot exhausts public mesh workspace')
    left, cpu = budget.remaining()
    blob, metrics = _encode_payload(
        X,
        clock,
        canonical_faces,
        epsilon,
        binary=binary,
        profile=profile,
        ordering_profile=ordering_profile,
        author_commit=author_commit,
        max_work_bytes=payload_work,
        wall_seconds=min(left, cpu),
    )
    left, cpu = budget.remaining()
    blob, metrics = mesh_identity.finalize(
        blob,
        X,
        clock,
        original_faces,
        epsilon,
        binary=binary,
        max_work_bytes=payload_work,
        wall_seconds=min(left, cpu),
        normal_diagnostics=True,
        metrics=metrics,
    )
    metrics.update(
        raw_geometry_bytes=int(X.nbytes + clock.nbytes + original_faces.nbytes),
        raw_topology_bytes=int(original_faces.nbytes),
        total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu,
    )
    budget.remaining()
    return blob, metrics
