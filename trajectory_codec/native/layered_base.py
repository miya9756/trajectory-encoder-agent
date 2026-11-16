"""Exact bases a caller may put under a bounded correction: a rig, or a rig
with a linear base on what the rig leaves.

``rigN`` is the integer rig alone and its model bytes are the rig model's.
``rigN-basisM`` fits the rig, decodes it, and fits the integer linear base to
the float32 difference between the source and the decoded rig base; the model
is one uncompressed container of the two serialized models. Its prediction is
the sum of the two exact bases in double precision, so it is as reproducible
as they are. Neither part guarantees an error bound.
"""

from __future__ import annotations

from trajectory_codec.native import integer_basis, integer_rig

MODEL_KIND = 'layered-base-model'
MAX_MODEL_BYTES = 2 << 20
_LAYERED = {
    rig + '-' + basis: (rig, basis) for rig in integer_rig.PROFILES for basis in ('basis64',)
}
PROFILES = integer_rig.PROFILES + tuple(_LAYERED)


def _metadata(shape, profile):
    rig, basis = _LAYERED[profile]
    return dict(
        schema=1,
        kind=MODEL_KIND,
        shape=list(shape),
        profile=profile,
        rig_profile=rig,
        basis_profile=basis,
        basis_input='float32(source - decoded rig base)',
        prediction='f64 rig base + f64 linear base',
    )


def rig_of(profile):
    """The rig profile a base profile starts with."""
    if profile in integer_rig.PROFILES:
        return profile
    if profile not in _LAYERED:
        raise ValueError('Unknown layered-base profile')
    return _LAYERED[profile][0]


def fit_model(X, profile, epsilon, **options):
    """Return the serialized model for a finite float32 ``X[n, t, 3]``.

    ``rig_model`` is the serialized rig of ``rig_of(profile)`` already fitted to
    this field at this tolerance; it is used in place of a second fit.
    """
    return fit_models(X, profile, epsilon, (integer_basis.COEFFICIENT_STEP,), **options)[0]


def fit_models(X, profile, epsilon, factors, **options):
    """``iter_models`` as a list."""
    return list(iter_models(X, profile, epsilon, factors, **options))


def iter_models(
    X,
    profile,
    epsilon,
    factors,
    *,
    max_work_bytes=256 << 20,
    rig_model=None,
    neighbours=None,
    nearest=False,
):
    """As ``fit_model``, once per coefficient step of the linear base.

    The rig is fitted once and has no such step: a rig alone gives one model.
    ``neighbours`` and ``nearest`` (see ``integer_basis``) are for the linear
    base's coefficients; the rig is stored the same with or without them.
    """
    import numpy as np
    from trajectory_codec import container

    if rig_model is not None and not isinstance(rig_model, bytes):
        raise ValueError('A supplied rig must be its serialized bytes')
    if profile in integer_rig.PROFILES:
        yield (
            rig_model
            if rig_model is not None
            else integer_rig.fit_model(X, profile, epsilon, max_work_bytes=max_work_bytes)
        )
        return
    if profile not in _LAYERED:
        raise ValueError('Unknown layered-base profile')
    rig, basis = _LAYERED[profile]
    first = (
        rig_model
        if rig_model is not None
        else integer_rig.fit_model(X, rig, epsilon, max_work_bytes=max_work_bytes)
    )
    # The rig base and the float32 remainder stay alive while the linear base is fitted.
    left = max_work_bytes - X.nbytes * 3 - len(first) * 4
    if left < 1 << 20:
        raise MemoryError('Layered base fitting workspace exceeds budget')
    arrays, step = integer_rig.decode_model(first, X.shape, rig, max_work_bytes)
    base = integer_rig.predict(arrays, step)
    del arrays
    remainder = np.empty(X.shape, np.float32)
    for at in range(0, len(X), 128):
        remainder[at : at + 128] = X[at : at + 128].astype(np.float64) - base[at : at + 128]
    del base
    for second in integer_basis.iter_models(
        remainder,
        basis,
        epsilon,
        factors,
        max_work_bytes=left + X.nbytes * 2,
        neighbours=neighbours,
        nearest=nearest,
    ):
        model = container.pack(
            dict(rig=np.frombuffer(first, np.uint8), basis=np.frombuffer(second, np.uint8)),
            _metadata(X.shape, profile),
            compression='none',
        )
        if len(model) > MAX_MODEL_BYTES:
            raise MemoryError('Layered base model exceeds its packet cap')
        yield model


def decode_model(blob, shape, profile, budget, neighbours=None):
    """Validate a serialized model; the two values feed ``predict``."""
    import numpy as np
    from trajectory_codec import container

    if profile in integer_rig.PROFILES:
        return integer_rig.decode_model(blob, shape, profile, budget)
    if profile not in _LAYERED:
        raise ValueError('Unknown layered-base profile')
    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_MODEL_BYTES:
        raise ValueError('Expected a bounded layered base model')
    info, descriptors = container.layout(blob, max_arrays=2, max_rank=1)[:2]
    if (
        info['metadata'] != _metadata(shape, profile)
        or set(descriptors) != {'rig', 'basis'}
        or any(row[1] != np.uint8 or len(row[0]) != 1 for row in descriptors.values())
        or info['uncompressed_payload_bytes'] != info['payload_bytes']
    ):
        raise ValueError('Layered base settings differ from the frozen profile')
    parts, _ = container.unpack(blob, max_bytes=info['payload_bytes'])
    rig, basis = _LAYERED[profile]
    first, step = integer_rig.decode_model(parts['rig'].tobytes(), shape, rig, budget)
    second, scale = integer_basis.decode_model(
        parts['basis'].tobytes(), shape, basis, budget, neighbours
    )
    return dict(rig=first, basis=second), (step, scale)


def predict(arrays, features):
    """The float64 base, identical wherever IEEE double arithmetic is."""
    if 'rig' not in arrays:
        return integer_rig.predict(arrays, features)
    predictor = integer_rig.predict(arrays['rig'], features[0])
    predictor += integer_basis.predict(arrays['basis'], features[1])
    return predictor


def counts(arrays):
    """Bones and linear curves of a decoded model, for the decision record."""
    rig = arrays.get('rig', arrays)
    basis = arrays.get('basis')
    return int(rig['centre'].shape[0]), 0 if basis is None else int(basis['curves'].shape[0])
