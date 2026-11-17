"""A fitted rig stored as integers and rebuilt with exact arithmetic.

Every vertex follows up to four rigid bones with convex weights (linear blend
skinning; the fit is in the style of smooth skinning decomposition):

    x_i(t) ~ sum_k w_ik (R_b(t) (p_i - c_b) + c_b + d_b(t)),  b = bone of slot k

The rest pose ``p`` is the first frame. The bones' motions are fitted on
every ``FIT_STRIDE``-th vertex (on more, down to all, where a mesh is small);
the bones and weights of every vertex are then solved once against those
motions. The fit on all vertices takes several times as long and makes the
archives of the paper's meshes a few percent smaller where a rig wins.
Everything is stored as integers:

- rest pose, bone centres and bone translations in steps of ``STEP``
  tolerances;
- weights in 255ths, largest first, the last one implied;
- each rotation as an integer quaternion that is not normalized. Its length
  is chosen per bone so that rounding moves no vertex of that bone by more
  than about ``STEP`` tolerances.

Rotations and translations are stored as second differences along time and
the rest pose as differences along the vertex order; all integer arrays are
zigzag bit planes under zstd.

The decoder never evaluates a trigonometric function. A rotation matrix times
the squared quaternion length is a matrix of integers; its product with the
integer offset ``p - c`` is exact in 64-bit integers. One division, one
addition, one multiplication per influence and one final scale follow in IEEE
double precision, in a fixed order. The base is therefore bit-identical on
every machine, which the caller needs because it stores a bounded correction
against this base. The base itself guarantees no error bound.

Callers serialize and decode this model before forming correction samples.
"""

from __future__ import annotations

import math

from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime

BONES = {'rig16': 16, 'rig32': 32, 'rig64': 64, 'rig128': 128}
PROFILES = tuple(BONES)
MODEL_KIND = 'integer-rig-model'
MAX_MODEL_BYTES = 2 << 20
INFLUENCES = 4
STEP = 0.5
ROTATION_STEPS = 4.0
MAX_QUATERNION = 1 << 16
MAX_OFFSET = 1 << 24
MAX_COORDINATE = 1 << 28
MIN_VERTICES_PER_BONE = 8
CLUSTER_PASSES = 8
ROUNDS = 6
WEIGHT_ITERATIONS = 300
# Bones are fitted on every FIT_STRIDE-th vertex while FIT_VERTICES remain.
FIT_STRIDE = 4
FIT_VERTICES = 512
_shape = ReferenceRuntime(ReferencePolicy('Integer rig model')).shape


def workspace_bound(shape):
    n, t, _ = _shape(shape)
    return n * t * 3 * 8 * 5 + (32 << 20)


def bone_count(shape, profile):
    return max(1, min(BONES[profile], shape[0] // MIN_VERTICES_PER_BONE))


def _metadata(shape, profile, step):
    return dict(
        schema=1,
        kind=MODEL_KIND,
        shape=list(shape),
        profile=profile,
        bones=bone_count(shape, profile),
        influences=INFLUENCES,
        step=step,
        step_tolerances=STEP,
        max_quaternion=MAX_QUATERNION,
        max_offset=MAX_OFFSET,
        rest_pose='first-frame-integer-steps-vertex-delta',
        weight_storage='three-of-four-255ths-descending',
        motion_storage='second-temporal-delta-zigzag-bitplanes',
        arithmetic='int64-rotation-product-then-f64-divide-add-blend-scale',
    )


def _descriptors(shape, bones):
    import numpy as np
    from trajectory_codec.native.temporal_layout import _bitplane_size

    n, t, _ = shape
    word = np.dtype('<i4')
    planes = dict(rest=n * 3, centre=bones * 3, rotation=bones * t * 4, translation=bones * t * 3)
    result = {
        'bone': ((INFLUENCES, n), np.dtype('u1'), INFLUENCES * n),
        'weight': ((INFLUENCES - 1, n), np.dtype('u1'), (INFLUENCES - 1) * n),
    }
    for name, count in planes.items():
        size = _bitplane_size(count, word)
        result[name] = ((size,), np.dtype('u1'), size)
    return result


# --- fitting (floating point; nothing here has to be reproducible bit for bit)


def _rigid(p, q, w=None):
    """Rotations ``[t, 3, 3]`` and translations ``[t, 3]`` with ``q ~ R p + d``."""
    import numpy as np

    w = np.ones(len(p)) if w is None else w
    total = w.sum()
    pc = (w[:, None] * p).sum(axis=0) / total
    qc = np.einsum('m,mtj->tj', w, q) / total
    h = np.einsum('m,mi,mtj->tij', w, p - pc, q - qc[None])
    return _polar(h, pc, qc)


def _polar(h, pc, qc):
    import numpy as np

    u, _, vt = np.linalg.svd(h)
    u[:, :, 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
    r = np.einsum('tji,tkj->tik', vt, u)
    return r, qc - np.einsum('tij,j->ti', r, pc)


def _errors(p, flat, r, d):
    """Squared error over all frames of every vertex under every bone."""
    import numpy as np

    out = np.empty((len(p), len(r)))
    for b in range(len(r)):
        y = p @ r[b].transpose(2, 0, 1).reshape(3, -1)
        y += d[b].reshape(1, -1)
        y -= flat
        out[:, b] = np.einsum('na,na->n', y, y)
    return out


def _simplex(v):
    import numpy as np

    u = -np.sort(-v, axis=1)
    css = np.cumsum(u, axis=1) - 1
    rho = (u - css / np.arange(1, v.shape[1] + 1) > 0).sum(axis=1)
    tau = css[np.arange(len(v)), rho - 1] / rho
    return np.maximum(v - tau[:, None], 0)


def _weights(p, x, r, d, slots):
    """Convex weights of each vertex over its bones, by projected gradient."""
    import numpy as np

    n, k = slots.shape
    w = np.empty((n, k))
    for first in range(0, n, 256):
        c = slots[first : first + 256]
        y = np.einsum('nktij,nj->nkti', r[c], p[first : first + 256]) + d[c]
        y = y.reshape(len(c), k, -1)
        g = np.einsum('nka,nla->nkl', y, y)
        b = np.einsum('nka,na->nk', y, x[first : first + 256].reshape(len(c), -1))
        rate = 1.0 / np.maximum(np.trace(g, axis1=1, axis2=2), 1e-30)[:, None]
        v = np.full((len(c), k), 1.0 / k)
        z, a = v.copy(), 1.0
        for _ in range(WEIGHT_ITERATIONS):
            new = _simplex(z - rate * (np.einsum('nkl,nl->nk', g, z) - b))
            a2 = (1 + math.sqrt(1 + 4 * a * a)) / 2
            z = new + (a - 1) / a2 * (new - v)
            v, a = new, a2
        w[first : first + 256] = v
    return w


def _blend(p, r, d, slots, w):
    import numpy as np

    out = np.zeros((len(p), r.shape[1], 3))
    for first in range(0, len(p), 256):
        rows = slice(first, first + 256)
        for k in range(slots.shape[1]):
            b = slots[rows, k]
            out[rows] += w[rows, k, None, None] * (np.einsum('ntij,nj->nti', r[b], p[rows]) + d[b])
    return out


def fit_stride(vertices, bones):
    """Every how many vertices the bones are fitted on."""
    enough = max(FIT_VERTICES, bones * MIN_VERTICES_PER_BONE)
    return min(FIT_STRIDE, max(1, vertices // enough))


def _fit(x, bones):
    """Rest pose, bone motions, bone slots and weights for float64 ``x``."""
    import numpy as np

    stride = fit_stride(len(x), bones)
    if stride == 1:
        return _fit_vertices(x, bones)
    # The bones move as a part of the vertices says; every vertex then takes
    # the bones that carry it best and its weights over them.
    _, r, d, _, _ = _fit_vertices(np.ascontiguousarray(x[::stride]), bones)
    p = x[:, 0].copy()
    slots = np.argsort(_errors(p, x.reshape(len(x), -1), r, d), axis=1)
    slots = slots[:, : min(INFLUENCES, bones)]
    return p, r, d, slots, _weights(p, x, r, d, slots)


def _fit_vertices(x, bones):
    """The fit on all of ``x``: rigid clusters, then weights and bones in turn."""
    import numpy as np

    n, frames, _ = x.shape
    flat = x.reshape(n, -1)
    p = x[:, 0].copy()
    # Farthest-point seeds on the rest pose, then rigid k-means on the motion.
    seeds = [int(np.linalg.norm(p - p.mean(axis=0), axis=1).argmax())]
    reach = np.linalg.norm(p - p[seeds[0]], axis=1)
    for _ in range(bones - 1):
        seeds.append(int(reach.argmax()))
        reach = np.minimum(reach, np.linalg.norm(p - p[seeds[-1]], axis=1))
    label = np.linalg.norm(p[:, None] - p[seeds][None], axis=2).argmin(axis=1)
    r = np.empty((bones, frames, 3, 3))
    d = np.empty((bones, frames, 3))
    e = None
    for _ in range(CLUSTER_PASSES):
        for b in range(bones):
            rows = np.flatnonzero(label == b)
            if len(rows) < 4:  # reseed a starved bone where the fit is worst
                worst = int((reach if e is None else e.min(axis=1)).argmax())
                rows = np.argsort(np.linalg.norm(p - p[worst], axis=1))[:16]
            r[b], d[b] = _rigid(p[rows], x[rows])
        e = _errors(p, flat, r, d)
        new = e.argmin(axis=1)
        if np.array_equal(new, label):
            break
        label = new
    k = min(INFLUENCES, bones)
    slots = np.argsort(e, axis=1)[:, :k]
    del e
    for _ in range(ROUNDS):
        w = _weights(p, x, r, d, slots)
        y = _blend(p, r, d, slots, w)
        for b in range(bones):  # one bone at a time against the others' current fit
            rows, slot = np.nonzero((slots == b) & (w > 1e-4))
            if len(rows) < 4:
                continue
            wb = w[rows, slot]
            own = np.einsum('tij,nj->nti', r[b], p[rows]) + d[b][None]
            q = x[rows] - y[rows] + wb[:, None, None] * own
            total = (wb * wb).sum()
            ps = ((wb * wb)[:, None] * p[rows]).sum(axis=0) / total
            qs = np.einsum('m,mtj->tj', wb, q) / total
            h = np.einsum('m,mi,mtj->tij', wb, p[rows] - ps, q - wb[:, None, None] * qs[None])
            r[b], d[b] = _polar(h, ps, qs)
            new = np.einsum('tij,nj->nti', r[b], p[rows]) + d[b][None]
            y[rows] += wb[:, None, None] * (new - own)
        del y
        slots = np.argsort(_errors(p, flat, r, d), axis=1)[:, :k]
    return p, r, d, slots, _weights(p, x, r, d, slots)


def _quaternions(r):
    """Unit quaternions ``(w, x, y, z)`` of rotation matrices, continuous along time."""
    import numpy as np

    m = r.reshape(-1, 3, 3)
    trace = np.trace(m, axis1=1, axis2=2)
    diagonal = np.stack([trace, m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], axis=1)
    pick = diagonal.argmax(axis=1)
    a, b, c = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
    s, u, v = m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1]
    one = 1 + 2 * diagonal - trace[:, None]
    one[:, 0] = 1 + trace
    cases = np.stack(
        [
            np.stack([one[:, 0], a, b, c], axis=1),
            np.stack([a, one[:, 1], s, u], axis=1),
            np.stack([b, s, one[:, 2], v], axis=1),
            np.stack([c, u, v, one[:, 3]], axis=1),
        ],
        axis=1,
    )
    q = cases[np.arange(len(m)), pick]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q = q.reshape(r.shape[:2] + (4,))
    q[:, 0] *= np.where(q[:, 0, 0] < 0, -1.0, 1.0)[:, None]
    for frame in range(1, q.shape[1]):
        flip = np.einsum('bi,bi->b', q[:, frame], q[:, frame - 1]) < 0
        q[flip, frame] *= -1
    return q


def fit_model(X, profile, epsilon, *, max_work_bytes=256 << 20):
    """Return the serialized model for a finite float32 ``X[n, t, 3]``."""
    import numpy as np
    from threadpoolctl import threadpool_limits
    from trajectory_codec import container
    from trajectory_codec.native.temporal_layout import _bitplanes

    if (
        not isinstance(X, np.ndarray)
        or X.dtype != np.float32
        or X.ndim != 3
        or profile not in PROFILES
    ):
        raise ValueError('Expected a bounded float32 XYZ field and integer-rig profile')
    if type(max_work_bytes) is not int or not 1 << 20 <= max_work_bytes <= 256 << 20:
        raise ValueError('Integer rig workspace must be an integer from 1 to 256 MiB')
    step = float(epsilon) * STEP
    if not math.isfinite(step) or step <= 0:
        raise ValueError('Integer rig needs a finite positive tolerance')
    shape = _shape(list(X.shape))
    if workspace_bound(shape) > max_work_bytes:
        raise MemoryError('Integer rig fitting workspace exceeds budget')
    if not np.all(np.isfinite(X)):
        raise ValueError('Integer rig requires all source samples finite')
    n, t, _ = X.shape
    bones = bone_count(shape, profile)
    with threadpool_limits(limits=1):
        p, r, d, slots, w = _fit(X.astype(np.float64), bones)
    if slots.shape[1] < INFLUENCES:  # fewer bones than influences: pad with zero weight
        pad = INFLUENCES - slots.shape[1]
        slots = np.concatenate([slots, np.repeat(slots[:, :1], pad, axis=1)], axis=1)
        w = np.concatenate([w, np.zeros((n, pad))], axis=1)
    weight = np.rint(w * 255).astype(np.int64)
    weight[np.arange(n), weight.argmax(axis=1)] += 255 - weight.sum(axis=1)
    order = np.argsort(-weight, axis=1, kind='stable')
    weight = np.take_along_axis(weight, order, axis=1)
    bone = np.take_along_axis(slots, order, axis=1)
    # An unused slot repeats the vertex's first bone, which keeps its integer
    # offset inside the checked range.
    bone = np.where(weight > 0, bone, bone[:, :1])
    rest = np.rint(p / step)
    centre = np.zeros((bones, 3))
    reach = np.zeros(bones)
    for b in range(bones):
        rows = np.flatnonzero(((bone == b) & (weight > 0)).any(axis=1))
        if len(rows):
            centre[b] = np.rint(rest[rows].mean(axis=0))
            reach[b] = np.linalg.norm(rest[rows] - centre[b], axis=1).max()
    # x = R (p - c) + c + d with c on the integer grid.
    c = centre * step
    shift = (d + np.einsum('btij,bj->bti', r, c) - c[:, None]) / step
    # Half a unit of quaternion rounding turns a bone by about 1 / length
    # radians; ROTATION_STEPS / reach (in steps) keeps that near one step.
    length = np.clip(np.ceil(ROTATION_STEPS * reach / (2 * STEP)), 4, MAX_QUATERNION - 1)
    rotation = np.rint(_quaternions(r) * length[:, None, None])
    offset = np.abs(rest[:, None, :] - centre[bone]).max(initial=0)
    largest = max(np.abs(rest).max(initial=0), np.abs(centre).max(initial=0))
    if (
        not np.all(np.isfinite(shift))
        or offset > MAX_OFFSET
        or max(largest, np.abs(shift).max(initial=0)) > MAX_COORDINATE
    ):
        raise ValueError('Integer rig coordinates exceed their exact range')

    def twice(values):
        once = np.diff(values, axis=1, prepend=0)
        return np.diff(once, axis=1, prepend=0).transpose(2, 0, 1)

    def planes(values):
        return _bitplanes(np.ascontiguousarray(values, dtype='<i4').reshape(-1, 1))

    model = container.pack(
        dict(
            bone=np.ascontiguousarray(bone.T, dtype='u1'),
            weight=np.ascontiguousarray(weight[:, : INFLUENCES - 1].T, dtype='u1'),
            rest=planes(np.diff(rest, axis=0, prepend=0).T),
            centre=planes(centre),
            rotation=planes(twice(rotation)),
            translation=planes(twice(np.rint(shift))),
        ),
        _metadata(X.shape, profile, step),
        compression='zstd',
        level=19,
    )
    if len(model) > MAX_MODEL_BYTES:
        raise MemoryError('Integer rig model exceeds its packet cap')
    return model


def decode_model(blob, shape, profile, budget):
    """Validate a serialized model; return its integer arrays and the step."""
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.native.temporal_layout import _unbitplanes

    if profile not in PROFILES:
        raise ValueError('Unknown integer-rig profile')
    shape = _shape(list(shape))
    if type(budget) is not int or not 1 << 20 <= budget <= 256 << 20:
        raise ValueError('Integer rig decode workspace must be from 1 to 256 MiB')
    if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_MODEL_BYTES:
        raise ValueError('Expected a bounded integer rig model')
    info, descriptors = container.layout(blob, max_arrays=6, max_rank=3)[:2]
    m = info['metadata']
    step = m.get('step') if isinstance(m, dict) else None
    if (
        type(step) is not float
        or not math.isfinite(step)
        or step <= 0
        or m != _metadata(shape, profile, step)
    ):
        raise ValueError('Integer rig settings differ from the frozen profile')
    bones = m['bones']
    expected = _descriptors(shape, bones)
    raw = sum(row[2] for row in expected.values())
    if descriptors != expected or info['uncompressed_payload_bytes'] != raw:
        raise ValueError('Integer rig numerical descriptors differ')
    if raw * 4 + workspace_bound(shape) > budget:
        raise MemoryError('Integer rig decode workspace exceeds budget')
    arrays, _ = container.unpack(blob, max_bytes=raw)
    n, t, _ = shape
    word = np.dtype('<i4')

    def integers(name, *dims):
        count = math.prod(dims)
        return _unbitplanes(arrays[name], (count, 1), word).reshape(dims).astype(np.int64)

    def motion(name, width):
        stored = integers(name, width, bones, t)
        return np.cumsum(np.cumsum(stored, axis=2), axis=2).transpose(1, 2, 0)

    rest = np.ascontiguousarray(np.cumsum(integers('rest', 3, n), axis=1).T)
    centre = integers('centre', bones, 3)
    rotation = motion('rotation', 4)
    translation = motion('translation', 3)
    bone = np.ascontiguousarray(arrays['bone'].T).astype(np.int64)
    weight = np.empty((n, INFLUENCES), np.int64)
    weight[:, : INFLUENCES - 1] = arrays['weight'].T
    weight[:, -1] = 255 - weight[:, : INFLUENCES - 1].sum(axis=1)
    if (
        bone.max(initial=0) >= bones
        or weight[:, -1].min(initial=0) < 0
        or np.abs(rotation).max(initial=0) > MAX_QUATERNION
        or (rotation * rotation).sum(axis=2).min(initial=1) < 1
        or np.abs(rest[:, None, :] - centre[bone]).max(initial=0) > MAX_OFFSET
        or max(
            np.abs(rest).max(initial=0),
            np.abs(centre).max(initial=0),
            np.abs(translation).max(initial=0),
        )
        > MAX_COORDINATE
    ):
        raise ValueError('Integer rig values exceed their exact range')
    return dict(
        rest=rest,
        centre=centre,
        rotation=np.ascontiguousarray(rotation),
        translation=np.ascontiguousarray(translation),
        bone=bone,
        weight=weight,
    ), step


def rotation_integers(rotation):
    """``|q|**2 R`` as integers ``[bones, t, 3, 3]`` and ``|q|**2`` ``[bones, t]``."""
    import numpy as np

    w, x, y, z = (rotation[:, :, k] for k in range(4))
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    rows = [
        [ww + xx - yy - zz, 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), ww - xx + yy - zz, 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), ww - xx - yy + zz],
    ]
    matrix = np.stack([np.stack(row, axis=-1) for row in rows], axis=-2)
    return matrix, ww + xx + yy + zz


def predict(arrays, step):
    """The float64 base, identical wherever IEEE double arithmetic is."""
    import numpy as np

    rest, centre, bone, weight = (arrays[k] for k in ('rest', 'centre', 'bone', 'weight'))
    # Entries stay under 4 * 2**32; times three offsets under 2**24 the sums
    # stay under 2**60 and are exact in int64.
    matrix, norm = rotation_integers(arrays['rotation'])
    norm = norm.astype(np.float64)[:, :, None]
    moved = (centre[:, None, :] + arrays['translation']).astype(np.float64)
    scale = step / 255.0
    n, t = len(rest), matrix.shape[1]
    predictor = np.empty((n, t, 3), np.float64)
    for first in range(0, n, 64):
        rows = slice(first, first + 64)
        total = np.zeros(predictor[rows].shape, np.float64)
        for k in range(INFLUENCES):
            b = bone[rows, k]
            turned = np.einsum('ntij,nj->nti', matrix[b], rest[rows] - centre[b])
            placed = turned.astype(np.float64) / norm[b]
            placed = placed + moved[b]
            total = total + weight[rows, k].astype(np.float64)[:, None, None] * placed
        predictor[rows] = total * scale
    if not np.all(np.isfinite(predictor)):
        raise ValueError('Integer rig predictor is nonfinite')
    return predictor
