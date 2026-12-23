"""A fresh decode of a ``.tgs`` file compared with every source sample.

Every original row and frame is checked: the Euclidean distance between the
decoded and source position must be at most ``epsilon.position`` and between the
rotation vectors at most ``epsilon.rotvec``, which also bounds the angle between
the two rotations, and so on for the scale and SH DC fields a file has. The angle
itself is reported. Appearance is reported per attribute against the source point
cloud when one is given; the SH rest coefficients of a file with a dc field against
the values the encoder held still. The row order must
be a permutation and the storage is counted part by part.

No numerical package is imported at module level.
"""

from __future__ import annotations

import math


def _rotvec_to_quaternion(v):
    import numpy as np

    angle = np.sqrt((v * v).sum(axis=-1))
    half = angle / 2
    # sin(a / 2) / a, its series below 1e-4 where the quotient loses digits.
    small = angle < 1e-4
    factor = np.where(small, 0.5 - angle * angle / 48, np.sin(half) / np.where(small, 1, angle))
    return np.concatenate([np.cos(half)[..., None], v * factor[..., None]], axis=-1)


def rotation_angle(a, b):
    """The angle of the rotation between rotation vectors ``a`` and ``b`` (float64)."""
    import numpy as np

    qa = _rotvec_to_quaternion(a.astype(np.float64))
    qb = _rotvec_to_quaternion(b.astype(np.float64))
    sign = np.where((qa * qb).sum(axis=-1) < 0, -1.0, 1.0)[..., None]
    chord = np.sqrt(((qa - sign * qb) ** 2).sum(axis=-1))
    return 4 * np.arcsin(np.minimum(1.0, chord / 2))


class _Errors:
    def __init__(self, epsilon):
        self.epsilon = epsilon
        self.worst = self.squared = self.angle = 0.0
        self.samples = 0
        self.where = None

    def add(self, decoded, source, rows, start, angles=False):
        import numpy as np

        d = decoded.astype(np.float64) - source.astype(np.float64)
        distance = np.sqrt((d * d).sum(axis=-1))
        peak = float(distance.max(initial=0.0))
        if peak > self.worst:
            r, t = np.unravel_index(int(distance.argmax()), distance.shape)
            self.worst, self.where = peak, [int(rows[r]), int(start + t)]
        self.squared += float((distance * distance).sum())
        self.samples += distance.size
        if angles:
            self.angle = max(self.angle, float(rotation_angle(decoded, source).max(initial=0.0)))

    def report(self, angles=False):
        out = dict(
            epsilon=self.epsilon,
            max_error=self.worst,
            rms_error=math.sqrt(self.squared / self.samples) if self.samples else 0.0,
            samples=self.samples,
            worst_row_frame=self.where,
            passed=self.worst <= self.epsilon,
        )
        if angles:
            out['max_angle_radians'] = self.angle
        return out


def storage(index, start):
    """Bytes of the file by kind of part; every byte is in one kind."""
    names = {row['name']: row['length'] for row in index['parts']}
    ref = index['reference']
    out = dict(
        index=start,
        appearance=names[ref['attributes']],
        static=names.get(ref.get('static'), 0),
        row_order=names[ref['order']],
        position=sum(names[b['position']] for b in index['blocks']),
        rotvec=sum(names[b['rotvec']] for b in index['blocks']),
    )
    for name in ('scale', 'dc'):
        if name in index['epsilon']:
            out[name] = sum(names[b[name]] for b in index['blocks'])
    out['total'] = sum(out.values())
    return out


def audit(blob, position, rotvec, ply=None, *, scale=None, dc=None, rest=None, deadline=None):
    """Decode ``blob`` afresh and compare it with the dense source fields (original order).

    ``scale`` and ``dc`` are the sources of those fields, each required exactly when the
    file has it. ``rest`` (rows, 3, k) is what the encoder held still in place of the
    cloud's SH rest coefficients.
    """
    import time

    import numpy as np

    from trajectory_codec.splats import archive
    from trajectory_codec.splats.rows import chunk_rows

    index, start = archive.read(blob)
    n, s, frames = index['rows'], index['static_rows'], index['frames']
    sources = dict(position=position, rotvec=rotvec)
    if scale is not None:
        sources['scale'] = scale
    if dc is not None:
        sources['dc'] = dc
    if tuple(sources) != archive.field_names(index) or any(
        source.shape != (n, frames, 3) for source in sources.values()
    ):
        raise ValueError('The source fields differ from the file identity')
    ref = archive.reference(blob, index, start)
    order = ref['order']
    errors = {name: _Errors(index['epsilon'][name]) for name in sources}
    step = chunk_rows(frames)

    def check():
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError('.tgs audit deadline exhausted')

    for at in range(0, s, step):
        check()
        rows = order[at : min(s, at + step)]
        for name, source in sources.items():
            decoded = ref['static_' + name][at : at + len(rows)]
            block = np.asarray(source[rows])
            errors[name].add(
                np.broadcast_to(decoded[:, None, :], block.shape),
                block,
                rows,
                0,
                angles=name == 'rotvec',
            )
    moving = order[s:]
    inverse = np.argsort(moving)
    for block, decoded in archive.iter_blocks(blob, index, start):
        first, last = block['start'], block['stop']
        # Read the source in original-row chunks; place them by the inverse order.
        for at in range(0, len(moving), step):
            check()
            stored = inverse[at : at + step]
            rows = moving[stored]
            for name, source in sources.items():
                errors[name].add(
                    decoded[name][stored],
                    np.asarray(source[rows, first:last]),
                    rows,
                    first,
                    angles=name == 'rotvec',
                )
    report = dict(
        position=errors['position'].report(),
        rotvec=errors['rotvec'].report(angles=True),
        **{name: errors[name].report() for name in ('scale', 'dc') if name in errors},
        rows=n,
        static_rows=s,
        moving_rows=n - s,
        frames=frames,
        blocks=len(index['blocks']),
        row_order='a permutation of every original row',
        storage=storage(index, start),
        error_scope='every original row and frame, decoded afresh from the complete file',
    )
    if ply is not None:
        a = ref['attributes']
        back = np.argsort(order)
        report['appearance'] = {}
        if a['log_scale'] is not None:
            report['appearance']['log_scale_max_error'] = float(
                np.abs(a['log_scale'][back] - ply['scale']).max()
            )
        if a['dc'] is not None:
            report['appearance']['dc_max_error'] = float(np.abs(a['dc'][back] - ply['dc']).max())
        report['appearance'].update(
            opacity_max_error=float(
                np.abs(
                    a['opacity'][back] - 1 / (1 + np.exp(-ply['opacity'].astype(np.float64)))
                ).max()
            ),
        )
        if a['sh_degree']:
            e = a['rest'][back].astype(np.float64) - (ply['rest'] if rest is None else rest)
            report['appearance'].update(
                sh_rest_rms_error=float(np.sqrt(np.mean(e * e))),
                sh_rest_max_error=float(np.abs(e).max()),
            )
    report['audit_passed'] = all(report[name]['passed'] for name in sources)
    return report
