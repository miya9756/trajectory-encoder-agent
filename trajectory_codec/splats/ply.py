"""The canonical attributes of a 3D Gaussian Splatting point cloud (binary PLY).

Reads one ``vertex`` element of float32 properties in the layout the reference
3DGS code writes: ``x y z``, optional normals, ``f_dc_0..2``, ``f_rest_*``,
``opacity``, ``scale_0..2`` and ``rot_0..3``. Anything else is refused rather
than guessed. Rows keep the file order.

No numerical package is imported at module level.
"""

from __future__ import annotations

MAX_HEADER_BYTES = 64 << 10
MAX_VERTICES = 1 << 24
REQUIRED = ('x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity') + tuple(
    'scale_%d' % i for i in range(3)
)


def _header(handle):
    lines, size = [], 0
    while True:
        line = handle.readline(MAX_HEADER_BYTES)
        size += len(line)
        if not line or size > MAX_HEADER_BYTES:
            raise ValueError('The PLY header is missing or too long')
        text = line.decode('ascii', 'strict').strip()
        lines.append(text)
        if text == 'end_header':
            return lines, size


def read(path):
    """``dict`` of float32 arrays: xyz, dc, rest (rows, 3, k), opacity, scale, rotation."""
    import numpy as np

    with open(path, 'rb') as handle:
        lines, offset = _header(handle)
        if lines[0] != 'ply' or 'format binary_little_endian 1.0' not in lines:
            raise ValueError('Expected a binary little-endian PLY file')
        count, names, element = None, [], None
        for line in lines:
            words = line.split()
            if words[:1] == ['element']:
                element = words[1]
                if element == 'vertex':
                    count = int(words[2])
                elif int(words[2]) != 0:
                    raise ValueError('Only a vertex element is supported')
            elif words[:1] == ['property'] and element == 'vertex':
                if len(words) != 3 or words[1] != 'float':
                    raise ValueError('Vertex properties must be float32 scalars')
                names.append(words[2])
        if count is None or not 1 <= count <= MAX_VERTICES:
            raise ValueError('The PLY holds no bounded vertex element')
        if len(set(names)) != len(names) or any(name not in names for name in REQUIRED):
            raise ValueError('The PLY lacks the 3DGS properties')
        data = np.fromfile(handle, dtype='<f4', count=count * len(names))
    if len(data) != count * len(names):
        raise ValueError('The PLY vertex data is truncated')
    data = data.reshape(count, len(names))
    column = {name: i for i, name in enumerate(names)}

    def take(keys):
        return np.ascontiguousarray(data[:, [column[k] for k in keys]])

    rest = sorted(
        (int(name[7:]), name) for name in names if name.startswith('f_rest_') and name[7:].isdigit()
    )
    if [i for i, _ in rest] != list(range(len(rest))) or len(rest) not in (0, 9, 24, 45):
        raise ValueError('f_rest must hold 0, 9, 24 or 45 coefficients, numbered from 0')
    rotation = ('rot_0', 'rot_1', 'rot_2', 'rot_3')
    out = dict(
        xyz=take(('x', 'y', 'z')),
        dc=take(('f_dc_0', 'f_dc_1', 'f_dc_2')),
        rest=take([name for _, name in rest]).reshape(count, 3, len(rest) // 3),
        opacity=np.ascontiguousarray(data[:, column['opacity']]),
        scale=take(('scale_0', 'scale_1', 'scale_2')),
        rotation=take(rotation) if all(k in column for k in rotation) else None,
    )
    if not all(np.isfinite(v).all() for v in out.values() if v is not None):
        raise ValueError('The PLY holds nonfinite attributes')
    return out


def sh_degree(rest):
    """The SH degree of ``rest`` coefficients per colour (0, 3, 8 or 15)."""
    return {0: 0, 3: 1, 8: 2, 15: 3}[rest.shape[2]]
