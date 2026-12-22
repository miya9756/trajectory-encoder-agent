"""The one catalogue of candidates a selector may try, per scope and profile.

Each row names one candidate: a ``label``, the ``engine`` that runs it and that
engine's fixed settings. A profile is an ordered tuple of labels; order is the
trial order and decides byte ties. Discovery (capability cards) and execution
(the selectors) both read this table, so they cannot drift apart.

Engines:

- ``native``       a native packet method from ``trajectory_codec.api``
- ``mesh-graph``   the self-contained mesh-graph codec
- ``author``       a pinned external codec on an observed field
- ``mdz-spatial``  MDZ with a spatial order or lattice model
- ``hevc``         PLAS grid ordering plus HEVC planes
- ``staged``       a path through the stage axes below, on a complete mesh
- ``sparse``       an exact base with sparse corrections, on an observed field
- ``primitives``   a 4EVER scene as a streamable .4evs archive; rows differ in the
                   order of the primitives inside each block
- ``splats``       a dynamic 3D Gaussian scene as a .tgs file; rows differ in the
                   frames of one time block

A staged row is not a named method but a pipeline: an order of the vertices,
a stack of bases (each fitted to what the decoded one before it leaves) and
the coder that closes the remainder within the tolerance. Its label spells the
path, ``morton+rig64+basis64+mdz``. Every order meets every base stack, so the
rows are the product of the axes and a profile is a choice among them.

This module contains no numerical imports, dependency probing or execution.
"""

from __future__ import annotations

from types import MappingProxyType

from trajectory_common.mdz_policy import LOGICAL_SAFE_PROFILE

SCOPES = ('trajectory', 'mesh', 'observed-field', 'mesh-staged', 'primitives', 'splats')
MAX_CANDIDATES = 12

# The stage axes of the staged mesh pipelines.
STAGE_ORDERS = ('given', 'morton')
STAGE_BASES = (
    (),
    ('lattice',),
    ('basis16',),
    ('basis32',),
    ('basis64',),
    ('rig16',),
    ('rig32',),
    ('rig64',),
    ('rig128',),
    ('rig16', 'basis64'),
    ('rig32', 'basis64'),
    ('rig64', 'basis64'),
    ('rig128', 'basis64'),
)
# ``mdz`` codes every coordinate of what the bases leave; ``sparse`` stores a
# correction only for the samples the bases leave outside the tolerance, and
# needs an exact integer base and no external program.
STAGE_RESIDUALS = ('mdz', 'sparse')
# ``basis`` is the linear base at a rank computed from the spectrum of the field
# for the sparse correction that follows it, so only that coder admits it.
STAGE_COMPUTED_BASES = (('basis',),)
STAGE_EXACT_BASES = (
    tuple(stack for stack in STAGE_BASES if stack and stack != ('lattice',)) + STAGE_COMPUTED_BASES
)

# The orders of the primitives inside a block of a .4evs archive.
PRIMITIVE_ORDERS = ('morton', 'morton+plas')
# Frames per time block of a Gaussian scene (the ``splats`` scope).
SPLAT_BLOCK_FRAMES = (15, 30, 60)


def stage_label(order, bases, residual):
    """The path of a staged pipeline; the given order is not spelled out."""
    return '+'.join(([] if order == 'given' else [order]) + list(bases) + [residual])


def _staged(order, bases, residual):
    row = dict(
        label=stage_label(order, bases, residual),
        engine='staged',
        order=order,
        bases=bases,
        residual=residual,
        options=dict(model_storage='auto-bitplanes', topology_storage='compact'),
    )
    if residual == 'sparse':
        row['options'] = {}
    else:
        row['family'] = residual
    return row


def _sparse(order, bases):
    return dict(
        label=stage_label(order, bases, 'sparse'),
        engine='sparse',
        order=order,
        bases=bases,
        residual='sparse',
        options={},
    )


_BITPLANES = dict(storage_layout='auto-bitplanes')
_GROUPED_MOTION = dict(storage_layout='auto-bitplanes', ordering_mode='motion')
_GROUPED_PLAS = dict(storage_layout='auto-bitplanes', ordering_mode='plas')


def _native(label, method, options=None):
    return dict(label=label, engine='native', method=method, options=options or {})


def _author(label, engine, family, profile=None, options=None):
    row = dict(label=label, engine=engine, family=family)
    if profile is not None:
        row['profile'] = profile
    row['options'] = options or {}
    return row


_ROWS = {
    'trajectory': (
        _native('delta', 'delta'),
        _native('temporal', 'greedy-mixed', _BITPLANES),
        _native('grouped-motion', 'grouped-sparse', _GROUPED_MOTION),
        _native('affine', 'affine-field'),
        _native('rigid-motion', 'rigid-groups', dict(ordering='motion')),
        _native('grouped-plas', 'grouped-sparse', _GROUPED_PLAS),
        _native('rigid-plas', 'rigid-groups', dict(ordering='plas')),
        _native('old-auto', 'auto-spatiotemporal'),
        _native('new-auto', 'auto-grouped'),
    ),
    'mesh': (
        _native('lossless', 'raw-zstd'),
        _native('delta', 'delta'),
        _native('delta2', 'delta2'),
        _native('temporal', 'greedy-mixed', _BITPLANES),
        _native('grouped-motion', 'grouped-sparse', _GROUPED_MOTION),
        _native('affine', 'affine-field'),
        _native('basis', 'spatial-basis'),
        _native('control', 'control-field'),
        _native('rigid', 'rigid-groups'),
        _native('pca', 'pca'),
        dict(label='mesh-graph', engine='mesh-graph', method='mesh-graph', options={}),
    ),
    'observed-field': (
        _native('native-delta', 'delta'),
        _native('native-temporal', 'greedy-mixed', _BITPLANES),
        _native('native-grouped-motion', 'grouped-sparse', _GROUPED_MOTION),
        _native('native-grouped-plas', 'grouped-sparse', _GROUPED_PLAS),
        _native('native-affine', 'affine-field'),
        _author('mdz', 'author', 'mdz', LOGICAL_SAFE_PROFILE),
        _author('mdz-morton', 'mdz-spatial', 'mdz', 'morton', dict(model_storage='auto-bitplanes')),
        _author(
            'mdz-lattice', 'mdz-spatial', 'mdz', 'lattice', dict(model_storage='auto-bitplanes')
        ),
        _author(
            'mdz-morton-lattice',
            'mdz-spatial',
            'mdz',
            'morton-lattice',
            dict(model_storage='auto-bitplanes'),
        ),
        _author('hrtc', 'author', 'hrtc', 'qp25'),
        _native('native-delta2', 'delta2'),
        _native('native-raw', 'raw-zstd'),
        _author('plas-hevc', 'hevc', 'hevc', options=dict(ordering='plas-cpu')),
        _author('plas-hevc-cuda', 'hevc', 'hevc', options=dict(ordering='plas-cuda')),
        _author('mdz-basis', 'mdz-spatial', 'mdz', 'basis64', dict(model_storage='auto-bitplanes')),
        _author(
            'mdz-morton-basis',
            'mdz-spatial',
            'mdz',
            'morton-basis64',
            dict(model_storage='auto-bitplanes'),
        ),
        _author(
            'mdz-rig', 'mdz-spatial', 'mdz', 'rig64-basis64', dict(model_storage='auto-bitplanes')
        ),
        _author(
            'mdz-morton-rig',
            'mdz-spatial',
            'mdz',
            'morton-rig64-basis64',
            dict(model_storage='auto-bitplanes'),
        ),
    )
    + tuple(_sparse(order, bases) for bases in STAGE_EXACT_BASES for order in STAGE_ORDERS),
    'mesh-staged': tuple(
        _staged(order, bases, residual)
        for residual in STAGE_RESIDUALS
        for bases in (STAGE_BASES if residual == 'mdz' else STAGE_EXACT_BASES)
        for order in STAGE_ORDERS
    ),
    # A scene of parametric primitives: every row keeps the same values and
    # differs only in which primitives become neighbours in the images.
    'primitives': tuple(
        dict(label=order, engine='primitives', order=order, options={})
        for order in PRIMITIVE_ORDERS
    ),
    # A dynamic 3D Gaussian scene: every row codes the same moving fields with the
    # same coder and differs only in the frames one time block holds.
    'splats': tuple(
        dict(label='blocks%d' % frames, engine='splats', options=dict(block_frames=frames))
        for frames in SPLAT_BLOCK_FRAMES
    ),
}


def _labels(scope, count=None):
    return tuple(row['label'] for row in _ROWS[scope][:count])


_PROFILES = {
    'trajectory': {
        'quick': _labels('trajectory', 3),
        'balanced': _labels('trajectory', 5),
        'thorough': _labels('trajectory'),
    },
    'mesh': {
        'quick': ('delta', 'temporal', 'grouped-motion'),
        'balanced': (
            'delta',
            'temporal',
            'grouped-motion',
            'affine',
            'basis',
            'control',
            'mesh-graph',
        ),
        'thorough': _labels('mesh'),
    },
    'observed-field': {
        'quick': ('native-delta', 'native-temporal', 'mdz', 'hrtc'),
        'balanced': _labels('observed-field', 10),
        'thorough': _labels('observed-field', 12),
        'with-video': _labels('observed-field', 10) + ('plas-hevc',),
        'with-video-cuda': _labels('observed-field', 10) + ('plas-hevc-cuda',),
        'with-bases': _labels('observed-field', 10) + ('mdz-basis', 'mdz-morton-basis'),
        # For articulated fields, such as the tiles of a large mesh: the rig
        # under MDZ in place of the two native rows that never won on them.
        'with-rig': (
            'native-delta',
            'native-temporal',
            'native-grouped-motion',
            'mdz',
            'mdz-morton',
            'mdz-lattice',
            'mdz-morton-lattice',
            'hrtc',
            'mdz-basis',
            'mdz-morton-basis',
            'mdz-rig',
        ),
        # The sparse residual stage next to the dense coders that still win
        # somewhere: strict fluids (native-temporal), the tightest tolerances
        # (the Morton rows) and the loosest (HRTC). The linear base has the
        # rank its spectrum asks for, so one row stands for every rank.
        'with-sparse': (
            'native-delta',
            'native-temporal',
            'mdz',
            'mdz-morton',
            'mdz-morton-lattice',
            'hrtc',
            'mdz-morton-basis',
            'basis+sparse',
            'morton+basis+sparse',
        ),
        # The same for articulated fields, such as the tiles of a large mesh.
        # The two rig rows are adjacent and share one fit. A tile has 120 s on
        # a slow core, so the temporal native row (a quarter of that, and not a
        # winner on articulated tiles) is left to the other profiles.
        'with-sparse-rig': (
            'native-delta',
            'mdz-morton',
            'mdz-morton-basis',
            'basis+sparse',
            'morton+basis+sparse',
            'rig64+sparse',
            'rig64+basis64+sparse',
        ),
    },
    'mesh-staged': {
        # The six members of the nested MDZ selector, in its trial order.
        'six': (
            'mdz',
            'lattice+mdz',
            'morton+mdz',
            'morton+lattice+mdz',
            'basis64+mdz',
            'rig64+basis64+mdz',
        ),
        # The six and the six further rows that added most on twelve development
        # meshes: lower ranks, smaller rigs and rigs without the linear base.
        # Rows that start with the same rig are adjacent, so it is fitted once.
        'dense': (
            'mdz',
            'lattice+mdz',
            'morton+mdz',
            'morton+lattice+mdz',
            'basis16+mdz',
            'basis32+mdz',
            'basis64+mdz',
            'rig16+basis64+mdz',
            'rig32+mdz',
            'rig32+basis64+mdz',
            'rig64+mdz',
            'rig64+basis64+mdz',
        ),
        # The six MDZ pipelines and four with the sparse residual stage: the
        # linear base at its computed rank, and three with a rig. Rows that
        # start with the same rig are adjacent, so it is fitted once.
        'with-sparse': (
            'mdz',
            'lattice+mdz',
            'morton+mdz',
            'morton+lattice+mdz',
            'basis64+mdz',
            'basis+sparse',
            'rig32+basis64+sparse',
            'rig64+basis64+mdz',
            'rig64+sparse',
            'rig64+basis64+sparse',
        ),
    },
    # ``fast`` writes the bytes of the 4EVER repository's compress_4ever.py;
    # ``thorough`` adds PLAS inside every aligned run of 4096 primitives.
    'primitives': {
        'fast': ('morton',),
        'thorough': PRIMITIVE_ORDERS,
    },
    # Longer blocks share a base over more frames; a viewer then waits longer
    # for its first block and holds more per block.
    'splats': {
        'fast': ('blocks30',),
        'balanced': ('blocks30', 'blocks60'),
        'thorough': ('blocks15', 'blocks30', 'blocks60'),
    },
}


def _self_contained(scope, profile):
    """The rows of ``profile`` that need no program outside this package."""
    external = {row['label'] for row in _ROWS[scope] if 'family' in row}
    return tuple(label for label in _PROFILES[scope][profile] if label not in external)


# The sparse profiles without their author rows: nothing to install, one
# integer decoder. What that gives up is measured in the paper's supplement.
_PROFILES['observed-field']['sparse'] = _self_contained('observed-field', 'with-sparse')
_PROFILES['observed-field']['sparse-rig'] = _self_contained('observed-field', 'with-sparse-rig')
_PROFILES['mesh-staged']['sparse-thorough'] = _self_contained('mesh-staged', 'with-sparse')
# The two of those rows that keep nearly all of it: the linear base at its
# computed rank, and the smaller rig under a linear base for articulated meshes.
_PROFILES['mesh-staged']['sparse'] = ('basis+sparse', 'rig32+basis64+sparse')

# One row and so no choice: the path that alone stays closest to the selection
# over the measured inputs, for a caller who cannot afford to measure the others.
FAST_PATH = 'basis+sparse'
_PROFILES['observed-field']['fast'] = (FAST_PATH,)
_PROFILES['mesh-staged']['fast'] = (FAST_PATH,)

# The profile a selector runs when the caller names none. For observed fields
# and staged meshes it is the self-contained one: every row is decoded by this
# package, so an archive needs no installed program to be written or read.
_DEFAULTS = {
    'trajectory': 'balanced',
    'mesh': 'balanced',
    'observed-field': 'sparse',
    'mesh-staged': 'sparse',
    'primitives': 'fast',
    'splats': 'balanced',
}
# Tiles of a large mesh are articulated fields: the rig rows are worth their time.
TILED_MESH_PROFILE = 'sparse-rig'

CANDIDATES = MappingProxyType(
    {
        scope: tuple(
            MappingProxyType(dict(row, options=MappingProxyType(row['options']))) for row in rows
        )
        for scope, rows in _ROWS.items()
    }
)
PROFILES = MappingProxyType(
    {scope: MappingProxyType(profiles) for scope, profiles in _PROFILES.items()}
)
DEFAULT_PROFILES = MappingProxyType(_DEFAULTS)


def _scope(scope):
    if scope not in CANDIDATES:
        raise ValueError('Unknown catalogue scope: ' + str(scope))
    return scope


def candidates(scope):
    """Fresh JSON-compatible rows for a scope; changing them changes no policy."""
    rows = []
    for row in CANDIDATES[_scope(scope)]:
        row = dict(row, options=dict(row['options']))
        if 'bases' in row:
            row['bases'] = list(row['bases'])
        if scope == 'observed-field':
            row['source_dtypes'] = (
                ['float32', 'float64'] if row['engine'] in ('native', 'hevc') else ['float32']
            )
        rows.append(row)
    return rows


def candidate(scope, label):
    """The fresh row with this label, or ValueError."""
    for row in candidates(scope):
        if row['label'] == label:
            return row
    raise ValueError('Unknown %s candidate: %s' % (scope, label))


def profile(scope, name):
    """Fresh rows of one profile, in trial order."""
    profiles = PROFILES[_scope(scope)]
    if name not in profiles:
        raise ValueError('Unknown %s profile: %s' % (scope, name))
    return [candidate(scope, label) for label in profiles[name]]
