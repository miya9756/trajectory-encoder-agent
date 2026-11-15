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

This module contains no numerical imports, dependency probing or execution.
"""

from __future__ import annotations

from types import MappingProxyType

from trajectory_common.mdz_policy import LOGICAL_SAFE_PROFILE

SCOPES = ('trajectory', 'mesh', 'observed-field')
MAX_CANDIDATES = 12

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
    },
}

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


def _scope(scope):
    if scope not in CANDIDATES:
        raise ValueError('Unknown catalogue scope: ' + str(scope))
    return scope


def candidates(scope):
    """Fresh JSON-compatible rows for a scope; changing them changes no policy."""
    rows = []
    for row in CANDIDATES[_scope(scope)]:
        row = dict(row, options=dict(row['options']))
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
