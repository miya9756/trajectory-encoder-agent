"""Finite observed-field policies shared by discovery and execution.

This module contains no numerical imports, dependency probing or execution.
"""

from __future__ import annotations

from types import MappingProxyType
from trajectory_common.mdz_policy import LOGICAL_SAFE_PROFILE

_ROWS = (
    dict(label='native-delta', engine='native', method='delta', options={}),
    dict(
        label='native-temporal',
        engine='native',
        method='greedy-mixed',
        options=dict(storage_layout='auto-bitplanes'),
    ),
    dict(
        label='native-grouped-motion',
        engine='native',
        method='grouped-sparse',
        options=dict(storage_layout='auto-bitplanes', ordering_mode='motion'),
    ),
    dict(
        label='native-grouped-plas',
        engine='native',
        method='grouped-sparse',
        options=dict(storage_layout='auto-bitplanes', ordering_mode='plas'),
    ),
    dict(label='native-affine', engine='native', method='affine-field', options={}),
    dict(label='mdz', engine='author', family='mdz', profile=LOGICAL_SAFE_PROFILE, options={}),
    dict(
        label='mdz-morton',
        engine='mdz-spatial',
        family='mdz',
        profile='morton',
        options=dict(model_storage='auto-bitplanes'),
    ),
    dict(
        label='mdz-lattice',
        engine='mdz-spatial',
        family='mdz',
        profile='lattice',
        options=dict(model_storage='auto-bitplanes'),
    ),
    dict(
        label='mdz-morton-lattice',
        engine='mdz-spatial',
        family='mdz',
        profile='morton-lattice',
        options=dict(model_storage='auto-bitplanes'),
    ),
    dict(label='hrtc', engine='author', family='hrtc', profile='qp25', options={}),
    dict(label='native-delta2', engine='native', method='delta2', options={}),
    dict(label='native-raw', engine='native', method='raw-zstd', options={}),
    dict(label='plas-hevc', engine='hevc', family='hevc', options=dict(ordering='plas-cpu')),
    dict(label='plas-hevc-cuda', engine='hevc', family='hevc', options=dict(ordering='plas-cuda')),
)
CANDIDATES = tuple(
    MappingProxyType(dict(row, options=MappingProxyType(row['options']))) for row in _ROWS
)
PROFILES = MappingProxyType(
    {
        'quick': ('native-delta', 'native-temporal', 'mdz', 'hrtc'),
        'balanced': tuple(row['label'] for row in _ROWS[:10]),
        'thorough': tuple(row['label'] for row in _ROWS[:12]),
        'with-video': tuple(row['label'] for row in _ROWS[:10]) + ('plas-hevc',),
        'with-video-cuda': tuple(row['label'] for row in _ROWS[:10]) + ('plas-hevc-cuda',),
    }
)


def candidate_descriptions():
    """Return fresh JSON-compatible descriptions; changing them changes no policy."""
    return [
        dict(
            row,
            options=dict(row['options']),
            source_dtypes=['float32', 'float64']
            if row['engine'] in ('native', 'hevc')
            else ['float32'],
        )
        for row in CANDIDATES
    ]


def candidate_description(label):
    for row in candidate_descriptions():
        if row['label'] == label:
            return row
    raise ValueError('Unknown observed-field candidate: ' + str(label))
