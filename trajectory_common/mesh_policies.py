"""Finite metadata-only native mesh policies shared by discovery and execution."""

from __future__ import annotations

from types import MappingProxyType

_ROWS = (
    dict(label='lossless', method='raw-zstd', options={}),
    dict(label='delta', method='delta', options={}),
    dict(label='delta2', method='delta2', options={}),
    dict(label='temporal', method='greedy-mixed', options={'storage_layout': 'auto-bitplanes'}),
    dict(
        label='grouped-motion',
        method='grouped-sparse',
        options={'storage_layout': 'auto-bitplanes', 'ordering_mode': 'motion'},
    ),
    dict(label='affine', method='affine-field', options={}),
    dict(label='basis', method='spatial-basis', options={}),
    dict(label='control', method='control-field', options={}),
    dict(label='rigid', method='rigid-groups', options={}),
    dict(label='pca', method='pca', options={}),
    dict(label='mesh-graph', method='mesh-graph', options={}),
)
CANDIDATES = tuple(
    MappingProxyType(dict(row, options=MappingProxyType(row['options']))) for row in _ROWS
)
PROFILES = MappingProxyType(
    {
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
        'thorough': tuple(row['label'] for row in _ROWS),
    }
)


def candidate_descriptions():
    """Return detached JSON-compatible policy rows; callers cannot mutate policy."""
    return [dict(row, options=dict(row['options'])) for row in CANDIDATES]
