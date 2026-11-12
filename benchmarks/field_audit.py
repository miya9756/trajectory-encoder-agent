"""Shared exact-field evidence mechanics, independent of study quality policy.

Field loading/hashing is shared by source-bound complete-field studies. The
caller owns the allowed inputs, normalizer and error ceiling. No numerical
library is imported until an operation is called.
"""

from __future__ import annotations
import hashlib
import json
import math


def record_hash(record):
    import numpy as np

    total = hashlib.sha256()
    fields = {}
    for name in ('positions', 'times', 'valid', 'track_ids', 'organ_labels', 'triangles'):
        value = getattr(record, 'labels' if name == 'organ_labels' else name, None)
        total.update(name.encode())
        if value is None:
            total.update(b'none')
            fields[name] = None
            continue
        component = hashlib.sha256()
        for first in range(0, len(value), 32):
            component.update(memoryview(np.ascontiguousarray(value[first : first + 32])).cast('B'))
        item = dict(shape=list(value.shape), dtype=value.dtype.str, sha256=component.hexdigest())
        fields[name] = item
        total.update(json.dumps(item, sort_keys=True, separators=(',', ':')).encode())
    return total.hexdigest(), fields


def source_arrays(case, *, max_work_bytes=256 << 20):
    import numpy as np

    if type(max_work_bytes) is not int or not 1 << 20 <= max_work_bytes <= 256 << 20:
        raise ValueError('Field workspace must be 1..256 MiB')
    n, t, dimensions = case['source_shape']
    if (
        type(n) is not int
        or type(t) is not int
        or dimensions != 3
        or not 1 <= n <= 8192
        or not 1 <= t <= 4096
        or n * t > 1_048_576
    ):
        raise ValueError('Original study field exceeds declared sample bounds')
    source_bytes = sum(
        case['input_files'][key]['bytes']
        for key in case['semantic_files'].values()
        if key is not None
    )
    if source_bytes * 6 + (16 << 20) > max_work_bytes:
        raise MemoryError('Original field loading/audit copies exceed declared workspace')
    values = {
        name: np.load(case['input_files'][key]['path'], allow_pickle=False)
        for name, key in case['semantic_files'].items()
        if key is not None
    }
    x = values['positions']
    n, t, _ = case['source_shape']
    if list(x.shape) != case['source_shape'] or x.dtype.str != case['source_dtype']:
        raise ValueError('Frozen source shape/dtype differs')
    if values['times'].dtype != np.float64 or values['times'].shape != (t,):
        raise ValueError('Original clock differs')
    if 'valid' not in values:
        values['valid'] = np.ones((n, t), bool)
    if (
        values['valid'].dtype != np.bool_
        or values['valid'].shape != (n, t)
        or int(values['valid'].sum()) != case['visibility']['visible_samples']
    ):
        raise ValueError('Original observation scope differs')
    if case['record_scope'] == 'observed':
        values['track_ids'] = np.arange(n, dtype='<u4')
        if values['organ_labels'].dtype.str != '<i4':
            raise ValueError('Signed source labels changed')
    elif not values['valid'].all() or values['triangles'].shape != (case['topology']['faces'], 3):
        raise ValueError('Original fixed-topology scope differs')
    return values


def initial_diagonal(values, case):
    import numpy as np

    initial = values['positions'][values['valid'][:, 0], 0].astype(np.float64)
    if not len(initial) or not np.isfinite(initial).all():
        raise ValueError('Original frame0 normalizer requires finite observed samples')
    diagonal = float(np.linalg.norm(initial.max(axis=0) - initial.min(axis=0)))
    if not math.isclose(diagonal, case['initial_bbox_diagonal'], rel_tol=2e-15, abs_tol=0):
        raise ValueError('Original frame0 normalizer changed')
    return diagonal


def full_audit(values, record, case, epsilon, *, max_work_bytes=256 << 20):
    """Audit the exact declared record; study-specific thresholds stay outside."""
    if case['record_scope'] == 'observed':
        if getattr(record, 'triangles', None) is not None:
            raise ValueError('Observed record invented mesh topology')
        from trajectory_agent.observed import audit_record

        quality = audit_record(
            values['positions'],
            values['times'],
            values['valid'],
            record,
            epsilon,
            track_ids=values['track_ids'],
            organ_labels=values['organ_labels'],
        )
    elif case['record_scope'] == 'mesh':
        if any(getattr(record, k, None) is not None for k in ('valid', 'track_ids', 'labels')):
            raise ValueError('Mesh record invented observed-field attributes')
        from trajectory_codec.mesh.mesh_identity import audit_record

        quality = audit_record(
            values['positions'],
            values['times'],
            values['triangles'],
            epsilon,
            record,
            max_work_bytes=max_work_bytes,
            normal_diagnostics=False,
        )
        quality = dict(
            quality,
            visible_samples=len(values['positions']) * values['positions'].shape[1],
            source_dtype=values['positions'].dtype.str,
            exact_original_timestamps=True,
            exact_original_topology=True,
            exact_original_identities=True,
        )
    else:
        raise ValueError('Unknown declared complete-field observation scope')
    if not quality['audit_passed'] or not quality['full_coverage']:
        raise ValueError('Complete original-source audit failed')
    return quality
