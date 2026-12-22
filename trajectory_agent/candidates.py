"""One way to run any catalogue candidate on any field.

``encode(row, source, epsilon, ...)`` is the single place where a catalogue row
meets an encoder. It looks at the row's ``engine`` and the source field's scope
and calls the matching codec with that codec's own signature, so the selectors
never import an encoder themselves. It only encodes: the caller must freshly
decode and audit the returned bytes before accepting them.

``unavailable(row, source, ...)`` says, without running anything, why a row
cannot run here (missing binary, wrong dtype, missing CUDA helper).

Numerical modules are imported inside the functions.
"""

from __future__ import annotations

import os
from pathlib import Path
from trajectory_common import platform_limits as resource

from trajectory_common.archive_registry import MAX_DECODER_BINARY_BYTES
from trajectory_common.budget import DEFAULT_WORK_BYTES

MAX_PLAS_PYTHON_BINARY_BYTES = 64 << 20
CUDA_MEMORY_BYTES = 512 << 20
CUDA_HELPER_ADDRESS_SPACE_BYTES = 8 << 30
AUTHOR_WALL_SECONDS = 88.0


def _executable(path, limit):
    path = Path(path).resolve(strict=True)
    return path.is_file() and os.access(path, os.X_OK) and 0 < path.stat().st_size <= limit


def unavailable(row, source, binaries, plas_python=None):
    """``None`` if the row can run on ``source``, else ``(reason, message)``."""
    engine = row['engine']
    if engine in ('native', 'mesh-graph'):
        return None
    if engine == 'primitives':
        from importlib.util import find_spec

        if find_spec('PIL') is None:
            return ('missing_dependency', 'The primitives scope needs Pillow with WebP')
        return None
    if engine != 'hevc' and source.positions.dtype.str != '<f4':
        return (
            'incompatible_dtype',
            'Optional authored candidates require original float32 positions',
        )
    if row.get('residual') == 'sparse':
        # An exact base with sparse corrections is native: no program to supply.
        return None
    family = row['family']
    if family not in binaries:
        return ('missing_dependency', 'No explicit caller-provided ' + family + ' decoder binary')
    try:
        if not _executable(binaries[family], MAX_DECODER_BINARY_BYTES[family]):
            return (
                'unavailable_dependency',
                'Configured author binary is not a bounded installed executable',
            )
    except (OSError, ValueError):
        return ('unavailable_dependency', 'Configured author binary is unavailable')
    if engine == 'hevc' and row['options']['ordering'] == 'plas-cuda':
        if plas_python is None:
            return (
                'missing_dependency',
                'PLAS CUDA requires explicit caller-provided plas_python with CUDA PyTorch and upstream PLAS; no CPU fallback',
            )
        try:
            if not _executable(plas_python, MAX_PLAS_PYTHON_BINARY_BYTES):
                return (
                    'unavailable_dependency',
                    'Configured PLAS Python is not a bounded installed executable',
                )
        except (OSError, ValueError):
            return (
                'unavailable_dependency',
                'Configured PLAS Python is unavailable; no CPU fallback',
            )
        hard = resource.getrlimit(resource.RLIMIT_AS)[1]
        if hard != resource.RLIM_INFINITY and hard < CUDA_HELPER_ADDRESS_SPACE_BYTES:
            return (
                'insufficient_process_memory',
                'PLAS CUDA helper requires an explicitly declared >=8192 MiB hard address-space cap; CPU defaults remain 768 MiB and no cap is raised automatically',
            )
    return None


def _wall(wall):
    return AUTHOR_WALL_SECONDS if wall is None else min(AUTHOR_WALL_SECONDS, wall)


def _native_mesh(row, source, epsilon, work, batch_tracks):
    import numpy as np
    from trajectory_codec import api, container
    from trajectory_codec.mesh import mesh_archive

    x = source.positions
    packets, used = [], {}
    for first in range(0, len(x), batch_tracks):
        chunk = x[first : first + batch_tracks]
        packet = api.encode(
            chunk,
            source.times,
            np.ones(chunk.shape[:2], dtype=bool),
            epsilon,
            row['method'],
            threads=1,
            max_work_bytes=work,
            verify=False,
            **row['options'],
        )
        packets.append(packet)
        actual = container.packet_info(packet)['metadata']['method']
        used[actual] = used.get(actual, 0) + 1
    native = mesh_archive.native_archive(
        packets, x.shape, x.dtype.str, batch_tracks=batch_tracks, max_work_bytes=work
    )
    blob = mesh_archive.pack_mesh(native, source.triangles, max_work_bytes=work)
    return blob, dict(packet_count=len(packets), packet_codecs=used)


def staged_member(row):
    """The module and profile that realize one staged mesh pipeline.

    A stage path maps onto the four MDZ mesh compositions: no base and no
    order is plain MDZ, an order alone or a base stack alone has its own
    module, and both together use the ordered wrapper around the base module.
    """
    order, bases, residual = row['order'], tuple(row['bases']), row['residual']
    if residual == 'sparse':
        return 'sparse_archive', '-'.join(bases)
    if residual != 'mdz':
        raise ValueError('Unknown residual coder in a staged pipeline: ' + str(residual))
    if not bases:
        return (
            ('reference_mdz', 'adp-full') if order == 'given' else ('reference_mdz_ordered', order)
        )
    base = '-'.join(bases)
    if order == 'given':
        return 'reference_mdz_models', base
    return 'reference_mdz_ordered_models', order + '-' + base


def _staged_mesh(row, source, epsilon, binaries, work, wall, reuse):
    import importlib

    if source.scope != 'mesh':
        raise ValueError('A staged pipeline needs a complete mesh')
    name, profile = staged_member(row)
    if row['residual'] == 'sparse':
        return _sparse(row, source, epsilon, work, reuse, triangles=source.triangles)
    module = importlib.import_module('trajectory_codec.author.' + name)
    options = dict(row['options'])
    if not row['bases']:
        options.pop('model_storage', None)
    return module.encode_candidate(
        source.positions,
        source.times,
        source.triangles,
        epsilon,
        binary=binaries[row['family']],
        profile=profile,
        max_work_bytes=work,
        wall_seconds=_wall(wall),
        normal_diagnostics=False,
        _context=reuse,
        **options,
    )


def _sparse(row, source, epsilon, work, reuse=None, **members):
    """An exact base with sparse corrections, on a mesh or on an observed field."""
    from trajectory_codec import sparse_archive

    return sparse_archive.encode_candidate(
        source.positions,
        source.times,
        source.valid,
        epsilon,
        order=row['order'],
        base='-'.join(row['bases']),
        max_work_bytes=work,
        reuse=reuse,
        **members,
    )


def _author_observed(row, source, epsilon, binaries, common, wall):
    from trajectory_codec.author import reference_observed

    family, profile = row['family'], row['profile']
    if family == 'mdz':
        from trajectory_common.mdz_policy import LOGICAL_SAFE_PROFILE, SAFE_PROFILE

        if profile != LOGICAL_SAFE_PROFILE:
            raise ValueError('Observed selector MDZ requests must use the explicit safety policy')
        profile = reference_observed.safe_mdz_profile(source.valid)
    blob, metrics = reference_observed.encode_candidate(
        source.positions,
        source.times,
        source.valid,
        epsilon,
        method=family,
        binary=binaries[family],
        profile=profile,
        wall_seconds=_wall(wall),
        identity_storage=row['options'].get('identity_storage', 'legacy'),
        **common,
    )
    if family == 'mdz':
        metrics = dict(
            metrics,
            requested_profile=LOGICAL_SAFE_PROFILE,
            effective_profile=profile,
            profile_selection_reason=(
                'existing batch10 avoids the authored adaptive full-batch probe for an eligible 11..18-frame visibility group'
                if profile == SAFE_PROFILE
                else 'all author-eligible visibility groups have safe full-batch probe lengths'
            ),
        )
    return blob, metrics


def encode(
    row,
    source,
    epsilon,
    *,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=None,
    binaries=None,
    plas_python=None,
    batch_tracks=128,
    threads=1,
    scope=None,
    reuse=None,
):
    """Encode ``source`` (a Field) with one catalogue row; return ``(bytes, metrics)``.

    The result is unverified. ``metrics`` holds whatever the codec reports.
    ``scope`` overrides the scope read from the field's members. ``reuse`` is a
    selection's own bounded cache of orders, triangle packets and shared bases
    (staged and sparse rows); with or without it the bytes are the same.
    """
    engine, options = row['engine'], dict(row['options'])
    scope = source.scope if scope is None else scope
    binaries = binaries or {}
    if engine == 'primitives':
        # ``source`` is a scene prepared once per selection; ``epsilon`` does not apply.
        if scope != 'primitives':
            raise ValueError('Candidate %s needs a prepared primitive scene' % row['label'])
        import time

        from trajectory_codec.primitives import stream_archive

        deadline = None if wall_seconds is None else time.monotonic() + wall_seconds
        return stream_archive.encode(source, order=row['order'], deadline=deadline)
    if engine == 'mesh-graph':
        from trajectory_codec.mesh import mesh_graph

        blob = mesh_graph.encode(
            source.positions,
            source.times,
            source.triangles,
            epsilon,
            max_work_bytes=max_work_bytes,
            **options,
        )
        return blob, dict(packet_count=1, packet_codecs={'mesh-graph': 1})
    if engine == 'staged':
        return _staged_mesh(row, source, epsilon, binaries, max_work_bytes, wall_seconds, reuse)
    if engine == 'native' and scope == 'mesh':
        return _native_mesh(row, source, epsilon, max_work_bytes, batch_tracks)
    if engine == 'native' and scope == 'points':
        from trajectory_codec import api

        blob = api.encode(
            source.positions,
            source.times,
            source.valid,
            epsilon,
            method=row['method'],
            threads=threads,
            max_work_bytes=max_work_bytes,
            verify=False,
            **options,
        )
        return blob, {}
    if scope != 'observed':
        raise ValueError('Candidate %s cannot encode a %s field' % (row['label'], scope))
    common = dict(
        track_ids=source.track_ids, organ_labels=source.labels, max_work_bytes=max_work_bytes
    )
    if engine == 'sparse':
        return _sparse(
            row,
            source,
            epsilon,
            max_work_bytes,
            reuse,
            track_ids=source.track_ids,
            organ_labels=source.labels,
        )
    if engine == 'native':
        from trajectory_codec import observed_archive

        return observed_archive.encode_candidate(
            source.positions,
            source.times,
            source.valid,
            epsilon,
            method=row['method'],
            options=options,
            batch_tracks=batch_tracks,
            threads=1,
            **common,
        )
    if engine == 'mdz-spatial':
        from trajectory_codec.author import reference_observed_mdz

        return reference_observed_mdz.encode_candidate(
            source.positions,
            source.times,
            source.valid,
            epsilon,
            binary=binaries['mdz'],
            profile=row['profile'],
            wall_seconds=_wall(wall_seconds),
            **common,
            **options,
        )
    if engine == 'hevc':
        from trajectory_codec.video import reference_hevc

        if options['ordering'] == 'plas-cuda':
            options.update(plas_python=plas_python, gpu_memory_bytes=CUDA_MEMORY_BYTES)
        return reference_hevc.encode(
            source.positions,
            source.times,
            source.valid,
            epsilon,
            binary=binaries['hevc'],
            wall_seconds=_wall(wall_seconds),
            threads=1,
            **common,
            **options,
        )
    if engine == 'author':
        return _author_observed(row, source, epsilon, binaries, common, wall_seconds)
    raise ValueError('Unknown candidate engine: ' + str(engine))
