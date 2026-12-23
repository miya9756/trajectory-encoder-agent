"""Selection in the ``splats`` scope: a dynamic 3D Gaussian scene as a ``.tgs`` file.

A source is a fixed set of Gaussians: dense centres and rotation vectors over
every frame, and the canonical point cloud for what does not move (scale,
opacity, colour). The shared stages run once: the motion of every row, the
static rows, the stored order and the reference (appearance, static state, row
order). The candidates of the catalogue then differ in how many frames a time
block holds. Each candidate codes every block's moving centres and rotation
vectors as TEA tiled fields at their bounds (profile ``fast``: the linear
integer basis with sparse corrections), keeps the tile archives unchanged, and
must leave every tile in the subset a viewer decodes. The complete file of
each candidate is decoded afresh and audited on every original row and frame;
the one search loop keeps the smallest that passes.

The bound is Euclidean per field: ``epsilon['position']`` on every centre and
``epsilon['rotvec']`` on every rotation vector (which bounds the rotation
angle), and likewise for the optional scale and SH DC fields. Appearance is not
bounded but reported per attribute. A scene whose SH changes over time moves
only its SH DC (a field); the caller gives the rest coefficients to hold still. The row order
is not kept in the file's layout, so the caller must allow reordering; the
original order is stored and audited.

Library callers install their own process limits, as the CLI does.
"""

from __future__ import annotations

import hashlib
import json
import math
import time

from trajectory_agent.candidate_search import (
    SearchFailure,
    SearchTimeout,
    failure_fields,
    implementation_fingerprints,
    search,
)
from trajectory_common import budget, catalogue

SCOPE = 'splats'
PROFILES = catalogue.PROFILES[SCOPE]
DEFAULT_PROFILE = catalogue.DEFAULT_PROFILES[SCOPE]
MAX_CANDIDATES = catalogue.MAX_CANDIDATES
DEFAULT_WALL_SECONDS = 4 * 3600.0
MAX_WALL_SECONDS = 24 * 3600
DEFAULT_WORK_BYTES = 3 << 30
# Palette entries for SH: one per about 24 rows, a power of two from 256 to 4096.
PALETTE_ROWS_PER_ENTRY = 24
PALETTE_RANGE = (256, 4096)
DEFAULT_KMEANS_ITERS = 10
TILE_WALL_SECONDS = 120
REORDER_REQUIRED = (
    'A .tgs file stores rows static first and along a Morton curve, with the original order '
    'beside them; allow reordering explicitly (allow_reorder=True, --allow-reorder)'
)
_DEADLINE = 'Whole splat selection deadline exhausted'


class SplatSelectionFailure(SearchFailure):
    pass


class SplatSelectionTimeout(SearchTimeout):
    pass


def _labels(profile, candidates):
    if profile not in PROFILES:
        raise ValueError('Unknown splats profile: ' + str(profile))
    labels = list(PROFILES[profile]) if candidates is None else candidates
    if (
        not isinstance(labels, (list, tuple))
        or not 1 <= len(labels) <= MAX_CANDIDATES
        or any(not isinstance(label, str) for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError('candidates must be 1..%d distinct splats labels' % MAX_CANDIDATES)
    return [catalogue.candidate(SCOPE, label) for label in labels]


def palette_size(rows):
    """The default SH palette size for ``rows`` Gaussians."""
    low, high = PALETTE_RANGE
    target = max(1, rows // PALETTE_ROWS_PER_ENTRY)
    return min(high, max(low, 1 << (target.bit_length() - 1)))


def block_ranges(frames, block_frames):
    """``ceil(frames / block_frames)`` blocks of near-equal length, in order."""
    count = -(-frames // block_frames)
    return [(i * frames // count, (i + 1) * frames // count) for i in range(count)]


def gather(source, moving, start, stop):
    """Frames ``[start, stop)`` of the rows ``moving`` (stored order), float32, read in row order."""
    import numpy as np

    from trajectory_codec.splats.rows import chunk_rows

    out = np.empty((len(moving), stop - start, 3), np.float32)
    inverse = np.argsort(moving)
    step = chunk_rows(source.shape[1])
    for at in range(0, len(moving), step):
        stored = inverse[at : at + step]
        out[stored] = source[moving[stored], start:stop]
    return out


def rotvec_from_quaternions(rotation, out):
    """Fill ``out`` (rows, frames, 3) from unit quaternions (w, x, y, z), unwrapped over time.

    Each frame takes the representative ``axis * (angle + 2 pi k)`` nearest the
    previous frame's vector, so a track has no jump of 2 pi.
    """
    import numpy as np

    from trajectory_codec.splats.rows import chunk_rows

    rows, frames, _ = rotation.shape
    step = chunk_rows(frames, 4)
    for first in range(0, rows, step):
        q = np.asarray(rotation[first : first + step], np.float64)
        previous = None
        for t in range(frames):
            a = q[:, t] / np.linalg.norm(q[:, t], axis=1, keepdims=True)
            a = np.where(a[:, :1] < 0, -a, a)
            w, v = a[:, 0], a[:, 1:]
            s = np.linalg.norm(v, axis=1)
            theta = 2.0 * np.arctan2(s, w)
            small = s <= 1e-12
            axis = v / np.where(small, 1.0, s)[:, None]
            r = axis * theta[:, None]
            r[small] = 2.0 * v[small] / w[small, None]
            if previous is not None:
                k = np.rint(((axis * previous).sum(1) - theta) / (2.0 * math.pi))
                k[small] = 0.0
                near = axis * (theta + 2.0 * math.pi * k)[:, None]
                r = np.where(small[:, None], r, near)
            out[first : first + step, t] = r
            previous = r


def _field(X, name, start, stop, epsilon, *, work, wall, progress):
    """One block field as a ``.tgs`` field packet of TEA tile archives, and its plan row."""
    import numpy as np

    from trajectory_agent import tiled_field
    from trajectory_codec.splats import tiles

    began = time.monotonic()
    blob, plan = tiled_field.select_tiled_field(
        X,
        None,
        None,
        epsilon,
        profile='fast',
        order='given',
        identity_storage='compact',
        max_work_bytes=work,
        tile_wall_seconds=TILE_WALL_SECONDS,
        wall_seconds=wall,
        progress=progress,
    )
    meta, rows, archives = tiled_field._open(blob, work)
    counts, at, kinds = [], 0, {}
    for placed, archive in zip(rows, archives):
        if not np.array_equal(placed, np.arange(at, at + len(placed))):
            raise ValueError('A tile of the given order holds rows out of sequence')
        described = tiles.check_tile(archive, len(placed), stop - start, epsilon)
        key = described['storage']
        kinds[key] = kinds.get(key, 0) + 1
        counts.append(len(placed))
        at += len(placed)
    packet = tiles.pack_field(name, start, stop, epsilon, archives, counts)
    return packet, dict(
        field=name,
        start=start,
        stop=stop,
        bytes=len(packet),
        tiles=len(counts),
        storages=kinds,
        tiled_field_bytes=len(blob),
        tiled_field_audit=plan['independent_audit'],
        seconds=time.monotonic() - began,
    )


def _prepare(sources, ply, epsilon, palette_entries, kmeans_iters, deadline, report, rest=None):
    import numpy as np

    from trajectory_codec.splats import reference, rows

    started = time.monotonic()
    deviation = rows.motion(sources, deadline=deadline)
    report(dict(stage='motion', seconds=time.monotonic() - started))
    static, grids = rows.static_rows(sources, epsilon, deviation, deadline=deadline)
    position = sources['position']
    first = np.asarray(position[:, 0], np.float64)
    order = rows.stored_order(first, static)
    s = int(static.sum())
    parts = dict(
        order=reference.encode_order(order),
        attributes=None,
        static=None,
    )
    if s:
        state = {name: np.asarray(source[order[:s], 0]) for name, source in sources.items()}
        parts['static'] = reference.encode_static(state, grids)
    report(dict(stage='rows', static_rows=s, moving_rows=len(order) - s))
    parts['attributes'], appearance = reference.encode_attributes(
        ply,
        order,
        palette_entries=palette_entries,
        iterations=kmeans_iters,
        deadline=deadline,
        scale_field='scale' in sources,
        dc_field='dc' in sources,
        rest=rest,
    )
    low = np.percentile(first, 0.5, axis=0)
    high = np.percentile(first, 99.5, axis=0)
    shared = dict(
        static_rows=s,
        moving_rows=len(order) - s,
        static_candidates=len(rows.static_candidates(deviation, epsilon)),
        motion={
            name + suffix: float(f(values))
            for name, values in deviation.items()
            for suffix, f in (('_max', np.max), ('_median', np.median))
        },
        appearance=appearance,
        reference_bytes={k: (0 if v is None else len(v)) for k, v in parts.items()},
        seconds=time.monotonic() - started,
    )
    bounds = dict(min=[float(v) for v in low], max=[float(v) for v in high])
    return order, s, parts, shared, bounds


def select_splat_encoder(
    position,
    rotvec,
    ply,
    epsilon,
    *,
    times=None,
    fps=30.0,
    camera=None,
    scale=None,
    dc=None,
    rest=None,
    allow_reorder=False,
    palette_entries=None,
    kmeans_iters=DEFAULT_KMEANS_ITERS,
    profile=DEFAULT_PROFILE,
    candidates=None,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=DEFAULT_WALL_SECONDS,
    progress=None,
):
    """Measure the requested candidates; return ``(file bytes, plan)``.

    ``position`` and ``rotvec`` are float32 ``(rows, frames, 3)`` arrays (memory
    maps are read in row chunks), rows in the point cloud's order; ``ply`` is
    ``trajectory_codec.splats.ply.read`` of that cloud. ``scale``, for a scene
    whose Gaussians change size, is the linear scale a renderer squares (signed),
    of the same shape, with its own bound ``epsilon['scale']``. ``dc``, for a scene
    whose base colour changes, is the SH DC (r, g, b) over time, of the same shape,
    with ``epsilon['dc']``; it needs ``rest`` (rows, 3, k), the SH rest coefficients
    the file holds still in place of the cloud's (as a rule their time mean). Byte ties
    keep the earlier candidate; a failed candidate is recorded and never wins.
    """
    import numpy as np

    from trajectory_codec.splats import audit, container

    started = time.monotonic()
    if allow_reorder is not True:
        raise PermissionError(REORDER_REQUIRED)
    budget.work_bytes(max_work_bytes)
    deadline = started + budget.wall_seconds(wall_seconds, maximum=MAX_WALL_SECONDS)
    if progress is not None and not callable(progress):
        raise ValueError('progress must be an observational callable or None')
    if (
        getattr(position, 'ndim', 0) != 3
        or position.shape[2] != 3
        or rotvec.shape != position.shape
        or position.dtype != np.float32
        or rotvec.dtype != np.float32
    ):
        raise ValueError('position and rotvec must be float32 (rows, frames, 3) of one shape')
    if scale is not None and (scale.shape != position.shape or scale.dtype != np.float32):
        raise ValueError('scale must be float32 of the shape of position')
    if dc is not None and (dc.shape != position.shape or dc.dtype != np.float32):
        raise ValueError('dc must be float32 of the shape of position')
    if (dc is None) != (rest is None):
        raise ValueError('A dc field needs the rest coefficients held still, and only it does')
    if rest is not None and (rest.shape != ply['rest'].shape or not np.isfinite(rest).all()):
        raise ValueError('rest must be finite and of the shape of the cloud\'s rest coefficients')
    sources = dict(position=position, rotvec=rotvec)
    if scale is not None:
        sources['scale'] = scale
    if dc is not None:
        sources['dc'] = dc
    n, frames, _ = position.shape
    if len(ply['xyz']) != n:
        raise ValueError('The point cloud has %d rows, the fields %d' % (len(ply['xyz']), n))
    if set(epsilon) != set(sources) or not all(
        isinstance(v, float) and math.isfinite(v) and v > 0 for v in epsilon.values()
    ):
        raise ValueError(
            'epsilon must give a positive finite bound for every field: ' + ', '.join(sources)
        )
    epsilon = {name: epsilon[name] for name in sources}
    clock = np.arange(frames, dtype=np.float64) if times is None else np.asarray(times)
    if clock.shape != (frames,) or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
        raise ValueError('times must ascend, one per frame')
    if not (isinstance(fps, (int, float)) and math.isfinite(fps) and fps > 0):
        raise ValueError('fps must be positive')
    if camera is not None:
        json.dumps(camera, allow_nan=False)
    definitions = _labels(profile, candidates)
    if palette_entries is None:
        palette_entries = palette_size(n)
    fingerprints = implementation_fingerprints()

    def expired():
        return time.monotonic() >= deadline

    def report(snapshot):
        if progress is not None:
            progress(json.loads(json.dumps(snapshot, allow_nan=False)))

    plan = dict(
        schema='splat-selection-v1',
        scope=SCOPE,
        status='running',
        profile=profile if candidates is None else None,
        requested_candidates=[row['label'] for row in definitions],
        selection_basis='smallest complete file whose every row and frame passed a fresh audit; '
        'stable order ties',
        contract=dict(
            position='Euclidean distance at most epsilon.position on every row and frame',
            rotvec='Euclidean distance at most epsilon.rotvec on every row and frame '
            '(the rotation angle is at most as large)',
            appearance='codebooks and a palette, error reported per attribute',
            order='stored static first and along a Morton curve; the original order is stored',
            coverage='strict: every row and frame kept',
            **(
                {'scale': 'Euclidean distance at most epsilon.scale on every row and frame'}
                if scale is not None
                else {}
            ),
            **(
                {
                    'dc': 'Euclidean distance at most epsilon.dc on every row and frame',
                    'sh_rest': 'held still: the given rest coefficients in a palette, '
                    'error reported against them',
                }
                if dc is not None
                else {}
            ),
        ),
        epsilon=dict(epsilon),
        options=dict(palette_entries=palette_entries, kmeans_iters=kmeans_iters, fps=fps),
        source=dict(rows=n, frames=frames, sh_degree=None),
        limits=dict(
            max_work_bytes=max_work_bytes,
            wall_seconds=wall_seconds,
            threads=1,
            hard_process_limits='caller must enforce CPU, affinity and address-space caps',
        ),
        source_code_sha256=fingerprints,
        shared=None,
        candidates=[],
        selected=None,
        elapsed_seconds=0.0,
    )
    from trajectory_codec.splats.ply import sh_degree

    plan['source']['sh_degree'] = sh_degree(ply['rest'])
    try:
        order, s, reference_parts, shared, bounds = _prepare(
            sources, ply, epsilon, palette_entries, kmeans_iters, deadline, report, rest=rest
        )
        plan['shared'] = shared
        report(dict(stage='shared', **{k: v for k, v in shared.items() if k != 'appearance'}))
        moving = order[s:]
        index_base = dict(
            format='tgs',
            version=container.VERSION,
            kind=container.KIND,
            rows=n,
            static_rows=s,
            frames=frames,
            times=[float(t) for t in clock],
            fps=float(fps),
            sh_degree=plan['source']['sh_degree'],
            epsilon=dict(epsilon),
            static_rule=container.static_rule(tuple(sources)),
            bounds=bounds,
            camera=camera,
        )

        def begin(definition, best):
            if expired():
                raise TimeoutError(_DEADLINE)
            row = dict(definition, status='pending', passed=False, complete_bytes=None)
            row['_began'] = time.perf_counter()
            return row

        def trial(definition, row, best):
            length = definition['options']['block_frames']
            parts = [('attributes', reference_parts['attributes'])]
            ref = dict(attributes='attributes', order='order')
            if s:
                parts.append(('static', reference_parts['static']))
                ref['static'] = 'static'
            blocks, fields = [], []
            if len(moving):
                for b, (first, last) in enumerate(block_ranges(frames, length)):
                    block = dict(start=first, stop=last)
                    for name, source in sources.items():
                        if expired():
                            raise TimeoutError(_DEADLINE)
                        X = gather(source, moving, first, last)
                        packet, info = _field(
                            X,
                            name,
                            first,
                            last,
                            epsilon[name],
                            work=max_work_bytes,
                            wall=min(3600.0, max(1.0, deadline - time.monotonic())),
                            progress=None,
                        )
                        X = None
                        label = 'b%04d.%s' % (b, name)
                        parts.append((label, packet))
                        block[name] = label
                        fields.append(info)
                        report(
                            dict(
                                stage='field',
                                candidate=definition['label'],
                                **{k: v for k, v in info.items() if k != 'tiled_field_audit'},
                            )
                        )
                    blocks.append(block)
            parts.append(('order', reference_parts['order']))
            blob = container.pack(dict(index_base, reference=ref, blocks=blocks), parts)
            encoded = time.perf_counter()
            measured = audit.audit(
                blob, position, rotvec, ply, scale=scale, dc=dc, rest=rest, deadline=deadline
            )
            if not measured['audit_passed']:
                raise ValueError('The decoded file exceeds a bound: %s' % json.dumps(measured))
            row.update(
                status='pass',
                passed=True,
                complete_bytes=len(blob),
                file_sha256=hashlib.sha256(blob).hexdigest(),
                blocks=len(blocks),
                fields=fields,
                audit=measured,
                encode_seconds=encoded - row['_began'],
                verified_encode_seconds=time.perf_counter() - row.pop('_began'),
            )
            return blob, dict(label=definition['label']), None

        def failed(definition, row, error):
            row.update(
                status='budget_failure'
                if isinstance(error, (MemoryError, TimeoutError))
                else 'failed',
                passed=False,
                complete_bytes=None,
                attempted_seconds=time.perf_counter() - row.pop('_began', time.perf_counter()),
                **failure_fields(error),
            )

        def recorded(row):
            plan['elapsed_seconds'] = time.monotonic() - started
            report(
                dict(
                    stage='candidate',
                    label=row['label'],
                    status=row['status'],
                    complete_bytes=row['complete_bytes'],
                )
            )

        best = search(
            definitions,
            plan['candidates'],
            begin=begin,
            trial=trial,
            failed=failed,
            expired=expired,
            recorded=recorded,
            deadline_message=_DEADLINE,
        )
    except TimeoutError as error:
        plan.update(status='timed-out', error=str(error)[:2048])
        raise SplatSelectionTimeout(str(error), plan) from error
    except Exception as error:
        plan.update(status='failed', **failure_fields(error))
        raise SplatSelectionFailure(str(error), plan) from error
    if best.blob is None:
        plan.update(status='failed', error='No candidate passed')
        raise SplatSelectionFailure('No splats candidate passed', plan)
    plan.update(
        status='selected',
        selected=best.info['label'],
        complete_bytes=len(best.blob),
        elapsed_seconds=time.monotonic() - started,
    )
    return best.blob, plan
