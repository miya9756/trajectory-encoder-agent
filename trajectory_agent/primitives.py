"""Selection in the ``primitives`` scope: a 4EVER scene as a streamable ``.4evs`` archive.

A source is a ``.4ever`` file of dynamic 4D ellipsoids (FEVER4D). Its shared
stages run once: parsing, the SH palette (fitted on the source order) and the
lifespan blocks. The candidates of the catalogue then differ only in the order
of the primitives inside each block. Each is encoded, decoded afresh from its
bytes and audited on every primitive (``trajectory_codec.primitives.audit``);
the one search loop keeps the smallest that passes, and the winner is decoded
and audited once more.

The acceptance is per attribute, not a Euclidean ``epsilon``: the header and
every geometry, opacity and base-colour code are kept bit-exactly; the SH
codes are kept exactly (``sh='raw'``) or replaced by their palette entry
(``sh='palette'``), whose error is measured and reported. A
``position_bound`` relaxes one attribute under its own contract: each spatial
mean may move within the bound (in scene units, or as a fraction of the
primitive's smallest spatial scale), and the audit checks every one against
its source. The primitive order
is not kept, so the caller must allow reordering explicitly: the viewer's
stochastic transparency draws its samples in primitive order, so a reordered
scene renders with other sampling noise.

Library callers install their own process limits, as the CLI does.
"""

from __future__ import annotations

import hashlib
import json
import time

from trajectory_agent.candidate_search import (
    SKIPPED,
    SearchFailure,
    SearchTimeout,
    failure_fields,
    implementation_fingerprints,
    search,
)
from trajectory_common import budget, catalogue
from trajectory_common.contracts import PRIMITIVES_BOUNDED_CONTRACT, PRIMITIVES_CONTRACT

SCOPE = 'primitives'
PROFILES = catalogue.PROFILES[SCOPE]
DEFAULT_PROFILE = catalogue.DEFAULT_PROFILES[SCOPE]
MAX_CANDIDATES = catalogue.MAX_CANDIDATES
MAX_SOURCE_BYTES = 1 << 30
DEFAULT_WALL_SECONDS = 3600.0
MAX_WALL_SECONDS = 6 * 3600
DEFAULT_WORK_BYTES = 3 << 30
REORDER_REQUIRED = (
    'A .4evs archive does not keep the order of the primitives; '
    'allow reordering explicitly (allow_reorder=True, --allow-reorder)'
)
_DEADLINE = 'Whole primitive selection deadline exhausted'


class PrimitiveSelectionFailure(SearchFailure):
    pass


class PrimitiveSelectionTimeout(SearchTimeout):
    pass


def _labels(profile, candidates):
    if profile not in PROFILES:
        raise ValueError('Unknown primitives profile: ' + str(profile))
    labels = list(PROFILES[profile]) if candidates is None else candidates
    if (
        not isinstance(labels, (list, tuple))
        or not 1 <= len(labels) <= MAX_CANDIDATES
        or any(not isinstance(label, str) for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError('candidates must be 1..%d distinct primitives labels' % MAX_CANDIDATES)
    return [catalogue.candidate(SCOPE, label) for label in labels]


def _webp():
    """None when Pillow can write lossless WebP here, else why not."""
    try:
        from PIL import features
    except ImportError:
        return 'Pillow is not installed: pip install -e ".[primitives]"'
    if not features.check('webp'):
        return 'This Pillow has no WebP support'
    return None


def preflight(
    source,
    *,
    sh='palette',
    palette_size=65536,
    position_bound=None,
    max_work_bytes=DEFAULT_WORK_BYTES,
):
    """What a selection on ``source`` would hold, without running it; MemoryError if over budget."""
    from trajectory_codec.primitives import fever4d, stream_archive

    if not isinstance(source, bytes) or not 0 < len(source) <= MAX_SOURCE_BYTES:
        raise ValueError('The source must be the bytes of a .4ever file of at most 1 GiB')
    h, _, _, _ = fever4d.parse(source)
    need = stream_archive.workspace(
        h['n'],
        h['levels'],
        sh=sh,
        palette_size=min(palette_size, h['n']),
        source_bytes=len(source),
        position_bound=position_bound is not None,
    )
    if need['total'] > max_work_bytes:
        raise MemoryError(
            'This scene needs %d MiB of declared workspace (it was given %d MiB)'
            % (-(-need['total'] // (1 << 20)), max_work_bytes >> 20)
        )
    return h, need


def select_primitive_encoder(
    source,
    *,
    allow_reorder=False,
    sh='palette',
    palette_size=65536,
    kmeans_iters=5,
    segment_frames=30,
    position_bound=None,
    position_bound_unit='scene',
    profile=DEFAULT_PROFILE,
    candidates=None,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=DEFAULT_WALL_SECONDS,
    progress=None,
):
    """Measure the requested candidates on a ``.4ever`` file; return ``(archive, plan)``.

    ``position_bound`` (with ``position_bound_unit``, ``'scene'`` or
    ``'smallest-axis'``) lets each spatial mean move within it, under the
    bounded-centres contract; None keeps every geometry code bit-exact.
    Byte ties keep the earlier candidate. A failed candidate is recorded and
    never wins. Without a passing candidate the plan travels with the raised
    ``PrimitiveSelectionFailure`` (or ``PrimitiveSelectionTimeout``).
    """
    from trajectory_agent import candidates as adapter
    from trajectory_codec.primitives import audit, bounded_positions, stream_archive

    started = time.monotonic()
    if allow_reorder is not True:
        raise PermissionError(REORDER_REQUIRED)
    budget.work_bytes(max_work_bytes)
    deadline = started + budget.wall_seconds(wall_seconds, maximum=MAX_WALL_SECONDS)
    if sh not in stream_archive.SH_MODES:
        raise ValueError('sh must be palette or raw')
    if position_bound is not None:
        position_bound, position_bound_unit = bounded_positions.check(
            position_bound, position_bound_unit
        )
    if progress is not None and not callable(progress):
        raise ValueError('progress must be an observational callable or None')
    definitions = _labels(profile, candidates)
    missing = _webp()
    if missing is not None:
        raise RuntimeError(missing)
    h, need = preflight(
        source,
        sh=sh,
        palette_size=palette_size,
        position_bound=position_bound,
        max_work_bytes=max_work_bytes,
    )
    fingerprints = implementation_fingerprints()

    def expired():
        return time.monotonic() >= deadline

    def report(snapshot):
        if progress is not None:
            progress(json.loads(json.dumps(snapshot, allow_nan=False)))

    plan = dict(
        schema='primitive-selection-v1',
        scope=SCOPE,
        contract_id=PRIMITIVES_CONTRACT if position_bound is None else PRIMITIVES_BOUNDED_CONTRACT,
        status='running',
        profile=profile if candidates is None else None,
        requested_candidates=[row['label'] for row in definitions],
        selection_basis='smallest freshly decoded complete archive whose every primitive passed the audit; stable order ties',
        contract=dict(
            header='bit-exact',
            geometry='bit-exact: fp16 means, temporal means, quaternions, spatial and temporal scales'
            if position_bound is None
            else 'fp16 spatial means within %g %s of the source (Euclidean); temporal means, quaternions, spatial and temporal scales bit-exact'
            % (
                position_bound,
                'scene units'
                if position_bound_unit == 'scene'
                else 'times the smallest spatial scale',
            ),
            colour='bit-exact base colour and opacity',
            sh='exact'
            if sh == 'raw' or not h['levels']
            else 'nearest palette entry, error reported',
            order='not kept (permitted by the caller)',
            coverage='strict: every primitive kept',
        ),
        options=dict(
            sh=sh,
            palette_size=palette_size,
            kmeans_iters=kmeans_iters,
            segment_frames=segment_frames,
            position_bound=position_bound,
            position_bound_unit=None if position_bound is None else position_bound_unit,
        ),
        source=dict(
            bytes=len(source),
            sha256=hashlib.sha256(source).hexdigest(),
            primitives=h['n'],
            sh_degrees=[level[0] for level in h['levels']],
            fps=h['fps'],
            time_range=list(h['time_range']),
        ),
        limits=dict(
            max_work_bytes=max_work_bytes,
            estimated_workspace_bytes=need['total'],
            wall_seconds=wall_seconds,
            threads=1,
            hard_process_limits='caller must enforce CPU, affinity and address-space caps',
        ),
        source_code_sha256=fingerprints,
        source_code_end_sha256=None,
        source_code_unchanged=None,
        shared=None,
        candidates=[],
        selected=None,
        elapsed_seconds=0.0,
    )
    try:
        shared_started = time.monotonic()
        prepared = stream_archive.prepare(
            source,
            sh=sh,
            palette_size=palette_size,
            kmeans_iters=kmeans_iters,
            segment_frames=segment_frames,
            position_bound=position_bound,
            position_bound_unit=position_bound_unit,
            deadline=deadline,
            progress=report,
        )
        plan['shared'] = dict(
            sh_mode=prepared.sh_mode,
            palette_entries=None if prepared.palette is None else len(prepared.palette),
            frames=prepared.frames,
            segments=prepared.n_segments,
            blocks=len(prepared.blocks),
            seconds=time.monotonic() - shared_started,
        )
        report(dict(stage='shared', **plan['shared']))

        def begin(definition, best):
            if expired():
                raise TimeoutError(_DEADLINE)
            row = dict(definition, status='pending', passed=False, complete_bytes=None)
            reason = adapter.unavailable(definition, prepared, {})
            if reason is not None:
                row.update(status=SKIPPED, reason=reason[0], error=reason[1])
            row['_began'] = time.perf_counter()
            return row

        def trial(definition, row, best):
            blob, metrics = adapter.encode(
                definition, prepared, None, wall_seconds=deadline - time.monotonic()
            )
            permutation = metrics.pop('permutation')
            if not isinstance(blob, bytes) or not 0 < len(blob) <= stream_archive.MAX_ARCHIVE_BYTES:
                raise ValueError('A candidate did not produce a bounded complete archive')
            encoded = time.perf_counter()
            record = stream_archive.decode_archive(
                blob, max_work_bytes=max_work_bytes, deadline=deadline
            )
            measured = audit.audit(prepared, record, permutation)
            record = None
            if expired():
                raise TimeoutError(_DEADLINE)
            began = row.pop('_began')
            row.update(
                status='pass',
                passed=True,
                complete_bytes=len(blob),
                archive_sha256=hashlib.sha256(blob).hexdigest(),
                metrics=metrics,
                audit=measured,
                encode_seconds=encoded - began,
                verified_encode_seconds=time.perf_counter() - began,
            )
            return blob, dict(label=definition['label'], permutation=permutation), None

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
        if not best:
            raise ValueError('No candidate passed the audit of every primitive')
        # The retained winner once more, from its bytes.
        measured = audit.audit(
            prepared,
            stream_archive.decode_archive(
                best.blob, max_work_bytes=max_work_bytes, deadline=deadline
            ),
            best.info['permutation'],
        )
        if hashlib.sha256(source).hexdigest() != plan['source']['sha256']:
            raise ValueError('An encoder changed the frozen source')
        end = implementation_fingerprints()
        if end != fingerprints:
            raise ValueError('Codec source changed during the primitive selection')
        if expired():
            raise TimeoutError(_DEADLINE)
    except TimeoutError as error:
        plan.update(status='timed-out', selected=None, elapsed_seconds=time.monotonic() - started)
        raise PrimitiveSelectionTimeout(str(error), plan) from error
    except Exception as error:
        plan.update(
            status='failed',
            selected=None,
            elapsed_seconds=time.monotonic() - started,
            **failure_fields(error),
        )
        raise PrimitiveSelectionFailure(str(error), plan) from error
    plan.update(
        status='selected',
        selected=dict(
            label=best.info['label'],
            complete_bytes=len(best),
            archive_sha256=hashlib.sha256(best.blob).hexdigest(),
            ratio=len(source) / len(best),
            audit=measured,
        ),
        source_code_end_sha256=end,
        source_code_unchanged=True,
        passing_candidates=sum(r['status'] == 'pass' for r in plan['candidates']),
        skipped_candidates=sum(r['status'] == SKIPPED for r in plan['candidates']),
        elapsed_seconds=time.monotonic() - started,
    )
    return best.blob, plan
