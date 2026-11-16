"""Selection among staged pipelines on one complete mesh.

A staged pipeline is a path through the stage axes of the catalogue: an order
of the vertices, a stack of bases, and the coder that closes what the bases
leave within the tolerance. This module supplies only what the scope needs:
how one pipeline is measured and how the plan is written. The loop is the one
in ``candidate_search``, the rows are the catalogue's, and the encoder is
reached through ``candidates.encode``.

Every candidate is decoded from its bytes through the public decoder and
audited against a frozen copy of the source; the winner is decoded and audited
once more, with normal diagnostics, before it is returned. A pipeline whose
decoder binary is missing, or whose source is not float32, is recorded as
skipped. Each pipeline has the author engines' own time allowance; an optional
deadline covers the whole selection and, once passed, leaves no winner.

No numerical package is imported at module level.
"""

from __future__ import annotations

import hashlib
import math
import time

from trajectory_common import catalogue
from trajectory_common.budget import DEFAULT_WORK_BYTES
from trajectory_codec.field import Field
from . import candidates as adapter
from . import mesh
from .candidate_search import (
    SKIPPED,
    SearchFailure,
    SearchTimeout,
    failure_fields,
    implementation_fingerprints,
    search,
)

SCOPE = 'mesh-staged'
PROFILES = catalogue.PROFILES[SCOPE]
DEFAULT_PROFILE = catalogue.DEFAULT_PROFILES[SCOPE]
MAX_CANDIDATES = catalogue.MAX_CANDIDATES
MAX_ARCHIVE_BYTES = 64 << 20
TOPOLOGY_STORAGES = ('legacy', 'compact')
_DEADLINE = 'Staged mesh whole-selection deadline exhausted'


class StagedSelectionFailure(SearchFailure):
    pass


class StagedSelectionTimeout(SearchTimeout):
    pass


def candidate_description(label):
    return catalogue.candidate(SCOPE, label)


def _rows(profile, labels, topology_storage):
    if profile not in PROFILES:
        raise ValueError('Unknown staged mesh profile')
    labels = list(PROFILES[profile]) if labels is None else labels
    if (
        not isinstance(labels, (list, tuple))
        or not 1 <= len(labels) <= MAX_CANDIDATES
        or any(not isinstance(label, str) for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError('candidates must contain 1..12 distinct staged pipeline labels')
    if topology_storage is not None and topology_storage not in TOPOLOGY_STORAGES:
        raise ValueError('Unknown triangle storage: ' + str(topology_storage))
    rows = [candidate_description(label) for label in labels]
    if topology_storage is not None:
        for row in rows:
            row['options']['topology_storage'] = topology_storage
    return rows


def _decode(blob, binaries, work, deadline):
    from trajectory_agent.archive import decode_archive

    left = None if deadline is None else deadline - time.monotonic()
    if left is not None and left <= 0:
        raise TimeoutError(_DEADLINE)
    options = {} if left is None else dict(wall_seconds=left)
    record = decode_archive(
        blob, decoder_binaries=binaries, max_work_bytes=work, threads=1, **options
    )
    if record.scope != 'mesh':
        raise ValueError('A staged pipeline must decode to a mesh')
    return record


def select_staged_mesh(
    X,
    times,
    triangles,
    epsilon,
    *,
    decoder_binaries=None,
    profile=DEFAULT_PROFILE,
    candidates=None,
    topology_storage=None,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=None,
):
    """Measure the pipelines of a profile on this complete mesh; return ``(bytes, plan)``.

    ``candidates`` names staged rows explicitly instead of a profile.
    ``topology_storage`` overrides the rows' triangle storage (``'legacy'``
    reproduces the bytes of the nested MDZ selector's members). Byte ties keep
    the earlier pipeline.
    """
    import numpy as np

    rows = _rows(profile, candidates, topology_storage)
    source, clock, faces, epsilon = mesh._inputs(X, times, triangles, epsilon, 128, max_work_bytes)
    if wall_seconds is not None and (
        isinstance(wall_seconds, bool)
        or not isinstance(wall_seconds, (int, float))
        or not math.isfinite(wall_seconds)
        or wall_seconds <= 0
    ):
        raise ValueError('wall_seconds must be finite and positive')
    binaries = dict(decoder_binaries or {})
    # A frozen snapshot: every pipeline sees the same vertices, clock and faces.
    x = np.array(source, copy=True, order='C')
    clock = clock.copy()
    faces = faces.copy()
    field = Field(x, clock, triangles=faces)
    own = x.nbytes + clock.nbytes + faces.nbytes
    # What pipelines have in common is computed once: the Morton order, the
    # triangle packet and a rig that several base stacks start with.
    from trajectory_common.reference_encoding import EncodingWork

    storages = {row['options'].get('topology_storage', 'compact') for row in rows}
    reuse = (
        EncodingWork(
            x.shape,
            len(faces),
            max_work_bytes - own,
            reuse=True,
            ordering=True,
            topology_storage=next(iter(storages)),
            base_models=True,
        )
        if len(storages) == 1
        else None
    )
    fingerprints = implementation_fingerprints()
    started = time.monotonic()
    deadline = None if wall_seconds is None else started + wall_seconds
    plan = dict(
        schema=1,
        scope='staged-mesh',
        status='running',
        profile=profile,
        epsilon=epsilon,
        comparison_scope='same complete bounded mesh; no pilot extrapolation',
        selection_basis='smallest freshly audited complete mesh archive among the requested pipelines; stable order ties',
        stage_axes=dict(
            orders=list(catalogue.STAGE_ORDERS),
            bases=[list(stack) for stack in catalogue.STAGE_BASES],
            residuals=list(catalogue.STAGE_RESIDUALS),
        ),
        requested_candidates=[row['label'] for row in rows],
        source_shape=list(x.shape),
        source_dtype=x.dtype.str,
        source_topology_dtype=faces.dtype.str,
        source_topology_shape=list(faces.shape),
        source_sha256=mesh._identity(x, clock, faces),
        source_code_sha256=fingerprints,
        full_coverage=True,
        provided_decoder_families=sorted(binaries),
        limits=dict(
            max_work_bytes=max_work_bytes,
            wall_seconds=wall_seconds,
            candidate_wall_seconds=adapter.AUTHOR_WALL_SECONDS,
            max_candidates=MAX_CANDIDATES,
            max_archive_bytes=MAX_ARCHIVE_BYTES,
            threads=1,
        ),
        candidates=[],
        selected=None,
    )

    def expired():
        return deadline is not None and time.monotonic() >= deadline

    def begin(definition, best):
        if expired():
            raise TimeoutError(_DEADLINE)
        row = dict(definition, status='pending', passed=False, complete_bytes=None)
        reason = adapter.unavailable(definition, field, binaries)
        if reason:
            row.update(status=SKIPPED, skip_reason=reason[0], error=reason[1])
        else:
            row['_began'] = time.perf_counter()
        return row

    def encode(definition, best):
        shared = reuse if reuse is not None and reuse.enabled else None
        work = (max_work_bytes - own if shared is None else shared.member_work()) - len(best)
        if work < 1 << 20:
            raise MemoryError('Retained incumbent leaves insufficient candidate workspace')
        left = None if deadline is None else deadline - time.monotonic()
        blob, metrics = adapter.encode(
            definition,
            field,
            epsilon,
            max_work_bytes=work,
            wall_seconds=left,
            binaries=binaries,
            reuse=shared,
        )
        return blob, metrics, work

    def trial(definition, row, best):
        try:
            blob, metrics, work = encode(definition, best)
        except MemoryError:
            if reuse is None or not reuse.enabled:
                raise
            # The cache's reservation must never cost a pipeline: release it and retry.
            reuse.clear('cache reservation prevented a pipeline', fallback=True)
            blob, metrics, work = encode(definition, best)
        if not isinstance(blob, bytes) or not 0 < len(blob) <= MAX_ARCHIVE_BYTES:
            raise ValueError('A staged pipeline did not produce a bounded complete archive')
        encoded = time.perf_counter()
        quality, _ = mesh.audit_record(
            _decode(blob, binaries, work, deadline), x, clock, faces, epsilon, work, normals=False
        )
        if expired():
            raise TimeoutError(_DEADLINE)
        began = row.pop('_began')
        row.update(
            status='pass',
            passed=True,
            complete_bytes=len(blob),
            archive_sha256=hashlib.sha256(blob).hexdigest(),
            max_error=quality['max_error'],
            rms_error=quality['rms_error'],
            model_bytes=metrics.get('model_bytes', 0),
            permutation_bytes=metrics.get('permutation_bytes', 0),
            encode_seconds=encoded - began,
            verified_encode_seconds=time.perf_counter() - began,
        )
        return blob, definition['label'], None

    def failed(definition, row, error):
        row.update(
            status='budget_failure' if isinstance(error, (MemoryError, TimeoutError)) else 'failed',
            passed=False,
            complete_bytes=None,
            attempted_seconds=time.perf_counter() - row.pop('_began'),
            **failure_fields(error),
        )

    try:
        best = search(
            rows,
            plan['candidates'],
            begin=begin,
            trial=trial,
            failed=failed,
            expired=None if deadline is None else expired,
            deadline_message=_DEADLINE,
        )
        if not best:
            raise ValueError('No staged pipeline passed the complete source audit')
        # The retained winner once more, now with the normal diagnostics.
        quality, normals = mesh.audit_record(
            _decode(best.blob, binaries, max_work_bytes - own, deadline),
            x,
            clock,
            faces,
            epsilon,
            max_work_bytes - own,
        )
        if mesh._identity(x, clock, faces) != plan['source_sha256']:
            raise ValueError('An encoder changed the frozen original mesh')
        end = implementation_fingerprints()
        if end != fingerprints:
            raise ValueError('Codec source changed during the staged selection')
        if expired():
            raise TimeoutError(_DEADLINE)
    except TimeoutError as error:
        plan.update(status='timed-out', selected=None, elapsed_seconds=time.monotonic() - started)
        raise StagedSelectionTimeout(str(error), plan) from error
    except Exception as error:
        plan.update(
            status='failed',
            selected=None,
            elapsed_seconds=time.monotonic() - started,
            **failure_fields(error),
        )
        raise StagedSelectionFailure(str(error), plan) from error
    chosen = next(row for row in plan['candidates'] if row['label'] == best.info)
    plan.update(
        status='selected',
        selected=dict(
            label=best.info,
            order=chosen['order'],
            bases=chosen['bases'],
            residual=chosen['residual'],
            complete_bytes=len(best),
            archive_sha256=hashlib.sha256(best.blob).hexdigest(),
            max_error=quality['max_error'],
            rms_error=quality['rms_error'],
            normal_metrics=normals,
        ),
        source_code_end_sha256=end,
        source_code_unchanged=True,
        shared_work=None if reuse is None else reuse.snapshot(),
        passing_candidates=sum(r['status'] == 'pass' for r in plan['candidates']),
        skipped_candidates=sum(r['status'] == SKIPPED for r in plan['candidates']),
        elapsed_seconds=time.monotonic() - started,
    )
    return best.blob, plan
