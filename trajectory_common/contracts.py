"""Versioned observation contracts and additive trial-result projections.

Importing this module does not import NumPy, codecs, native libraries or an
encoder. Contracts describe semantics; capability cards describe scope limits.
"""

from __future__ import annotations
from dataclasses import asdict, dataclass
import math
from numbers import Real
from types import MappingProxyType

POINTS_CONTRACT = 'points-observed-euclidean-v1'
MESH_CONTRACT = 'mesh-full-euclidean-v1'
KNOT_PILOT_CONTRACT = 'knot-pilot-euclidean-v1'
PRIMITIVES_CONTRACT = 'primitives-fever4d-exact-geometry-v1'
PRIMITIVES_BOUNDED_CONTRACT = 'primitives-fever4d-bounded-centres-v1'
SPLATS_CONTRACT = 'splats-gaussian-sequence-bounded-motion-v1'
TRIAL_RESULT_SCHEMA = 'trajectory-trial-result-v1'


@dataclass(frozen=True)
class ObservationContract:
    id: str
    dimensions: tuple[int, ...]
    source_dtypes: tuple[str, ...]
    visibility: str
    topology: str
    identity: str
    coverage_policy: str = 'strict; no observations removed'
    error: str = 'maximum Euclidean position error in source coordinate units over the declared retained observations'
    audit: str = 'fresh decoded source-dtype positions at every retained original observed timestamp; coverage certified separately'
    byte_scope: str = 'complete decodable packet, including required metadata and side information'

    def to_dict(self):
        return asdict(self)


CONTRACTS = MappingProxyType(
    {
        POINTS_CONTRACT: ObservationContract(
            POINTS_CONTRACT,
            (2, 3),
            ('float32', 'float64'),
            'original observed mask; explicit gaps and singletons preserved',
            'none required',
            'original track identities, timestamps and visibility provenance',
            coverage_policy='strict by default; track removal requires an explicit nonzero budget and retained/source coverage evidence',
        ),
        MESH_CONTRACT: ObservationContract(
            MESH_CONTRACT,
            (3,),
            ('float32', 'float64'),
            'all vertices at all original timestamps',
            'lossless fixed triangle connectivity',
            'original vertex order, timestamps and triangle indices',
        ),
        KNOT_PILOT_CONTRACT: ObservationContract(
            KNOT_PILOT_CONTRACT,
            (3,),
            ('float32',),
            'all selected original tracks at all timestamps in the declared window',
            'not a mesh',
            'explicit original uint32 track IDs and exact float64 timestamps',
        ),
        PRIMITIVES_CONTRACT: ObservationContract(
            PRIMITIVES_CONTRACT,
            (3,),
            ('float16',),
            'each primitive over the time span its own parameters give',
            'none: a set of 4D ellipsoids',
            'not kept: the primitive order changes, which needs the caller\'s explicit permission',
            coverage_policy='strict; every primitive kept',
            error='header, fp16 means, temporal means, quaternions, scales, base colour and opacity bit-exact; SH codes exact or the nearest entry of a stored palette, whose error is reported, not bounded',
            audit='fresh decode of every primitive through the .4ever bytes the viewer reads, paired with its source row by the encoder permutation; streaming blocks checked against every visible span',
            byte_scope='complete .4evs file: index, header, palette and every image',
        ),
        PRIMITIVES_BOUNDED_CONTRACT: ObservationContract(
            PRIMITIVES_BOUNDED_CONTRACT,
            (3,),
            ('float16',),
            'each primitive over the time span its own parameters give',
            'none: a set of 4D ellipsoids',
            'not kept: the primitive order changes, which needs the caller\'s explicit permission',
            coverage_policy='strict; every primitive kept',
            error='each fp16 spatial mean unchanged or within the caller\'s bound of its source in Euclidean distance (in scene units, or a fraction of the primitive\'s smallest spatial scale), so the centre moves by the same vector at every time; header, temporal means, quaternions, scales, base colour and opacity bit-exact; SH codes exact or the nearest entry of a stored palette, whose error is reported, not bounded',
            audit='fresh decode of every primitive through the .4ever bytes the viewer reads, paired with its source row by the encoder permutation; every spatial mean checked against its source and its bound; streaming blocks checked against every visible span',
            byte_scope='complete .4evs file: index, header, palette and every image',
        ),
        SPLATS_CONTRACT: ObservationContract(
            SPLATS_CONTRACT,
            (3,),
            ('float32',),
            'every Gaussian at every frame of its clock',
            'none: a set of 3D Gaussians whose positions and rotations change over time',
            'kept through a stored permutation from the stored rows back to the source rows; the reorder needs the caller\'s explicit permission',
            coverage_policy='strict; every Gaussian and frame kept',
            error='position Euclidean distance at most epsilon position and rotation vector Euclidean distance at most epsilon rotvec, which bounds the rotation angle, at every Gaussian and frame; appearance (scale, opacity, colour and SH) is coded once, its error reported, not bounded',
            audit='fresh decode of every block and the static rows; every Gaussian and frame checked through the stored permutation, with the rotation angle measured as well',
            byte_scope='complete .tgs file: index, appearance, static rows, row order and every block field',
        ),
    }
)


def describe_contract(contract_id):
    try:
        return CONTRACTS[contract_id].to_dict()
    except (KeyError, TypeError) as error:
        raise ValueError('Unknown observation contract: ' + str(contract_id)) from error


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except (OverflowError, ValueError):
        return False


def _measurement(row, key, unit):
    field = key
    if (
        key == 'max_individual_process_rss_mib'
        and key not in row
        and 'individual-process' in str(row.get('rss_scope', ''))
    ):
        field = 'max_process_rss_mib'
    value = row.get(field)
    known = _number(value)
    return dict(
        value=float(value) if known else None,
        unit=unit,
        known=known,
        source_field=field,
        worker_reported_snapshot=row.get('worker_reported_' + field),
        snapshot_scope=row.get('worker_reported_resource_scope'),
        missing_reason=None
        if known
        else (
            row.get('resource_measurement_missing_reason', 'producer_did_not_record')
            if field not in row or value is None
            else 'invalid_measurement'
        ),
    )


def _failure(row, origin, phase):
    failure = row.get('failure')
    kind = row.get('error_type', failure.get('type') if isinstance(failure, dict) else None)
    message = row.get(
        'error', failure.get('message', '') if isinstance(failure, dict) else failure or ''
    )
    if isinstance(failure, dict) and failure.get('stage'):
        phase = failure['stage']
    message = str(message)
    lower = message.lower()
    cause, evidence = 'unspecified', 'unclassified'
    if kind == 'SearchLimitExceeded':
        cause, evidence = 'leaf_trial_budget', 'explicit_type'
    elif row.get('supervisor_timeout'):
        cause, evidence = 'time_budget', 'supervisor_wall_deadline'
    elif (
        kind == 'TimeoutError'
        or row.get('status') in ('timeout', 'budget_failure')
        and ('deadline' in lower or 'timeout' in lower or 'timed out' in lower)
    ):
        cause, evidence = 'time_budget', 'explicit_type_or_status'
    elif kind == 'MemoryError':
        cause, evidence = 'memory_budget', 'explicit_type'
    elif any(
        t in lower
        for t in (
            'insufficient memory for the java runtime',
            'native memory allocation (malloc) failed',
            'java.lang.outofmemoryerror',
        )
    ):
        # Strong runtime-message evidence is retained as such; it is not a
        # measured RSS value and does not change the original status.
        cause, evidence = 'memory_exhaustion', 'runtime_message'
    elif kind == 'ValueError':
        cause, evidence = (
            ('audit_rejected', 'explicit_validation')
            if any(
                t in lower
                for t in (
                    'audit',
                    'euclidean error',
                    'changed original',
                    'changed clock',
                    'changed mesh',
                    'source-dtype',
                )
            )
            else ('validation_rejected', 'explicit_type')
        )
    elif kind == 'RuntimeError':
        cause, evidence = 'execution_error', 'explicit_type'
    elif row.get('status') == 'budget_failure':
        cause, evidence = 'resource_or_process_limit', 'status_only'
    reported_by = origin
    author_message = any(
        t in lower
        for t in ('author executable exited', 'author command exceeded', 'author process exceeded')
    )
    if author_message:
        origin = 'author-process'
    return dict(
        origin=origin,
        reported_by=reported_by,
        origin_evidence='runtime_message' if author_message else 'producer',
        phase=phase,
        cause=cause,
        classification_evidence=evidence,
        raw_error_type=kind,
        raw_error=message,
    )


def _coverage(row, metrics, contract_id):
    if contract_id != POINTS_CONTRACT:
        return dict(
            policy='strict', full_coverage=row.get('full_coverage', metrics.get('full_coverage'))
        )
    options = row.get('options')
    options = options if isinstance(options, dict) else {}
    field = (
        'requested_max_drop_fraction'
        if 'requested_max_drop_fraction' in row
        else ('options.drop_fraction' if 'drop_fraction' in options else 'contract-default')
    )
    budget = (
        row.get('requested_max_drop_fraction')
        if field == 'requested_max_drop_fraction'
        else options.get('drop_fraction', 0.0)
    )
    error_scope = row.get('error_scope', metrics.get('error_scope'))
    retained_reported = isinstance(error_scope, str) and 'retained' in error_scope.lower()
    reduced = (
        retained_reported
        or row.get('full_coverage') is False
        or any(_number(row.get(k)) and row[k] < 1 for k in ('track_coverage', 'sample_coverage'))
    )
    for source, kept in (
        ('source_nonempty_tracks', 'retained_nonempty_tracks'),
        ('source_visible_samples', 'retained_visible_samples'),
    ):
        if type(row.get(source)) is int and type(row.get(kept)) is int and row[kept] < row[source]:
            reduced = True
    if field == 'contract-default' and reduced:
        field = 'not_recorded'
        budget = None
    valid = _number(budget) and budget <= 1
    result = dict(
        policy='explicit-track-removal-budget'
        if valid and budget > 0
        else (
            'strict'
            if valid
            else (
                'retained-budget-not-recorded'
                if field == 'not_recorded'
                else 'unknown-invalid-budget'
            )
        ),
        requested_max_drop_fraction=float(budget) if valid else None,
        drop_budget_source=field,
        budget_scope='nonempty source tracks per packet/tile; sample coverage reported separately',
        full_coverage=row.get('full_coverage'),
        reported_error_scope=error_scope,
        retained_observation_scope=bool(reduced or valid and budget > 0),
    )
    for name in ('track_coverage', 'sample_coverage'):
        value = row.get(name)
        result[name] = float(value) if _number(value) and value <= 1 else None
    for name in (
        'source_nonempty_tracks',
        'source_visible_samples',
        'retained_nonempty_tracks',
        'retained_visible_samples',
    ):
        value = row.get(name)
        result[name] = value if type(value) is int and value >= 0 else None
    return result


@dataclass(frozen=True)
class TrialResult:
    """Projection only: the producer's legacy row is never rewritten."""

    schema: str
    contract_id: str
    status: str
    raw_status: object
    raw_status_field: str
    complete_bytes: int | None
    observation_scope: str
    byte_scope: str
    coverage: dict
    failure: dict | None
    resources: dict

    @classmethod
    def from_legacy(
        cls,
        row,
        *,
        contract_id,
        origin='experiment',
        phase='trial',
        observation_scope=None,
        byte_scope=None,
    ):
        describe_contract(contract_id)
        if not isinstance(row, dict):
            raise ValueError('Trial result requires a mapping')
        raw_field = 'status' if 'status' in row else 'passed'
        raw = row.get(raw_field)
        passed = raw in ('pass', 'passed', 'success') if raw_field == 'status' else raw is True
        size = row.get('complete_bytes', row.get('complete_packet_bytes', row.get('packet_bytes')))
        if passed and (type(size) is not int or size <= 0):
            raise ValueError('A passing trial requires positive complete archive bytes')
        if not passed and size is not None:
            raise ValueError('An unsuccessful trial cannot advertise complete archive bytes')
        failure = None if passed else _failure(row, origin, phase)
        status = (
            'pass'
            if passed
            else (
                'budget_failure'
                if raw in ('budget_failure', 'timeout')
                or failure['cause'] in ('memory_budget', 'time_budget', 'leaf_trial_budget')
                else 'failed'
            )
        )
        resources = {
            key: _measurement(row, key, unit)
            for key, unit in (
                ('cpu_seconds', 'seconds'),
                ('process_wall_seconds', 'seconds'),
                ('elapsed_seconds', 'seconds'),
                ('max_individual_process_rss_mib', 'MiB'),
            )
        }
        metrics = row.get('metrics')
        if metrics is None:
            metrics = {}
        if not isinstance(metrics, dict):
            raise ValueError('Trial metrics must be a mapping or null')
        coverage = _coverage(row, metrics, contract_id)
        pilot_packets = contract_id == POINTS_CONTRACT and 'tiles' in row
        retained = contract_id == POINTS_CONTRACT and coverage['retained_observation_scope']
        point_scope = (
            (
                'retained observed samples on sampled original track tiles'
                if retained
                else 'sampled original track tiles at all original times'
            )
            if pilot_packets
            else (
                'retained original trajectory observations'
                if retained
                else 'producer-declared original trajectory observations; full-field coverage not inferred'
            )
        )
        observation_scope = (
            observation_scope
            or {
                POINTS_CONTRACT: point_scope,
                MESH_CONTRACT: 'complete bounded mesh field at original timestamps',
                KNOT_PILOT_CONTRACT: 'declared original track/window subset at original timestamps',
            }[contract_id]
        )
        byte_scope = (
            byte_scope
            or row.get('byte_scope')
            or metrics.get('byte_scope')
            or (
                'sum of complete pilot packets; excludes final-field stream framing'
                if pilot_packets
                else 'complete producer-declared decodable packet including required metadata'
            )
        )
        return cls(
            TRIAL_RESULT_SCHEMA,
            contract_id,
            status,
            raw,
            raw_field,
            size if passed else None,
            observation_scope,
            byte_scope,
            coverage,
            failure,
            resources,
        )

    def to_dict(self):
        return asdict(self)


def normalize_trial_result(
    row, *, contract_id, origin='experiment', phase='trial', observation_scope=None, byte_scope=None
):
    return TrialResult.from_legacy(
        row,
        contract_id=contract_id,
        origin=origin,
        phase=phase,
        observation_scope=observation_scope,
        byte_scope=byte_scope,
    ).to_dict()


def attach_trial_result(
    row, *, contract_id, origin='experiment', phase='trial', observation_scope=None, byte_scope=None
):
    result = dict(row)
    result['trial_result'] = normalize_trial_result(
        row,
        contract_id=contract_id,
        origin=origin,
        phase=phase,
        observation_scope=observation_scope,
        byte_scope=byte_scope,
    )
    return result
