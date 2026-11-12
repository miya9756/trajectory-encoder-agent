"""Bounded complete-field selection with births, retirements and visibility gaps.

The candidate catalogue is finite and shared with static discovery. Every
accepted archive retains the original rows, identity dtypes, clock and mask,
and passes a fresh common decode/source audit. Large fields and 2D trajectories
retain the separate streaming workflow. Library callers install hard process
limits; the ``trajectory-field`` CLI installs them before numerical imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time
from collections.abc import Mapping

from trajectory_common.archive_registry import AUTHOR_FAMILIES, MAX_DECODER_BINARY_BYTES
from trajectory_common.observed_policies import (
    CANDIDATES,
    PROFILES,
    candidate_description,
    candidate_descriptions,
)

DEFAULT_WORK_BYTES = 256 << 20
MAX_ARCHIVE_BYTES = 64 << 20
MAX_TRACKS = 8192
MAX_FRAMES = 4096
MAX_SAMPLES = 1_048_576
MAX_CANDIDATES = 12
MAX_METRICS_BYTES = 256 << 10
MAX_PLAN_BYTES = 120 << 10
MAX_PLAS_PYTHON_BINARY_BYTES = 64 << 20
CUDA_MEMORY_BYTES = 512 << 20
CUDA_HELPER_ADDRESS_SPACE_BYTES = 8 << 30
_METADATA_EXPANSION = 128
_METADATA_WORK = 16 << 20


class FieldSelectionFailure(ValueError):
    def __init__(self, message, plan):
        super().__init__(message)
        self.plan = plan
        self.evidence = plan


class FieldSelectionTimeout(TimeoutError):
    def __init__(self, message, plan):
        super().__init__(message)
        self.plan = plan
        self.evidence = plan


class CandidateUnavailable(ValueError):
    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class _Source:
    positions: object
    times: object
    valid: object
    track_ids: object
    organ_labels: object
    own_workspace_bytes: int
    fingerprint: str
    identity_defaults: dict


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{name} must be an integer in [{low},{high}]')
    return value


def _wall(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 < value <= 120
    ):
        raise ValueError('wall_seconds must be finite and in (0,120]')
    return float(value)


def _remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError('Observed-field whole-selection deadline exhausted')
    return seconds


def _identities(value, count, name, *, unique=False):
    import numpy as np

    if (
        not isinstance(value, np.ndarray)
        or value.shape != (count,)
        or value.dtype.kind not in 'iu'
        or value.dtype.itemsize > 8
        or not value.dtype.isnative
    ):
        raise ValueError(
            name + ' must be a native-endian integer array with one <=8-byte value per original row'
        )
    if unique and len(np.unique(value)) != count:
        raise ValueError('Original track IDs must be unique')
    return value


def _fingerprint(x, clock, mask, ids, labels):
    import numpy as np

    digest = hashlib.sha256()
    for name, array in (
        ('positions', x),
        ('times', clock),
        ('valid', mask),
        ('track_ids', ids),
        ('organ_labels', labels),
    ):
        digest.update(name.encode())
        if array is None:
            digest.update(b'none')
            continue
        digest.update(
            json.dumps([list(array.shape), array.dtype.str], separators=(',', ':')).encode()
        )
        for first in range(0, len(array), 32):
            digest.update(memoryview(np.ascontiguousarray(array[first : first + 32])).cast('B'))
    return digest.hexdigest()


def source_fingerprints():
    """Bounded recursive implementation inventory for this measured workflow."""
    from trajectory_common.source_inventory import source_fingerprints as inventory

    return inventory(Path(__file__).resolve().parents[1])


def _prepare(X, times, valid, epsilon, track_ids, organ_labels, max_work_bytes):
    import numpy as np

    _integer(max_work_bytes, 1 << 20, DEFAULT_WORK_BYTES, 'max_work_bytes')
    if (
        not isinstance(X, np.ndarray)
        or X.ndim != 3
        or X.shape[2] != 3
        or X.dtype not in (np.dtype('float32'), np.dtype('float64'))
    ):
        raise ValueError('Observed fields require a float32/64 (tracks,frames,3) ndarray')
    n, frames, _ = X.shape
    if not 1 <= n <= MAX_TRACKS or not 1 <= frames <= MAX_FRAMES or n * frames > MAX_SAMPLES:
        raise ValueError(
            'Observed field exceeds bounded track/frame/sample limits; use the streaming workflow'
        )
    try:
        number = float(epsilon)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            'epsilon must be finite and positive in source coordinate units'
        ) from error
    if isinstance(epsilon, (bool, np.bool_)) or not math.isfinite(number) or number <= 0:
        raise ValueError('epsilon must be finite and positive in source coordinate units')
    if track_ids is not None:
        _identities(track_ids, n, 'track_ids', unique=True)
    if organ_labels is not None:
        _identities(organ_labels, n, 'organ_labels')
    # Freeze the bounded complete input once so every candidate sees the same
    # bytes. Reserve copies, bounded audit tiles, and capped plan/metrics first.
    identity_bytes = n * 4 if track_ids is None else track_ids.nbytes
    identity_bytes += 0 if organ_labels is None else organ_labels.nbytes
    own = (
        X.nbytes
        + n * frames * 4
        + frames * 8
        + identity_bytes
        + min(32, n) * frames * 112
        + _METADATA_WORK
        + (1 << 20)
    )
    if own + (1 << 20) > max_work_bytes:
        raise MemoryError(
            'Frozen complete observed field and audit/metadata workspace exceed the budget'
        )
    if times is not None and (
        not isinstance(times, np.ndarray) or times.dtype != np.float64 or times.shape != (frames,)
    ):
        raise ValueError(
            'Supplied timestamps must be an exact float64 vector matching all original frames'
        )
    if valid is not None and (
        not isinstance(valid, np.ndarray) or valid.dtype != np.bool_ or valid.shape != X.shape[:2]
    ):
        raise ValueError(
            'Supplied visibility must be a boolean array matching every original row and time'
        )
    x = np.array(X, copy=True, order='C')
    clock = np.arange(frames, dtype=np.float64) if times is None else np.array(times, copy=True)
    if not np.all(np.isfinite(clock)) or not np.all(clock[1:] > clock[:-1]):
        raise ValueError('Timestamps must be finite and strictly increasing')
    mask = np.isfinite(x).all(axis=2) if valid is None else np.array(valid, copy=True, order='C')
    for first in range(0, n, 32):
        if not np.isfinite(x[first : first + 32][mask[first : first + 32]]).all():
            raise ValueError('A declared visible original position is nonfinite')
    ids = np.arange(n, dtype=np.uint32) if track_ids is None else np.array(track_ids, copy=True)
    labels = None if organ_labels is None else np.array(organ_labels, copy=True)
    defaults = dict(
        track_ids='original input row indices, stored as uint32'
        if track_ids is None
        else 'provided exact identities',
        organ_labels='absent; decoded value remains None'
        if organ_labels is None
        else 'provided exact labels',
        times='canonical float64 frame indices, not physical seconds'
        if times is None
        else 'provided exact float64 clock',
        valid='inferred from finite XYZ' if valid is None else 'provided exact boolean visibility',
    )
    return _Source(
        x, clock, mask, ids, labels, own, _fingerprint(x, clock, mask, ids, labels), defaults
    ), number


def audit_record(X, times, valid, record, epsilon, *, track_ids, organ_labels=None):
    """Fresh exact-identity/coverage and bounded-tile source-position audit."""
    import numpy as np

    try:
        number = float(epsilon)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('Audit epsilon must be finite and positive') from error
    if isinstance(epsilon, (bool, np.bool_)) or not math.isfinite(number) or number <= 0:
        raise ValueError('Audit epsilon must be finite and positive')
    epsilon = number
    if (
        not isinstance(X, np.ndarray)
        or X.ndim != 3
        or X.shape[2] != 3
        or X.dtype not in (np.dtype('float32'), np.dtype('float64'))
        or not isinstance(valid, np.ndarray)
        or valid.dtype != np.bool_
        or valid.shape != X.shape[:2]
        or not isinstance(times, np.ndarray)
        or times.dtype != np.float64
        or times.shape != (X.shape[1],)
    ):
        raise ValueError('Invalid original observed-field audit inputs')
    if not np.isfinite(times).all() or not np.all(times[1:] > times[:-1]):
        raise ValueError('Original audit timestamps must be finite and strictly increasing')
    _identities(track_ids, len(X), 'track_ids', unique=True)
    if organ_labels is not None:
        _identities(organ_labels, len(X), 'organ_labels')
    y = getattr(record, 'positions', None)
    clock = getattr(record, 'times', None)
    mask = getattr(record, 'valid', None)
    ids = getattr(record, 'track_ids', None)
    labels = getattr(record, 'organ_labels', None)
    if (
        not isinstance(y, np.ndarray)
        or y.shape != X.shape
        or y.dtype != X.dtype
        or not isinstance(clock, np.ndarray)
        or clock.dtype != times.dtype
        or clock.shape != times.shape
        or clock.tobytes() != times.tobytes()
        or not isinstance(mask, np.ndarray)
        or mask.dtype != np.bool_
        or mask.shape != valid.shape
        or not np.array_equal(mask, valid)
    ):
        raise ValueError(
            'Decoded observed field changed original dtype, shape, clock or visibility'
        )
    if (
        not isinstance(ids, np.ndarray)
        or ids.dtype != track_ids.dtype
        or ids.shape != track_ids.shape
        or ids.tobytes() != track_ids.tobytes()
        or (labels is None) != (organ_labels is None)
        or organ_labels is not None
        and (
            not isinstance(labels, np.ndarray)
            or labels.dtype != organ_labels.dtype
            or labels.shape != organ_labels.shape
            or labels.tobytes() != organ_labels.tobytes()
        )
    ):
        raise ValueError(
            'Decoded observed field changed original identity values/dtypes or optional organ labels'
        )
    scale = squared = 0.0
    count = 0
    for first in range(0, len(X), 32):
        observed = valid[first : first + 32]
        block = y[first : first + 32]
        source = X[first : first + 32]
        if (
            not np.isfinite(block[observed]).all()
            or not np.isfinite(source[observed]).all()
            or not np.isnan(block[~observed]).all()
        ):
            raise ValueError('Decoded observed field removed observations or filled hidden samples')
        with np.errstate(over='ignore', invalid='ignore'):
            errors = np.hypot.reduce(
                np.abs(block.astype(np.float64) - source.astype(np.float64)), axis=2
            )[observed]
        if not np.isfinite(errors).all():
            raise ValueError('Decoded original-source position errors are nonfinite')
        if len(errors):
            maximum = float(errors.max())
            if maximum > epsilon:
                raise ValueError('Decoded original-source Euclidean position error exceeds epsilon')
            if maximum > scale:
                squared = squared * (scale / maximum) ** 2 if scale else 0.0
                scale = maximum
            if scale:
                squared += float(np.sum((errors / scale) ** 2))
            count += len(errors)
    return dict(
        audit_passed=True,
        full_coverage=True,
        source_dtype=X.dtype.str,
        max_error=scale,
        rms_error=scale * math.sqrt(squared / count) if count else 0.0,
        visible_samples=count,
        original_track_rows=len(X),
        track_coverage=1.0,
        sample_coverage=1.0,
        exact_original_timestamps=True,
        exact_original_visibility=True,
        exact_original_identities=True,
        exact_original_organ_labels=True,
        hidden_samples_are_nan=True,
        error_scope='every original observed XYZ sample at exact supplied times',
    )


def _binaries(value):
    if value is None:
        return {}
    if not isinstance(value, Mapping) or any(
        family not in AUTHOR_FAMILIES or not isinstance(path, (str, os.PathLike))
        for family, path in value.items()
    ):
        raise ValueError(
            'decoder_binaries must map registered author families to trusted installed paths'
        )
    return dict(value)


def _plas_python(value):
    """Normalize caller configuration; archive metadata never supplies this path."""
    if value is None:
        return None
    if not isinstance(value, (str, os.PathLike)):
        raise ValueError('plas_python must be an explicit trusted installed Python path or None')
    path = os.fspath(value)
    if not isinstance(path, str) or not path or len(path) > 4096 or '\0' in path:
        raise ValueError('plas_python must be a bounded nonempty trusted Python path')
    return str(Path(path).absolute())


def _compatible(candidate, source, binaries, plas_python=None):
    if candidate['engine'] == 'native':
        return None
    if candidate['engine'] != 'hevc' and source.positions.dtype.str != '<f4':
        return (
            'incompatible_dtype',
            'Optional authored candidates require original float32 positions',
        )
    family = candidate['family']
    if family not in binaries:
        return ('missing_dependency', 'No explicit caller-provided ' + family + ' decoder binary')
    try:
        path = Path(binaries[family]).resolve(strict=True)
        if (
            not path.is_file()
            or not os.access(path, os.X_OK)
            or not 0 < path.stat().st_size <= MAX_DECODER_BINARY_BYTES[family]
        ):
            return (
                'unavailable_dependency',
                'Configured author binary is not a bounded installed executable',
            )
    except (OSError, ValueError):
        return ('unavailable_dependency', 'Configured author binary is unavailable')
    if candidate['engine'] == 'hevc' and candidate['options']['ordering'] == 'plas-cuda':
        if plas_python is None:
            return (
                'missing_dependency',
                'PLAS CUDA requires explicit caller-provided plas_python with CUDA PyTorch and upstream PLAS; no CPU fallback',
            )
        try:
            path = Path(plas_python).resolve(strict=True)
            if (
                not path.is_file()
                or not os.access(path, os.X_OK)
                or not 0 < path.stat().st_size <= MAX_PLAS_PYTHON_BINARY_BYTES
            ):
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


def _encode_inner(candidate, source, epsilon, binaries, batch_tracks, work, wall, plas_python=None):
    options = dict(candidate['options'])
    common = dict(track_ids=source.track_ids, organ_labels=source.organ_labels, max_work_bytes=work)
    if candidate['engine'] == 'native':
        from trajectory_codec import observed_archive

        return observed_archive.encode_candidate(
            source.positions,
            source.times,
            source.valid,
            epsilon,
            method=candidate['method'],
            options=options,
            batch_tracks=batch_tracks,
            threads=1,
            **common,
        )
    if candidate['engine'] == 'mdz-spatial':
        from trajectory_codec import reference_observed_mdz

        return reference_observed_mdz.encode_candidate(
            source.positions,
            source.times,
            source.valid,
            epsilon,
            binary=binaries['mdz'],
            profile=candidate['profile'],
            wall_seconds=min(88.0, wall),
            **common,
            **options,
        )
    if candidate['engine'] == 'hevc':
        from trajectory_codec import reference_hevc

        if options['ordering'] == 'plas-cuda':
            options.update(plas_python=plas_python, gpu_memory_bytes=CUDA_MEMORY_BYTES)
        return reference_hevc.encode(
            source.positions,
            source.times,
            source.valid,
            epsilon,
            binary=binaries['hevc'],
            wall_seconds=min(88.0, wall),
            threads=1,
            **common,
            **options,
        )
    from trajectory_codec import reference_observed

    profile = candidate['profile']
    if candidate['family'] == 'mdz':
        from trajectory_common.mdz_policy import LOGICAL_SAFE_PROFILE, SAFE_PROFILE

        if profile != LOGICAL_SAFE_PROFILE:
            raise ValueError('Observed selector MDZ requests must use the explicit safety policy')
        profile = reference_observed.safe_mdz_profile(source.valid)
    blob, metrics = reference_observed.encode_candidate(
        source.positions,
        source.times,
        source.valid,
        epsilon,
        method=candidate['family'],
        binary=binaries[candidate['family']],
        profile=profile,
        wall_seconds=min(88.0, wall),
        **common,
    )
    if candidate['family'] == 'mdz':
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


def _audit_candidate(blob, source, epsilon, binaries, work, deadline):
    from trajectory_agent.archive import decode_archive

    record = decode_archive(
        blob,
        decoder_binaries=binaries,
        max_work_bytes=work,
        wall_seconds=_remaining(deadline),
        threads=1,
    )
    quality = audit_record(
        source.positions,
        source.times,
        source.valid,
        record,
        epsilon,
        track_ids=source.track_ids,
        organ_labels=source.organ_labels,
    )
    _remaining(deadline)
    return quality


def _attempt(
    candidate, source, epsilon, binaries, objective, batch_tracks, work, deadline, plas_python=None
):
    began = time.perf_counter()
    encoder_options = (
        dict(plas_python=plas_python) if candidate['options'].get('ordering') == 'plas-cuda' else {}
    )
    inner, metrics = _encode_inner(
        candidate,
        source,
        epsilon,
        binaries,
        batch_tracks,
        work,
        _remaining(deadline),
        **encoder_options,
    )
    _remaining(deadline)
    if (
        not isinstance(inner, bytes)
        or not 0 < len(inner) <= MAX_ARCHIVE_BYTES
        or not isinstance(metrics, dict)
        or type(metrics.get('complete_bytes')) is not int
        or metrics['complete_bytes'] != len(inner)
    ):
        raise ValueError('Candidate did not produce a complete bounded observed archive')
    encoded_metrics = json.dumps(
        metrics, sort_keys=True, allow_nan=False, separators=(',', ':')
    ).encode()
    if len(encoded_metrics) > MAX_METRICS_BYTES:
        raise MemoryError('Candidate diagnostics exceed the bounded field ledger')
    # Returned Python diagnostics coexist with archives and decoded arrays.
    # A conservative JSON expansion allowance is charged separately from the
    # retained whole-plan reserve, including the progress snapshot below.
    metadata_work = len(encoded_metrics) * _METADATA_EXPANSION + (256 << 10)
    del encoded_metrics
    work -= metadata_work
    if work < len(inner) + (1 << 20):
        raise MemoryError('Returned candidate diagnostics leave insufficient audit workspace')
    plain_bytes = len(inner)
    plain_sha = hashlib.sha256(inner).hexdigest()
    blob = inner
    if objective == 'compact':
        from trajectory_codec import archive_envelope

        blob = archive_envelope.compact(inner, max_work_bytes=work)
        recovered = archive_envelope.unwrap(blob, max_work_bytes=work - len(inner))
        if recovered != inner:
            raise ValueError('Compact objective changed accepted inner archive bytes')
        del recovered, inner
    if len(blob) > MAX_ARCHIVE_BYTES:
        raise MemoryError('Complete observed-field objective archive exceeds 64 MiB')
    quality = _audit_candidate(blob, source, epsilon, binaries, work, deadline)
    _remaining(deadline)
    return blob, dict(
        complete_bytes=len(blob),
        archive_sha256=hashlib.sha256(blob).hexdigest(),
        plain_complete_bytes=plain_bytes,
        plain_archive_sha256=plain_sha,
        objective=objective,
        exact_inner_bytes_preserved=objective == 'compact',
        independent_audit=quality,
        encoder_metrics=metrics,
        verified_encode_seconds=time.perf_counter() - began,
        audit_passed=True,
        full_coverage=True,
    )


def _objective(value):
    if value not in ('plain', 'compact'):
        raise ValueError('objective must be plain or compact')
    return value


def encode_candidate(
    X,
    times=None,
    valid=None,
    epsilon=0.5,
    *,
    candidate='native-delta',
    track_ids=None,
    organ_labels=None,
    decoder_binaries=None,
    objective='plain',
    batch_tracks=128,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=120,
    plas_python=None,
):
    """Encode/audit one explicit catalogue member; return (complete bytes, metrics)."""
    deadline = time.monotonic() + _wall(wall_seconds)
    _integer(batch_tracks, 1, 256, 'batch_tracks')
    _objective(objective)
    definition = candidate_description(candidate)
    binaries = _binaries(decoder_binaries)
    plas_python = _plas_python(plas_python)
    source, epsilon = _prepare(X, times, valid, epsilon, track_ids, organ_labels, max_work_bytes)
    unavailable = _compatible(definition, source, binaries, plas_python)
    if unavailable:
        raise CandidateUnavailable(*unavailable)
    blob, metrics = _attempt(
        definition,
        source,
        epsilon,
        binaries,
        objective,
        batch_tracks,
        max_work_bytes - source.own_workspace_bytes,
        deadline,
        plas_python,
    )
    if (
        _fingerprint(
            source.positions, source.times, source.valid, source.track_ids, source.organ_labels
        )
        != source.fingerprint
    ):
        raise ValueError('Candidate mutated the frozen original field')
    _remaining(deadline)
    return blob, dict(
        metrics,
        candidate=candidate,
        source_fingerprint_sha256=source.fingerprint,
        identity_defaults=source.identity_defaults,
    )


def _serialized_plan(plan):
    raw = json.dumps(plan, separators=(',', ':'), allow_nan=False).encode()
    if len(raw) > MAX_PLAN_BYTES or len(raw) * _METADATA_EXPANSION + (256 << 10) > _METADATA_WORK:
        raise MemoryError('Observed-field decision exceeds its bounded metadata workspace')
    return raw


def select_field_encoder(
    X,
    times=None,
    valid=None,
    epsilon=0.5,
    *,
    track_ids=None,
    organ_labels=None,
    decoder_binaries=None,
    profile='balanced',
    candidates=None,
    objective='plain',
    batch_tracks=128,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=120,
    progress=None,
    plas_python=None,
):
    """Measure a complete finite field catalogue and return its accepted winner.

    Byte ties retain requested order. Missing optional dependencies and float64
    incompatibility are explicit skipped rows. A whole-selection deadline gives
    an incomplete plan and no winner. ``compact`` compares every candidate's
    complete envelope; no inner-format dominance bound is used.
    """
    started = time.monotonic()
    deadline = started + _wall(wall_seconds)
    _integer(batch_tracks, 1, 256, 'batch_tracks')
    _objective(objective)
    if profile not in PROFILES:
        raise ValueError('Unknown observed-field profile')
    labels = list(PROFILES[profile]) if candidates is None else candidates
    if (
        not isinstance(labels, (list, tuple))
        or not 1 <= len(labels) <= MAX_CANDIDATES
        or any(not isinstance(label, str) for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError('candidates must contain 1..12 distinct explicit observed-field labels')
    definitions = [candidate_description(label) for label in labels]
    if progress is not None and not callable(progress):
        raise ValueError('progress must be an observational callable or None')
    binaries = _binaries(decoder_binaries)
    plas_python = _plas_python(plas_python)
    source, epsilon = _prepare(X, times, valid, epsilon, track_ids, organ_labels, max_work_bytes)
    source_start = source_fingerprints()
    plan = dict(
        schema=1,
        scope='bounded-observed-field',
        contract_id='points-observed-euclidean-v1',
        status='running',
        profile=profile,
        objective=objective,
        epsilon=epsilon,
        selected=None,
        selection_basis='smallest freshly audited complete field archive among the finite compatible requested candidates; stable order ties',
        source_shape=list(source.positions.shape),
        source_dtype=source.positions.dtype.str,
        original_track_rows=len(source.positions),
        visible_samples=int(source.valid.sum()),
        source_nonempty_tracks=int(source.valid.any(axis=1).sum()),
        full_coverage=True,
        coverage_policy='strict; no observations removed or interpolated',
        source_fingerprint_sha256=source.fingerprint,
        identity_defaults=source.identity_defaults,
        source_code_sha256=source_start,
        source_code_end_sha256=None,
        source_code_unchanged=None,
        requested_candidates=list(labels),
        candidates=[],
        provided_decoder_families=sorted(binaries),
        provided_encoder_dependencies=['plas-python'] if plas_python is not None else [],
        limits=dict(
            max_work_bytes=max_work_bytes,
            own_workspace_bytes=source.own_workspace_bytes,
            wall_seconds=wall_seconds,
            threads=1,
            batch_tracks=batch_tracks,
            max_candidates=MAX_CANDIDATES,
            max_archive_bytes=MAX_ARCHIVE_BYTES,
            max_candidate_metrics_bytes=MAX_METRICS_BYTES,
            max_plan_bytes=MAX_PLAN_BYTES,
            hard_process_limits='caller must enforce CPU, affinity and address-space caps',
        ),
        elapsed_seconds=0.0,
    )
    best = None

    def checkpoint():
        plan['elapsed_seconds'] = time.monotonic() - started
        raw = _serialized_plan(plan)
        if progress is not None:
            # Observers receive a detached JSON snapshot. Their mutations cannot
            # change candidate order, audits, incumbent state or published proof.
            progress(json.loads(raw))

    checkpoint()
    try:
        for definition in definitions:
            _remaining(deadline)
            row = dict(
                definition,
                status='pending',
                passed=False,
                complete_bytes=None,
                retained_incumbent_bytes=len(best[0]) if best else 0,
            )
            unavailable = _compatible(definition, source, binaries, plas_python)
            if unavailable:
                row.update(status='skipped', skip_reason=unavailable[0], error=unavailable[1])
            else:
                work = max_work_bytes - source.own_workspace_bytes - row['retained_incumbent_bytes']
                began = time.perf_counter()
                try:
                    if work < 1 << 20:
                        raise MemoryError(
                            'Retained incumbent leaves insufficient candidate workspace'
                        )
                    blob, metrics = _attempt(
                        definition,
                        source,
                        epsilon,
                        binaries,
                        objective,
                        batch_tracks,
                        work,
                        deadline,
                        plas_python,
                    )
                    accepted_row = dict(
                        row, **metrics, status='pass', passed=True, candidate_workspace_bytes=work
                    )
                    # Admit diagnostics before retaining them in the whole-plan
                    # reserve. A large new row remains charged to candidate work
                    # until this check; rejection retains only a small failure.
                    _serialized_plan(dict(plan, candidates=plan['candidates'] + [accepted_row]))
                    row = accepted_row
                    if best is None or len(blob) < len(best[0]):
                        best = blob, definition['label'], metrics
                    blob = None
                except Exception as error:
                    accepted_row = None
                    metrics = None
                    row.update(
                        status='budget_failure'
                        if isinstance(error, (MemoryError, TimeoutError))
                        else 'failed',
                        complete_bytes=None,
                        error_type=type(error).__name__,
                        error=str(error)[:2048],
                        attempted_seconds=time.perf_counter() - began,
                        candidate_workspace_bytes=work,
                    )
                    plan['candidates'].append(row)
                    checkpoint()
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            'Observed-field whole-selection deadline exhausted'
                        ) from error
                    continue
            plan['candidates'].append(row)
            checkpoint()
        _remaining(deadline)
        if best is None:
            plan.update(status='failed', error='No complete observed-field candidate passed')
            checkpoint()
            raise FieldSelectionFailure(plan['error'], plan)
        # Recheck the retained winner after the whole finite search. Earlier
        # candidates, caller mutations or changed dependencies cannot replace
        # this final complete decode and original-snapshot acceptance.
        final_quality = _audit_candidate(
            best[0],
            source,
            epsilon,
            binaries,
            max_work_bytes - source.own_workspace_bytes,
            deadline,
        )
        if (
            _fingerprint(
                source.positions, source.times, source.valid, source.track_ids, source.organ_labels
            )
            != source.fingerprint
        ):
            raise ValueError('An encoder changed the frozen original observed field')
        end = source_fingerprints()
        if end != source_start:
            raise ValueError('Observed-field implementation changed during selection')
        _remaining(deadline)
        plan.update(
            status='selected',
            selected=dict(
                label=best[1],
                complete_bytes=len(best[0]),
                archive_sha256=hashlib.sha256(best[0]).hexdigest(),
                objective=objective,
                independent_audit=final_quality,
            ),
            source_code_end_sha256=end,
            source_code_unchanged=True,
            attempted_candidates=sum(r['status'] != 'skipped' for r in plan['candidates']),
            eligible_candidates=sum(r['status'] != 'skipped' for r in plan['candidates']),
            passing_candidates=sum(r['status'] == 'pass' for r in plan['candidates']),
            skipped_candidates=sum(r['status'] == 'skipped' for r in plan['candidates']),
        )
        checkpoint()
        return best[0], plan
    except TimeoutError as error:
        plan.update(status='timed-out', selected=None, error=str(error)[:2048])
        try:
            checkpoint()
        except Exception:
            pass
        raise FieldSelectionTimeout(str(error), plan) from error
    except FieldSelectionFailure:
        raise
    except Exception as error:
        plan.update(
            status='failed', selected=None, error_type=type(error).__name__, error=str(error)[:2048]
        )
        try:
            checkpoint()
        except Exception:
            pass
        raise FieldSelectionFailure(str(error), plan) from error


def main(argv=None):
    from .observed_cli import main as cli_main

    return cli_main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
