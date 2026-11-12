"""Sample-time trajectory compression with explicit resource and error contracts."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import math

import numpy as np

from trajectory_codec.native import baselines
from trajectory_codec import container

BASELINES = baselines.METHODS
TEMPORAL = (
    'rdp-linear',
    'greedy-linear',
    'greedy-mixed',
    'split-cubic',
    'dp-linear',
    'dp-mixed',
    'dp-count',
)
TRANSFORMS = ('dct', 'pca', 'zfp', 'zfp-delta')
EXTRA = ('delta2-shuffle', 'adaptive-delta', 'auto-predict')
ZFP_TUNED = ('zfp-auto', 'zfp-delta-auto')
SPATIOTEMPORAL = ('spatial-anchors', 'spatial-basis', 'affine-field', 'control-field')
GROUPED = ('grouped-sparse', 'rigid-groups')
METHODS = (
    BASELINES
    + TEMPORAL
    + TRANSFORMS
    + EXTRA
    + ZFP_TUNED
    + SPATIOTEMPORAL
    + GROUPED
    + ('auto-spatiotemporal', 'auto-grouped')
)
DEFAULT_WORK_BYTES = 256 << 20


@dataclass(frozen=True)
class NativeMethod:
    """How the shared packet API calls one native backend module.

    ``module`` owns ``encode(X, times, valid, epsilon, method=..., **options)``
    returning ``(arrays, details)`` and ``decode(arrays, details, times, valid)``
    returning positions. The flags say which shared budgets each call receives.
    """

    module: str
    encode_work: bool = True  # encode receives max_work_bytes
    encode_threads: bool = False  # encode receives threads
    decode_budget: bool = False  # decode receives max_work_bytes and threads
    quantization_ratio: bool = False  # encode defaults quantization_ratio=1.0
    storage_layouts: bool = False  # alternative control storage layouts apply


def _family(names, module, **flags):
    return {name: NativeMethod(module, **flags) for name in names}


_BUDGETED = dict(encode_threads=True, decode_budget=True)
# The single table of native packet methods. Composite Auto methods are searches
# over these and have no backend module of their own.
NATIVE_METHODS = {
    **_family(BASELINES, 'native.baselines', encode_work=False),
    **_family(EXTRA, 'native.predictive_extra'),
    **_family(ZFP_TUNED, 'native.zfp_tuned'),
    **_family(TRANSFORMS, 'native.transforms'),
    **_family(
        TEMPORAL, 'native.temporal', quantization_ratio=True, storage_layouts=True, **_BUDGETED
    ),
    'dp-mixed-lp': NativeMethod('native.temporal_lp', quantization_ratio=True, **_BUDGETED),
    'spatial-anchors': NativeMethod('native.spatial_anchors', **_BUDGETED),
    'spatial-anchors-blend': NativeMethod('native.spatial_anchors', **_BUDGETED),
    'spatial-basis': NativeMethod('native.spatial_basis', **_BUDGETED),
    'affine-field': NativeMethod('native.affine_field', **_BUDGETED),
    'control-field': NativeMethod('native.control_field', **_BUDGETED),
    'grouped-sparse': NativeMethod('native.grouped_sparse', storage_layouts=True, **_BUDGETED),
    'rigid-groups': NativeMethod('native.rigid_groups', **_BUDGETED),
    'coverage-subset': NativeMethod('coverage', encode_work=False, decode_budget=True),
}
assert set(SPATIOTEMPORAL + GROUPED) <= set(NATIVE_METHODS)
assert len(NATIVE_METHODS) == len(METHODS) - 2 + 3  # minus two Auto composites, plus library-only


def native_method(method):
    """Return the table entry for ``method`` or raise the public unknown-method error."""
    entry = NATIVE_METHODS.get(method) if isinstance(method, str) else None
    if entry is None:
        raise ValueError('Unknown trajectory method: ' + str(method))
    return entry


def _has(method, flag):
    entry = NATIVE_METHODS.get(method) if isinstance(method, str) else None
    return entry is not None and getattr(entry, flag)


@dataclass(frozen=True)
class TrajectoryRecord:
    positions: np.ndarray
    times: np.ndarray
    valid: np.ndarray
    metadata: dict
    retained_tracks: np.ndarray | None = None
    source_valid: np.ndarray | None = None


def _shape(shape):
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 3
        or any(type(n) is not int or n < 1 for n in shape)
        or shape[2] not in (2, 3)
    ):
        raise ValueError('Expected a nonempty (tracks, frames, 2 or 3) array')
    return tuple(shape)


def workspace_bound(shape, method):
    """Conservative per-packet working allocation estimate, excluding caller input.

    Streaming limits the packet shape. A process address-space limit in the CLI
    additionally bounds native libraries/JIT, whose allocations are not governed
    by this estimate. This estimate is deliberately not a claimed RSS theorem.
    """
    M, T, D = _shape(list(shape))
    n = M * T * D
    # Dense models, source conversion, packing copies, decode and audit temporaries.
    base = n * 128 + M * T * 32 + T * 16 + (8 << 20)
    if method in GROUPED or method in ('auto-grouped', 'coverage-subset'):
        base += n * 256 + M * T * 32 + ((M + 127) // 128) * 32768
    if method == 'control-field':
        base += n * 128 + T * (1 << D) ** 2 * 32 + ((M + 127) // 128) * 32768
    if method == 'dct':
        base += min(T, 256) ** 2 * 16
    if method == 'pca':
        base += min(M, 256) * T * D * 64
    return base


def _inputs(X, times, valid):
    X = np.asarray(X)
    _shape(list(X.shape))
    if X.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('Positions must be float32 or float64')
    M, T, D = X.shape
    times = np.arange(T, dtype=np.float64) if times is None else np.asarray(times, dtype=np.float64)
    if times.shape != (T,) or not np.all(np.isfinite(times)) or not np.all(np.diff(times) > 0):
        raise ValueError('Times must be finite, strictly increasing, and match frames')
    finite = np.all(np.isfinite(X), axis=2)
    if valid is None:
        valid = finite
    else:
        valid = np.asarray(valid)
        if valid.dtype != np.dtype('bool') or valid.shape != (M, T):
            raise ValueError('Validity must be a boolean (tracks, frames) array')
        if np.any(valid & ~finite):
            raise ValueError('A visible position is not finite')
    return X, times, valid


def audit(reference, reconstructed, valid, epsilon):
    """Fresh Euclidean errors on visible original samples (no curve-time claim)."""
    if np.shape(reference) != np.shape(reconstructed) or np.shape(valid) != np.shape(reference)[:2]:
        raise ValueError('Audit shapes differ')
    a = np.asarray(reference)[valid].astype(np.float64)
    b = np.asarray(reconstructed)[valid].astype(np.float64)
    error = np.hypot.reduce(a - b, axis=1)
    if len(error):
        maximum = float(np.max(error))
        rms = float(maximum * np.sqrt(np.mean((error / maximum) ** 2))) if maximum else 0.0
        p99 = float(np.percentile(error, 99))
    else:
        maximum = rms = p99 = 0.0
    return dict(
        max_error=maximum,
        rms_error=rms,
        p99_error=p99,
        passed=bool(np.all(np.isfinite(error)) and maximum <= epsilon),
        visible_samples=int(len(error)),
    )


def _backend(method):
    return importlib.import_module('.' + native_method(method).module, __package__)


def _workspace_need(shape, method, options):
    need = workspace_bound(shape, method)
    if method in TEMPORAL and options.get('storage_layout', 'absolute') != 'absolute':
        need += math.prod(shape) * 256
    if options.get('drop_fraction', 0):
        need += math.prod(shape) * 384
    return need


def _preflight(X, epsilon, method, threads, max_work_bytes, options):
    if not isinstance(threads, int) or isinstance(threads, bool) or not 1 <= threads <= 8:
        raise ValueError('threads must be an integer in [1,8]')
    if not isinstance(max_work_bytes, int) or max_work_bytes < (1 << 20):
        raise ValueError('max_work_bytes must be an integer of at least 1 MiB')
    # Check sizes before allocating finite masks or converted copies.
    need = _workspace_need(np.shape(X), method, options)
    if need > max_work_bytes:
        raise MemoryError(
            f'Estimated packet workspace {need} exceeds budget {max_work_bytes}; stream smaller track batches'
        )
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('epsilon must be positive and finite')
    return need


def _effective_search_options(method, options):
    """Conservative defaults: preserve option types and unknown options exactly."""
    import inspect

    effective = dict(options)
    if method == 'auto-grouped':
        effective.setdefault('max_trials', 6)
        return effective, ()
    if method == 'auto-spatiotemporal':
        candidates = effective.setdefault(
            'candidates',
            (
                'delta',
                'field-predict',
                'greedy-mixed',
                'spatial-anchors',
                'affine-field',
                'spatial-basis',
            ),
        )
        defaults = {'spatial-anchors': dict(anchor_counts=(1,), selectors=('motion',), blend=False)}
        effective.setdefault(
            'candidate_options', {m: defaults[m] for m in candidates if m in defaults}
        )
        return effective, ()
    backend = _backend(method)
    for name, param in inspect.signature(backend.encode).parameters.items():
        if (
            name not in ('X', 'times', 'valid', 'epsilon', 'method', 'threads', 'max_work_bytes')
            and param.default is not inspect.Parameter.empty
        ):
            effective.setdefault(name, param.default)
    effective.setdefault('storage_layout', 'absolute')
    effective.setdefault('drop_fraction', 0.0)
    if _has(method, 'quantization_ratio'):
        effective.setdefault('quantization_ratio', 1.0)
        if 'quantization_ratio' not in options:
            effective['quantization_ratio'] = 1.0
    return effective, (id(backend.encode), id(backend.decode))


def encode(
    X,
    times=None,
    valid=None,
    epsilon=0.5,
    method='delta2',
    *,
    threads=1,
    max_work_bytes=DEFAULT_WORK_BYTES,
    verify=True,
    **options,
):
    """Encode unchanged packet bytes; Auto may reuse audited request-local packets.

    Explicit ``trajectory_codec.search.SearchSession`` contexts expose a bounded
    API-trial DAG. A direct non-Auto encode outside a session retains its no-hash
    path. ``verify=False`` packets enter reuse only after a caller audit accepts
    them; generic selection still freshly decodes/audits every outer candidate.
    """
    from trajectory_codec import search

    session = search.current_session()
    composite = isinstance(method, str) and method in search.COMPOSITES
    if session is None:
        if not composite:
            return _encode_impl(
                X,
                times,
                valid,
                epsilon,
                method,
                threads=threads,
                max_work_bytes=max_work_bytes,
                verify=verify,
                **options,
            )
        # Run the same preflight before session setup/source hashing.
        _preflight(X, epsilon, method, threads, max_work_bytes, options)
        with search.SearchSession(max_work_bytes=max_work_bytes):
            return encode(
                X,
                times,
                valid,
                epsilon,
                method,
                threads=threads,
                max_work_bytes=max_work_bytes,
                verify=verify,
                **options,
            )
    leaf = not composite and not bool(options.get('drop_fraction', 0))
    key = None
    try:
        need = _preflight(X, epsilon, method, threads, max_work_bytes, options)
        can_hash = session.prepare(need, max_work_bytes)
    except Exception as error:
        node = session.begin(method, leaf, None)
        session.failed(node, error)
        session.end(node)
        raise
    if can_hash and leaf and type(verify) is bool:
        try:
            effective, functions = _effective_search_options(method, options)
            key = search.request_key(
                X,
                times,
                valid,
                epsilon,
                method,
                effective,
                threads,
                max_work_bytes,
                session.identity,
                (id(_encode_impl), id(_backend), id(decode), *functions),
            )
        except TimeoutError as error:
            node = session.begin(method, leaf, None)
            session.failed(node, error)
            session.end(node)
            raise
        except Exception:
            key = None  # Unsupported/custom options keep their legacy producer path.
    node = session.begin(method, leaf, key)
    try:
        entry = session.lookup(key)
        if entry is not None:
            packet, origin = entry
            node['reused_from'] = origin
            session.finish(node, key, packet, True, hit=True)
            return packet
        session.execution(node)
        packet = _encode_impl(
            X,
            times,
            valid,
            epsilon,
            method,
            threads=threads,
            max_work_bytes=max_work_bytes,
            verify=verify,
            **options,
        )
        if key is not None:
            # A producer/caller must not leave a packet under a pre-mutation key.
            if session.room < search.HASH_WORK_BYTES:
                key = None
            else:
                try:
                    effective_after, functions_after = _effective_search_options(method, options)
                    after = search.request_key(
                        X,
                        times,
                        valid,
                        epsilon,
                        method,
                        effective_after,
                        threads,
                        max_work_bytes,
                        session.identity,
                        (id(_encode_impl), id(_backend), id(decode), *functions_after),
                    )
                    if after != key:
                        node['input_or_producer_changed'] = True
                        key = None
                except TimeoutError:
                    raise
                except Exception:
                    key = None  # Key setup is optional; successful legacy output survives.
        session.finish(node, key, packet, verify if type(verify) is bool else False)
        return packet
    except Exception as error:
        session.failed(node, error)
        raise
    finally:
        session.end(node)


def _encode_impl(
    X,
    times=None,
    valid=None,
    epsilon=0.5,
    method='delta2',
    *,
    threads=1,
    max_work_bytes=DEFAULT_WORK_BYTES,
    verify=True,
    **options,
):
    """Encode one bounded packet. CLI streams packets for arbitrarily many tracks.

    Error is max Euclidean distance at visible original sample times. Invalid
    coordinates are intentionally absent. ``verify=False`` requires the caller
    to perform a fresh decode and audit, as the benchmark does.
    """
    _preflight(X, epsilon, method, threads, max_work_bytes, options)
    X, times, valid = _inputs(X, times, valid)
    drop_fraction = options.pop('drop_fraction', 0.0)
    if (
        not isinstance(drop_fraction, (int, float, np.number))
        or isinstance(drop_fraction, (bool, np.bool_))
        or not np.isfinite(drop_fraction)
        or not 0 <= drop_fraction <= 0.25
    ):
        raise ValueError('drop_fraction must be finite and in [0,0.25]')
    if drop_fraction:
        from trajectory_codec import coverage

        packet = coverage.encode_subset(
            X,
            times,
            valid,
            float(epsilon),
            method,
            drop_fraction=float(drop_fraction),
            threads=threads,
            max_work_bytes=max_work_bytes,
            encode_options=options,
        )
        if verify:
            restored = decode(packet, max_work_bytes=max_work_bytes, threads=threads)
            if (
                np.any(restored.valid & ~valid)
                or not audit(X, restored.positions, restored.valid, float(epsilon))['passed']
            ):
                raise ValueError('Coverage packet failed retained-source audit')
        return packet
    if method == 'auto-grouped':
        max_trials = options.pop('max_trials', 6)
        if type(max_trials) is not int or not 1 <= max_trials <= 6 or options:
            raise ValueError('auto-grouped accepts max_trials in [1,6]')
        # Exact complete packets compete; the old automatic selector remains
        # an unchanged witness, so new storage/model overhead cannot regress it.
        profiles = (
            ('auto-spatiotemporal', {}),
            ('greedy-mixed', {'storage_layout': 'auto-bitplanes'}),
            ('grouped-sparse', {'storage_layout': 'auto-bitplanes', 'ordering_mode': 'motion'}),
            ('grouped-sparse', {'storage_layout': 'auto-bitplanes', 'ordering_mode': 'plas'}),
            ('rigid-groups', {'ordering': 'motion'}),
            ('rigid-groups', {'ordering': 'plas'}),
        )
        best = None
        for candidate, profile in profiles[:max_trials]:
            try:
                packet = encode(
                    X,
                    times,
                    valid,
                    epsilon,
                    candidate,
                    threads=threads,
                    max_work_bytes=max_work_bytes,
                    verify=True,
                    **profile,
                )
            except (ValueError, MemoryError, FloatingPointError, OverflowError):
                continue
            if best is None or len(packet) < len(best):
                best = packet
        if best is None:
            raise ValueError('No grouped compression candidate satisfied the contract')
        return best
    if method == 'auto-spatiotemporal':
        candidates = tuple(
            options.pop(
                'candidates',
                (
                    'delta',
                    'field-predict',
                    'greedy-mixed',
                    'spatial-anchors',
                    'affine-field',
                    'spatial-basis',
                ),
            )
        )
        default_options = {
            'spatial-anchors': dict(anchor_counts=(1,), selectors=('motion',), blend=False)
        }
        candidate_options = options.pop(
            'candidate_options', {m: default_options[m] for m in candidates if m in default_options}
        )
        allowed = set(BASELINES + TEMPORAL + SPATIOTEMPORAL + GROUPED)
        if (
            options
            or not 1 <= len(candidates) <= 7
            or len(set(candidates)) != len(candidates)
            or any(m not in allowed for m in candidates)
            or not isinstance(candidate_options, dict)
            or any(
                k not in candidates or not isinstance(v, dict) for k, v in candidate_options.items()
            )
        ):
            raise ValueError('Invalid bounded spatiotemporal candidate profile')
        best = None
        for candidate in candidates:
            try:
                packet = encode(
                    X,
                    times,
                    valid,
                    epsilon,
                    candidate,
                    threads=threads,
                    max_work_bytes=max_work_bytes,
                    verify=True,
                    **candidate_options.get(candidate, {}),
                )
            except (ValueError, MemoryError, FloatingPointError, OverflowError):
                continue
            if best is None or len(packet) < len(best):
                best = packet
        if best is None:
            best = encode(
                X,
                times,
                valid,
                epsilon,
                'raw-zstd',
                threads=threads,
                max_work_bytes=max_work_bytes,
                verify=True,
            )
        # The selected codec's exact packet is returned, so selector metadata
        # cannot erase a measured gain. Profiles/trial time live in run evidence.
        return best
    backend = _backend(method)
    storage_layout = options.pop('storage_layout', 'absolute')
    if storage_layout not in (
        'absolute',
        'auto',
        'auto-bitplanes',
        'absolute-shuffle',
        'delta',
        'delta-shuffle',
        'spatial-delta',
        'spatial-delta-shuffle',
        'zigzag-bitplanes',
        'delta-zigzag-bitplanes',
    ):
        raise ValueError('Unknown temporal storage layout')
    if storage_layout != 'absolute' and not _has(method, 'storage_layouts'):
        raise ValueError('Storage layouts require a temporal or grouped-sparse codec')
    if storage_layout.startswith('spatial-') and method != 'grouped-sparse':
        raise ValueError('Spatial control prediction requires grouped-sparse ordering')
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        entry = native_method(method)
        kwargs = dict(options)
        if entry.encode_work:
            kwargs['max_work_bytes'] = max_work_bytes
        if entry.encode_threads:
            kwargs['threads'] = threads
        if entry.quantization_ratio:
            kwargs.setdefault('quantization_ratio', 1.0)
        arrays, details = backend.encode(X, times, valid, float(epsilon), method=method, **kwargs)
    if any(name.startswith('_') for name in arrays):
        raise ValueError('Backend used a reserved array name')
    arrays = dict(arrays, _times=times, _valid=np.packbits(valid.ravel(), bitorder='little'))
    metadata = dict(
        schema=1,
        method=method,
        shape=list(X.shape),
        dtype=X.dtype.str,
        epsilon=float(epsilon),
        details=details,
    )
    blob = container.pack(
        arrays, metadata, compression='none' if method == 'raw' else 'zstd', level=3
    )
    if storage_layout != 'absolute':
        from trajectory_codec.native import temporal_layout

        layout_valid = valid[arrays['track_order']] if details.get('track_ordered') else valid
        automatic = storage_layout in ('auto', 'auto-bitplanes')
        bitplanes = storage_layout in (
            'auto-bitplanes',
            'zigzag-bitplanes',
            'delta-zigzag-bitplanes',
        )
        found = automatic
        for name, candidate_arrays, candidate_details in temporal_layout.layout_candidates(
            arrays,
            details,
            layout_valid,
            max_work_bytes=max_work_bytes,
            include_bitplanes=bitplanes,
        ):
            if not automatic and name != storage_layout:
                continue
            candidate_meta = dict(metadata, details=candidate_details)
            packet = container.pack(candidate_arrays, candidate_meta, compression='zstd', level=3)
            if not automatic or len(packet) < len(blob):
                blob = packet
            found = True
        if not found:
            # Unrepresentable integer differences retain the safe original.
            blob = container.pack(arrays, metadata, compression='zstd', level=3)
    if verify:
        restored = decode(blob, max_work_bytes=max_work_bytes, threads=threads)
        measured = audit(X, restored.positions, valid, float(epsilon))
        if not measured['passed']:
            raise ValueError(f'Decoded error {measured["max_error"]} exceeds epsilon {epsilon}')
    return blob


def decode(blob, *, max_work_bytes=DEFAULT_WORK_BYTES, threads=1):
    """Decode a bounded packet, validating size before allocating output arrays."""
    if not isinstance(threads, int) or not 1 <= threads <= 8:
        raise ValueError('threads must be in [1,8]')
    info = container.packet_info(blob)
    meta = info['metadata']
    if not isinstance(meta, dict) or meta.get('schema') != 1:
        raise ValueError('Unsupported trajectory schema')
    if not isinstance(meta.get('details'), dict):
        raise ValueError('Malformed trajectory backend metadata')
    shape = _shape(meta['shape'])
    method = meta['method']
    if meta.get('details', {}).get('shape') != list(shape):
        raise ValueError('Backend dimensions differ from packet dimensions')
    if method == 'coverage-subset' and (
        meta['details'].get('epsilon') != meta.get('epsilon')
        or meta['details'].get('source_dtype') != meta.get('dtype')
        or meta['details'].get('coverage') != meta.get('coverage')
    ):
        raise ValueError('Coverage summary differs from outer packet contract')
    need = workspace_bound(shape, method)
    if method in TEMPORAL and 'storage_layout' in meta.get('details', {}):
        need += math.prod(shape) * 256
    if need > max_work_bytes:
        raise MemoryError('Decoded packet exceeds working-memory budget')
    from trajectory_codec.search import current_session

    session = current_session()
    if session is not None:
        session.prepare(need, max_work_bytes)
    dtype = np.dtype(meta['dtype'])
    if dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('Unsupported position dtype')
    arrays, meta = container.unpack(blob, max_bytes=max_work_bytes)
    M, T, D = shape
    packed = arrays.pop('_valid')
    times = arrays.pop('_times')
    if packed.dtype != np.uint8 or packed.shape != ((M * T + 7) // 8,):
        raise ValueError('Malformed visibility array')
    if (
        times.dtype != np.dtype('<f8')
        or times.shape != (T,)
        or not np.all(np.isfinite(times))
        or not np.all(np.diff(times) > 0)
    ):
        raise ValueError('Malformed timestamp array')
    valid = np.unpackbits(packed, bitorder='little', count=M * T).reshape(M, T).astype(bool)
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        kwargs = (
            dict(max_work_bytes=max_work_bytes, threads=threads)
            if _has(method, 'decode_budget')
            else {}
        )
        positions = _backend(method).decode(arrays, meta['details'], times, valid, **kwargs)
    if np.shape(positions) != shape:
        raise ValueError('Backend decoded incorrect dimensions')
    with np.errstate(over='ignore', invalid='ignore'):
        positions = np.asarray(positions, dtype=dtype)
    if not np.all(np.isfinite(positions[valid])):
        raise ValueError('Decoded visible positions are not finite')
    positions[~valid] = np.nan
    retained = (
        np.unpackbits(arrays['retained'], bitorder='little', count=M).astype(bool)
        if method == 'coverage-subset'
        else None
    )
    source_valid = (
        np.unpackbits(arrays['source_valid'], bitorder='little', count=M * T)
        .reshape(M, T)
        .astype(bool)
        if method == 'coverage-subset'
        else None
    )
    return TrajectoryRecord(positions, times, valid, meta, retained, source_valid)
