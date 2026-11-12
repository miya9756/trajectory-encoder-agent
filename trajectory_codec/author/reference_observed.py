"""Visibility-preserving transport for five unchanged author numerical cores.

This is a benchmark adapter, not a new compression algorithm. Rows with the
same contiguous observed interval share an original-order dense field; gaps are
never filled and hidden samples are never sent to a core. The common exact
fallback for a group with fewer than two rows/frames or 64 row-frame samples
avoids tiny native inputs. Every fallback byte and all routing/identity bytes
count. The sample floor was fixed on synthetic preflight: MDZ's unchanged
driver allocates only twice the raw scalar bytes for compressed output, while
its quantizer/Huffman/Zstd framing has fixed overhead. It is not a success
guarantee for larger groups; native errors are retained, never rescued.

One candidate-wide CPU/wall budget covers all native commands and its fresh
decode. The fixed limits are 512 interval groups, 65,536 row routes, 256 MiB
declared workspace and 768 MiB author-process address space. Callers must also
install a process limit before numerical imports (as the benchmark worker does).
Existing fixed-topology archives/adapters remain unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time

from trajectory_common.reference_runtime import ReferencePolicy, ReferenceRuntime
from trajectory_common.reference_transport import hexadecimal
from trajectory_common.archive_registry import REFERENCE_MODULES
from trajectory_common.mdz_policy import effective_profile, unsafe_full_probe

DEFAULT_WORK_BYTES = 256 << 20
MAX_STREAM_BYTES = 64 << 20
MAX_ARCHIVE_BYTES = MAX_STREAM_BYTES + (4 << 20)
MAX_IDENTITY_BYTES = 2 << 20
MAX_GROUPS = 512
MAX_ROUTES = 65536
MIN_AUTHOR_SAMPLES = 64
EXACT_FALLBACK = 'exact-f32-if-rows<2-or-frames<2-or-rows*frames<64'
METHODS = ('mdz', 'hrtc', 'pfpl', 'sperr', 'mixpiece')
_runtime = ReferenceRuntime(
    ReferencePolicy(
        'Observed author reference',
        child_address_space_bytes=768 << 20,
        max_stream_bytes=MAX_STREAM_BYTES,
        max_transient_bytes=192 << 20,
        max_work_bytes=DEFAULT_WORK_BYTES,
    )
)
_run = _runtime.run


@dataclass(frozen=True)
class ObservedRecord:
    positions: object
    times: object
    valid: object
    track_ids: object
    organ_labels: object
    metadata: dict


def _method(method, profile):
    if method not in METHODS:
        raise ValueError('Unknown observed reference method')
    module = importlib.import_module(REFERENCE_MODULES[method])
    if not isinstance(profile, str) or profile not in module.PROFILES:
        raise ValueError('Unknown frozen observed reference profile')
    return module


def _workspace(shape, raw_bytes, max_work_bytes):
    n, t, _ = _runtime.shape(list(shape))
    # Dense source/output, float64 audit/conversion copies, masks/routes and
    # simultaneous framing copies. This is a declared bound, not measured RSS.
    own = n * t * 3 * 4 * 18 + n * t * 4 + MAX_ROUTES * 4 + (16 << 20)
    if own + raw_bytes * 4 > max_work_bytes:
        raise MemoryError('Observed reference complete workspace exceeds budget')
    return own


def _ids(value, n, label, *, unique=False):
    import numpy as np

    if (
        not isinstance(value, np.ndarray)
        or value.shape != (n,)
        or value.dtype.kind not in 'iu'
        or value.dtype.itemsize > 8
    ):
        raise ValueError('Expected exact integer ' + label + ' per original row')
    if unique and len(np.unique(value)) != n:
        raise ValueError('Original track IDs must be unique')
    return np.ascontiguousarray(value)


def _inputs(X, times, valid, epsilon, track_ids, organ_labels, max_work_bytes):
    import numpy as np

    if not isinstance(X, np.ndarray) or X.dtype != np.float32 or X.ndim != 3:
        raise ValueError('Observed author reference requires float32 XYZ')
    n, t, _ = _runtime.shape(list(X.shape))
    _workspace(X.shape, 0, max_work_bytes)
    if (
        isinstance(epsilon, (bool, np.bool_))
        or not isinstance(epsilon, (int, float, np.number))
        or not math.isfinite(float(epsilon))
        or epsilon <= 0
    ):
        raise ValueError('epsilon must be finite and positive')
    if (
        not isinstance(times, np.ndarray)
        or times.dtype != np.float64
        or times.shape != (t,)
        or not np.all(np.isfinite(times))
        or not np.all(times[1:] > times[:-1])
    ):
        raise ValueError('Expected exact float64 strictly increasing timestamps')
    if not isinstance(valid, np.ndarray) or valid.dtype != np.bool_ or valid.shape != (n, t):
        raise ValueError('Expected original boolean visibility')
    for first in range(0, n, 128):
        if not np.all(np.isfinite(X[first : first + 128][valid[first : first + 128]])):
            raise ValueError('Every observed original position must be finite')
    ids = (
        np.arange(n, dtype=np.uint32)
        if track_ids is None
        else _ids(track_ids, n, 'track IDs', unique=True)
    )
    labels = None if organ_labels is None else _ids(organ_labels, n, 'organ labels')
    return np.ascontiguousarray(times, dtype='<f8'), np.ascontiguousarray(valid), ids, labels


def _groups(valid):
    import numpy as np

    grouped = {}
    total = 0
    for row, mask in enumerate(valid):
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
        for start, stop in edges.reshape(-1, 2):
            total += 1
            if total > MAX_ROUTES:
                raise ValueError('Observed reference row routes exceed fixed limit')
            key = int(start), int(stop)
            if key not in grouped:
                if len(grouped) >= MAX_GROUPS:
                    raise ValueError('Observed reference visibility groups exceed fixed limit')
                grouped[key] = []
            grouped[key].append(row)
    routes = []
    groups = []
    for (start, stop), rows in sorted(grouped.items()):
        groups.append(
            dict(
                start=start,
                stop=stop,
                route_start=len(routes),
                rows=len(rows),
                storage='raw' if _raw_group(len(rows), stop - start) else 'author',
            )
        )
        routes.extend(rows)
    return groups, np.asarray(routes, dtype='<u4')


def _raw_group(rows, frames):
    return rows < 2 or frames < 2 or rows * frames < MIN_AUTHOR_SAMPLES


def safe_mdz_profile(valid):
    """Choose one existing MDZ profile for all authored intervals in a field.

    Only groups actually sent to the author count. Exact fallback groups retain
    their original samples and need no adaptive probe, including all-hidden
    fields. This changes no author executable, grouping or packet format.
    """
    import numpy as np

    if not isinstance(valid, np.ndarray) or valid.dtype != np.bool_ or valid.ndim != 2:
        raise ValueError('MDZ safety policy requires bounded original boolean visibility')
    _runtime.shape([*valid.shape, 3])
    groups, _ = _groups(valid)
    return effective_profile(g['stop'] - g['start'] for g in groups if g['storage'] == 'author')


def _guard_mdz_profile(method, profile, groups):
    if (
        method == 'mdz'
        and profile == 'adp-full'
        and any(
            g['storage'] == 'author' and unsafe_full_probe(g['stop'] - g['start']) for g in groups
        )
    ):
        raise ValueError(
            'MDZ adp-full has an unsafe adaptive probe on eligible11..18-frame intervals; use adp-batch10'
        )


def _parameters(method, profile, epsilon, module, *, source_bound=None):
    scalar = math.nextafter(float(epsilon) / math.sqrt(3), 0.0)
    if scalar <= 0:
        raise ValueError('epsilon too small for scalar tolerance')
    if method == 'mdz':
        return dict(
            scalar_tolerance=scalar,
            batch_size=module.PROFILES[profile],
            adaptive_method=-1,
            block_size=128,
            quantbin_count=1024,
            layout='planes-tn',
        )
    if method == 'hrtc':
        scalar, settings = module._settings(epsilon, profile, source_bound)
        return dict(scalar_tolerance=scalar, source_bound=source_bound, **settings)
    if method == 'pfpl':
        scalar, effective = module._tolerance(epsilon)
        return dict(
            scalar_tolerance=scalar, effective_scalar_tolerance_f32=effective, layout='planes-nt'
        )
    if method == 'sperr':
        return dict(scalar_tolerance=scalar, layout=profile, threads=1, quality_mode='absolute-PWE')
    return dict(scalar_tolerance=module._scalar(epsilon), layout=profile)


def _native_group(X, method, profile, epsilon, module, binary, budget, stream_allowance):
    """Invoke existing pinned native drivers; retain their original algorithms."""
    import numpy as np

    n, t, _ = X.shape
    if method == 'mdz' and profile == 'adp-full' and unsafe_full_probe(t):
        raise ValueError(
            'MDZ adp-full has an unsafe adaptive probe on11..18 frames; use adp-batch10'
        )
    bound = math.nextafter(max(1.0, float(np.max(np.abs(X.astype(np.float64))))), math.inf)
    p = _parameters(
        method, profile, epsilon, module, source_bound=bound if method == 'hrtc' else None
    )
    if method in ('hrtc', 'mixpiece') and sys.byteorder != 'little':
        raise ValueError('Pinned author driver requires little endian')
    if method == 'mixpiece' and bound / p['scalar_tolerance'] > 1 << 29:
        raise ValueError('Mix-Piece integer quantization range exceeded')
    streams = []
    with tempfile.TemporaryDirectory(prefix='observed-author-encode-') as temp:
        directory = Path(temp)
        for axis in range(1 if method == 'hrtc' else 3):
            source, target = directory / 'input.bin', directory / 'stream.bin'
            if method == 'hrtc':
                np.ascontiguousarray(X.transpose(1, 0, 2), dtype='<f8').tofile(source)
                m = dict(shape=[n, t, 3], numtraj=n * 3, **p)
                command = module._command(binary, 'compress', m, source, target)
            elif method == 'mdz':
                np.ascontiguousarray(X[:, :, axis].T, dtype='<f4').tofile(source)
                command = [
                    binary,
                    'encode',
                    source,
                    target,
                    t,
                    n,
                    format(p['scalar_tolerance'], '.17g'),
                    p['batch_size'],
                    -1,
                ]
            elif method == 'pfpl':
                np.ascontiguousarray(X[:, :, axis], dtype='<f4').tofile(source)
                command = [
                    binary,
                    'encode',
                    source,
                    target,
                    format(p['effective_scalar_tolerance_f32'], '.17g'),
                ]
            elif method == 'sperr':
                _, dims = module._spec([n, t, 3], profile)
                plane = X[:, :, axis] if profile == 'planes-nt' else X[:, :, axis].T
                np.ascontiguousarray(plane, dtype='<f4').tofile(source)
                command = [
                    binary,
                    source,
                    '-c',
                    '--ftype',
                    32,
                    '--dims',
                    *dims,
                    '--pwe',
                    format(p['scalar_tolerance'], '.17g'),
                    '--bitstream',
                    target,
                ]
            else:
                np.ascontiguousarray(X[:, :, axis], dtype='<f8').tofile(source)
                command = [
                    binary,
                    'encode',
                    source,
                    target,
                    n,
                    t,
                    format(p['scalar_tolerance'], '.17g'),
                    profile,
                ]
            allowance = stream_allowance - sum(map(len, streams))
            _run(command, directory, budget, allowance)
            if not target.is_file() or not 0 < target.stat().st_size <= allowance:
                raise ValueError('Author encoder produced no bounded native stream')
            payload = target.read_bytes()
            _check_native(payload, method, module, n, t, profile, p)
            streams.append(payload)
            source.unlink()
            target.unlink()
    return streams, p


def _check_native(payload, method, module, n, t, profile, parameters):
    if method == 'pfpl':
        module._native(payload, n * t * 4, parameters['effective_scalar_tolerance_f32'])
    elif method == 'sperr':
        module._native(payload, module._spec([n, t, 3], profile)[1])
    elif method == 'mixpiece':
        module._native(payload, n, t, parameters['scalar_tolerance'], profile)


def _restore_group(streams, shape, method, profile, module, parameters, binary, budget):
    import numpy as np

    n, t, _ = shape
    result = np.empty((n, t, 3), np.float32)
    with tempfile.TemporaryDirectory(prefix='observed-author-decode-') as temp:
        directory = Path(temp)
        for axis, payload in enumerate(streams):
            _check_native(payload, method, module, n, t, profile, parameters)
            source, target = directory / 'stream.bin', directory / 'restored.bin'
            source.write_bytes(payload)
            expected = n * t * (24 if method == 'hrtc' else 8 if method == 'mixpiece' else 4)
            if method == 'hrtc':
                command = module._command(
                    binary,
                    'decompress',
                    dict(shape=list(shape), numtraj=n * 3, **parameters),
                    source,
                    target,
                )
            elif method == 'sperr':
                command = [binary, source, '-d', '--decomp_f', target]
            else:
                command = [binary, 'decode', source, target]
            _run(command, directory, budget, expected)
            if not target.is_file() or target.stat().st_size != expected:
                raise ValueError('Author decoder output size differs from observed group')
            dtype = '<f8' if method in ('hrtc', 'mixpiece') else '<f4'
            a = np.fromfile(target, dtype=dtype)
            with np.errstate(over='ignore', invalid='ignore'):
                if method == 'hrtc':
                    result[:] = a.reshape(t, n, 3).transpose(1, 0, 2)
                elif method == 'mdz' or method == 'sperr' and profile == 'planes-tn':
                    result[:, :, axis] = a.reshape(t, n).T
                else:
                    result[:, :, axis] = a.reshape(n, t)
            source.unlink()
            target.unlink()
    if not np.all(np.isfinite(result)):
        raise ValueError('Author decoded nonfinite source-dtype positions')
    return result


def _layout(blob, max_bytes, max_arrays):
    """Bounded descriptor preflight before any decompression or dense allocation."""
    import numpy as np
    from trajectory_codec import container

    if not isinstance(blob, bytes) or not 0 < len(blob) <= max_bytes:
        raise ValueError('Expected bounded complete observed reference packet')
    info = container.packet_info(blob)
    _, size, _ = container.PREFIX.unpack_from(blob)
    h = json.loads(blob[container.PREFIX.size : container.PREFIX.size + size])
    rows, raw = h.get('arrays'), h.get('raw_bytes')
    if (
        h.get('version') != 1
        or h.get('compression') not in ('none', 'zstd')
        or type(raw) is not int
        or not 0 <= raw <= max_bytes
        or not isinstance(rows, list)
        or not 1 <= len(rows) <= max_arrays
    ):
        raise ValueError('Malformed observed reference packet layout')
    descriptors = {}
    offset = 0
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Malformed observed reference array descriptor')
        name, shape = row.get('name'), row.get('shape')
        if not isinstance(row.get('dtype'), str):
            raise ValueError('Malformed observed reference array dtype')
        try:
            dtype = np.dtype(row.get('dtype'))
        except (ValueError, TypeError) as error:
            raise ValueError('Malformed observed reference array dtype') from error
        if (
            not isinstance(name, str)
            or name in descriptors
            or not isinstance(shape, list)
            or len(shape) > 3
            or any(type(v) is not int or v < 0 for v in shape)
            or dtype.kind not in 'biuf'
            or dtype.hasobject
        ):
            raise ValueError('Malformed observed reference array identity')
        length = math.prod(shape) * dtype.itemsize
        if (
            type(row.get('offset')) is not int
            or type(row.get('bytes')) is not int
            or row['offset'] != offset
            or row['bytes'] != length
            or offset + length > raw
        ):
            raise ValueError('Malformed observed reference array extent')
        descriptors[name] = (tuple(shape), dtype, length)
        offset += length
    if offset != raw:
        raise ValueError('Observed reference packet has undescribed bytes')
    return info, descriptors, h['compression']


def _unpack(blob, max_work_bytes):
    import numpy as np
    from trajectory_codec import container

    info, descriptors, compression = _layout(blob, MAX_ARCHIVE_BYTES, 1 + MAX_GROUPS * 3)
    m = info['metadata']
    if (
        compression != 'none'
        or not isinstance(m, dict)
        or type(m.get('schema')) is not int
        or m.get('schema') != 1
        or m.get('kind') != 'observed-author-reference'
        or m.get('dtype') != '<f4'
        or m.get('full_coverage') is not True
        or m.get('transport') != 'equal-contiguous-visibility-runs-v1'
        or m.get('external_decoder_required') is not True
        or m.get('small_group_fallback') != EXACT_FALLBACK
    ):
        raise ValueError('Unsupported observed reference archive identity')
    n, t, _ = _runtime.shape(m.get('shape'))
    module = _method(m.get('method'), m.get('profile'))
    epsilon = m.get('epsilon')
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not math.isfinite(epsilon)
        or epsilon <= 0
        or m.get('author_commit') != module.AUTHOR_COMMIT
        or not hexadecimal(m.get('binary_sha256'), 64)
    ):
        raise ValueError('Malformed observed reference method/quality identity')
    groups = m.get('groups')
    if not isinstance(groups, list) or len(groups) > MAX_GROUPS:
        raise ValueError('Malformed observed reference visibility groups')
    raw = info['uncompressed_payload_bytes']
    _workspace([n, t, 3], raw, max_work_bytes)
    if raw != info['payload_bytes']:
        raise ValueError('Observed reference outer stream must remain uncompressed')
    if 'identity' not in descriptors:
        raise ValueError('Missing observed reference original identity')
    s, d, length = descriptors['identity']
    if len(s) != 1 or d != np.uint8 or not 0 < length <= MAX_IDENTITY_BYTES:
        raise ValueError('Malformed observed reference identity stream')
    arrays, _ = container.unpack(blob, max_bytes=raw)
    identity_blob = arrays['identity'].tobytes()
    ii, dd, _ = _layout(identity_blob, MAX_IDENTITY_BYTES, 6)
    if ii['metadata'] != dict(schema=1, kind='observed-reference-identity'):
        raise ValueError('Malformed observed reference identity packet')
    required = {'times', 'valid', 'track_ids', 'routes'}
    if set(dd) not in (required, required | {'organ_labels'}):
        raise ValueError('Observed reference identity fields differ')
    if dd['times'] != ((t,), np.dtype('<f8'), t * 8) or dd['valid'] != (
        (n, t),
        np.dtype('bool'),
        n * t,
    ):
        raise ValueError('Observed reference clock/mask descriptors differ')
    route_shape, route_dtype, route_length = dd['routes']
    if len(route_shape) != 1 or route_dtype != np.dtype('<u4') or route_length > MAX_ROUTES * 4:
        raise ValueError('Malformed bounded original-row routes')
    for key in ('track_ids', 'organ_labels'):
        if key in dd:
            shape, dtype, _ = dd[key]
            if shape != (n,) or dtype.kind not in 'iu' or dtype.itemsize > 8:
                raise ValueError('Malformed exact original row metadata')
    identity, _ = container.unpack(identity_blob, max_bytes=MAX_IDENTITY_BYTES)
    clock, valid, ids, labels = (
        identity['times'],
        identity['valid'],
        identity['track_ids'],
        identity.get('organ_labels'),
    )
    if not np.all(np.isfinite(clock)) or not np.all(clock[1:] > clock[:-1]):
        raise ValueError('Malformed exact observed timestamps')
    _ids(ids, n, 'track IDs', unique=True)
    routes = identity['routes']
    owned = np.zeros((n, t), bool)
    expected = {'identity'}
    route_at = 0
    previous = (-1, -1)
    for index, g in enumerate(groups):
        if (
            not isinstance(g, dict)
            or set(g) != {'start', 'stop', 'route_start', 'rows', 'storage', 'parameters'}
            or any(type(g.get(k)) is not int for k in ('start', 'stop', 'route_start', 'rows'))
            or not 0 <= g['start'] < g['stop'] <= t
            or not 1 <= g['rows'] <= n
            or g['route_start'] != route_at
            or route_at + g['rows'] > len(routes)
            or (g['start'], g['stop']) <= previous
        ):
            raise ValueError('Malformed original observed interval/routing')
        rows = routes[route_at : route_at + g['rows']]
        start, stop = g['start'], g['stop']
        if np.any(rows >= n) or np.any(rows[1:] <= rows[:-1]) or np.any(owned[rows, start:stop]):
            raise ValueError('Observed intervals have invalid or duplicate ownership')
        owned[rows, start:stop] = True
        raw_group = _raw_group(g['rows'], stop - start)
        if g['storage'] != ('raw' if raw_group else 'author'):
            raise ValueError('Changed common exact small-group fallback rule')
        if raw_group:
            name = f'g{index:04d}_raw'
            if g['parameters'] != {} or descriptors.get(name) != (
                (g['rows'], stop - start, 3),
                np.dtype('<f4'),
                g['rows'] * (stop - start) * 12,
            ):
                raise ValueError('Malformed exact fallback samples')
            expected.add(name)
        else:
            p = g['parameters']
            bound = p.get('source_bound') if isinstance(p, dict) else None
            method = m['method']
            if method == 'hrtc' and (
                isinstance(bound, bool) or not isinstance(bound, (int, float))
            ):
                raise ValueError('Malformed HRTC source bound')
            if p != _parameters(method, m['profile'], epsilon, module, source_bound=bound):
                raise ValueError('Changed frozen author-core parameters')
            for axis in range(1 if method == 'hrtc' else 3):
                name = f'g{index:04d}_s{axis}'
                desc = descriptors.get(name)
                if (
                    desc is None
                    or len(desc[0]) != 1
                    or desc[1] != np.uint8
                    or not 0 < desc[2] <= MAX_STREAM_BYTES
                ):
                    raise ValueError('Malformed bounded author group stream')
                _check_native(
                    arrays[name].tobytes(), method, module, g['rows'], stop - start, m['profile'], p
                )
                expected.add(name)
        route_at += g['rows']
        previous = start, stop
    if route_at != len(routes) or set(descriptors) != expected or not np.array_equal(owned, valid):
        raise ValueError('Observed routing does not preserve exact original visibility/coverage')
    canonical_groups, canonical_routes = _groups(valid)
    if (
        not np.array_equal(canonical_routes, routes)
        or any(
            {k: g[k] for k in expected_group} != expected_group
            for g, expected_group in zip(groups, canonical_groups)
        )
        or len(groups) != len(canonical_groups)
    ):
        raise ValueError('Observed intervals differ from canonical contiguous visibility runs')
    if m['method'] == 'mixpiece' and not isinstance(m.get('decoder_files_sha256'), dict):
        raise ValueError('Missing Mix-Piece decoder dependency identities')
    return arrays, m, identity, module


def _decode(blob, binary, digest, dependencies, max_work_bytes, budget, *, prepared=None):
    import numpy as np

    arrays, m, identity, module = _unpack(blob, max_work_bytes) if prepared is None else prepared
    if m['binary_sha256'] != digest:
        raise ValueError('Observed reference decoder binary differs from archived identity')
    if m['method'] == 'mixpiece' and m['decoder_files_sha256'] != dependencies:
        raise ValueError('Mix-Piece decoder dependencies differ from archived identity')
    result = np.full(m['shape'], np.nan, np.float32)
    for index, g in enumerate(m['groups']):
        budget.remaining()
        if g['storage'] == 'raw':
            restored = arrays[f'g{index:04d}_raw']
            if not np.all(np.isfinite(restored)):
                raise ValueError('Nonfinite original observed fallback samples')
        else:
            streams = [
                arrays[f'g{index:04d}_s{axis}'].tobytes()
                for axis in range(1 if m['method'] == 'hrtc' else 3)
            ]
            restored = _restore_group(
                streams,
                (g['rows'], g['stop'] - g['start'], 3),
                m['method'],
                m['profile'],
                module,
                g['parameters'],
                binary,
                budget,
            )
        rows = identity['routes'][g['route_start'] : g['route_start'] + g['rows']]
        result[rows, g['start'] : g['stop']] = restored
    if _runtime.binary(binary)[1] != digest:
        raise ValueError('Observed reference binary changed during decoding')
    if m['method'] == 'mixpiece' and module._dependencies(binary) != dependencies:
        raise ValueError('Mix-Piece decoder dependencies changed during decoding')
    budget.remaining()
    return ObservedRecord(
        result,
        identity['times'].copy(),
        identity['valid'].copy(),
        identity['track_ids'].copy(),
        None if 'organ_labels' not in identity else identity['organ_labels'].copy(),
        m,
    )


def decode_archive(blob, *, binary, max_work_bytes=DEFAULT_WORK_BYTES, wall_seconds=88):
    """Restore the original rows/mask/clock using archive and pinned decoder only."""
    budget = _runtime.budget(wall_seconds)
    work = _runtime.work(max_work_bytes)
    prepared = _unpack(blob, work)
    _, m, _, module = prepared
    binary, digest = _runtime.binary(binary)
    dependencies = module._dependencies(binary) if m['method'] == 'mixpiece' else None
    return _decode(blob, binary, digest, dependencies, work, budget, prepared=prepared)


def encode_candidate(
    X,
    times,
    valid,
    epsilon,
    *,
    method,
    binary,
    profile,
    track_ids=None,
    organ_labels=None,
    max_work_bytes=DEFAULT_WORK_BYTES,
    wall_seconds=88,
):
    """Encode a complete observed field and freshly audit every original sample."""
    import numpy as np
    from trajectory_codec import api, container

    budget = _runtime.budget(wall_seconds)
    work = _runtime.work(max_work_bytes)
    module = _method(method, profile)
    clock, mask, ids, labels = _inputs(X, times, valid, epsilon, track_ids, organ_labels, work)
    binary, digest = _runtime.binary(binary)
    dependencies = module._dependencies(binary) if method == 'mixpiece' else None
    groups, routes = _groups(mask)
    # Preflight the COMPLETE interval family before starting even its first
    # safe native command: a later short birth/retirement run cannot be hidden.
    _guard_mdz_profile(method, profile, groups)
    side = dict(times=clock, valid=mask, track_ids=ids, routes=routes)
    if labels is not None:
        side['organ_labels'] = labels
    started = time.monotonic()
    identity = container.pack(
        side, dict(schema=1, kind='observed-reference-identity'), compression='zstd'
    )
    if len(identity) > MAX_IDENTITY_BYTES:
        raise MemoryError('Exact observed identity side information exceeds cap')
    arrays = dict(identity=np.frombuffer(identity, np.uint8))
    total = 0
    raw_samples = 0
    for index, g in enumerate(groups):
        budget.remaining()
        rows = routes[g['route_start'] : g['route_start'] + g['rows']]
        part = np.ascontiguousarray(X[rows, g['start'] : g['stop']], dtype='<f4')
        if g['storage'] == 'raw':
            arrays[f'g{index:04d}_raw'] = part
            raw_samples += g['rows'] * (g['stop'] - g['start'])
            g['parameters'] = {}
        else:
            streams, parameters = _native_group(
                part,
                method,
                profile,
                float(epsilon),
                module,
                binary,
                budget,
                MAX_STREAM_BYTES - total,
            )
            g['parameters'] = parameters
            for axis, payload in enumerate(streams):
                arrays[f'g{index:04d}_s{axis}'] = np.frombuffer(payload, np.uint8)
                total += len(payload)
        _workspace(X.shape, sum(a.nbytes for a in arrays.values()), work)
    metadata = dict(
        schema=1,
        kind='observed-author-reference',
        dtype='<f4',
        shape=list(X.shape),
        full_coverage=True,
        transport='equal-contiguous-visibility-runs-v1',
        method=method,
        profile=profile,
        epsilon=float(epsilon),
        author_commit=module.AUTHOR_COMMIT,
        binary_sha256=digest,
        external_decoder_required=True,
        groups=groups,
        small_group_fallback=EXACT_FALLBACK,
    )
    if dependencies is not None:
        metadata['decoder_files_sha256'] = dependencies
    blob = container.pack(arrays, metadata, compression='none')
    if len(blob) > MAX_ARCHIVE_BYTES:
        raise MemoryError('Observed reference complete archive exceeds cap')
    if _runtime.binary(binary)[1] != digest:
        raise ValueError('Observed reference binary changed during encoding')
    encode_seconds = time.monotonic() - started
    started = time.monotonic()
    restored = _decode(blob, binary, digest, dependencies, work, budget)
    decode_seconds = time.monotonic() - started
    started = time.monotonic()
    if (
        restored.positions.shape != X.shape
        or restored.positions.dtype != X.dtype
        or not np.array_equal(restored.times, clock)
        or not np.array_equal(restored.valid, mask)
        or restored.track_ids.dtype != ids.dtype
        or not np.array_equal(restored.track_ids, ids)
        or (labels is None) != (restored.organ_labels is None)
        or labels is not None
        and (
            restored.organ_labels.dtype != labels.dtype
            or not np.array_equal(restored.organ_labels, labels)
        )
        or not np.all(np.isnan(restored.positions[~mask]))
    ):
        raise ValueError('Observed reference changed original identity/visibility')
    quality = api.audit(X, restored.positions, mask, epsilon)
    if not quality['passed']:
        raise ValueError(
            f"Observed reference fresh float32 Euclidean error {quality['max_error']} exceeds epsilon {epsilon}"
        )
    budget.remaining()
    metrics = dict(
        method=method,
        profile=profile,
        complete_bytes=len(blob),
        author_stream_bytes=total,
        identity_packet_bytes=len(identity),
        exact_fallback_coordinate_bytes=raw_samples * 12,
        exact_fallback_observations=raw_samples,
        visibility_groups=len(groups),
        row_routes=len(routes),
        small_group_fallback_rule=EXACT_FALLBACK,
        author_command_count=len(budget.commands),
        author_child_limits_verified=all(item['known'] for item in budget.child_limits),
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        visible_samples=int(mask.sum()),
        raw_coordinate_bytes=int(X.nbytes),
        full_coverage=True,
        track_coverage=1.0,
        sample_coverage=1.0,
        audit_passed=True,
        epsilon=float(epsilon),
        max_error=quality['max_error'],
        rms_error=quality['rms_error'],
        p99_error=quality['p99_error'],
        encode_seconds=encode_seconds,
        decode_seconds=decode_seconds,
        audit_seconds=time.monotonic() - started,
        author_commit=module.AUTHOR_COMMIT,
        binary_sha256=digest,
        byte_scope='All native author streams, exact fallback positions, exact clocks/masks/IDs/labels/routing and all framing',
        error_scope='Every original observed float32 XYZ sample at exact original times; hidden samples remain NaN',
        prediction_context='Original row order within equal contiguous visibility intervals; no imputation or fabricated topology',
        author_core_unchanged=True,
        total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu,
        resource_limits=dict(
            max_work_bytes=work,
            child_address_space_bytes=768 << 20,
            max_groups=MAX_GROUPS,
            max_routes=MAX_ROUTES,
            min_author_samples=MIN_AUTHOR_SAMPLES,
            candidate_cpu_seconds=90,
            candidate_wall_seconds=wall_seconds,
        ),
    )
    return blob, metrics
