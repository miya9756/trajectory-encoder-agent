"""Small frozen full-field temporal x spatial-control-packing diagnostic.

This is not a selector, an MDZ composition, or a timing benchmark. Every cell
uses the same polynomial-run decoder, quantizer, packet membership and Zstd3.
The spatial toggle is a compound source-motion order + temporal/run-seed
difference layout; its effect must not be called pure spatial prediction.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time

from trajectory_common import experiment_runtime as runtime
from trajectory_common.contracts import POINTS_CONTRACT

ROOT = Path(__file__).resolve().parents[1]
CELLS = ('T0S0', 'T0S1', 'T1S0', 'T1S1')
LIMITS = dict(
    runtime.REFERENCE_LIMITS,
    parent_soft_address_space_bytes=384 << 20,
    author_child_address_space_bytes=0,
    concurrent_effective_address_space_bytes=(384 + 768) << 20,
    study_wall_seconds=600,
    study_disk_cap_bytes=1 << 30,
    trial_disk_reserve_bytes=96 << 20,
    max_work_bytes=256 << 20,
)
BATCH_TRACKS = 128
MAX_FIELD_BYTES = 40 << 20
FILE_KEYS = (
    'positions_path',
    'times_path',
    'valid_path',
    'track_ids_path',
    'organ_labels_path',
    'triangles_path',
)


@dataclass(frozen=True)
class FactorialRecord:
    positions: object
    times: object
    valid: object
    track_ids: object
    organ_labels: object
    triangles: object


def _digest(value):
    import numpy as np

    h = hashlib.sha256()
    h.update(json.dumps([list(value.shape), value.dtype.str]).encode())
    for first in range(0, len(value), BATCH_TRACKS):
        h.update(np.ascontiguousarray(value[first : first + BATCH_TRACKS]).tobytes())
    return h.hexdigest()


def _adjacent(X, times, valid, epsilon, work):
    """Every observed endpoint, using the native canonical endpoint quantizer."""
    import numpy as np
    from trajectory_codec.native import temporal

    X, times, valid = temporal._input(X, times, valid, epsilon)
    temporal._validate_finite_tiles(X, valid)
    n, frames, dimensions = X.shape
    if X.nbytes * 32 + (2 << 20) > work:
        raise MemoryError('Adjacent-run workspace exceeds budget')
    q = float(epsilon) * 0.5 / math.sqrt(dimensions)
    if not math.isfinite(q) or q <= 0:
        raise ValueError('Unrepresentable canonical quantization step')
    first = int(np.argmax(valid)) if np.any(valid) else None
    origin = (
        X[first // frames, first % frames].astype(np.float64)
        if first is not None
        else np.zeros(dimensions, np.float64)
    )
    clean = np.where(valid[..., None], X.astype(np.float64), origin)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        scaled = (clean - origin) / q
    if not np.all(np.isfinite(scaled)) or np.max(np.abs(scaled), initial=0) > 2**62:
        raise ValueError('Canonical endpoint integer range exceeded')
    width = np.int32 if np.max(np.abs(scaled), initial=0) < 2**28 else np.int64
    endpoints = np.rint(scaled).astype(np.int64)
    canonical = (endpoints.astype(np.float64) * q + origin).astype(X.dtype)
    errors = np.linalg.norm(canonical.astype(np.float64) - X.astype(np.float64), axis=2)
    if np.any(errors[valid] > epsilon) or not np.all(np.isfinite(errors[valid])):
        raise ValueError('Canonical endpoints exceed decoded source bound')
    track, starts, stops = temporal._runs(valid)
    ends = []
    controls = []
    rs = [0]
    rc = [0]
    for row, a, b in zip(track, starts, stops):
        ends.extend(range(int(a) + 1, int(b)))
        controls.append(endpoints[row, a:b])
        rs.append(len(ends))
        rc.append(rc[-1] + int(b - a))
    arrays = dict(
        ends=np.asarray(ends, np.int32),
        degrees=np.ones(len(ends), np.uint8),
        controls=(
            np.concatenate(controls).astype(width) if controls else np.empty((0, dimensions), width)
        ),
        run_segments=np.asarray(rs, np.int64),
        run_controls=np.asarray(rc, np.int64),
    )
    return arrays, dict(
        v=1,
        shape=list(X.shape),
        q=q,
        origin=origin.tolist(),
        method='greedy-mixed',
        max_span=64,
        format='polynomial-runs',
        objective='factorial-fixed-grammar',
    )


def encode_packet(X, times, valid, epsilon, cell, *, max_work_bytes=256 << 20):
    """One <=128-track packet, decoded by ordinary trajectory_codec.api.decode."""
    import numpy as np
    from trajectory_codec import container
    from trajectory_codec.native import grouped_sparse, ordering, temporal, temporal_layout

    if cell not in CELLS or not 0 < len(X) <= BATCH_TRACKS:
        raise ValueError('Need a declared cell and 1..128 original tracks')
    if cell.startswith('T0'):
        arrays, details = _adjacent(X, times, valid, epsilon, max_work_bytes)
    else:
        arrays, details = temporal.encode(
            X,
            times,
            valid,
            epsilon,
            'greedy-mixed',
            threads=1,
            max_work_bytes=max_work_bytes,
            quantization_ratio=0.5,
            max_span=64,
            chunk_tracks=BATCH_TRACKS,
        )
        if details.get('format') != 'polynomial-runs':
            raise ValueError('Temporal factorial does not permit hidden raw fallback')
        details = dict(details, objective='factorial-fixed-grammar')
    ordinary_controls = len(arrays['controls'])
    segments = len(arrays['ends'])
    q = details['q']
    origin = details['origin']
    width = arrays['controls'].dtype.str
    # Source-only order: no complexity grouping and no dependence on fitted knots.
    if cell.endswith('S1'):
        order, _ = ordering.order(
            X, times, valid, mode='motion', complexity=None, passes=0, max_work_bytes=max_work_bytes
        )
        layout = 'spatial-delta-shuffle'
    else:
        order = np.arange(len(X), dtype=np.int32)
        layout = 'absolute-shuffle'
    arrays, details = grouped_sparse.repack(arrays, details, valid, order)
    arrays.update(_times=times, _valid=np.packbits(valid.ravel(), bitorder='little'))
    selected = None
    for name, aa, dd in temporal_layout.layout_candidates(
        arrays, details, valid[order], max_work_bytes=max_work_bytes
    ):
        if name == layout:
            selected = aa, dd
            break
    if selected is None:
        raise ValueError('Declared fixed control layout is not representable')
    aa, dd = selected
    metadata = dict(
        schema=1,
        method='grouped-sparse',
        shape=list(X.shape),
        dtype=X.dtype.str,
        epsilon=float(epsilon),
        details=dd,
    )
    packet = container.pack(aa, metadata, compression='zstd', level=3)
    return packet, dict(
        stored_control_vectors=ordinary_controls,
        segments=segments,
        q=q,
        origin=origin,
        integer_dtype=width,
        layout=layout,
        permutation_sha256=_digest(order),
    )


def _validate_source(X, times, valid, ids, labels, faces, epsilon, work):
    import numpy as np

    if type(work) is not int or not 1 << 20 <= work <= 256 << 20:
        raise ValueError('Factorial workspace must be an integer in [1,256] MiB')
    if (
        not isinstance(X, np.ndarray)
        or X.dtype != np.float32
        or X.ndim != 3
        or X.shape[2] != 3
        or not X.shape[0]
        or not 0 < X.shape[1] <= 4096
        or X.nbytes > MAX_FIELD_BYTES
    ):
        raise ValueError('Need bounded nonempty float32 XYZ field, <=4096 frames')
    if X.nbytes * 6 + valid.nbytes * 4 + (32 << 20) > work:
        raise MemoryError('Complete-field and output assembly workspace exceeds cap')
    if (
        times.dtype != np.float64
        or times.shape != (X.shape[1],)
        or not np.all(np.isfinite(times))
        or not np.all(np.diff(times) > 0)
        or valid.dtype != bool
        or valid.shape != X.shape[:2]
        or not math.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise ValueError('Invalid clock, visibility or source-unit epsilon')
    if ids.shape != (len(X),) or ids.dtype.kind not in 'iu' or len(np.unique(ids)) != len(ids):
        raise ValueError('Need exact distinct original integer track identities')
    if labels is not None and (labels.shape != (len(X),) or labels.dtype.kind not in 'iu'):
        raise ValueError('Invalid exact organ labels')
    if faces is not None and (
        faces.ndim != 2
        or faces.shape[1] != 3
        or faces.dtype.kind not in 'iu'
        or np.any(faces < 0)
        or np.any(faces >= len(X))
    ):
        raise ValueError('Invalid original integer topology')


def encode_archive(
    X,
    times,
    valid,
    epsilon,
    cell,
    *,
    track_ids=None,
    organ_labels=None,
    triangles=None,
    max_work_bytes=256 << 20,
):
    """Build, freshly decode and audit every observation of one declared field."""
    import numpy as np
    from trajectory_codec import api, container

    if track_ids is None:
        track_ids = np.arange(len(X), dtype=np.uint32)
    _validate_source(X, times, valid, track_ids, organ_labels, triangles, epsilon, max_work_bytes)
    side = dict(times=times, valid=valid, track_ids=track_ids)
    if organ_labels is not None:
        side['organ_labels'] = organ_labels
    if triangles is not None:
        side['triangles'] = triangles
    identity = container.pack(
        side, dict(schema=1, kind='temporal-factorial-identity'), compression='zstd', level=3
    )
    packets = []
    offsets = [0]
    details = []
    started = time.monotonic()
    for first in range(0, len(X), BATCH_TRACKS):
        packet, info = encode_packet(
            X[first : first + BATCH_TRACKS],
            times,
            valid[first : first + BATCH_TRACKS],
            epsilon,
            cell,
            max_work_bytes=max_work_bytes,
        )
        packets.append(packet)
        offsets.append(offsets[-1] + len(packet))
        details.append(info)
        if offsets[-1] + len(identity) > max_work_bytes // 4:
            raise MemoryError('Complete factorial archive assembly exceeds cap')
    arrays = dict(
        identity=np.frombuffer(identity, np.uint8),
        streams=np.frombuffer(b''.join(packets), np.uint8),
        offsets=np.asarray(offsets, np.int64),
    )
    blob = container.pack(
        arrays,
        dict(
            schema=1,
            kind='temporal-factorial-v1',
            shape=list(X.shape),
            dtype=X.dtype.str,
            batch_tracks=BATCH_TRACKS,
        ),
        compression='none',
    )
    encode_seconds = time.monotonic() - started
    restored = decode_archive(blob, max_work_bytes=max_work_bytes)
    if (
        not np.array_equal(restored.times, times)
        or not np.array_equal(restored.valid, valid)
        or not np.array_equal(restored.track_ids, track_ids)
        or (organ_labels is None) != (restored.organ_labels is None)
        or organ_labels is not None
        and not np.array_equal(restored.organ_labels, organ_labels)
        or (triangles is None) != (restored.triangles is None)
        or triangles is not None
        and not np.array_equal(restored.triangles, triangles)
    ):
        raise ValueError('Complete decoded identity differs from original source')
    quality = api.audit(X, restored.positions, valid, epsilon)
    if not quality['passed']:
        raise ValueError('Complete decoded source error exceeds epsilon')
    return blob, dict(
        cell=cell,
        epsilon=float(epsilon),
        complete_bytes=len(blob),
        full_coverage=True,
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        visible_samples=int(valid.sum()),
        dense_observed_position_vectors=int(valid.sum()),
        stored_control_vectors=sum(d['stored_control_vectors'] for d in details),
        segments=sum(d['segments'] for d in details),
        independent_audit=quality,
        decoded_sha256=_digest(restored.positions),
        packet_parameters=details,
        diagnostic_encode_seconds=encode_seconds,
        byte_scope='All native packets and exact outer clocks/masks/IDs/labels/topology/framing',
        timing_scope='One diagnostic run; not a controlled timing comparison',
    )


def decode_archive(blob, *, max_work_bytes=256 << 20):
    import numpy as np
    from trajectory_codec import api, container

    arrays, meta = container.unpack(blob, max_bytes=max_work_bytes // 3)
    if (
        meta.get('kind') != 'temporal-factorial-v1'
        or meta.get('schema') != 1
        or meta.get('batch_tracks') != BATCH_TRACKS
        or set(arrays) != {'identity', 'streams', 'offsets'}
    ):
        raise ValueError('Malformed factorial outer archive')
    if arrays['identity'].dtype != np.uint8 or arrays['identity'].ndim != 1:
        raise ValueError('Malformed factorial identity byte stream')
    shape = meta.get('shape')
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or any(type(n) is not int or n <= 0 for n in shape)
        or shape[2] != 3
        or math.prod(shape) * 4 > MAX_FIELD_BYTES
        or meta.get('dtype') != '<f4'
    ):
        raise ValueError('Malformed or oversize factorial shape')
    side, identity = container.unpack(arrays['identity'].tobytes(), max_bytes=max_work_bytes // 4)
    if (
        identity != dict(schema=1, kind='temporal-factorial-identity')
        or not {'times', 'valid', 'track_ids'} <= set(side)
        or set(side) - {'times', 'valid', 'track_ids', 'organ_labels', 'triangles'}
    ):
        raise ValueError('Malformed factorial identity')
    offsets = arrays['offsets']
    streams = arrays['streams']
    expected = (shape[0] + BATCH_TRACKS - 1) // BATCH_TRACKS
    if (
        offsets.dtype != np.int64
        or offsets.shape != (expected + 1,)
        or offsets[0] != 0
        or streams.dtype != np.uint8
        or streams.ndim != 1
        or offsets[-1] != len(streams)
        or any(int(a) >= int(b) for a, b in zip(offsets[:-1], offsets[1:]))
    ):
        raise ValueError('Malformed factorial packet index')
    positions = np.full(shape, np.nan, np.float32)
    _validate_source(
        positions,
        side['times'],
        side['valid'],
        side['track_ids'],
        side.get('organ_labels'),
        side.get('triangles'),
        1.0,
        max_work_bytes,
    )
    for index, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
        first = index * BATCH_TRACKS
        record = api.decode(
            streams[int(a) : int(b)].tobytes(), max_work_bytes=max_work_bytes, threads=1
        )
        if (
            record.positions.shape != positions[first : first + BATCH_TRACKS].shape
            or record.positions.dtype != positions.dtype
            or not np.array_equal(record.times, side['times'])
            or not np.array_equal(record.valid, side['valid'][first : first + BATCH_TRACKS])
        ):
            raise ValueError('Factorial packet differs from exact outer identities')
        positions[first : first + BATCH_TRACKS] = record.positions
    return FactorialRecord(
        positions,
        side['times'],
        side['valid'],
        side['track_ids'],
        side.get('organ_labels'),
        side.get('triangles'),
    )


def worker(path):
    runtime.install_limits(True, limits=LIMITS)
    q = json.loads(Path(path).read_text())
    folder = Path(q['trial_dir'])
    started = time.monotonic()
    try:
        from benchmarks.unified import source_hashes, unchanged

        if (
            q['cell'] not in CELLS
            or source_hashes() != q['source_sha256']
            or not unchanged(q['evidence_sha256'])
        ):
            raise ValueError('Frozen factorial source, case or input changed')
        import numpy as np

        sample = q['sample']
        X = np.load(sample['positions_path'], allow_pickle=False)
        times = np.load(sample['times_path'], allow_pickle=False)

        def optional(name):
            return np.load(sample[name], allow_pickle=False) if sample.get(name) else None

        valid = optional('valid_path')
        if valid is None:
            valid = np.ones(X.shape[:2], bool)
        blob, metrics = encode_archive(
            X,
            times,
            valid,
            sample['epsilon'],
            q['cell'],
            track_ids=optional('track_ids_path'),
            organ_labels=optional('organ_labels_path'),
            triangles=optional('triangles_path'),
            max_work_bytes=LIMITS['max_work_bytes'],
        )
        if source_hashes() != q['source_sha256'] or not unchanged(q['evidence_sha256']):
            raise ValueError('Frozen factorial source or input changed during run')
        target = folder / 'archive.bin'
        target.write_bytes(blob)
        result = dict(
            metrics, status='pass', archive_path=str(target), archive_sha256=runtime.sha(target)
        )
    except Exception as error:
        result = dict(
            status='budget_failure' if isinstance(error, (MemoryError, TimeoutError)) else 'failed',
            complete_bytes=None,
            error_type=type(error).__name__,
            error=str(error),
        )
    result['elapsed_seconds'] = time.monotonic() - started
    runtime.dump(
        folder / 'result.json', runtime.record_worker_result(result, contract_id=POINTS_CONTRACT)
    )
    return 0 if result['status'] == 'pass' else 2


def paired_checks(rows, cases):
    """Check exact spatial geometry and common canonical quantization."""
    spatial = []
    quantization = []
    for sample in cases:
        for temporal in ('T0', 'T1'):
            selected = [
                r
                for r in rows
                if r['dataset'] == sample['dataset'] and r['cell'].startswith(temporal)
            ]
            passed = len(selected) == 2 and all(r['status'] == 'pass' for r in selected)
            same = passed and selected[0]['decoded_sha256'] == selected[1]['decoded_sha256']
            spatial.append(
                dict(
                    dataset=sample['dataset'],
                    temporal=temporal,
                    both_passed=passed,
                    bitwise_decoded_equal=same if passed else None,
                )
            )
        selected = [r for r in rows if r['dataset'] == sample['dataset']]
        passed = len(selected) == 4 and all(r['status'] == 'pass' for r in selected)
        signature = lambda row: [
            (p['q'], p['origin'], p['integer_dtype']) for p in row['packet_parameters']
        ]
        same = passed and all(signature(row) == signature(selected[0]) for row in selected[1:])
        quantization.append(
            dict(
                dataset=sample['dataset'],
                all_cells_passed=passed,
                canonical_quantization_equal=same if passed else None,
            )
        )
    return spatial, quantization


def run(cases_path, output_dir):
    """Freeze three explicit cases before any measured field is loaded."""
    from benchmarks.component_study import snapshot
    from benchmarks.unified import source_hashes, unchanged

    runtime.install_limits(False, limits=LIMITS)
    started = time.monotonic()
    cases_path = Path(cases_path).resolve(strict=True)
    if cases_path.stat().st_size > 1 << 20:
        raise ValueError('Cases metadata exceeds cap')
    cases = json.loads(cases_path.read_text())
    if (
        not isinstance(cases, list)
        or len(cases) != 3
        or {s.get('dataset') for s in cases} != {'growfields', 'cloth', 'dt4d'}
        or len({s.get('id') for s in cases}) != 3
    ):
        raise ValueError('Need exactly one declared field per GrowFields/cloth/DT4D')
    evidence = {str(cases_path): runtime.sha(cases_path)}
    for sample in cases:
        if (
            not sample.get('positions_path')
            or not sample.get('times_path')
            or not math.isfinite(sample['epsilon'])
            or sample['epsilon'] <= 0
        ):
            raise ValueError('Case lacks original positions, clock or source-unit epsilon')
        total = 0
        for name in FILE_KEYS:
            if sample.get(name):
                path = Path(sample[name]).resolve(strict=True)
                if not path.is_file() or path.stat().st_size > MAX_FIELD_BYTES + (1 << 20):
                    raise ValueError('Original NPY input exceeds bounded field scope')
                total += path.stat().st_size
                sample[name] = str(path)
                evidence[str(path)] = runtime.sha(path)
        if total > 48 << 20:
            raise ValueError('Case source storage exceeds cap')
    out = Path(output_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Need new empty factorial output directory')
    out.mkdir(parents=True, exist_ok=True)
    sources = source_hashes()
    snapshot(out / 'measured-source.zip', sources)
    protocol = dict(
        schema=1,
        scope='Three development-known full-field component diagnostics; no timing claim',
        samples=cases,
        cells=list(CELLS),
        limits=LIMITS,
        source_sha256=sources,
        evidence_sha256=evidence,
        quantization_ratio=0.5,
        batch_tracks=BATCH_TRACKS,
        temporal_off='mandatory adjacent degree1 spans, including stationary samples',
        temporal_on='native greedy-mixed, max_span64',
        spatial_off='identity order plus absolute-shuffle',
        spatial_on='source-motion order complexity=None plus spatial-delta-shuffle',
        spatial_scope='Compound spatial control packing including within-run temporal differences; not predictor/MDZ',
        compression='zstd3',
        paired_spatial_decoded_equality_required=True,
        measured_source_zip_sha256=runtime.sha(out / 'measured-source.zip'),
    )
    runtime.dump(out / 'protocol.json', protocol)
    evidence = dict(
        evidence,
        **{
            str(out / 'protocol.json'): runtime.sha(out / 'protocol.json'),
            str(out / 'measured-source.zip'): runtime.sha(out / 'measured-source.zip'),
        },
    )
    report = dict(
        schema=1,
        status='running',
        protocol=protocol,
        protocol_sha256=runtime.identity(protocol),
        rows=[],
        expected_cases=12,
        all_cases_passed=False,
    )

    def checkpoint():
        report['elapsed_seconds'] = time.monotonic() - started
        report['finished_cases'] = len(report['rows'])
        report['failed_cases'] = sum(row['status'] != 'pass' for row in report['rows'])
        runtime.dump(out / 'report.json', report)

    def check():
        if time.monotonic() - started >= LIMITS['study_wall_seconds']:
            raise TimeoutError('Factorial study deadline exhausted')
        if source_hashes() != sources or not unchanged(evidence):
            raise ValueError('Frozen factorial source/input changed')
        if (
            sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
            + LIMITS['trial_disk_reserve_bytes']
            > LIMITS['study_disk_cap_bytes']
        ):
            raise MemoryError('Factorial study disk cap exhausted')

    checkpoint()
    try:
        with runtime.LOCK.open('a') as lock:
            while True:
                check()
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.2)
            for sample in cases:
                for cell in CELLS:
                    check()
                    folder = out / 'trials' / f'{sample["dataset"]}-{cell}'
                    folder.mkdir(parents=True)
                    request = dict(
                        sample=sample,
                        cell=cell,
                        source_sha256=sources,
                        evidence_sha256=evidence,
                        trial_dir=str(folder),
                    )
                    runtime.dump(folder / 'request.json', request)
                    available = min(
                        LIMITS['trial_wall_seconds'],
                        LIMITS['study_wall_seconds'] - (time.monotonic() - started),
                    )
                    execution = runtime.execute_worker(
                        folder,
                        root=ROOT,
                        worker_module='benchmarks.temporal_factorial',
                        wall_seconds=available,
                    )
                    result = folder / 'result.json'
                    row = (
                        json.loads(result.read_text())
                        if result.exists()
                        else dict(
                            status='failed',
                            complete_bytes=None,
                            cpu_seconds=None,
                            max_individual_process_rss_mib=None,
                            resource_measurement_missing_reason='worker_exited_without_result',
                        )
                    )
                    row = runtime.supervise_result(
                        row,
                        returncode=execution['returncode'],
                        timed_out=execution['timed_out'],
                        has_result=result.exists(),
                    )
                    row.update(
                        dataset=sample['dataset'],
                        sample_id=sample['id'],
                        cell=cell,
                        process_returncode=execution['returncode'],
                    )
                    report['rows'].append(row)
                    checkpoint()
        pairs, quantization = paired_checks(report['rows'], cases)
        all_spatial = all(p['bitwise_decoded_equal'] is True for p in pairs)
        all_quantization = all(p['canonical_quantization_equal'] is True for p in quantization)
        all_passed = len(report['rows']) == 12 and all(
            r['status'] == 'pass' for r in report['rows']
        )
        report.update(
            status='complete',
            spatial_pairs=pairs,
            quantization_pairs=quantization,
            passing_cases=sum(r['status'] == 'pass' for r in report['rows']),
            all_spatial_pairs_bitwise_equal=all_spatial,
            all_canonical_quantization_equal=all_quantization,
            all_cases_passed=all_passed and all_spatial and all_quantization,
        )
        check()
        report.update(source_unchanged=True, evidence_unchanged=True)
        checkpoint()
    except Exception as error:
        report.update(status='interrupted', error_type=type(error).__name__, error=str(error))
        checkpoint()
        raise
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--cases', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    if args.worker:
        return worker(args.worker)
    if args.cases is None or args.output_dir is None:
        parser.error('--cases and --output-dir required')
    report = run(args.cases, args.output_dir)
    return 0 if report['all_cases_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
