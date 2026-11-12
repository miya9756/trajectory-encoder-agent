"""Count stored position/control vectors on all twelve frozen held-out cases.

This complements the byte benchmark: a predictive codec can preserve one integer
D-vector per visible sample while entropy coding many fewer bits. Polynomial DP
instead stores a smaller collection of quantized control D-vectors, plus a shared
origin, run offsets, span degrees, exact timestamps and exact visibility.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time


def _limits(cpu_seconds, wall_seconds, memory_mib, affinity):
    if not 1 <= cpu_seconds <= 120 or not 0 < wall_seconds <= 120 or not 256 <= memory_mib <= 2048:
        raise ValueError('Require CPU/wall <=120 seconds and address space <=2048 MiB')
    available = sorted(os.sched_getaffinity(0))
    cpu = available[-1] if affinity is None else affinity
    if cpu not in available:
        raise ValueError('CPU affinity is unavailable')
    os.sched_setaffinity(0, {cpu})
    for key in (
        'OPENBLAS_NUM_THREADS',
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS',
        'BLIS_NUM_THREADS',
        'VECLIB_MAXIMUM_THREADS',
        'NUMEXPR_NUM_THREADS',
        'NUMBA_NUM_THREADS',
    ):
        os.environ[key] = '1'
    requested = memory_mib << 20
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY:
        requested = min(requested, hard)
    resource.setrlimit(resource.RLIMIT_AS, (requested, requested))
    _, hard_cpu = resource.getrlimit(resource.RLIMIT_CPU)
    cpu_seconds = min(cpu_seconds, hard_cpu) if hard_cpu != resource.RLIM_INFINITY else cpu_seconds
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))

    def deadline(signum, frame):
        raise TimeoutError('Representation audit wall deadline')

    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, wall_seconds)
    return dict(
        cpu_affinity=[cpu],
        threads=1,
        address_space_limit_bytes=requested,
        cpu_seconds_limit=cpu_seconds,
        wall_seconds_limit=wall_seconds,
    )


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Output stem for .json and .csv')
    parser.add_argument('--cpu-seconds', type=int, default=120)
    parser.add_argument('--wall-seconds', type=float, default=120)
    parser.add_argument('--memory-mib', type=int, default=2048)
    parser.add_argument('--affinity', type=int)
    args = parser.parse_args(argv)
    controls = _limits(args.cpu_seconds, args.wall_seconds, args.memory_mib, args.affinity)
    import numpy as np
    from trajectory_codec import api, container
    from benchmarks.trajectory.datasets import load_cases

    root = Path(__file__).resolve().parents[2]
    source_hashes = {
        str(path.relative_to(root)): _hash(path)
        for path in sorted((root / 'trajectory_codec').rglob('*.py'))
    }
    source_hashes[str(Path(__file__).relative_to(root))] = _hash(Path(__file__))
    rows = []
    started = time.perf_counter()
    for case in load_cases(args.data_dir, 'heldout'):
        epsilon = float(case.tolerances[len(case.tolerances) // 2])
        original = int(case.valid.sum())
        padded = np.pad(case.valid, ((0, 0), (1, 0)))
        run_count = int(np.count_nonzero(padded[:, 1:] & ~padded[:, :-1]))
        raw_packet = api.encode(
            case.X, case.times, case.valid, epsilon, 'raw', threads=1, verify=True
        )
        raw_bytes = len(raw_packet)
        del raw_packet
        for method in ('dp-mixed', 'delta'):
            tick = time.perf_counter()
            options = dict(quantization_ratio=1.0, max_span=64) if method == 'dp-mixed' else {}
            packet = api.encode(
                case.X, case.times, case.valid, epsilon, method, threads=1, verify=True, **options
            )
            decoded = api.decode(packet, threads=1)
            measured = api.audit(case.X, decoded.positions, case.valid, epsilon)
            if (
                not measured['passed']
                or not np.array_equal(decoded.valid, case.valid)
                or not np.array_equal(decoded.times, case.times)
            ):
                raise ValueError(
                    f'Fresh independent representation audit failed: {case.name} {method}'
                )
            arrays, metadata = container.unpack(packet, max_bytes=256 << 20)
            info = container.packet_info(packet)
            details = metadata['details']
            histogram = {str(degree): 0 for degree in range(4)}
            if method == 'dp-mixed' and details.get('format') == 'polynomial-runs':
                vectors = len(arrays['controls'])
                origin_vectors = 1
                spans = len(arrays['ends'])
                histogram = {
                    str(degree): int(np.count_nonzero(arrays['degrees'] == degree))
                    for degree in range(4)
                }
                if vectors != run_count + int(np.sum(arrays['degrees'])):
                    raise ValueError('Stored polynomial-control count identity failed')
                if (
                    len(arrays['run_controls']) != run_count + 1
                    or len(arrays['run_segments']) != run_count + 1
                ):
                    raise ValueError('Stored run offsets do not preserve all visible runs')
                vector_dtype = arrays['controls'].dtype.str
                vector_bytes = arrays['controls'].nbytes
                span_index_bytes = arrays['ends'].nbytes
                span_degree_bytes = arrays['degrees'].nbytes
                run_offset_bytes = arrays['run_controls'].nbytes + arrays['run_segments'].nbytes
                representation = 'quantized-polynomial-controls'
            elif method == 'dp-mixed':
                vectors = len(arrays['raw_coordinates'])
                origin_vectors, spans = 0, 0
                vector_dtype = arrays['raw_coordinates'].dtype.str
                vector_bytes = arrays['raw_coordinates'].nbytes
                span_index_bytes = span_degree_bytes = run_offset_bytes = 0
                representation = 'explicit-raw-fallback'
            else:
                vectors = len(arrays['values'])
                if vectors != original:
                    raise ValueError(
                        'Predictive residual vector count differs from original visibility'
                    )
                origin_vectors, spans = 0, 0
                vector_dtype = arrays['values'].dtype.str
                vector_bytes = arrays['values'].nbytes
                span_index_bytes = span_degree_bytes = run_offset_bytes = 0
                representation = (
                    'raw-fallback'
                    if details.get('raw_fallback')
                    else 'quantized-delta-residual-vectors'
                )
            row = dict(
                case=case.name,
                dataset=case.dataset,
                split=case.split,
                epsilon=epsilon,
                units=case.units,
                method=method,
                tracks=case.X.shape[0],
                frames=case.X.shape[1],
                dimensions=case.X.shape[2],
                original_visible_positions=original,
                visible_runs=run_count,
                representation=representation,
                stored_control_or_residual_vectors=vectors,
                shared_origin_vectors=origin_vectors,
                total_stored_D_vectors=vectors + origin_vectors,
                vector_count_reduction=original / (vectors + origin_vectors)
                if vectors + origin_vectors
                else None,
                control_or_residual_vector_dtype=vector_dtype,
                vector_array_bytes=vector_bytes,
                span_count=spans,
                span_index_bytes=span_index_bytes,
                span_degree_bytes=span_degree_bytes,
                run_offset_bytes=run_offset_bytes,
                degree0_spans=histogram['0'],
                degree1_spans=histogram['1'],
                degree2_spans=histogram['2'],
                degree3_spans=histogram['3'],
                model_arrays_uncompressed_bytes=sum(
                    array.nbytes for name, array in arrays.items() if not name.startswith('_')
                ),
                common_timestamp_bytes=arrays['_times'].nbytes,
                common_packed_visibility_bytes=arrays['_valid'].nbytes,
                packet_bytes=len(packet),
                packet_header_bytes=info['header_bytes'],
                packet_compressed_payload_bytes=info['payload_bytes'],
                raw_packet_bytes=raw_bytes,
                byte_compression_ratio=raw_bytes / len(packet),
                max_error=measured['max_error'],
                audit_passed=measured['passed'],
                mask_exact=True,
                timestamps_exact=True,
                encode_verify_decode_audit_seconds=time.perf_counter() - tick,
                source_sha256=case.metadata.get('source_sha256'),
            )
            rows.append(row)
            print(
                json.dumps(
                    {
                        key: row[key]
                        for key in (
                            'case',
                            'method',
                            'original_visible_positions',
                            'total_stored_D_vectors',
                            'span_count',
                            'packet_bytes',
                            'max_error',
                        )
                    }
                ),
                flush=True,
            )
    if len(rows) != 24 or len({row['case'] for row in rows}) != 12:
        raise ValueError('Audit must cover all twelve held-out cases and both methods')
    summaries = []
    for dataset in sorted({r['dataset'] for r in rows}) + ['all']:
        for method in ('dp-mixed', 'delta'):
            selected = [
                r
                for r in rows
                if r['method'] == method and (dataset == 'all' or r['dataset'] == dataset)
            ]
            visible = sum(r['original_visible_positions'] for r in selected)
            vectors = sum(r['total_stored_D_vectors'] for r in selected)
            packet_bytes = sum(r['packet_bytes'] for r in selected)
            raw_bytes = sum(r['raw_packet_bytes'] for r in selected)
            summaries.append(
                dict(
                    dataset=dataset,
                    method=method,
                    cases=len(selected),
                    original_visible_positions=visible,
                    total_stored_D_vectors=vectors,
                    control_or_residual_vectors=sum(
                        r['stored_control_or_residual_vectors'] for r in selected
                    ),
                    shared_origin_vectors=sum(r['shared_origin_vectors'] for r in selected),
                    span_count=sum(r['span_count'] for r in selected),
                    vector_count_reduction=visible / vectors if vectors else None,
                    packet_bytes=packet_bytes,
                    raw_packet_bytes=raw_bytes,
                    byte_compression_ratio=raw_bytes / packet_bytes,
                    degree_histogram={
                        str(d): sum(r[f'degree{d}_spans'] for r in selected) for d in range(4)
                    },
                    audit_passed=all(r['audit_passed'] for r in selected),
                )
            )
    document = dict(
        schema=1,
        status='complete',
        selection='all twelve frozen heldout cases; middle tolerance for each dataset',
        methods=['dp-mixed', 'delta'],
        temporal_options=dict(quantization_ratio=1.0, max_span=64),
        count_contract='Polynomial count includes all quantized control D-vectors plus one stored shared origin per packet. Delta preserves one integer D-residual vector for every visible original position; bit reduction comes from quantization, prediction and entropy coding. Exact timestamps, packed visibility, offsets, degrees and metadata are counted in packet bytes, not in the D-vector count.',
        manifest_sha256=_hash(args.data_dir / 'manifest.json'),
        core_source_hashes=source_hashes,
        resources=controls,
        seconds=time.perf_counter() - started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        rows=rows,
        summaries=summaries,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix('.json').write_text(
        json.dumps(document, indent=2, allow_nan=False) + '\n'
    )
    with args.output.with_suffix('.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        json.dumps(
            dict(
                status='complete',
                cases=12,
                methods=2,
                rows=len(rows),
                seconds=document['seconds'],
                peak_rss_bytes=document['peak_rss_bytes'],
                summaries=summaries,
            )
        ),
        flush=True,
    )


if __name__ == '__main__':
    main()
