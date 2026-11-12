"""One bounded retained-packet adaptation or cold final-decoding phase."""

from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace

from trajectory_common.study_runtime import load, dump, sha, THREADS
from trajectory_common.source_inventory import imported_source_receipt, PRODUCT_PACKAGES
from trajectory_common.experiment_runtime import install_limits, worker_usage
from benchmarks.field_audit import source_arrays, record_hash, initial_diagonal, full_audit


def no_gpu_dependencies():
    prefixes = (
        'torch',
        'plas',
        'cupy',
        'pycuda',
        'numba.cuda',
        'trajectory_codec.video.plas_cuda',
        'trajectory_codec.video._plas_cuda_worker',
    )
    found = [
        name for name in sys.modules if any(name == p or name.startswith(p + '.') for p in prefixes)
    ]
    if found:
        raise ValueError('Source-free decoder loaded GPU encoder dependencies: ' + ','.join(found))
    return dict(
        gpu_calls=0, torch_loaded=False, cuda_helper_loaded=False, upstream_plas_loaded=False
    )


def legacy_mesh_digest(record):
    """Match the published historical mesh witness convention, not a new hash."""
    import numpy as np

    digest = hashlib.sha256()
    for name in ('positions', 'times', 'triangles'):
        value = getattr(record, name)
        if not isinstance(value, np.ndarray):
            raise ValueError('Historical mesh witness requires arrays')
        digest.update(
            json.dumps([name, list(value.shape), value.dtype.str], separators=(',', ':')).encode()
        )
        for first in range(0, len(value), 128):
            digest.update(memoryview(np.ascontiguousarray(value[first : first + 128])).cast('B'))
    return digest.hexdigest()


def assert_historical_witness(record, witness):
    from benchmarks.field_archive_refresh import OBSERVED_WITNESS_FIELDS

    _, fields = record_hash(record)
    if witness['kind'] == 'record-fields-v1':
        if (
            set(witness['fields']) != set(OBSERVED_WITNESS_FIELDS) | {'triangles'}
            or fields != witness['fields']
        ):
            raise ValueError('Original decoded field witness changed')
    elif witness['kind'] == 'observed-five-fields-v1':
        expected = witness['fields']
        if (
            set(expected) != set(OBSERVED_WITNESS_FIELDS)
            or fields['triangles'] is not None
            or getattr(record, 'triangles', None) is not None
            or {name: fields[name] for name in OBSERVED_WITNESS_FIELDS} != expected
        ):
            raise ValueError('Original exact five-field observed witness changed')
    elif witness['kind'] == 'legacy-mesh-arrays-v1':
        if legacy_mesh_digest(record) != witness['sha256']:
            raise ValueError('Original mesh geometry/clock/topology witness changed')
    else:
        raise ValueError('Unknown original decoded witness convention')
    return fields


def position_time_identity(fields):
    return {name: fields[name] for name in ('positions', 'times')}


def assert_face_values(record, original):
    import numpy as np

    faces = getattr(record, 'triangles', None)
    if (
        not isinstance(faces, np.ndarray)
        or faces.dtype.kind not in 'iu'
        or faces.shape != original.shape
        or not np.array_equal(faces, original)
    ):
        raise ValueError('Old decoded topology values differ from original source')


def assert_quality_unchanged(quality, historical, diagonal):
    if historical is None:
        return
    for name in ('max_error', 'rms_error'):
        old = historical[name]
        new = quality[name]
        if (
            not math.isfinite(old)
            or not math.isfinite(new)
            or not math.isclose(
                new, old, rel_tol=2e-12, abs_tol=64 * sys.float_info.epsilon * diagonal
            )
        ):
            raise ValueError('Retained geometry changed original ' + name)


def audit(values, record, case):
    quality = full_audit(values, record, case, case['epsilon'], max_work_bytes=256 << 20)
    assert_quality_unchanged(quality, case.get('historical_quality'), case['initial_bbox_diagonal'])
    quality.update(
        acceptance_epsilon=case['epsilon'],
        reference_epsilon=case['reference_epsilon'],
        reference_pass=quality['max_error'] <= case['reference_epsilon'],
    )
    if (
        'historical_reference_pass' in case
        and quality['reference_pass'] != case['historical_reference_pass']
    ):
        raise ValueError('Original strict-cap pass/fail flag changed')
    return quality


def _imported(root, protocol):
    modules = (
        'benchmarks.field_audit',
        'benchmarks.field_archive_refresh',
        'benchmarks.field_archive_refresh_worker',
    )
    main = sys.modules.get('__main__')
    filename = getattr(main, '__file__', None)
    if (
        filename is not None
        and Path(filename).resolve() == root / 'benchmarks/field_archive_refresh_worker.py'
    ):
        modules += ('__main__',)
    return imported_source_receipt(
        root, protocol['source_sha256'], prefixes=PRODUCT_PACKAGES, modules=modules
    )


def _gpu_receipt(metrics, protocol):
    stats = metrics['ordering_stats']
    helper = stats['diagnostics']['helper']
    expected = protocol['external_cuda_versions']
    for key in (
        'cuda_device_name',
        'kornia_version',
        'numpy_version',
        'torch_cuda_version',
        'torch_version',
    ):
        if helper.get(key) != expected[key]:
            raise ValueError('Pinned CUDA helper environment changed: ' + key)
    if (
        stats['algorithm'] != 'plas-upstream-cuda-v1'
        or helper.get('upstream_core_sha256') != protocol['plas_core']['sha256']
        or helper.get('gpu_memory_bytes') != 512 << 20
        or helper.get('gpu_peak_allocated_bytes', math.inf) > 512 << 20
    ):
        raise ValueError('GPU PLAS source/allocator policy differs')
    actual = helper.get('actual_limits', {}).get('address_space_bytes', [])
    if len(actual) != 2 or any(type(v) is not int or not 0 < v <= 8 << 30 for v in actual):
        raise ValueError('GPU helper actual host memory limits exceed declared8GiB')
    commands = metrics.get('commands', [])
    receipts = metrics.get('child_limits', [])
    if len(commands) != len(receipts) or not commands:
        raise ValueError('FFmpeg command limit telemetry is incomplete')
    for receipt in receipts:
        actual = receipt.get('actual', {}).get('limits', {}).get('address_space_bytes', [])
        if (
            receipt.get('known') is not True
            or len(actual) != 2
            or any(type(v) is not int or not 0 < v <= 768 << 20 for v in actual)
        ):
            raise ValueError('FFmpeg actual child memory limits exceed declared768MiB')
    return dict(algorithm=stats['algorithm'], helper=helper, gpu_memory_scope=protocol['gpu_scope'])


def phase(request_path):
    begun = time.monotonic()
    from benchmarks.field_archive_refresh import verify_binding, workspace_admission

    request = load(request_path)
    out = Path(request['measurement_root']).resolve()
    root = out / 'runtime'
    if (
        Path(__file__).resolve().parent.parent != root
        or sha(out / 'protocol.json') != request['protocol_sha256']
    ):
        raise ValueError('Frozen worker/protocol binding differs')
    protocol = load(out / 'protocol.json')
    case = request['case']
    folder = Path(request['trial_dir'])
    if (
        request['schema'] != 1
        or request['phase'] not in ('adapt', 'encode', 'decode')
        or case not in load(out / 'manifest.json')['cases']
        or request['limits'] != protocol['limits']
        or not 0 < request['phase_wall_seconds'] <= 180
        or not folder.resolve().is_relative_to(out / 'trials')
        or not folder.is_dir()
        or (folder / 'result.json').exists()
        or (folder / 'archive.trc').exists()
    ):
        raise ValueError('Fresh phase differs from immutable study plan')
    if (
        request['phase'] == 'encode'
        and protocol['mode'] != 'byteplanes-v4'
        or request['phase'] == 'adapt'
        and protocol['mode'] != 'retained'
    ):
        raise ValueError('Phase incompatible with frozen study mode')
    limits = dict(protocol['limits'])
    if request['phase'] == 'decode':
        limits.update(
            worker_soft_address_space_bytes=2 << 30, worker_hard_address_space_bytes=2 << 30
        )
    install_limits(True, limits=limits)
    for name in THREADS:
        os.environ[name] = '1'
    if Path(os.environ.get('NUMBA_CACHE_DIR', '')).resolve() != out / 'cache/numba':
        raise ValueError('Numerical cache must belong to charged study')
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (256 << 20, 256 << 20))
    signal.alarm(max(1, math.ceil(request['phase_wall_seconds'])))
    row = dict(
        schema=1,
        status='running',
        case_id=case['case_id'],
        phase=request['phase'],
        complete_bytes=None,
        original_universe_index=case.get('original_universe_index'),
    )

    def left():
        value = request['phase_wall_seconds'] - (time.monotonic() - begun)
        if value <= 0:
            raise TimeoutError('Shared case deadline')
        return value

    try:
        verify_binding(protocol, out, case, protocol_sha256=request['protocol_sha256'])
        row['admitted_work_bytes'] = workspace_admission(case)
        import numpy as np
        from threadpoolctl import threadpool_info

        if sys.version != protocol['environment']['python']:
            raise ValueError('Base Python identity changed')
        if any(item['num_threads'] != 1 for item in threadpool_info()):
            raise ValueError('Numerical library thread cap differs')
        for name, expected in protocol['environment']['distributions'].items():
            if importlib.metadata.version(name) != expected['version']:
                raise ValueError('Base numerical dependency changed: ' + name)
        from trajectory_agent.archive import decode_archive

        binaries = {name: item['path'] for name, item in protocol['binaries'].items()}
        work = protocol['limits']['max_work_bytes']
        values = None
        start = time.perf_counter()
        if request['phase'] == 'adapt':
            no_gpu_dependencies()
            old = case['old_packet']
            blob = Path(old['path']).read_bytes()
            tick = time.perf_counter()
            record = decode_archive(
                blob, decoder_binaries=binaries, max_work_bytes=work, wall_seconds=min(88.0, left())
            )
            row['old_sourcefree_decode_seconds'] = time.perf_counter() - tick
            fields = assert_historical_witness(record, case['historical_witness'])
            identity = position_time_identity(fields)
            no_gpu_dependencies()
            values = source_arrays(case)
            initial_diagonal(values, case)
            original_hash = record_hash(SimpleNamespace(**values))[0]
            if case['record_scope'] == 'mesh':
                assert_face_values(record, values['triangles'])
                from trajectory_codec.mesh.mesh_topology_envelope import wrap

                tick = time.perf_counter()
                final = wrap(blob, values['triangles'], max_work_bytes=work)
                row['topology_framing_seconds'] = time.perf_counter() - tick
            else:
                final = blob
            del record
            record = decode_archive(
                final,
                decoder_binaries=binaries,
                max_work_bytes=work,
                wall_seconds=min(88.0, left()),
            )
            digest, final_fields = record_hash(record)
            if position_time_identity(final_fields) != identity:
                raise ValueError('Identity adaptation changed positions or original clock')
            quality = audit(values, record, case)
            row.update(
                old_archive_sha256=old['sha256'],
                old_complete_bytes=old['bytes'],
                adaptation_overhead_bytes=len(final) - len(blob),
                original_decoded_fields=fields,
                old_geometry_clock_unchanged=True,
                adaptation_seconds=time.perf_counter() - start,
            )
            blob = final
        elif request['phase'] == 'encode':
            values = source_arrays(case)
            initial_diagonal(values, case)
            original_hash = record_hash(SimpleNamespace(**values))[0]
            from trajectory_codec.video.reference_hevc import encode

            start = time.perf_counter()
            blob, metrics = encode(
                values['positions'],
                values['times'],
                values['valid'],
                case['epsilon'],
                binary=binaries['hevc'],
                track_ids=values.get('track_ids'),
                organ_labels=values.get('organ_labels'),
                triangles=values.get('triangles'),
                ordering='plas-cuda',
                plas_python=protocol['plas_python']['path'],
                gpu_memory_bytes=512 << 20,
                max_work_bytes=work,
                wall_seconds=min(88.0, left()),
            )
            row['public_encode_seconds'] = time.perf_counter() - start
            row['gpu_telemetry'] = _gpu_receipt(metrics, protocol)
            record = decode_archive(
                blob, decoder_binaries=binaries, max_work_bytes=work, wall_seconds=min(88.0, left())
            )
            quality = audit(values, record, case)
            digest, final_fields = record_hash(record)
            identity = position_time_identity(final_fields)
            row['verified_encode_seconds'] = time.perf_counter() - start
            row['metrics'] = metrics
        else:
            no_gpu_dependencies()
            previous = request['previous']
            path = Path(previous['archive_path'])
            if (
                not path.is_file()
                or not 0 < path.stat().st_size <= 64 << 20
                or sha(path) != previous['archive_sha256']
            ):
                raise ValueError('Final formed packet identity changed')
            blob = path.read_bytes()
            start = time.perf_counter()
            record = decode_archive(
                blob, decoder_binaries=binaries, max_work_bytes=work, wall_seconds=min(88.0, left())
            )
            row['decode_seconds'] = time.perf_counter() - start
            digest, final_fields = record_hash(record)
            identity = position_time_identity(final_fields)
            if (
                identity != previous['position_time_identity']
                or digest != previous['decoded_sha256']
            ):
                raise ValueError('Cold final decode differs from formation witness')
            dependency = no_gpu_dependencies()
            values = source_arrays(case)
            initial_diagonal(values, case)
            original_hash = record_hash(SimpleNamespace(**values))[0]
            quality = audit(values, record, case)
            row.update(
                decoder_dependency_audit=dependency, source_arrays_loaded_after_decode_timers=True
            )
        if record_hash(SimpleNamespace(**values))[0] != original_hash:
            raise ValueError('Refresh modified original source arrays')
        if request['phase'] != 'decode':
            with (folder / 'archive.trc').open('xb') as handle:
                handle.write(blob)
            row['archive_path'] = str(folder / 'archive.trc')
        row.update(
            complete_bytes=len(blob),
            archive_sha256=hashlib.sha256(blob).hexdigest(),
            decoded_sha256=digest,
            decoded_fields=final_fields,
            position_time_identity=identity,
            independent_audit=quality,
            source_dtype=record.positions.dtype.str,
        )
        if request['phase'] != 'encode':
            no_gpu_dependencies()
        row['imported_sources'] = _imported(root, protocol)
        verify_binding(protocol, out, case, protocol_sha256=request['protocol_sha256'])
        left()
        row.update(status='pass', source_inputs_binaries_unchanged=True)
    except BaseException as error:
        # A partial new packet is retained as a diagnostic file, never accepted.
        import traceback

        row.update(
            status='budget_failure' if isinstance(error, (MemoryError, TimeoutError)) else 'failed',
            complete_bytes=None,
            error_type=type(error).__name__,
            error=str(error)[:4096],
            traceback=traceback.format_exc()[-12000:],
        )
    row.update(
        worker_usage(),
        elapsed_seconds=time.monotonic() - begun,
        installed_limits=dict(
            address_space_bytes=list(resource.getrlimit(resource.RLIMIT_AS)),
            cpu_seconds=list(resource.getrlimit(resource.RLIMIT_CPU)),
            affinity=sorted(os.sched_getaffinity(0)),
            thread_environment={k: os.environ[k] for k in THREADS},
        ),
    )
    dump(folder / 'result.json', row)
    return row['status'] == 'pass'


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--worker', type=Path, required=True)
    raise SystemExit(not phase(p.parse_args().worker))
