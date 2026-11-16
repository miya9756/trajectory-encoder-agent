"""One bounded encode or cold-decode phase of a rate-distortion case.

The encode phase calls the public encoder of the case's series, freshly decodes
its archive through the product decoder registry and audits every original
observation. The decode phase times a source-free decode of that archive in a
new process and only then loads the original arrays to audit it again.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace

from benchmarks.field_audit import full_audit, initial_diagonal, record_hash, source_arrays

GPU_MODULES = (
    'torch',
    'plas',
    'cupy',
    'pycuda',
    'numba.cuda',
    'trajectory_codec.video.plas_cuda',
    'trajectory_codec.video._plas_cuda_worker',
)


def no_gpu_dependencies():
    """A source-free decoder must not have loaded any GPU or sorter module."""
    loaded = [
        name
        for name in sys.modules
        if any(name == prefix or name.startswith(prefix + '.') for prefix in GPU_MODULES)
    ]
    if loaded:
        raise ValueError('Source-free decoder loaded encoder dependencies: ' + ','.join(loaded))


def exploration_epsilon(values):
    """A loose finite acceptance ceiling for quantizers that ignore epsilon."""
    import numpy as np

    peak = 0.0
    for first in range(0, len(values['positions']), 32):
        visible = values['positions'][first : first + 32][values['valid'][first : first + 32]]
        if not np.isfinite(visible).all():
            raise ValueError('Visible original source is not finite')
        peak = max(peak, float(np.abs(visible.astype(np.float64)).max(initial=0.0)))
    return 8 * math.sqrt(3) * (peak + 1)


def encode_case(values, case, epsilon, binaries, protocol, wall):
    """Dispatch one frozen series definition to its public encoder."""
    spec = case['definition']
    limits = protocol['limits']
    work = limits['max_work_bytes']
    x, clock = values['positions'], values['times']
    kind = spec['encoder']
    if kind == 'selector' and case['record_scope'] == 'observed':
        from benchmarks.rd_study import POINT_SELECTOR_PROFILE
        from trajectory_agent.observed import select_field_encoder

        return select_field_encoder(
            x,
            clock,
            values['valid'],
            epsilon,
            track_ids=values['track_ids'],
            organ_labels=values['organ_labels'],
            profile=POINT_SELECTOR_PROFILE,
            objective='plain',
            batch_tracks=128,
            max_work_bytes=work,
            wall_seconds=min(120.0, wall()),
        )
    if kind in ('selector', 'staged-mesh'):
        from benchmarks.rd_study import MESH_SELECTOR_PROFILE, MESH_SELECTOR_WALL_SECONDS
        from trajectory_agent.staged_mesh import select_staged_mesh

        return select_staged_mesh(
            x,
            clock,
            values['triangles'],
            epsilon,
            max_work_bytes=work,
            wall_seconds=min(MESH_SELECTOR_WALL_SECONDS, wall()),
            **(
                dict(profile=MESH_SELECTOR_PROFILE)
                if kind == 'selector'
                else dict(candidates=[spec['candidate']])
            ),
        )
    if kind == 'author-mesh':
        module = importlib.import_module('trajectory_codec.author.' + spec['module'])
        return module.encode_candidate(
            x,
            clock,
            values['triangles'],
            epsilon,
            binary=binaries[spec['binary']],
            max_work_bytes=work,
            wall_seconds=min(88.0, wall()),
            **spec['options'],
        )
    if kind == 'native-mesh':
        from trajectory_agent import mesh

        return mesh.encode_candidate(
            x,
            clock,
            values['triangles'],
            epsilon,
            spec['method'],
            spec['options'],
            batch_tracks=128,
            max_work_bytes=work,
        )
    if kind == 'observed-candidate':
        from trajectory_agent import observed

        return observed.encode_candidate(
            x,
            clock,
            values['valid'],
            epsilon,
            candidate=spec['candidate'],
            track_ids=values['track_ids'],
            organ_labels=values['organ_labels'],
            decoder_binaries={k: binaries[k] for k in spec['binaries']},
            objective='plain',
            batch_tracks=128,
            max_work_bytes=work,
            wall_seconds=min(120.0, wall()),
        )
    identity = {k: values[k] for k in ('track_ids', 'organ_labels', 'triangles') if k in values}
    gpu = dict(
        binary=binaries['hevc'],
        ordering='plas-cuda',
        plas_python=protocol['plas_python']['path'],
        gpu_memory_bytes=limits['gpu_torch_allocator_bytes'],
        max_work_bytes=work,
        **identity,
    )
    if kind == 'hevc-native':
        from trajectory_codec.video import reference_hevc_native

        blob, metrics = reference_hevc_native.encode(
            x,
            clock,
            values['valid'],
            epsilon,
            crf=case['epsilon_setting']
            if case['epsilon_mode'] == 'source-peak-exploration'
            else None,
            threads=1,
            wall_seconds=wall(),
            **spec['options'],
            **gpu,
        )
        if any(metrics[k] != v for k, v in spec['options'].items()):
            raise ValueError('Encoder changed the explicit depth or sample layout')
        return blob, metrics
    if kind == 'hevc-byteplanes':
        from trajectory_codec.video import reference_hevc

        return reference_hevc.encode(
            x, clock, values['valid'], epsilon, wall_seconds=min(88.0, wall()), **gpu
        )
    raise ValueError('Unknown frozen series encoder: ' + str(kind))


def phase(request_path):
    begun = time.monotonic()
    from benchmarks.rd_study import SOURCE_OPTIONS, THREADS, dump, load, sha, verify_binding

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
        not folder.resolve().is_relative_to(out / 'trials')
        or not folder.is_dir()
        or (folder / 'result.json').exists()
        or (folder / 'archive.trc').exists()
    ):
        raise ValueError('Fresh phase directory inside the declared study required')
    if (
        request['schema'] != 1
        or request['phase'] not in ('encode', 'decode')
        or case not in load(out / 'manifest.json')['cases']
        or request['limits'] != protocol['limits']
        or not 0 < request['phase_wall_seconds'] <= protocol['limits']['trial_wall_seconds']
    ):
        raise ValueError('Worker request differs from the fixed plan')
    from trajectory_common.experiment_runtime import install_limits, worker_usage

    limits = dict(protocol['limits'])
    gpu_encode = request['phase'] == 'encode' and case['definition']['gpu']
    if gpu_encode:
        limits['worker_hard_address_space_bytes'] = limits['gpu_worker_hard_address_space_bytes']
    else:
        # Only an explicit GPU encode may launch the CUDA helper.
        limits.pop('gpu_helper_hard_address_space_bytes')
    install_limits(True, limits=limits)
    for name in THREADS:
        os.environ[name] = '1'
    if Path(os.environ.get('NUMBA_CACHE_DIR', '')).resolve() != out / 'cache/numba':
        raise ValueError('Numerical compilation cache must belong to the charged study')
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (256 << 20, 256 << 20))
    signal.alarm(max(1, math.ceil(request['phase_wall_seconds'])))
    row = dict(
        schema=1,
        status='running',
        case_id=case['case_id'],
        phase=request['phase'],
        complete_bytes=None,
    )

    def wall():
        remaining = request['phase_wall_seconds'] - (time.monotonic() - begun)
        if remaining <= 0:
            raise TimeoutError('Phase deadline')
        return remaining

    try:
        verify_binding(protocol, out, case, protocol_sha256=request['protocol_sha256'])
        from threadpoolctl import threadpool_info

        import numpy  # noqa: F401  (loaded so threadpool_info sees its BLAS)

        if sys.version != protocol['environment']['python']:
            raise ValueError('Base Python differs')
        if any(pool['num_threads'] != 1 for pool in threadpool_info()):
            raise ValueError('Numerical library threads exceed one')
        for name, expected in protocol['environment']['distributions'].items():
            if importlib.metadata.version(name) != expected['version']:
                raise ValueError('Base dependency changed: ' + name)
        from trajectory_agent.archive import decode_archive
        from trajectory_codec import container

        binaries = {name: record['path'] for name, record in protocol['binaries'].items()}
        work = protocol['limits']['max_work_bytes']
        if request['phase'] == 'encode':
            values = source_arrays(case)
            initial_diagonal(values, case)
            epsilon = (
                case['epsilon'] if case['epsilon'] is not None else exploration_epsilon(values)
            )
            before = record_hash(SimpleNamespace(**values))[0]
            start = time.perf_counter()
            blob, metrics = encode_case(values, case, epsilon, binaries, protocol, wall)
            row['public_encode_seconds'] = time.perf_counter() - start
            if not isinstance(blob, bytes) or metrics.get('complete_bytes', len(blob)) != len(blob):
                raise ValueError('Encoder returned incomplete bytes')
            record = decode_archive(
                blob, decoder_binaries=binaries, max_work_bytes=work, wall_seconds=min(86.0, wall())
            )
            quality = full_audit(values, record, case, epsilon)
            duration = time.perf_counter() - start
            digest, fields = record_hash(record)
            if record_hash(SimpleNamespace(**values))[0] != before:
                raise ValueError('Encoder mutated the original arrays')
            with (folder / 'archive.trc').open('xb') as handle:
                handle.write(blob)
            selected = metrics.get('selected')
            row.update(
                complete_bytes=len(blob),
                archive_sha256=hashlib.sha256(blob).hexdigest(),
                archive_kind=container.packet_info(blob)['metadata'].get('kind'),
                archive_path=str(folder / 'archive.trc'),
                acceptance_epsilon=epsilon,
                verified_encode_seconds=duration,
                independent_audit=quality,
                decoded_sha256=digest,
                decoded_fields=fields,
                selected=selected.get('label') if isinstance(selected, dict) else selected,
                metrics=metrics,
            )
        else:
            no_gpu_dependencies()
            path = Path(request['archive_path'])
            if (
                not path.is_file()
                or not 0 < path.stat().st_size <= 64 << 20
                or sha(path) != request['archive_sha256']
            ):
                raise ValueError('Accepted packet extent or hash differs')
            blob = path.read_bytes()
            start = time.perf_counter()
            record = decode_archive(
                blob, decoder_binaries=binaries, max_work_bytes=work, wall_seconds=min(86.0, wall())
            )
            duration = time.perf_counter() - start
            digest, fields = record_hash(record)
            if digest != request['encode_decoded_sha256']:
                raise ValueError('Cold source-free decode differs from the encoder witness')
            no_gpu_dependencies()
            values = source_arrays(case)
            initial_diagonal(values, case)
            quality = full_audit(values, record, case, request['acceptance_epsilon'])
            row.update(
                complete_bytes=len(blob),
                archive_sha256=request['archive_sha256'],
                decode_seconds=duration,
                decoded_sha256=digest,
                decoded_fields=fields,
                independent_audit=quality,
                source_arrays_loaded_after_decode_timer=True,
            )
        from trajectory_common.source_inventory import PRODUCT_PACKAGES, imported_source_receipt

        names = tuple(
            'benchmarks.' + Path(name).stem
            for name in SOURCE_OPTIONS['files']
            if not name.endswith(('__init__.py', 'rd_worker.py'))
        ) + ('__main__',)
        row['imported_sources'] = imported_source_receipt(
            root, protocol['source_sha256'], prefixes=PRODUCT_PACKAGES, modules=names
        )
        verify_binding(protocol, out, case, protocol_sha256=request['protocol_sha256'])
        wall()
        row.update(status='pass', source_inputs_binaries_unchanged=True)
    except BaseException as error:
        (folder / 'archive.trc').unlink(missing_ok=True)
        import traceback

        row.update(
            status='budget_failure' if isinstance(error, (MemoryError, TimeoutError)) else 'failed',
            complete_bytes=None,
            error_type=type(error).__name__,
            error=str(error)[:4096],
            traceback=traceback.format_exc()[-12000:],
        )
    row.update(worker_usage(), elapsed_seconds=time.monotonic() - begun)
    dump(folder / 'result.json', row)
    return row['status'] == 'pass'


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--worker', type=Path, required=True)
    raise SystemExit(not phase(p.parse_args().worker))
