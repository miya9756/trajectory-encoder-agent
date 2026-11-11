"""One bounded shipped-selector E/D phase at a fixed coarser error ceiling."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace

from benchmarks.hevc_native8_worker import (source_arrays,record_hash,audit as _legacy_audit,
                                           imported_sources as _shared_imported_sources)


def no_gpu_encoder_dependencies():
    """CPU grid definitions are harmless; GPU/sorter execution dependencies are not."""
    forbidden=('torch','plas','cupy','pycuda','numba.cuda','trajectory_codec.plas_cuda','trajectory_codec._plas_cuda_worker')
    loaded=[name for name in sys.modules if any(name==p or name.startswith(p+'.') for p in forbidden)]
    if loaded:raise ValueError('GPU-free source-free decoder loaded encoder dependencies: '+','.join(loaded))
    return dict(torch_loaded=False,cuda_helper_loaded=False,upstream_plas_loaded=False,
        cpu_grid_module_loaded='trajectory_codec.plas_grid' in sys.modules,source_arrays_loaded_before_decode=False)


def audit(values,record,case,epsilon):
    """The declared coarse ceiling is primary; old ceilings remain context only."""
    if case['record_scope']=='observed':
        # Registered author decoders use their own observed-record dataclass.
        # The shared structural contract, not one concrete class, defines exact
        # dtype/clock/mask/identity and observed-position acceptance.
        if getattr(record,'triangles',None) is not None:raise ValueError('Observed record invented topology')
        from trajectory_agent.observed import audit_record
        quality=audit_record(values['positions'],values['times'],values['valid'],record,epsilon,
            track_ids=values['track_ids'],organ_labels=values['organ_labels'])
        old_epsilon=case['original_max_error_ceiling'];old_pass=quality['max_error']<=old_epsilon
    else:
        quality=_legacy_audit(values,record,case,epsilon)
        old_epsilon=quality.pop('reference_epsilon');old_pass=quality.pop('reference_pass')
    quality.pop('exploration_epsilon',None)
    quality.update(epsilon=epsilon,acceptance_epsilon=epsilon,reference_epsilon=epsilon,
        reference_pass=quality['audit_passed'] and quality['max_error']<=epsilon,
        old_cap_epsilon=old_epsilon,old_cap_pass=old_pass)
    return quality


def imported_sources(root,protocol):
    """Include both shared helper modules and this fixed coarse harness."""
    from benchmarks.hevc_coarse_study import sha
    found=_shared_imported_sources(root,protocol)
    for name in ('benchmarks.hevc_coarse_study','benchmarks.hevc_coarse_worker','__main__'):
        module=sys.modules.get(name);filename=getattr(module,'__file__',None)
        if filename is None:continue
        path=Path(filename).resolve()
        if name=='__main__' and path!=root/'benchmarks/hevc_coarse_worker.py':continue
        if not path.is_relative_to(root):raise ValueError('Coarse harness import escaped snapshot')
        relative=path.relative_to(root).as_posix()
        if relative not in protocol['source_sha256'] or sha(path)!=protocol['source_sha256'][relative]:
            raise ValueError('Coarse harness source identity differs')
        found[name]=relative
    return found


def normalize(values,case):
    import numpy as np
    initial=values['positions'][values['valid'][:,0],0].astype(np.float64)
    diagonal=float(np.linalg.norm(initial.max(axis=0)-initial.min(axis=0)))
    if not math.isclose(diagonal,case['initial_bbox_diagonal'],rel_tol=2e-15,abs_tol=0):
        raise ValueError('Original frame0 normalizer changed')
    return diagonal


def encode_mesh(values,epsilon,*,binary,max_work_bytes,wall_seconds):
    """Keep the shipped numerical winner and preserve source topology dtype."""
    from benchmarks.hevc_coarse_study import MESH_OPTIONS
    from trajectory_codec.reference_mdz_pipeline import encode_candidate
    from trajectory_codec.mesh_dtype_envelope import wrap
    inner,metrics=encode_candidate(values['positions'],values['times'],values['triangles'],epsilon,
        binary=binary,max_work_bytes=max_work_bytes,wall_seconds=wall_seconds,**MESH_OPTIONS)
    blob=wrap(inner,values['triangles'],max_work_bytes=max_work_bytes)
    framing=dict(inner_bytes=len(inner),complete_bytes=len(blob),overhead_bytes=len(blob)-len(inner),
                 source_dtype=values['triangles'].dtype.str)
    metrics=dict(metrics,inner_metrics=metrics,inner_selector_complete_bytes=len(inner),complete_bytes=len(blob),
                 topology_dtype_framing=framing,
                 numerical_selection_scope='Unchanged shipped selector winner before counted identity framing')
    return blob,metrics,dict(inner_selector_bytes=len(inner),topology_dtype_framing_bytes=len(blob)-len(inner),
        source_topology_dtype=values['triangles'].dtype.str)


def phase(request_path):
    begun=time.monotonic()
    from benchmarks.hevc_coarse_study import (load,dump,sha,verify_binding,THREADS,MESH_OPTIONS,
        MESH_ENCODER_WALL_SECONDS,SOURCEFREE_DECODE_WALL_SECONDS)
    request=load(request_path);out=Path(request['measurement_root']).resolve();root=out/'runtime'
    if Path(__file__).resolve().parent.parent!=root or sha(out/'protocol.json')!=request['protocol_sha256']:
        raise ValueError('Frozen worker/protocol binding differs')
    protocol=load(out/'protocol.json');case=request['case'];folder=Path(request['trial_dir'])
    if (not folder.resolve().is_relative_to(out/'trials') or not folder.is_dir()
            or (folder/'result.json').exists() or (folder/'archive.trc').exists()):
        raise ValueError('Fresh phase directory inside declared study required')
    if (request['schema']!=1 or request['phase'] not in ('encode','decode')
            or case not in load(out/'manifest.json')['cases'] or request['limits']!=protocol['limits']
            or not 0<request['phase_wall_seconds']<=180):raise ValueError('Worker differs from fixed plan')
    from trajectory_common.experiment_runtime import install_limits,worker_usage
    install_limits(True,limits=protocol['limits'])
    for name in THREADS:os.environ[name]='1'
    expected_cache=out/'cache/numba'
    if Path(os.environ.get('NUMBA_CACHE_DIR','')).resolve()!=expected_cache:
        raise ValueError('Numerical compilation cache must belong to the charged study')
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_FSIZE,(256<<20,256<<20))
    signal.alarm(max(1,math.ceil(request['phase_wall_seconds'])))
    row=dict(schema=1,status='running',case_id=case['case_id'],phase=request['phase'],complete_bytes=None,gpu_calls=0)
    def left():
        remaining=request['phase_wall_seconds']-(time.monotonic()-begun)
        if remaining<=0:raise TimeoutError('Shared case/phase deadline')
        return remaining
    try:
        verify_binding(protocol,out,case,protocol_sha256=request['protocol_sha256'])
        import numpy as np
        import scipy
        import zstandard
        from threadpoolctl import threadpool_info
        if sys.version!=protocol['environment']['python']:raise ValueError('Base Python differs')
        if any(p['num_threads']!=1 for p in threadpool_info()):raise ValueError('Numerical library threads exceed one')
        for name,expected in protocol['environment']['distributions'].items():
            if importlib.metadata.version(name)!=expected['version']:raise ValueError('Base dependency changed: '+name)
        from trajectory_agent.archive import decode_archive
        from trajectory_codec import container
        binaries={name:r['path'] for name,r in protocol['binaries'].items()}
        if request['phase']=='encode':
            values=source_arrays(case);normalize(values,case);before=record_hash(SimpleNamespace(**values))[0]
            start=time.perf_counter()
            if case['selector']=='observed-balanced':
                from trajectory_agent.observed import select_field_encoder
                blob,metrics=select_field_encoder(values['positions'],values['times'],values['valid'],case['epsilon'],
                    track_ids=values['track_ids'],organ_labels=values['organ_labels'],decoder_binaries=binaries,
                    profile='balanced',objective='plain',batch_tracks=128,
                    max_work_bytes=protocol['limits']['max_work_bytes'],wall_seconds=min(120.,left()))
            elif case['selector']=='selector-four':
                # The shipped transport canonicalizes faces to uint32. Retain
                # the unchanged numerical winner inside a counted, registered
                # identity envelope when source topology has another dtype.
                blob,metrics,framing=encode_mesh(values,case['epsilon'],binary=binaries['mdz'],
                    max_work_bytes=protocol['limits']['max_work_bytes'],wall_seconds=min(MESH_ENCODER_WALL_SECONDS,left()))
                row.update(framing)
            else:raise ValueError('Unknown frozen shipped selector')
            row['public_encode_seconds']=time.perf_counter()-start
            record=decode_archive(blob,decoder_binaries=binaries,max_work_bytes=protocol['limits']['max_work_bytes'],wall_seconds=min(SOURCEFREE_DECODE_WALL_SECONDS,left()))
            quality=audit(values,record,case,case['epsilon']);duration=time.perf_counter()-start
            digest,fields=record_hash(record)
            if record_hash(SimpleNamespace(**values))[0]!=before:raise ValueError('Selector mutated original arrays')
            with (folder/'archive.trc').open('xb') as handle:handle.write(blob)
            row.update(complete_bytes=len(blob),archive_sha256=hashlib.sha256(blob).hexdigest(),
                archive_kind=container.packet_info(blob)['metadata']['kind'],archive_path=str(folder/'archive.trc'),
                verified_encode_seconds=duration,independent_audit=quality,decoded_sha256=digest,decoded_fields=fields,
                metrics=metrics,selected=metrics.get('selected'),
                numba_cache_scope='Result-owned; first compilation inside timed E, later process compiled-code cache reuse; no explicit warmup')
        else:
            no_gpu_encoder_dependencies();path=Path(request['archive_path'])
            if not path.is_file() or not 0<path.stat().st_size<=64<<20 or sha(path)!=request['archive_sha256']:
                raise ValueError('Accepted packet extent/hash differs')
            blob=path.read_bytes();start=time.perf_counter()
            record=decode_archive(blob,decoder_binaries=binaries,max_work_bytes=protocol['limits']['max_work_bytes'],wall_seconds=min(SOURCEFREE_DECODE_WALL_SECONDS,left()))
            duration=time.perf_counter()-start;digest,fields=record_hash(record)
            if digest!=request['encode_decoded_sha256']:raise ValueError('Cold source-free decode differs from encoder witness')
            dependency=no_gpu_encoder_dependencies();values=source_arrays(case);normalize(values,case)
            quality=audit(values,record,case,case['epsilon'])
            row.update(complete_bytes=len(blob),archive_sha256=request['archive_sha256'],decode_seconds=duration,
                decoded_sha256=digest,decoded_fields=fields,independent_audit=quality,
                decoder_dependency_audit=dependency,source_arrays_loaded_after_decode_timers=True)
        no_gpu_encoder_dependencies()
        row.update(epsilon=case['epsilon'],acceptance_epsilon=case['epsilon'],
            reference_epsilon=case['epsilon'],reference_pass=quality['reference_pass'],
            old_cap_epsilon=quality['old_cap_epsilon'],old_cap_pass=quality['old_cap_pass'])
        row['imported_sources']=imported_sources(root,protocol)
        verify_binding(protocol,out,case,protocol_sha256=request['protocol_sha256']);left()
        row.update(status='pass',source_inputs_binaries_unchanged=True)
    except BaseException as error:
        (folder/'archive.trc').unlink(missing_ok=True)
        import traceback
        row.update(status='budget_failure' if isinstance(error,(MemoryError,TimeoutError)) else 'failed',
            complete_bytes=None,error_type=type(error).__name__,error=str(error)[:4096],traceback=traceback.format_exc()[-12000:])
        if getattr(error,'plan',None):row['failed_plan']=error.plan
    row.update(worker_usage(),elapsed_seconds=time.monotonic()-begun,
        installed_limits=dict(address_space_bytes=list(resource.getrlimit(resource.RLIMIT_AS)),
            cpu_seconds=list(resource.getrlimit(resource.RLIMIT_CPU)),affinity=sorted(os.sched_getaffinity(0)),
            thread_environment={k:os.environ[k] for k in THREADS}))
    dump(folder/'result.json',row);return row['status']=='pass'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=Path,required=True)
    raise SystemExit(not phase(p.parse_args().worker))
