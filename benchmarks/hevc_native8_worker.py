"""One bounded native8 encode or independent source-free decode phase."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace


def record_hash(record):
    import numpy as np
    total = hashlib.sha256(); fields = {}
    for name in ('positions','times','valid','track_ids','organ_labels','triangles'):
        value = getattr(record,name,None); total.update(name.encode())
        if value is None: total.update(b'none'); fields[name]=None; continue
        component = hashlib.sha256()
        for first in range(0,len(value),32):
            component.update(memoryview(np.ascontiguousarray(value[first:first+32])).cast('B'))
        item=dict(shape=list(value.shape),dtype=value.dtype.str,sha256=component.hexdigest())
        fields[name]=item; total.update(json.dumps(item,sort_keys=True,separators=(',',':')).encode())
    return total.hexdigest(),fields


def source_arrays(case):
    import numpy as np
    values={name:np.load(case['input_files'][key]['path'],allow_pickle=False)
            for name,key in case['semantic_files'].items() if key is not None}
    x=values['positions']; n,t,_=case['source_shape']
    if list(x.shape)!=case['source_shape'] or x.dtype.str!=case['source_dtype']:
        raise ValueError('Frozen source shape/dtype differs')
    if values['times'].dtype!=np.float64 or values['times'].shape!=(t,):raise ValueError('Original clock differs')
    if 'valid' not in values:values['valid']=np.ones((n,t),bool)
    if (values['valid'].dtype!=np.bool_ or values['valid'].shape!=(n,t)
            or int(values['valid'].sum())!=case['visibility']['visible_samples']):
        raise ValueError('Original observation scope differs')
    if case['record_scope']=='observed':
        values['track_ids']=np.arange(n,dtype='<u4')
        if values['organ_labels'].dtype.str!='<i4':raise ValueError('Signed source labels changed')
    elif not values['valid'].all() or values['triangles'].shape!=(case['topology']['faces'],3):
        raise ValueError('Original fixed-topology scope differs')
    return values


def source_bounds(values,case):
    import numpy as np
    from benchmarks.hevc_native8_study import exploration_epsilon
    peak=0.
    for first in range(0,len(values['positions']),32):
        visible=values['positions'][first:first+32][values['valid'][first:first+32]]
        if not np.isfinite(visible).all():raise ValueError('Visible original source is not finite')
        peak=max(peak,float(np.abs(visible.astype(np.float64)).max(initial=0.)))
    initial=values['positions'][values['valid'][:,0],0].astype(np.float64)
    d0=float(np.linalg.norm(initial.max(axis=0)-initial.min(axis=0)))
    if not math.isclose(d0,case['initial_bbox_diagonal'],rel_tol=2e-15,abs_tol=0):
        raise ValueError('Initial-frame normalizer changed')
    return peak,exploration_epsilon(peak)


def audit(values,record,case,epsilon):
    import numpy as np
    from trajectory_codec.mesh_archive import MeshRecord
    from trajectory_codec.observed_archive import ObservedRecord
    if case['record_scope']=='observed':
        if not isinstance(record,ObservedRecord) or getattr(record,'triangles',None) is not None:
            raise ValueError('Observed typed record changed')
        from trajectory_agent.observed import audit_record
        quality=audit_record(values['positions'],values['times'],values['valid'],record,epsilon,
            track_ids=values['track_ids'],organ_labels=values['organ_labels'])
    else:
        if not isinstance(record,MeshRecord) or any(getattr(record,k,None) is not None for k in ('valid','track_ids','organ_labels')):
            raise ValueError('Mesh typed record changed')
        x,y,clock,faces=values['positions'],record.positions,values['times'],values['triangles']
        if (y.shape!=x.shape or y.dtype!=x.dtype or record.times.dtype!=clock.dtype
                or record.times.tobytes()!=clock.tobytes() or record.triangles.dtype!=faces.dtype
                or record.triangles.shape!=faces.shape or record.triangles.tobytes()!=faces.tobytes()):
            raise ValueError('Original clock, shape, dtype or topology changed')
        maximum=squared=0.;count=0
        for first in range(0,len(x),32):
            error=np.hypot.reduce(y[first:first+32].astype(np.float64)-x[first:first+32].astype(np.float64),axis=2)
            if not np.isfinite(error).all():raise ValueError('Nonfinite original-source errors')
            maximum=max(maximum,float(error.max(initial=0.)));squared+=float(np.square(error/epsilon).sum());count+=error.size
        if maximum>epsilon:raise ValueError('Declared exploration contract exceeded')
        quality=dict(audit_passed=True,full_coverage=True,max_error=maximum,rms_error=epsilon*math.sqrt(squared/count),
            visible_samples=count,source_dtype=x.dtype.str,exact_original_timestamps=True,
            exact_original_topology=True,exact_original_identities=True)
    if not quality['audit_passed'] or not quality['full_coverage']:raise ValueError('Full source audit failed')
    quality=dict(quality,reference_epsilon=case['original_max_error_ceiling'],
        reference_pass=quality['max_error']<=case['original_max_error_ceiling'],exploration_epsilon=epsilon)
    return quality


def imported_sources(root,protocol):
    from benchmarks.hevc_native8_study import sha
    found={}
    for name,module in list(sys.modules.items()):
        if not name.startswith(('trajectory_common','trajectory_codec','trajectory_agent','benchmarks.hevc_native8')):continue
        filename=getattr(module,'__file__',None)
        if filename is None:continue
        path=Path(filename).resolve()
        if not path.is_relative_to(root):raise ValueError('Runtime escaped frozen snapshot: '+name)
        relative=path.relative_to(root).as_posix()
        if relative not in protocol['source_sha256'] or sha(path)!=protocol['source_sha256'][relative]:
            raise ValueError('Imported source identity differs: '+name)
        found[name]=relative
    return found


def no_sorter_or_torch():
    forbidden=('torch','plas','trajectory_codec.plas_cuda','trajectory_codec.plas_grid','trajectory_codec._plas_cuda_worker')
    if any(n==p or n.startswith(p+'.') for n in sys.modules for p in forbidden):
        raise ValueError('Source-free decoder loaded encoder GPU/sorter dependency')
    return dict(torch_loaded=False,plas_sorter_loaded=False,source_arrays_loaded_before_decode=False)


def phase(request_path):
    begun=time.monotonic()
    from benchmarks.hevc_native8_study import (load,dump,sha,verify_binding,THREADS)
    request=load(request_path);out=Path(request['measurement_root']).resolve();root=out/'runtime'
    if Path(__file__).resolve().parent.parent!=root or sha(out/'protocol.json')!=request['protocol_sha256']:
        raise ValueError('Frozen worker root/protocol binding differs')
    protocol=load(out/'protocol.json');case=request['case'];folder=Path(request['trial_dir'])
    if (not folder.resolve().is_relative_to(out/'trials') or not folder.is_dir()
            or (folder/'result.json').exists() or (folder/'archive.trc').exists()):
        raise ValueError('Fresh phase directory inside the declared study required')
    if (request['schema']!=1 or request['phase'] not in ('encode','decode')
            or case not in load(out/'manifest.json')['cases'] or request['limits']!=protocol['limits']
            or not 0<request['phase_wall_seconds']<=180):raise ValueError('Worker request differs from fixed plan')
    from trajectory_common.experiment_runtime import install_limits,worker_usage
    install_limits(True,limits=protocol['limits'])
    for name in THREADS:os.environ[name]='1'
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_FSIZE,(256<<20,256<<20))
    import signal;signal.alarm(max(1,math.ceil(request['phase_wall_seconds'])))
    row=dict(schema=1,status='running',case_id=case['case_id'],phase=request['phase'],complete_bytes=None)
    def left():
        remaining=request['phase_wall_seconds']-(time.monotonic()-begun)
        if remaining<=0:raise TimeoutError('Shared case/phase deadline')
        return min(178.,remaining)
    try:
        verify_binding(protocol,out,case,protocol_sha256=request['protocol_sha256'])
        import numpy as np
        import scipy
        import zstandard
        from threadpoolctl import threadpool_info
        if sys.version!=protocol['environment']['python']:raise ValueError('Base Python differs')
        if any(p['num_threads']!=1 for p in threadpool_info()):raise ValueError('Numerical threads exceed one')
        for name,expected in protocol['environment']['distributions'].items():
            if importlib.metadata.version(name)!=expected['version']:raise ValueError('Base dependency changed: '+name)
        from trajectory_agent.archive import decode_archive
        from trajectory_codec import reference_hevc_native,container
        binaries={k:v['path'] for k,v in protocol['binaries'].items()}
        if request['phase']=='encode':
            values=source_arrays(case);peak,epsilon=source_bounds(values,case)
            before=record_hash(SimpleNamespace(**values))[0]
            kwargs=dict(binary=binaries['hevc'],ordering='plas-cuda',plas_python=protocol['plas_python']['path'],
                gpu_memory_bytes=protocol['limits']['gpu_torch_allocator_bytes'],bit_depth=8,
                sample_layout=case['sample_layout'],crf=case['crf'],threads=1,
                max_work_bytes=protocol['limits']['max_work_bytes'],wall_seconds=left())
            for key in ('track_ids','organ_labels','triangles'):
                if key in values:kwargs[key]=values[key]
            start=time.perf_counter()
            blob,metrics=reference_hevc_native.encode(values['positions'],values['times'],values['valid'],epsilon,**kwargs)
            row['public_encode_seconds']=time.perf_counter()-start
            if metrics['bit_depth']!=8 or metrics['sample_layout']!=case['sample_layout'] or metrics['crf']!=case['crf']:
                raise ValueError('Encoder changed explicit depth/layout/CRF')
            record=decode_archive(blob,decoder_binaries=binaries,max_work_bytes=protocol['limits']['max_work_bytes'],wall_seconds=left())
            quality=audit(values,record,case,epsilon);duration=time.perf_counter()-start
            digest,fields=record_hash(record)
            if record_hash(SimpleNamespace(**values))[0]!=before:raise ValueError('Encoder mutated original source arrays')
            stats=metrics['ordering_stats'];helper=stats['diagnostics']['helper']
            if metrics['ordering']!='plas-cuda' or not stats['upstream_gpu_implementation']:
                raise ValueError('Explicit CUDA method silently substituted a backend')
            for key,expected in protocol['external_cuda_versions'].items():
                if helper.get(key)!=expected:raise ValueError('GPU environment differs: '+key)
            if stats['upstream_core_sha256']!=protocol['plas_core']['sha256']:
                raise ValueError('GPU author implementation changed')
            packet=folder/'archive.trc'
            with packet.open('xb') as handle:handle.write(blob)
            row.update(complete_bytes=len(blob),archive_sha256=hashlib.sha256(blob).hexdigest(),
                archive_kind=container.packet_info(blob)['metadata']['kind'],archive_path=str(packet),
                verified_encode_seconds=duration,exploration_epsilon=epsilon,source_peak_abs=peak,
                independent_audit=quality,decoded_sha256=digest,decoded_fields=fields,metrics=metrics,
                gpu_telemetry=dict(**{k:helper.get(k) for k in ('cuda_device_name','torch_version','torch_cuda_version',
                    'kornia_version','numpy_version','gpu_peak_allocated_bytes','gpu_peak_reserved_bytes','gpu_memory_bytes')},
                    ordering='plas-cuda',full_ordering_stats=stats))
        else:
            no_sorter_or_torch();packet=Path(request['archive_path'])
            if not packet.is_file() or packet.stat().st_size>64<<20 or sha(packet)!=request['archive_sha256']:
                raise ValueError('Accepted packet extent/hash differs')
            blob=packet.read_bytes();start=time.perf_counter()
            record=decode_archive(blob,decoder_binaries=binaries,max_work_bytes=protocol['limits']['max_work_bytes'],wall_seconds=left())
            duration=time.perf_counter()-start;digest,fields=record_hash(record)
            if digest!=request['encode_decoded_sha256']:raise ValueError('Cold source-free decode differs from encoder witness')
            dependency=no_sorter_or_torch()
            values=source_arrays(case);peak,epsilon=source_bounds(values,case)
            quality=audit(values,record,case,epsilon)
            row.update(complete_bytes=len(blob),archive_sha256=request['archive_sha256'],decode_seconds=duration,
                decoded_sha256=digest,decoded_fields=fields,independent_audit=quality,
                exploration_epsilon=epsilon,source_peak_abs=peak,decoder_dependency_audit=dependency,
                source_arrays_loaded_after_decode_timers=True)
        row['imported_sources']=imported_sources(root,protocol)
        verify_binding(protocol,out,case,protocol_sha256=request['protocol_sha256']);left()
        row.update(status='pass',source_inputs_binaries_unchanged=True)
    except BaseException as error:
        (folder/'archive.trc').unlink(missing_ok=True)
        import traceback
        row.update(status='budget_failure' if isinstance(error,(MemoryError,TimeoutError)) else 'failed',
            complete_bytes=None,error_type=type(error).__name__,error=str(error)[:4096],traceback=traceback.format_exc()[-12000:])
        if getattr(error,'details',None):row['rejected_geometry']=error.details
    row.update(worker_usage(),elapsed_seconds=time.monotonic()-begun,
        installed_limits=dict(address_space_bytes=list(resource.getrlimit(resource.RLIMIT_AS)),
            cpu_seconds=list(resource.getrlimit(resource.RLIMIT_CPU)),affinity=sorted(os.sched_getaffinity(0)),
            thread_environment={k:os.environ[k] for k in THREADS}))
    dump(folder/'result.json',row)
    return row['status']=='pass'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=Path,required=True)
    raise SystemExit(not phase(p.parse_args().worker))
