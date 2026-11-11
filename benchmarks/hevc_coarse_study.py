"""Fixed GPU-free shipped-selector extension at eight coarser error ceilings.

This is curve context for the separate native8 experiment, not a new selector
or a search for favorable tolerances. No numerical implementations load here.
"""
from __future__ import annotations
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import zipfile

from benchmarks.hevc_native8_study import (sha,load,dump,pin,verify_files,disk_bytes,environment,THREADS)

ROOT=Path(__file__).resolve().parents[1]
RATIOS=(.002,.005,.01,.02,.05,.1,.2,.5)
MESH_OPTIONS=dict(model_profile='lattice',ordering_profile='morton',combined_profile='morton-lattice',model_storage='auto-bitplanes')
MESH_ENCODER_WALL_SECONDS=88.
SOURCEFREE_DECODE_WALL_SECONDS=86.
PINS=dict(mdz='2921d87f40e95c4c9e7dea43b03e1173723eff5bf48a6fa695f680a17707cfb3',
          hrtc='53c9fda9902b196233a9c8f5ff38a6ead6e8f28238057e799ba88f5ec148cbee')
LIMITS=dict(one_cpu=True,parent_soft_address_space_bytes=256<<20,parent_hard_address_space_bytes=2<<30,
    worker_soft_address_space_bytes=2<<30,worker_hard_address_space_bytes=2<<30,
    author_child_address_space_bytes=768<<20,max_work_bytes=256<<20,
    trial_cpu_upper_bound_seconds=180,trial_wall_seconds=180,case_wall_seconds=180,
    study_wall_seconds=3600,study_disk_cap_bytes=2<<30,transient_disk_reserve_bytes=128<<20)


def prepare_cases(old):
    fields={}
    for c in old['cases']:
        key=c['dataset'],c['sample_id']
        if key not in fields:fields[key]=c
        elif c['input_files']!=fields[key]['input_files']:raise ValueError('Prior settings disagree on original source')
    if {d:sum(k[0]==d for k in fields) for d in ('growfields','cloth','dt4d')}!=dict(growfields=1,cloth=6,dt4d=6):
        raise ValueError('Expected original1/6/6 fields')
    cases=[]
    for ratio in RATIOS:
        for field in fields.values():
            c=copy.deepcopy(field)
            for name in ('bit_depth','crf','lossless','sample_layout','archive_kind'):c.pop(name,None)
            c.update(case_id='coarse-'+repr(ratio)+'-'+field['dataset']+'-'+field['sample_id'],
                variant_id='shipped-selector-'+repr(ratio),epsilon_ratio=ratio,
                original_max_error_ceiling=field['epsilon'],epsilon=ratio*field['initial_bbox_diagonal'],
                selector='observed-balanced' if field['dataset']=='growfields' else 'selector-four',
                candidate='shipped-observed-balanced' if field['dataset']=='growfields' else 'shipped-selector-four',
                phase_kind='standalone-selector',
                ordering=None,objective='plain',acceptance_scope='Every original observed position under this explicit normalized maximum-error ceiling')
            cases.append(c)
    validate_cases(cases);return cases


def validate_cases(cases):
    if len(cases)!=104 or len({c['case_id'] for c in cases})!=104:raise ValueError('Expected104 unique fixed cases')
    for ratio in RATIOS:
        rows=[r for r in cases if r['epsilon_ratio']==ratio]
        if {d:sum(r['dataset']==d for r in rows) for d in ('growfields','cloth','dt4d')}!=dict(growfields=1,cloth=6,dt4d=6):
            raise ValueError('Each ceiling must retain thirteen original fields')
        for r in rows:
            expected='observed-balanced' if r['dataset']=='growfields' else 'selector-four'
            if r['epsilon']!=ratio*r['initial_bbox_diagonal'] or r['selector']!=expected or r['objective']!='plain':
                raise ValueError('Fixed selector/ceiling policy differs')


def verify_binding(protocol,out,case=None,*,protocol_sha256):
    if sha(out/'protocol.json')!=protocol_sha256:raise ValueError('Initially pinned protocol changed')
    for name,key in [('manifest.json','manifest_sha256'),('measured-source.zip','source_zip_sha256')]:
        if sha(out/name)!=protocol[key]:raise ValueError('Frozen metadata/source snapshot changed')
    for name,digest in protocol['source_sha256'].items():
        if sha(out/'runtime'/name)!=digest or sha(Path(protocol['original_product'])/name)!=digest:
            raise ValueError('Original or frozen runtime changed: '+name)
    verify_files(case['input_files'].values() if case else protocol['input_files'])
    verify_files([protocol['old_manifest'],protocol['old_protocol'],protocol['environment']['executable'],
                  *protocol['binaries'].values()])
    verify_files([r['metadata'] for r in protocol['environment']['distributions'].values()])


def prepare(args):
    out=args.output.resolve()
    if out.exists():raise FileExistsError('Fresh output required')
    if out==ROOT or out.is_relative_to(ROOT) or ROOT.is_relative_to(out):raise ValueError('Output must be disjoint from source tree')
    old_manifest=pin(args.old_manifest);old_protocol=pin(args.old_protocol or args.old_manifest.parent/'protocol.json')
    if out.is_relative_to(Path(old_manifest['path']).parent) or out.is_relative_to(Path(old_protocol['path']).parent):
        raise ValueError('Output cannot be inside preserved evidence')
    old=load(old_manifest['path']);prior=load(old_protocol['path'])
    if prior['manifest_sha256']!=old_manifest['sha256'] or prior['manifest']!=old:raise ValueError('Prior identity binding differs')
    cases=prepare_cases(old);inputs={v['path']:v for c in cases for v in c['input_files'].values()}
    verify_files(inputs.values())
    if any(out.is_relative_to(Path(r['path']).resolve().parent) or Path(r['path']).resolve().is_relative_to(out) for r in inputs.values()):
        raise ValueError('Output must be separate from every source field')
    binaries={name:pin(getattr(args,name)) for name in ('mdz','hrtc')}
    for name,p in binaries.items():
        if p['sha256']!=PINS[name] or not os.access(p['path'],os.X_OK):raise ValueError('Trusted authored binary differs: '+name)
    paths=[p for name in ('trajectory_common','trajectory_codec','trajectory_agent') for p in (ROOT/name).rglob('*.py')]
    paths += [ROOT/'benchmarks'/name for name in ('__init__.py','hevc_native8_study.py','hevc_native8_worker.py','hevc_coarse_study.py','hevc_coarse_worker.py')]
    paths += [p for p in (ROOT/'LICENSES').rglob('*') if p.is_file()]
    if not 3<=len(paths)<=180 or sum(p.stat().st_size for p in paths)>16<<20:raise MemoryError('Source snapshot extent exceeds cap')
    out.mkdir(parents=True);sources={}
    for p in sorted(paths):
        name=p.relative_to(ROOT).as_posix();target=out/'runtime'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,target);sources[name]=sha(target);target.chmod(0o444)
    manifest=dict(schema=1,cases=cases,ratios=RATIOS,expected_fields_per_dataset=dict(growfields=1,cloth=6,dt4d=6),
        mesh_options=MESH_OPTIONS,grow_profile='balanced',objective='plain',purpose='Fixed coarser shipped-selector RD context',
        design_timing='Eight ceilings fixed after previewing native8 distortion range, before observing any coarse-selector outcomes',
        range_context_reason='Previewed GrowFields native8 CRF32 RMS reached9.14 percentD0; extend through0.5D0 maximum-error ceiling to measure high-loss comparison context')
    dump(out/'manifest.json',manifest)
    with zipfile.ZipFile(out/'measured-source.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for name in sources:z.write(out/'runtime'/name,name)
        z.write(out/'manifest.json','manifest.json')
    protocol=dict(schema=1,measurement_root=str(out),original_product=str(ROOT),limits=LIMITS,
        old_manifest=old_manifest,old_protocol=old_protocol,input_files=list(inputs.values()),binaries=binaries,
        source_sha256=sources,source_zip_sha256=sha(out/'measured-source.zip'),manifest_sha256=sha(out/'manifest.json'),
        environment=environment(),expected_cases=104,encode_repetitions=1,decode_repetitions=1,warmups=0,
        no_retries=True,gpu_calls=0,numerical_threads=1,parallel_cases=1,
        numba_cache_scope='Result-owned cache/numba, charged to study disk; no explicit warmup, first compilation inside E, later process cache reuse recorded',
        topology_dtype_framing=dict(kind='mdz-mesh-dtype-envelope-v1',
            purpose='Preserve exact original source face dtype around the unchanged shipped uint32-topology packet',
            uint32_source='Inner packet returned unchanged',
            accounting='Envelope bytes and formation/common decoding time fully charged; this is contract framing, not a numerical codec change'),
        mesh_encoder_wall_seconds=MESH_ENCODER_WALL_SECONDS,sourcefree_decode_wall_seconds=SOURCEFREE_DECODE_WALL_SECONDS,
        context='New normalized maximum-error ceilings; original data, shipped profiles and full coverage unchanged. Timings are a separate cold process cohort.')
    dump(out/'protocol.json',protocol);return protocol


def execute_phase(out,protocol,case,index,phase,deadline,encode=None,*,protocol_sha256):
    from trajectory_common.experiment_runtime import execute_worker,supervise_result
    verify_binding(protocol,out,case,protocol_sha256=protocol_sha256)
    folder=out/'trials'/f'{index:03d}-{case["case_id"]}-{phase}';folder.mkdir(parents=True);scratch=folder/'scratch';scratch.mkdir()
    allowance=min(180.,max(.001,deadline-time.monotonic()))
    request=dict(schema=1,case=case,phase=phase,trial_dir=str(folder),measurement_root=str(out),
        protocol_sha256=protocol_sha256,limits=LIMITS,phase_wall_seconds=allowance)
    if encode:request.update(archive_path=encode['archive_path'],archive_sha256=encode['archive_sha256'],encode_decoded_sha256=encode['decoded_sha256'])
    dump(folder/'request.json',request)
    def monitor():
        if time.monotonic()>=deadline:raise TimeoutError('Shared case/study deadline')
        if disk_bytes(out)+LIMITS['transient_disk_reserve_bytes']>LIMITS['study_disk_cap_bytes']:
            raise MemoryError('Study disk cap including transient reserve')
    monitor()
    execution=execute_worker(folder,root=out/'runtime',worker_module='benchmarks.hevc_coarse_worker',wall_seconds=allowance,scratch=scratch,monitor=monitor)
    monitor();has=(folder/'result.json').is_file()
    row=load(folder/'result.json') if has else dict(status='failed',complete_bytes=None,error='No worker result')
    row=supervise_result(row,returncode=execution['returncode'],timed_out=execution['timed_out'],has_result=has)
    row.update(result_path=str(folder/'result.json'),result_sha256=sha(folder/'result.json') if has else None,
        process_returncode=execution['returncode'],supervisor_timeout=execution['timed_out'])
    if row['status']=='pass' and phase=='encode':
        path=folder/'archive.trc'
        if not path.is_file() or path.stat().st_size!=row['complete_bytes'] or sha(path)!=row['archive_sha256']:
            row.update(status='failed',complete_bytes=None,error='Accepted packet changed')
        else:row['archive_path']=str(path)
    compact={k:v for k,v in row.items() if k not in ('metrics','traceback','imported_sources')}
    dump(folder/'row.json',compact);return compact


def combine(case,encode=None,decode=None):
    passed=bool(encode and decode and encode['status']==decode['status']=='pass')
    if passed and encode['decoded_sha256']!=decode['decoded_sha256']:raise ValueError('Cold decoder differs from encoder witness')
    q=decode['independent_audit'] if passed else {};n=case['visibility']['visible_samples'];d0=case['initial_bbox_diagonal']
    return dict(case_id=case['case_id'],field_id=case['field_id'],dataset=case['dataset'],sample_id=case['sample_id'],
        selector=case['selector'],method='selector-balanced' if case['dataset']=='growfields' else 'selector-four',
        shipped=True,transport='plain',epsilon=case['epsilon'],epsilon_ratio=case['epsilon_ratio'],
        reference_epsilon=case['epsilon'],reference_pass=q['max_error']<=case['epsilon'] if passed else None,
        old_cap_epsilon=case['original_max_error_ceiling'],old_cap_pass=q.get('old_cap_pass') if passed else None,
        visible_samples=n,initial_bbox_diagonal=d0,
        status='pass' if passed else encode.get('status','incomplete') if encode and encode['status']!='pass' else decode.get('status','incomplete') if decode else 'incomplete',
        complete_bytes=encode['complete_bytes'] if passed else None,archive_sha256=encode.get('archive_sha256') if passed else None,
        archive_path=encode.get('archive_path') if passed else None,decoded_sha256=decode.get('decoded_sha256') if passed else None,
        rms_error=q.get('rms_error'),max_error=q.get('max_error'),normalized_mse=(q['rms_error']/d0)**2 if passed else None,
        rms_percent_D0=100*q['rms_error']/d0 if passed else None,bits_per_observed_position=8*encode['complete_bytes']/n if passed else None,
        verified_encode_seconds=encode.get('verified_encode_seconds') if passed else None,
        sourcefree_decode_seconds=decode.get('decode_seconds') if passed else None,independent_audit=q if passed else None,encode=encode,decode=decode)


def run(args):
    from trajectory_common.experiment_runtime import install_limits
    install_limits(False,limits=LIMITS,parent_cpu_seconds=180)
    for name in THREADS:os.environ[name]='1'
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    lock=open('/tmp/trajectory-baseline-one-build.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=prepare(args);out=args.output.resolve();digest=sha(out/'protocol.json');manifest=load(out/'manifest.json')
    os.environ['NUMBA_CACHE_DIR']=str(out/'cache/numba')
    started=time.monotonic();deadline=started+LIMITS['study_wall_seconds'];rows=[]
    summary=dict(schema=1,status='running',expected_cases=104,protocol_sha256=digest,ratios=RATIOS,rows=rows,
        expected_fields_per_dataset=manifest['expected_fields_per_dataset'],all_cases_passed=False,no_retries=True,gpu_calls=0)
    def checkpoint():
        phases=[p for row in rows for p in (row['encode'],row['decode']) if p]
        rss=[p['max_individual_process_rss_mib'] for p in phases if p.get('max_individual_process_rss_mib') is not None]
        summary.update(recorded_cases=len(rows),passed_cases=sum(r['status']=='pass' for r in rows),elapsed_seconds=time.monotonic()-started,
            disk_bytes=disk_bytes(out),maximum_measured_individual_rss_mib=max(rss,default=None))
        dump(out/'summary.json',summary)
    checkpoint()
    try:
        for index,case in enumerate(manifest['cases']):
            if time.monotonic()>=deadline:raise TimeoutError('Whole study deadline')
            if disk_bytes(out)+LIMITS['transient_disk_reserve_bytes']>LIMITS['study_disk_cap_bytes']:raise MemoryError('Disk admission cap')
            verify_binding(protocol,out,case,protocol_sha256=digest);case_deadline=min(deadline,time.monotonic()+180.)
            encode=execute_phase(out,protocol,case,index,'encode',case_deadline,protocol_sha256=digest);decode=None
            if encode['status']=='pass' and time.monotonic()<case_deadline:
                decode=execute_phase(out,protocol,case,index,'decode',case_deadline,encode,protocol_sha256=digest)
            rows.append(combine(case,encode,decode));checkpoint()
            dump(out/'progress.json',dict(status='running',completed_cases=len(rows),expected_cases=104,passed_cases=summary['passed_cases'],
                elapsed_seconds=summary['elapsed_seconds'],last={k:rows[-1][k] for k in ('case_id','status','complete_bytes','rms_error','max_error')}))
            print(json.dumps(dict(completed_cases=len(rows),expected_cases=104,case_id=case['case_id'],status=rows[-1]['status'])),flush=True)
            if encode.get('error')=='No worker result':raise ValueError('Worker infrastructure failure')
        verify_binding(protocol,out,protocol_sha256=digest)
        if time.monotonic()>=deadline:raise TimeoutError('Final acceptance deadline')
        if disk_bytes(out)+LIMITS['transient_disk_reserve_bytes']>LIMITS['study_disk_cap_bytes']:raise MemoryError('Final disk cap')
        summary.update(status='complete',source_inputs_binaries_unchanged=True,all_cases_passed=all(r['status']=='pass' for r in rows))
    except BaseException as error:
        summary.update(status='failed',error_type=type(error).__name__,error=str(error),source_inputs_binaries_unchanged=None)
        checkpoint();raise
    checkpoint();dump(out/'progress.json',{k:summary[k] for k in ('status','recorded_cases','passed_cases','elapsed_seconds')})
    return {k:summary[k] for k in ('status','recorded_cases','passed_cases','elapsed_seconds')}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('run','preflight'))
    p.add_argument('--old-manifest',type=Path,required=True);p.add_argument('--old-protocol',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--mdz',type=Path,required=True);p.add_argument('--hrtc',type=Path,required=True)
    args=p.parse_args(argv)
    result=dict(status='pass',cases=len(prepare_cases(load(args.old_manifest))),numerical_imports=False) if args.command=='preflight' else run(args)
    print(json.dumps(result,sort_keys=True))


if __name__=='__main__':main()
