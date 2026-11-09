"""Independent read-only review of all fresh GrowFields RD witnesses.

No NumPy/codec imports, numerical fitting/decoding, archive decompression or
source-array loads. Hash complete archive files and validate preserved receipts.
"""
from pathlib import Path
import argparse
import hashlib
import io
import json
import math
import os
import resource
import statistics
import time
import zipfile


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def identity(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def read(path):
    path=Path(path)
    assert path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=64<<20,path
    return json.loads(path.read_text())


def timing(value, numbers):
    assert value['samples']==numbers
    assert all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in numbers)
    assert value['median']==statistics.median(numbers) and value['minimum']==min(numbers) and value['maximum']==max(numbers)


def quality(q,epsilon,digest):
    for key in ('audit_passed','full_coverage','exact_original_timestamps','exact_original_identities','exact_original_visibility','exact_original_organ_labels','hidden_samples_are_nan'):
        assert q[key] is True,key
    assert q['source_dtype']=='float32' and q['visible_samples']==236045
    assert q['decoded_sha256']==digest
    assert all(type(q[k]) in (int,float) and math.isfinite(q[k]) and 0<=q[k]<=epsilon for k in ('max_error','rms_error','p99_error'))


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--repo-root',type=Path,default=Path.cwd())
    a.add_argument('--study',type=Path,required=True)
    a.add_argument('--parity',type=Path,required=True)
    a.add_argument('--runtime-parity',type=Path,required=True)
    a.add_argument('--output',type=Path,default=Path(__file__).with_name('growfields-complete-review.json'))
    args=a.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS,(384<<20,384<<20));resource.setrlimit(resource.RLIMIT_CPU,(30,30))
    began=time.monotonic();study=args.study.resolve(strict=True);report_path=study/'report.json';r=read(report_path);p=r['protocol']
    watched={str(study/n):sha(study/n) for n in ('report.json','protocol.json','measured-source.zip')}
    assert r['status']=='complete' and r['source_unchanged'] and r['evidence_unchanged'] and r['all_cases_passed']
    assert r['protocol_sha256']==identity(p) and read(study/'protocol.json')==p
    assert r['expected_cases']==r['finished_cases']==len(r['rows'])==65
    assert r['failed_cases']==r['failed_compact_cases']==0
    assert p['corpus']=='growfields' and p['compact_transport'] is True and p['repeats']==1 and p['decode_repeats']==3
    assert p['absolute_epsilons']==[.125,.25,.5,1.,2.]
    assert p['expected_cases']==65
    parity=read(args.parity);runtime=read(args.runtime_parity)
    assert parity['status']==runtime['status']=='pass' and runtime['recorded_runtime_fields_equal']
    assert p['source_parity_receipt_sha256']==sha(args.parity) and p['runtime_parity_receipt_sha256']==sha(args.runtime_parity)
    assert p['hardware']==runtime['current'] and len(p['hardware']['affinity'])==1
    assert all(v=='1' for k,v in p['hardware']['thread_environment'].items() if k!='NUMBA_THREADING_LAYER')
    bundle=args.repo_root/'docs/benchmarks/matched-three-dataset/evidence/source-metadata.zip'
    assert sha(bundle)==parity['legacy_bundle']['sha256']==runtime['legacy_bundle_sha256']
    z=zipfile.ZipFile(bundle);old=json.loads(z.read('growfields/report.json'));oldp=old['protocol']
    assert p['methods']==oldp['methods'] and p['authors']==oldp['authors'] and p['samples']==oldp['samples']
    assert p['reference_report_sha256']==hashlib.sha256(z.read('growfields/report.json')).hexdigest()
    assert p['reference_protocol_sha256']==old['protocol_sha256']
    assert len(p['methods'])==13 and len(p['samples'])==1
    sample=p['samples'][0]
    assert sample['shape']==[2981,97,3] and sample['visible_positions']==236045 and sample['total_positions']==289157
    assert sample['initial_bbox_diagonal']==101.59707538909203
    for item in sample['source_files'].values():
        # Bind to already-streamed preflight hashes; do not open source arrays.
        assert parity['verified_input_dependency_sha256'][item['path']]==item['sha256']
        assert p['evidence_sha256'][item['path']]==item['sha256']
    sources=(study/'measured-source.zip').read_bytes()
    assert hashlib.sha256(sources).hexdigest()==p['measured_source_zip_sha256']
    with zipfile.ZipFile(io.BytesIO(sources)) as snap:
        assert len(snap.namelist())==len(set(snap.namelist()))==len(p['source_sha256'])
        assert set(snap.namelist())==set(p['source_sha256'])
        assert sum(i.file_size for i in snap.infolist())<=8<<20
        for name,h in p['source_sha256'].items():assert hashlib.sha256(snap.read(name)).hexdigest()==h,name
    limits=p['limits'];expected_limits=dict(one_cpu=True,max_work_bytes=256<<20,parent_soft_address_space_bytes=384<<20,
        worker_soft_address_space_bytes=768<<20,worker_hard_address_space_bytes=768<<20,author_child_address_space_bytes=768<<20,
        trial_cpu_upper_bound_seconds=90,trial_wall_seconds=90,study_wall_seconds=900,study_disk_cap_bytes=1<<30,trial_disk_reserve_bytes=272<<20,
        concurrent_effective_address_space_bytes=(384+768+768)<<20)
    assert limits==expected_limits,(limits,expected_limits)
    assert 0<r['elapsed_seconds']<900
    methods=set(p['methods']);eps=(.125,.25,.5,1.,2.)
    expected={(sample['id'],e,m) for e in eps for m in methods}
    actual={(row['sample_id'],row['epsilon'],row['method']) for row in r['rows']}
    assert actual==expected and len(actual)==len(r['rows'])
    planned={(row['sample_id'],row['epsilon_ratio']*sample['initial_bbox_diagonal'],row['method']) for row in p['planned_cases']}
    assert planned==expected and len(p['planned_cases'])==65
    expected_evidence=dict(p['evidence_sha256']);expected_evidence.update({str(study/n):watched[str(study/n)] for n in ('protocol.json','measured-source.zip')})
    archives={};processes={};calls=timed=authors=commands=0;max_rss=0.;max_cpu=max_wall=0.
    for row in r['rows']:
        e=row['epsilon'];m=row['method'];digest=row['encode_decoded_sha256']
        assert row['status']=='pass' and row['epsilon_ratio']*sample['initial_bbox_diagonal']==e
        assert row['source_loaded_after_all_decode_timers'] is True and row['decoded_sha256']==digest==row['warmup_decoded_sha256']
        assert len(row['encode_repetitions'])==1
        rep=row['encode_repetitions'][0]
        assert rep['complete_bytes']==row['complete_bytes'] and rep['archive_sha256']==row['archive_sha256']
        timing(row['encode_seconds'],[rep['verified_encode_seconds']]);quality(rep['audit'],e,digest)
        for phase in ('encode','decode'):
            proc=row[phase+'_process'];assert proc['status']=='pass' and proc['process_returncode']==0 and not proc.get('supervisor_timeout',False)
            for k in ('cpu_seconds','elapsed_seconds','process_wall_seconds','max_individual_process_rss_mib'):
                assert type(proc[k]) in (int,float) and math.isfinite(proc[k]) and proc[k]>=0,(phase,k,proc[k])
            assert proc['cpu_seconds']<=90 and proc['process_wall_seconds']<=90 and proc['max_individual_process_rss_mib']<=768
            max_rss=max(max_rss,proc['max_individual_process_rss_mib']);max_cpu=max(max_cpu,proc['cpu_seconds']);max_wall=max(max_wall,proc['process_wall_seconds'])
            tid=proc['trial_id'];assert tid not in processes;folder=study/'trials'/tid
            q=read(folder/'request.json');res=read(folder/'row.json')
            assert q['corpus']=='growfields' and q['phase']==phase and q['method']==m and q['epsilon']==e
            assert q['sample']==sample and q['authors']==p['authors'] and q['definition']==p['methods'][m]
            assert q['source_sha256']==p['source_sha256'] and q['evidence_sha256']==expected_evidence
            assert res['status']=='pass' and res['process_returncode']==0 and res['source_unchanged'] and res['evidence_unchanged']
            assert res['trial_result']['contract_id']=='points-observed-euclidean-v1' and res['trial_result']['status']=='pass'
            for k in ('cpu_seconds','max_individual_process_rss_mib','process_wall_seconds'):
                assert res[k]==proc[k]
            processes[tid]=dict(phase=phase,method=m,epsilon=e,cpu_seconds=proc['cpu_seconds'],rss_mib=proc['max_individual_process_rss_mib'],wall_seconds=proc['process_wall_seconds'])
            if phase=='encode':
                warm=res['warmup_report'];assert warm['process_returncode']==0 and warm['observed']['status']=='pass' and warm['observed']['numba_threads']==1
        c=row['compact'];assert c['status']=='pass' and c['original_archive_sha256']==row['archive_sha256']
        assert c['exact_inner_bytes'] and c['decoded_bitwise_equal'] and c['matches_encoded_output']
        assert c['decoded_sha256']==digest and c['warmup_decoded_sha256']==digest and c['source_loaded_after_all_decode_timers']
        for mode,entry in (('plain',row),('compact',c)):
            assert len(entry['decode_repetitions'])==3
            assert all(rep['decoded_sha256']==digest for rep in entry['decode_repetitions'])
            timing(entry['decode_seconds'],[rep['decode_seconds'] for rep in entry['decode_repetitions']])
            quality(entry['independent_audit'],e,digest)
            path=Path(entry['archive_path']);assert path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=64<<20
            assert path.stat().st_size==entry['complete_bytes'] and sha(path)==entry['archive_sha256']
            assert str(path) not in archives
            archives[str(path)]=dict(method=m,epsilon=e,transport=mode,bytes=entry['complete_bytes'],sha256=entry['archive_sha256'],decoded_sha256=digest)
            calls+=4;timed+=3
        for k in ('max_error','rms_error','p99_error','visible_samples'):
            assert row['independent_audit'][k]==c['independent_audit'][k]==rep['audit'][k]
        timing(c['wrapper_seconds'],c['encoding']['wrapper_seconds']['samples'])
        assert len(c['wrapper_seconds']['samples'])==1 and c['timing_scope']=='One wrapper-only pack; excluded from verified plain encoding'
        definition=p['methods'][m]
        if definition['module']!='native-observed':
            metric=row['metrics'];authors+=1;commands+=metric['author_command_count']
            assert metric['author_core_unchanged'] and metric['author_child_limits_verified']
            assert metric['profile']==definition['profile'] and metric['author_command_count']>0
            assert metric['source_shape']==sample['shape'] and metric['visible_samples']==236045
            assert metric['full_coverage'] and metric['track_coverage']==metric['sample_coverage']==1.
            limits2=metric['resource_limits'];assert limits2['child_address_space_bytes']==768<<20 and limits2['max_work_bytes']==256<<20
            assert limits2['candidate_cpu_seconds']==90 and limits2['candidate_wall_seconds']==86
    assert len(archives)==130 and len(processes)==130 and calls==520 and timed==390 and authors==25
    assert len(list((study/'trials').glob('*/row.json')))==130
    disk=sum(f.stat().st_size for f in study.rglob('*') if f.is_file())
    assert disk+limits['trial_disk_reserve_bytes']<=limits['study_disk_cap_bytes']
    for path,h in watched.items():assert sha(path)==h,path
    result=dict(schema=1,status='pass',scope='Independent complete fresh GrowFields RD metadata and storage-witness review',
        cases=65,transports=130,verified_packet_hashes=130,worker_phases=130,source_free_decode_calls=520,timed_source_free_decode_calls=390,
        exact_plain_compact_encoded_output_pairs=65,author_encode_case_limit_receipts=25,producer_reported_author_command_count=commands,
        study_elapsed_seconds=r['elapsed_seconds'],study_disk_bytes=disk,reserved_disk_bytes=limits['trial_disk_reserve_bytes'],
        max_individual_process_rss_mib=max_rss,max_phase_cpu_seconds=max_cpu,max_phase_wall_seconds=max_wall,
        numerical_imports=False,numerical_fits=False,decodes_run=False,archive_decompression=False,source_arrays_loaded=False,
        input_hashes=watched,parity_receipt_sha256=sha(args.parity),runtime_receipt_sha256=sha(args.runtime_parity),
        recorded_runtime_fields_equal=True,data_and_profile_bindings_match_legacy=True,source_snapshot_entries_verified=len(p['source_sha256']),
        archive_witnesses=archives,processes=processes,review_elapsed_seconds=time.monotonic()-began)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:result[k] for k in ('status','cases','transports','worker_phases','source_free_decode_calls','max_individual_process_rss_mib','study_disk_bytes','review_elapsed_seconds')},indent=2))


if __name__=='__main__':main()
