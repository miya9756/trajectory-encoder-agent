"""Independent metadata/storage-witness audit of a completed mesh RD extension.

Uses only the standard library. No numerical imports/fits/decodes, source-array
reads, archive payload decompression, or mutations of scientific study evidence.
"""
from pathlib import Path
import argparse
import collections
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
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def read(path):
    p=Path(path);assert p.is_file() and not p.is_symlink() and 0<p.stat().st_size<=64<<20,p
    return json.loads(p.read_text())


def identity(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def timing(value,numbers):
    assert value['samples']==numbers
    assert all(type(n) in (int,float) and math.isfinite(n) and n>=0 for n in numbers)
    assert value['median']==statistics.median(numbers) and value['minimum']==min(numbers) and value['maximum']==max(numbers)


def quality(q,epsilon,digest,observations):
    for key in ('audit_passed','full_coverage','exact_original_timestamps','exact_original_identities'):
        assert q[key] is True,key
    assert q['visible_samples']==observations and q['decoded_sha256']==digest
    assert all(type(q[k]) in (int,float) and math.isfinite(q[k]) and 0<=q[k]<=epsilon for k in ('max_error','rms_error'))


def selector(row,epsilon):
    order=['MDZ','model','ordering','combined'];ledger=row['candidates']
    assert row['metrics']['candidates']==ledger and [c['label'] for c in ledger]==order
    assert row['metrics']['selection_rule']=='Smallest complete passing archive; byte ties retain earlier candidate'
    incumbent=None;choice=None;tie_events=0;status_counts=collections.Counter()
    for c in ledger:
        status_counts[c['status']]+=1
        assert c['status'] in ('pass','dominated','failed')
        if c['status']=='pass':
            assert type(c['complete_bytes']) is int and c['complete_bytes']>0
            m=c['metrics'];assert m['complete_bytes']==c['complete_bytes'] and m['audit_passed'] and m['full_coverage']
            assert 0<=m['max_error']<=epsilon
            if incumbent is not None and c['complete_bytes']==incumbent:tie_events+=1
            if incumbent is None or c['complete_bytes']<incumbent:incumbent=c['complete_bytes'];choice=c['label']
        elif c['status']=='dominated':
            assert c['complete_bytes'] is None and c['audit_passed'] is False
            assert c['audit_status']=='not-source-audited-byte-dominated'
            assert incumbent is not None and c['byte_limit']==c['accepted_incumbent_bytes']==incumbent
            assert c['lower_bound']>=incumbent and c['bound_scope']=='complete-candidate-packet'
        else:assert c['complete_bytes'] is None
        assert c['attempts'] and c['attempts'][-1]['status']==c['status']
    assert row['selected_label']==row['metrics']['selected_label']==choice
    assert row['complete_bytes']==incumbent and row['encode_repetitions'][0]['selected_label']==choice
    return choice,status_counts,tie_events


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--repo-root',type=Path,default=Path.cwd())
    a.add_argument('--study',type=Path,required=True)
    a.add_argument('--corpus',choices=('cloth','dt4d'),required=True)
    a.add_argument('--parity',type=Path,required=True)
    a.add_argument('--runtime-parity',type=Path,required=True)
    a.add_argument('--output',type=Path)
    args=a.parse_args();os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS,(384<<20,384<<20));resource.setrlimit(resource.RLIMIT_CPU,(60,60))
    began=time.monotonic();study=args.study.resolve(strict=True);r=read(study/'report.json');p=r['protocol'];corpus=args.corpus
    watched={str(study/n):sha(study/n) for n in ('report.json','protocol.json','measured-source.zip')}
    assert r['status']=='complete' and r['source_unchanged'] and r['evidence_unchanged'] and r['all_cases_passed']
    assert r['protocol_sha256']==identity(p) and read(study/'protocol.json')==p
    assert r['expected_cases']==r['finished_cases']==len(r['rows'])==p['expected_cases']==144
    assert r['failed_cases']==r['failed_compact_cases']==0
    assert p['corpus']==corpus and p['compact_transport'] is False and p['compact_scope'] is None
    assert p['repeats']==1 and p['decode_repeats']==3 and p['ratios']==[.0002,.00075]
    assert p['historical_mesh_anchors']==[.0001,.0005,.001]
    parity=read(args.parity);runtime=read(args.runtime_parity)
    assert parity['status']==runtime['status']=='pass' and runtime['recorded_runtime_fields_equal']
    assert p['source_parity_receipt_sha256']==sha(args.parity) and p['runtime_parity_receipt_sha256']==sha(args.runtime_parity)
    assert p['hardware']==runtime['current']==runtime['legacy'][corpus] and len(p['hardware']['affinity'])==1
    assert all(v=='1' for k,v in p['hardware']['thread_environment'].items() if k!='NUMBA_THREADING_LAYER')
    bundle=args.repo_root/'docs/benchmarks/matched-three-dataset/evidence/source-metadata.zip'
    assert sha(bundle)==parity['legacy_bundle']['sha256']==runtime['legacy_bundle_sha256']
    with zipfile.ZipFile(bundle) as z:
        old_bytes=z.read(corpus+'/report.json');old=json.loads(old_bytes);oldp=old['protocol']
        assert p['reference_report_sha256']==hashlib.sha256(old_bytes).hexdigest()
        assert p['reference_protocol_sha256']==old['protocol_sha256']
        assert p['methods']==oldp['methods'] and p['authors']==oldp['authors'] and p['samples']==oldp['samples']
        assert oldp['hardware']==p['hardware']
        old_sources=json.loads(z.read(corpus+'/protocol.json'))['source_sha256']
    assert len(p['methods'])==12 and len(p['samples'])==6
    expected_limits=dict(oldp['limits'],study_wall_seconds=1500)
    assert p['limits']==expected_limits and 0<r['elapsed_seconds']<1500
    assert p['evidence_sha256'][parity['methods_config']['path']]==parity['methods_config']['sha256']
    for name,h in parity['calibration_evidence_sha256'].items():assert p['evidence_sha256'][name]==h
    for a in p['authors'].values():
        for name,h in a['decoder_files_sha256'].items():
            assert p['evidence_sha256'][name]==parity['verified_input_dependency_sha256'][name]==h
    samples={s['id']:s for s in p['samples']}
    assert len(samples)==6 and all(s['split']=='evaluation' and s['all_vertices_and_frames_retained'] for s in samples.values())
    for s in samples.values():
        for name,v in s['prepared_files'].items():
            path=str(Path(s['positions_path']).parent/name)
            assert p['evidence_sha256'][path]==parity['verified_input_dependency_sha256'][path]==v['sha256']
    sources=(study/'measured-source.zip').read_bytes()
    assert hashlib.sha256(sources).hexdigest()==p['measured_source_zip_sha256']
    with zipfile.ZipFile(io.BytesIO(sources)) as z:
        assert len(z.namelist())==len(set(z.namelist()))==len(p['source_sha256']) and set(z.namelist())==set(p['source_sha256'])
        assert sum(i.file_size for i in z.infolist())<=8<<20
        for name,h in p['source_sha256'].items():assert hashlib.sha256(z.read(name)).hexdigest()==h,name
    participating=parity['source_parity']['explicit_participating_modules_byte_equal']
    for name in participating:assert p['source_sha256'][name]==parity['source_parity']['current_hashes'][name]==old_sources[name],name
    expected={(sid,e,m) for sid in samples for e in (.0002,.00075) for m in p['methods']}
    actual={(x['sample_id'],x['epsilon_ratio'],x['method']) for x in r['rows']}
    assert actual==expected and len(actual)==144
    plan=[(x['sample_id'],x['epsilon_ratio'],x['method']) for x in p['planned_cases']]
    assert set(plan)==expected and len(plan)==144
    # Protocol JSON keys are sorted; reconstruct the frozen definition order,
    # not incidental dictionary order after deserialization.
    names=['mdz','hrtc','pfpl','sperr','mixpiece','native-auto','native-bitplanes',
           'mdz-lattice','mdz-morton','mdz-combined','sperr-lattice','selector-four']
    assert set(names)==set(p['methods'])
    ordered=[]
    for i,s in enumerate(p['samples']):
        for j,e in enumerate((.0002,.00075)):
            rotation=((i//2)*4+j)%len(names);order=names[rotation:]+names[:rotation]
            if i%2:order.reverse()
            ordered.extend((s['id'],e,m) for m in order)
    assert plan==ordered and [(x['sample_id'],x['epsilon_ratio'],x['method']) for x in r['rows']]==plan
    for e in (.0002,.00075):
        orders=[[m for sid,ratio,m in plan if sid==s['id'] and ratio==e] for s in p['samples']]
        for m in names:assert sum(order.index(m) for order in orders)==33
    expected_evidence=dict(p['evidence_sha256']);expected_evidence.update({str(study/n):watched[str(study/n)] for n in ('protocol.json','measured-source.zip')})
    archives={};processes={};selection=collections.Counter();bybound={str(e):collections.Counter() for e in (.0002,.00075)}
    ledger_status=collections.Counter();tie_events=0;max_rss=max_cpu=max_wall=0.
    for row in r['rows']:
        sample=samples[row['sample_id']];e=row['epsilon'];method=row['method'];digest=row['encode_decoded_sha256'];observations=math.prod(sample['shape'][:2])
        assert row['status']=='pass' and e==row['epsilon_ratio']*sample['initial_bbox_diagonal']
        assert row['source_loaded_after_all_decode_timers'] is True and row['decoded_sha256']==digest==row['warmup_decoded_sha256']
        assert len(row['encode_repetitions'])==1
        rep=row['encode_repetitions'][0]
        assert rep['complete_bytes']==row['complete_bytes'] and rep['archive_sha256']==row['archive_sha256']
        timing(row['encode_seconds'],[rep['verified_encode_seconds']]);quality(rep['audit'],e,digest,observations)
        assert len(row['decode_repetitions'])==3 and all(q['decoded_sha256']==digest for q in row['decode_repetitions'])
        timing(row['decode_seconds'],[q['decode_seconds'] for q in row['decode_repetitions']]);quality(row['independent_audit'],e,digest,observations)
        m=row['metrics'];assert m['complete_bytes']==row['complete_bytes'] and m['full_coverage'] and m['audit_passed']
        assert m['source_shape']==sample['shape'] and m['source_dtype']=='<f4' and m['visible_samples']==observations
        assert 0<=m['max_error']<=e
        if method=='selector-four':
            label,statuses,ties=selector(row,e);selection[label]+=1;bybound[str(row['epsilon_ratio'])][label]+=1;ledger_status.update(statuses);tie_events+=ties
        for phase in ('encode','decode'):
            proc=row[phase+'_process'];assert proc['status']=='pass' and proc['process_returncode']==0 and not proc.get('supervisor_timeout',False)
            for key in ('cpu_seconds','elapsed_seconds','process_wall_seconds','max_individual_process_rss_mib'):
                assert type(proc[key]) in (int,float) and math.isfinite(proc[key]) and proc[key]>=0,(phase,key)
            assert proc['cpu_seconds']<=90 and proc['elapsed_seconds']<=90 and proc['process_wall_seconds']<=90 and proc['max_individual_process_rss_mib']<=768
            max_rss=max(max_rss,proc['max_individual_process_rss_mib']);max_cpu=max(max_cpu,proc['cpu_seconds']);max_wall=max(max_wall,proc['process_wall_seconds'])
            tid=proc['trial_id'];assert tid not in processes;folder=study/'trials'/tid
            q=read(folder/'request.json');res=read(folder/'row.json')
            assert q['corpus']==corpus and q['phase']==phase and q['method']==method and q['epsilon']==e and q['epsilon_ratio']==row['epsilon_ratio']
            assert q['sample']==sample and q['authors']==p['authors'] and q['definition']==p['methods'][method]
            assert q['source_sha256']==p['source_sha256'] and q['evidence_sha256']==expected_evidence
            assert res['status']=='pass' and res['process_returncode']==0 and res['source_unchanged'] and res['evidence_unchanged']
            assert res['trial_result']['contract_id']=='mesh-full-euclidean-v1' and res['trial_result']['status']=='pass'
            for key in ('cpu_seconds','max_individual_process_rss_mib','process_wall_seconds'):assert res[key]==proc[key]
            processes[tid]=dict(phase=phase,method=method,sample_id=sample['id'],epsilon_ratio=row['epsilon_ratio'],cpu_seconds=proc['cpu_seconds'],rss_mib=proc['max_individual_process_rss_mib'],wall_seconds=proc['process_wall_seconds'])
            if phase=='encode':
                w=res['warmup_report'];assert w['process_returncode']==0 and w['observed']['status']=='pass' and w['observed']['numba_threads']==1
        path=Path(row['archive_path']);assert path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=64<<20
        assert path.stat().st_size==row['complete_bytes'] and sha(path)==row['archive_sha256']
        assert str(path) not in archives
        archives[str(path)]=dict(method=method,sample_id=sample['id'],epsilon_ratio=row['epsilon_ratio'],bytes=row['complete_bytes'],sha256=row['archive_sha256'],decoded_sha256=digest)
    assert len(archives)==144 and len(processes)==288 and sum(selection.values())==12
    assert len(list((study/'trials').glob('*/row.json')))==288
    disk=sum(f.stat().st_size for f in study.rglob('*') if f.is_file())
    assert disk+p['limits']['trial_disk_reserve_bytes']<=p['limits']['study_disk_cap_bytes']
    for path,h in watched.items():assert sha(path)==h,path
    result=dict(schema=1,status='pass',scope='Independent metadata/storage witness audit of completed mesh RD extension',corpus=corpus,
        cases=144,worker_phases=288,verified_packet_hashes=144,source_free_decode_calls=576,timed_source_free_decode_calls=432,
        full_original_shape_clock_and_topology_audit_receipts=288,source_snapshot_entries_verified=len(p['source_sha256']),
        participating_mesh_modules_equal_to_anchors=len(participating),methods_authors_data_and_runtime_match_anchors=True,
        selector_votes=dict(selection),selector_votes_by_bound={k:dict(v) for k,v in bybound.items()},selector_ledger_status_counts=dict(ledger_status),stable_tie_events=tie_events,
        method_order_plan_exact_and_counterbalanced=True,study_elapsed_seconds=r['elapsed_seconds'],study_disk_bytes=disk,reserved_disk_bytes=p['limits']['trial_disk_reserve_bytes'],
        max_individual_process_rss_mib=max_rss,max_phase_cpu_seconds=max_cpu,max_phase_wall_seconds=max_wall,
        numerical_imports=False,numerical_fits=False,decodes_run=False,archive_payload_decompression=False,source_arrays_loaded=False,source_array_bytes_read=False,
        input_hashes=watched,parity_receipt_sha256=sha(args.parity),runtime_receipt_sha256=sha(args.runtime_parity),archives=archives,processes=processes,
        resource_scope='Normal supervised worker CPU/wall/RSS receipts and frozen author runtime bindings; no fabricated separate per-child receipt',review_elapsed_seconds=time.monotonic()-began)
    output=args.output or Path(__file__).with_name(corpus+'-complete-review.json');output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:result[k] for k in ('status','corpus','cases','worker_phases','verified_packet_hashes','selector_votes','study_disk_bytes','max_individual_process_rss_mib','review_elapsed_seconds')},indent=2))


if __name__=='__main__':main()
