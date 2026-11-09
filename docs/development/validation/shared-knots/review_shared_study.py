"""Independent stdlib-only review of the completed 72-case held-out study."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import resource
import signal
import statistics
import struct
import time
import zipfile
import zlib

BASE = Path(__file__).resolve().parents[1]
METHODS = ['independent-greedy','independent-dp','shared-additive','shared-entropy','mdz','selector-four']
RATIOS = [.0001,.0005,.001]
TEMPORAL = set(METHODS[:4])
PREFIX = struct.Struct('<8sII')
SIZES = {'|u1':1,'|i1':1,'<u4':4,'<i4':4,'<u8':8,'<i8':8,'<f4':4,'<f8':8}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def digest(data):return hashlib.sha256(data).hexdigest()

def identity(value):
    return digest(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode())

def read(path,cap=64<<20):
    p=Path(path)
    assert p.is_file() and not p.is_symlink() and 0<p.stat().st_size<=cap,p
    return json.loads(p.read_text())

def number(x):
    assert type(x) in (int,float) and math.isfinite(x) and x>=0,x
    return x

def summary(samples):
    assert samples and all(number(v)==v for v in samples)
    return dict(samples=samples,median=statistics.median(samples),minimum=min(samples),maximum=max(samples))

def packet(blob):
    """Read array descriptors/CRC only; never decompress numerical payloads."""
    assert 16<=len(blob)<=64<<20
    magic,n,crc=PREFIX.unpack_from(blob)
    assert magic==b'TRCODEC1' and 0<n<=1<<20 and 16+n<=len(blob)
    header_bytes=bytes(blob[16:16+n]);h=json.loads(header_bytes);payload=memoryview(blob)[16+n:]
    assert zlib.crc32(payload,zlib.crc32(header_bytes))==crc
    assert h['version']==1 and type(h['raw_bytes']) is int and 0<=h['raw_bytes']<=64<<20
    assert h['compression'] in ('none','zstd') and type(h['metadata']) is dict
    descriptors={};offset=0
    for d in h['arrays']:
        assert d['name'] not in descriptors and d['dtype'] in SIZES
        assert type(d['shape']) is list and all(type(x) is int and x>=0 for x in d['shape'])
        length=math.prod(d['shape'])*SIZES[d['dtype']]
        assert d['offset']==offset and d['bytes']==length and offset+length<=h['raw_bytes']
        descriptors[d['name']]=d;offset+=length
    assert offset==h['raw_bytes']
    if h['compression']=='none':assert len(payload)==h['raw_bytes']
    return h,descriptors,payload

def raw_array(parsed,name):
    h,d,payload=parsed;assert h['compression']=='none'
    item=d[name];return payload[item['offset']:item['offset']+item['bytes']]

def temporal_archive(blob,sample,method,metrics,epsilon):
    mesh=packet(blob);mh,md,_=mesh
    assert mh['compression']=='none' and set(md)=={'topology','trajectories'}
    assert mh['metadata']==dict(schema=1,kind='grouped-temporal-mesh',shape=sample['shape'],
        dtype='<f4',full_coverage=True,topology='lossless-original-vertex-indices')
    topology=packet(raw_array(mesh,'topology'))
    assert topology[0]['metadata']==dict(schema=1,vertices=sample['shape'][0])
    assert set(topology[1])=={'triangles'} and topology[1]['triangles']['shape']==[sample['faces'],3]
    assert topology[1]['triangles']['dtype']=='<u4'
    field_blob=raw_array(mesh,'trajectories');field=packet(field_blob);fh,fd,_=field
    assert fh['compression']=='none' and set(fd)=={'group_bytes','group_offsets'}
    assert fh['metadata']==dict(schema=1,kind='grouped-temporal-field',shape=sample['shape'],
        dtype='<f4',full_coverage=True,row_order='original',group_size=32)
    assert metrics['inner_field_bytes']==len(field_blob) and metrics['field_sha256']==digest(field_blob)
    offsets=[v[0] for v in struct.iter_unpack('<Q',raw_array(field,'group_offsets'))]
    packed=raw_array(field,'group_bytes');n,t,_=sample['shape'];count=(n+31)//32
    assert len(offsets)==count+1 and offsets[0]==0 and offsets[-1]==len(packed)
    assert all(a<b for a,b in zip(offsets,offsets[1:]))
    assert metrics['group_size']==32 and len(metrics['groups'])==count
    groups=[];controls=pieces=boundaries=rank_groups=0
    for index,(a,b,stats) in enumerate(zip(offsets,offsets[1:],metrics['groups'])):
        p=packed[a:b];h,d,_=packet(p);g=min(32,n-index*32);meta=h['metadata']
        assert h['compression']=='zstd' and meta['shape']==[g,t,3] and meta['dtype']=='<f4'
        assert meta['epsilon']==epsilon and meta['schema']==1
        detail=meta['details'];assert detail['q']==epsilon*.5/math.sqrt(3)
        assert detail['shape']==[g,t,3] and detail['v']==1
        assert stats['complete_bytes']==len(p)
        assert d['_times']['dtype']=='<f8' and d['_times']['shape']==[t]
        assert d['_valid']['dtype']=='|u1' and d['_valid']['shape']==[(g*t+7)//8]
        detail_keys={'v','shape','format','q','origin'}
        group=dict(sha256=digest(p),complete_bytes=len(p),origin=detail['origin'],q=detail['q'],
            dtype=meta['dtype'],shape=meta['shape'],control_dtype=d['controls']['dtype'] if 'controls' in d else None)
        if method.startswith('independent'):
            assert meta.get('kind') is None and meta['method']=='dp-mixed'
            assert set(detail)==detail_keys and detail['format']=='polynomial-runs'
            assert stats['pieces']==d['ends']['shape'][0]
            assert stats['control_vectors']==d['controls']['shape'][0]
            controls+=stats['control_vectors'];pieces+=stats['pieces']
        else:
            assert meta['kind']=='shared-temporal-group' and set(detail)==detail_keys
            assert detail['format']=='shared-polynomial-group'
            assert d['ends']['dtype']=='<i4' and len(d['ends']['shape'])==1
            spans=d['ends']['shape'][0]
            assert d['degrees']['dtype']=='|u1' and d['degrees']['shape']==[spans,g]
            assert d['controls']['shape'][1:]==[3] and d['seeds']['shape']==[g,3]
            assert d['controls']['dtype']==d['seeds']['dtype']==stats['integer_dtype']
            assert stats['selected_spans']==spans and stats['selected_additive_bytes']==(4+g)*spans+d['controls']['bytes']
            candidates=stats['candidates'];assert 1<=len(candidates)<=(8 if method=='shared-entropy' else 1)
            assert [c['rank'] for c in candidates]==list(range(len(candidates)))
            assert [(c['additive_bytes'],c['shared_spans']) for c in candidates]==sorted((c['additive_bytes'],c['shared_spans']) for c in candidates)
            selected=min(candidates,key=lambda c:(c['complete_bytes'],c['rank']))
            assert stats['selected_rank']==selected['rank']
            assert selected['complete_bytes']==len(p) and selected['archive_sha256']==digest(p)
            assert stats['selected_packet_sha256']==digest(p)
            assert stats['seed_complete_bytes']==candidates[0]['complete_bytes']
            assert stats['seed_packet_sha256']==candidates[0]['archive_sha256']
            assert len(p)<=stats['seed_complete_bytes']
            assert stats['path_regeneration_track_intervals']==g*sum(c['shared_spans'] for c in candidates)
            assert stats['path_regeneration_fit_error_sample_visits']==8*g*sum(t-1+c['shared_spans'] for c in candidates)
            assert stats['fitted_track_intervals']==stats['admission_track_intervals']+stats['path_regeneration_track_intervals']
            assert stats['conservative_fit_error_sample_visits']==stats['admission_fit_error_sample_visits']+stats['path_regeneration_fit_error_sample_visits']
            assert stats['quantization_step']==detail['q'] and stats['origin']==detail['origin']
            group.update(seed_sha256=stats['seed_packet_sha256'],seed_complete_bytes=stats['seed_complete_bytes'],
                         selected_rank=stats['selected_rank'],spans=spans)
            controls+=g+d['controls']['shape'][0];pieces+=g*spans;boundaries+=spans
            rank_groups+=int(stats['selected_rank']>0)
        groups.append(group)
    if method.startswith('shared'):
        assert metrics['fitted_track_intervals']==sum(g['fitted_track_intervals'] for g in metrics['groups'])<=20_000_000
        assert metrics['conservative_fit_error_sample_visits']==sum(g['conservative_fit_error_sample_visits'] for g in metrics['groups'])<=2_000_000_000
        assert metrics['group_packet_bytes']==sum(g['complete_bytes'] for g in groups)
        assert metrics['additive_group_packet_bytes']==sum(g['seed_complete_bytes'] for g in groups)
        assert metrics['global_entropy_optimality'] is False and metrics['max_work_bytes']==256<<20
        assert metrics['complete_bytes']==len(blob) and len(field_blob)<=metrics['additive_complete_bytes']
    return dict(field_sha256=digest(field_blob),field_bytes=len(field_blob),groups=groups,
        stored_control_vectors=controls,stored_piece_records=pieces,
        shared_boundary_records=boundaries if method.startswith('shared') else None,
        nonzero_rank_groups=rank_groups if method.startswith('shared') else None,
        groups_count=count)

def selector(metrics,complete_bytes):
    candidates=metrics['candidates'];assert [c['label'] for c in candidates]==['MDZ','model','ordering','combined']
    incumbent=None;winner=None
    for c in candidates:
        if c['status']=='pass':
            assert type(c['complete_bytes']) is int and c['complete_bytes']>0
            assert c['metrics']['audit_passed'] is True and c['metrics']['full_coverage'] is True
            if incumbent is None or c['complete_bytes']<incumbent:incumbent=c['complete_bytes'];winner=c['label']
        else:
            assert c.get('complete_bytes') is None
            if c['status']=='dominated':
                assert incumbent is not None and c['lower_bound']>=incumbent
                assert c['audit_passed'] is False and c['bound_scope']=='complete-candidate-packet'
    assert winner==metrics['selected_label'] and complete_bytes==incumbent
    assert metrics['portfolio_wrapper_bytes']==0
    assert number(metrics['portfolio_encode_seconds'])>=0
    return winner

def source_audit(q,sample,epsilon):
    assert q['audit_passed'] is True and q['full_coverage'] is True
    assert q['exact_original_timestamps'] is True and q['exact_original_identities'] is True
    assert q['visible_samples']==sample['shape'][0]*sample['shape'][1]
    assert number(q['max_error'])<=epsilon and number(q['rms_error'])<=q['max_error']
    assert len(q['decoded_sha256'])==64

def process(row,phase):
    assert row['profile']==phase and row['process_returncode']==0 and row['status']=='pass'
    assert row['source_unchanged'] is True and row['evidence_unchanged'] is True
    assert not row.get('supervisor_timeout',False)
    assert number(row['elapsed_seconds'])<=120 and number(row['process_wall_seconds'])<=121
    assert number(row['cpu_seconds'])<=121 and number(row['max_individual_process_rss_mib'])<=768
    trial=row['trial_result'];assert trial['schema']=='trajectory-trial-result-v1'
    assert trial['contract_id']=='mesh-full-euclidean-v1' and trial['status']=='pass'
    assert trial['complete_bytes']==row['complete_bytes'] and trial['coverage']['policy']=='strict'
    if phase=='encode':assert trial['coverage']['full_coverage'] is True
    else:
        # The unchanged neutral projection does not infer coverage from a
        # nested independent_audit; the raw decoder audit is mandatory below.
        assert trial['coverage']['full_coverage'] in (True,None)
        assert row['independent_audit']['full_coverage'] is True
    if phase=='encode':
        warm=row['warmup_report'];assert warm['process_returncode']==0
        assert warm['observed']['status']=='pass' and warm['observed']['numba_threads']==1
        assert number(warm['seconds'])<=60.5
        assert number(warm['observed']['max_individual_process_rss_mib'])<=768

def aggregate(rows,samples,method,ratio,extra):
    selected=[r for r in rows if r['method']==method and r['epsilon_ratio']==ratio]
    assert len(selected)==4 and {r['sample_id'] for r in selected}==set(samples)
    passing=sum(r['status']=='pass' for r in selected);complete=passing==4
    total=sum(s['shape'][0]*s['shape'][1] for s in samples.values())
    point=dict(method=method,epsilon_ratio=ratio,comparison_complete=complete,passing=passing,
        expected_fields=4,visible_samples=total,raw_geometry_bytes=sum(s['raw_geometry_bytes'] for s in samples.values()))
    for key in ('complete_bytes','bits_per_observed_position','rms_percent_D0','rms_error','max_over_epsilon',
                'verified_encode_seconds','isolated_decode_seconds','stored_control_vectors','stored_piece_records',
                'shared_boundary_records','nonzero_rank_groups','groups'):point[key]=None
    if complete:
        size=sum(r['complete_bytes'] for r in selected)
        weighted=[(samples[r['sample_id']]['shape'][0]*samples[r['sample_id']]['shape'][1],
                   r['independent_audit']['rms_error'],samples[r['sample_id']]['initial_bbox_diagonal']) for r in selected]
        point.update(complete_bytes=size,bits_per_observed_position=8*size/total,
            rms_percent_D0=100*math.sqrt(math.fsum(n*(rms/d0)**2 for n,rms,d0 in weighted)/total),
            rms_error=math.sqrt(math.fsum(n*rms*rms for n,rms,d0 in weighted)/total),
            max_over_epsilon=max(r['independent_audit']['max_error']/r['epsilon'] for r in selected),
            verified_encode_seconds=math.fsum(r['encode_seconds']['median'] for r in selected),
            isolated_decode_seconds=math.fsum(r['decode_seconds']['median'] for r in selected))
        if method in TEMPORAL:
            for key in ('stored_control_vectors','stored_piece_records','groups'):
                source='groups_count' if key=='groups' else key
                point[key]=sum(extra[(r['sample_id'],ratio,method)][source] for r in selected)
            if method.startswith('shared'):
                for key in ('shared_boundary_records','nonzero_rank_groups'):
                    point[key]=sum(extra[(r['sample_id'],ratio,method)][key] for r in selected)
    return point

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--study',type=Path,default=BASE/'studies/primary')
    parser.add_argument('--measurement-root',type=Path,default=BASE/'measurement')
    args=parser.parse_args();began=time.monotonic()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS,(384<<20,384<<20));resource.setrlimit(resource.RLIMIT_CPU,(90,90));signal.alarm(120)
    study=args.study.resolve();measurement=args.measurement_root.resolve()
    report=read(study/'report.json');protocol=read(study/'protocol.json');freeze=read(BASE/'validation/measurement-freeze.json')
    assert report['status']=='complete' and report['finished_cases']==report['expected_cases']==72
    assert report['protocol']==protocol and report['protocol_sha256']==identity(protocol)
    assert protocol['expected_cases']==72 and protocol['ratios']==RATIOS and protocol['repeats']==1 and protocol['decode_repeats']==3
    assert protocol['source_sha256']==freeze['source_sha256']
    for name,d in protocol['source_sha256'].items():assert sha(measurement/name)==d,name
    assert sha(study/'measured-source.zip')==protocol['measured_source_zip_sha256']
    with zipfile.ZipFile(study/'measured-source.zip') as archive:
        assert len(archive.namelist())==len(set(archive.namelist())) and set(archive.namelist())==set(protocol['source_sha256'])
        assert sum(i.file_size for i in archive.infolist())<16<<20
        for name,d in protocol['source_sha256'].items():assert digest(archive.read(name))==d,name
    contract=read(BASE/'validation/shared-codec-contract-review.json')
    assert contract['status']=='pass' and not contract['blocking_findings']
    assert contract['reviewed_module_sha256']==protocol['source_sha256']['trajectory_codec/shared_temporal.py']
    baseline=read(BASE/'baseline.json');unchanged=[]
    for name,d in protocol['source_sha256'].items():
        if name in baseline['sha256'] and name not in ('trajectory_agent/archive.py','trajectory_common/capabilities.py'):
            assert d==baseline['sha256'][name],name;unchanged.append(name)
    for path,d in protocol['evidence_sha256'].items():assert sha(path)==d,path
    expected_evidence=dict(protocol['evidence_sha256'])
    expected_evidence.update({str(study/name):sha(study/name) for name in ('protocol.json','measured-source.zip')})
    assert len(protocol['hardware']['affinity'])==1
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT'):
        assert protocol['hardware']['thread_environment'][key]=='1'
    limits=protocol['limits'];assert limits['one_cpu'] is True and limits['max_work_bytes']==256<<20
    assert limits['worker_hard_address_space_bytes']==limits['author_child_address_space_bytes']==768<<20
    assert limits['trial_wall_seconds']==limits['trial_cpu_upper_bound_seconds']==120
    assert limits['study_wall_seconds']==3600 and limits['study_disk_cap_bytes']==2<<30
    assert protocol['authors']['mdz']['author_commit']=='db2eca3ea8ae526ee1328649a1caf1a691b45873'
    for p,d in protocol['authors']['mdz']['decoder_files_sha256'].items():assert sha(p)==d
    assert set(protocol['methods'])==set(METHODS)
    common=dict(group_size=32,max_span=16,quantization_ratio=.5,threads=1,max_work_bytes=256<<20,wall_seconds=88)
    for method in METHODS[:4]:
        definition=protocol['methods'][method];assert definition['module']=='trajectory_codec.shared_temporal'
        expected=dict(common)
        if method.startswith('shared'):expected.update(k_paths=8,max_sample_evaluations=2_000_000_000)
        assert definition['options']==expected
    assert protocol['methods']['mdz']==dict(module='benchmarks.mdz_reference',author='mdz',profile='adp-full')
    assert protocol['methods']['selector-four']==dict(module='benchmarks.mdz_pipeline',author='mdz',profile='four-members',
        options=dict(model_profile='lattice',ordering_profile='morton',combined_profile='morton-lattice',model_storage='auto-bitplanes'))
    samples={s['id']:s for s in protocol['samples']};assert len(samples)==4
    manifest=read(BASE/'prepared/manifest.json');assert protocol['samples']==manifest['samples']
    assert protocol['holdout_manifest_sha256']==sha(BASE/'prepared/manifest.json')
    assert protocol['holdout_receipt_sha256']==sha(BASE/'validation/holdout-audit.json')
    assert protocol['preparation_review_sha256']==sha(BASE/'validation/preparation-review.json')
    assert protocol['round_plan_sha256']==sha(BASE/'round-plan.json') and protocol['premeasurement_budget_sha256']==sha(BASE/'premeasurement-budget.json')
    planned=[]
    for index,sample in enumerate(protocol['samples']):
        for bound,ratio in enumerate(RATIOS):
            rot=(3*(index//2)+bound)%6;order=METHODS[rot:]+METHODS[:rot]
            if index%2:order.reverse()
            planned.extend(dict(sample_id=sample['id'],epsilon_ratio=ratio,method=m) for m in order)
    assert protocol['planned_cases']==planned
    rows=report['rows'];assert len(rows)==72 and len({(r['sample_id'],r['epsilon_ratio'],r['method']) for r in rows})==72
    extra={};failures=[];cases=[];phase_count=packet_count=decode_calls=0;peak=0.;maxwall=0.;winners={}
    for index,(row,plan) in enumerate(zip(rows,planned)):
        assert all(row[k]==v for k,v in plan.items())
        sample=samples[row['sample_id']];epsilon=row['epsilon_ratio']*sample['initial_bbox_diagonal'];assert row['epsilon']==epsilon
        seen=[]
        for ordinal,phase in ((index*2,'encode'),(index*2+1,'decode')):
            folder=study/'trials'/f'{ordinal:03d}-{row["method"]}-{row["sample_id"]}-{row["epsilon_ratio"]:g}-{phase}'
            if not folder.exists():assert phase=='decode' and row['status']!='pass';continue
            q=read(folder/'request.json');actual=read(folder/'row.json')
            assert q['phase']==q['profile']==phase and q['method']==row['method'] and q['sample']==sample
            assert q['epsilon']==epsilon and q['epsilon_ratio']==row['epsilon_ratio']
            assert q['definition']==protocol['methods'][row['method']] and q['authors']==protocol['authors']
            assert q['source_sha256']==protocol['source_sha256'] and q['evidence_sha256']==expected_evidence
            assert q['trial_dir']==str(folder)
            if actual['status']=='pass':
                process(actual,phase);result=read(folder/'result.json');assert result['status']=='pass'
                assert result['complete_bytes']==actual['complete_bytes'] and result['source_unchanged'] is True and result['evidence_unchanged'] is True
                source_audit(actual['independent_audit'],sample,epsilon)
                peak=max(peak,actual['max_individual_process_rss_mib']);maxwall=max(maxwall,actual['process_wall_seconds'])
            else:assert actual.get('complete_bytes') is None
            phase_count+=1;seen.append(actual)
        if row['status']!='pass':
            assert row['complete_bytes'] is None;failures.append(dict(sample_id=row['sample_id'],method=row['method'],epsilon_ratio=row['epsilon_ratio'],failure_phase=row['failure_phase']));continue
        assert len(seen)==2 and all(s['status']=='pass' for s in seen)
        e,d=seen;assert row['complete_bytes']==e['complete_bytes']==d['complete_bytes']
        assert e['encode_decoded_sha256']==d['decoded_sha256']==row['decoded_sha256']==row['encode_decoded_sha256']==row['warmup_decoded_sha256']
        assert row['warmup_decoded_sha256']==d['warmup_decoded_sha256']
        assert d['source_loaded_after_all_decode_timers'] is row['source_loaded_after_all_decode_timers'] is True
        assert d['matches_encoded_output'] is True and len(e['encode_repetitions'])==len(row['encode_repetitions'])==1
        assert e['encode_repetitions']==row['encode_repetitions'] and e['metrics']==row['metrics']
        assert d['decode_repetitions']==row['decode_repetitions'] and len(row['decode_repetitions'])==3
        assert row['encode_seconds']==summary([row['encode_repetitions'][0]['verified_encode_seconds']])
        assert row['decode_seconds']==summary([r['decode_seconds'] for r in row['decode_repetitions']])
        assert all(r['decoded_sha256']==row['decoded_sha256'] for r in row['decode_repetitions'])
        source_audit(row['encode_repetitions'][0]['audit'],sample,epsilon)
        assert row['independent_audit']==d['independent_audit'] and row['metrics']['complete_bytes']==row['complete_bytes']
        archive=Path(row['archive_path']);assert archive==Path(e['archive_path']) and archive.is_file() and not archive.is_symlink()
        assert archive.stat().st_size==row['complete_bytes'] and sha(archive)==row['archive_sha256']==e['archive_sha256']==d['archive_sha256']
        blob=archive.read_bytes();packet(blob);packet_count+=1;decode_calls+=4
        key=(row['sample_id'],row['epsilon_ratio'],row['method'])
        if row['method'] in TEMPORAL:extra[key]=temporal_archive(blob,sample,row['method'],row['metrics'],epsilon)
        elif row['method']=='selector-four':
            winner=selector(row['metrics'],len(blob));winners[winner]=winners.get(winner,0)+1
        cases.append(dict(sample_id=row['sample_id'],method=row['method'],epsilon_ratio=row['epsilon_ratio'],epsilon=epsilon,
            status='pass',complete_bytes=row['complete_bytes'],rms_error=row['independent_audit']['rms_error'],
            rms_percent_D0=100*row['independent_audit']['rms_error']/sample['initial_bbox_diagonal'],
            max_over_epsilon=row['independent_audit']['max_error']/epsilon,verified_encode_seconds=row['encode_seconds']['median'],
            isolated_decode_seconds=row['decode_seconds']['median'],archive_sha256=row['archive_sha256'],decoded_sha256=row['decoded_sha256']))
    assert report['failed_cases']==len(failures) and report['all_cases_passed']==(not failures)
    assert report['source_unchanged'] is True and report['evidence_unchanged'] is True
    assert number(report['elapsed_seconds'])<=3600
    entropy_proofs=[]
    bykey={(r['sample_id'],r['epsilon_ratio'],r['method']):r for r in rows}
    for sample in samples:
        for ratio in RATIOS:
            addkey=(sample,ratio,'shared-additive');entkey=(sample,ratio,'shared-entropy')
            if addkey not in extra or entkey not in extra:continue
            a,b=extra[addkey],extra[entkey];ar,er=bykey[addkey],bykey[entkey]
            assert er['complete_bytes']<=ar['complete_bytes'] and b['field_bytes']<=a['field_bytes']
            assert er['metrics']['additive_complete_bytes']==a['field_bytes']
            assert er['metrics']['additive_field_sha256']==a['field_sha256']
            for ag,eg in zip(a['groups'],b['groups']):
                assert eg['seed_sha256']==ag['sha256'] and eg['seed_complete_bytes']==ag['complete_bytes']
            for method in METHODS[:4]:
                k=(sample,ratio,method)
                if k in extra:
                    for ag,g in zip(a['groups'],extra[k]['groups']):
                        assert all(ag[v]==g[v] for v in ('origin','q','shape','dtype','control_dtype'))
            entropy_proofs.append(dict(sample_id=sample,epsilon_ratio=ratio,additive_bytes=ar['complete_bytes'],
                entropy_bytes=er['complete_bytes'],additive_field_sha256=a['field_sha256'],
                exact_seed_groups=len(a['groups']),nonzero_rank_groups=b['nonzero_rank_groups']))
    points=[aggregate(rows,samples,m,r,extra) for r in RATIOS for m in METHODS]
    disk=sum(p.stat().st_size for p in study.rglob('*') if p.is_file())
    assert disk+limits['trial_disk_reserve_bytes']<=limits['study_disk_cap_bytes']
    receipt=dict(schema=1,status='pass',reviewer_source_sha256=sha(__file__),study_report_sha256=sha(study/'report.json'),
        protocol_sha256=sha(study/'protocol.json'),measurement_freeze_sha256=sha(BASE/'validation/measurement-freeze.json'),
        source_snapshot_sha256=sha(study/'measured-source.zip'),source_files_checked=len(protocol['source_sha256']),
        unchanged_prior_modules=unchanged,expected_cases=72,cases_checked=len(rows),passing_cases=72-len(failures),
        failures=failures,worker_phases_checked=phase_count,complete_archive_hashes_checked=packet_count,
        source_free_calls_checked=decode_calls,entropy_seed_proofs=entropy_proofs,
        selector_decisions=winners,points=points,cases=cases,declared_limits=limits,
        study_disk_bytes=disk,max_phase_wall_seconds=maxwall,max_individual_process_rss_mib=peak,
        elapsed_seconds=time.monotonic()-began,review_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        review_one_cpu=True,review_address_space_bytes=384<<20,review_cpu_limit_seconds=90,
        no_numerical_imports=True,no_source_array_materialization=True,no_fits_or_decodes=True,
        author_resource_scope='Pinned unchanged runtime enforces and validates author child caps during execution; MDZ adapters retain aggregate child CPU and normal worker resource receipts, not per-command launcher files')
    output=BASE/'validation/shared-study-review.json';output.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:receipt[k] for k in ('status','cases_checked','passing_cases','worker_phases_checked',
        'complete_archive_hashes_checked','source_free_calls_checked','selector_decisions','elapsed_seconds','review_peak_rss_mib')},indent=2))

if __name__=='__main__':main()
