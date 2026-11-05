"""Independent stdlib-only metadata/witness review; no fits or source arrays."""
from pathlib import Path
import collections
import gzip
import hashlib
import importlib.util
import json
import math
import os
import resource
import statistics
import time
import zipfile

started=time.monotonic()
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
resource.setrlimit(resource.RLIMIT_AS,(384<<20,384<<20))
resource.setrlimit(resource.RLIMIT_CPU,(60,60))
ROUND=Path(__file__).resolve().parents[1]
PRODUCT=ROUND/'product'
PRIMARY=ROUND/'primary'
BUILDER=PRODUCT/'scripts/build_minimax_report.py'
PREVIOUS=PRODUCT/'docs/benchmarks/knot-allocation/evidence/report.json.gz'
DOC=PRODUCT/'docs/benchmarks/minimax-proposals'
PROFILES=('ls-dp','scan-lp','incumbent-lp')
RATIOS=(.0001,.0005,.001)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def read(path):
    assert path.is_file() and not path.is_symlink() and path.stat().st_size<32<<20
    with (gzip.open(path,'rb') if path.suffix=='.gz' else path.open('rb')) as f:
        b=f.read((64<<20)+1)
    assert len(b)<64<<20
    return json.loads(b)

inputs=[PRIMARY/'report.json',PRIMARY/'protocol.json',PRIMARY/'measured-source.zip',PREVIOUS,BUILDER,
        DOC/'summary.json',DOC/'table.md',DOC/'build.json',DOC/'evidence/report.json.gz',
        DOC/'evidence/protocol.json.gz',DOC/'evidence/measured-source.zip',DOC/'evidence/SHA256SUMS.json']
before={str(p):sha(p) for p in inputs}
r=read(PRIMARY/'report.json');p=r['protocol'];old=read(PREVIOUS)
assert read(PRIMARY/'protocol.json')==p
assert hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==r['protocol_sha256']
assert r['status']=='complete' and r['source_unchanged'] and r['evidence_unchanged']
assert r['finished_points']==18 and r['finished_rows']==54 and r['failed_rows']==0
samples={s['id']:s for s in p['samples']};assert len(samples)==6
assert p['profiles']==list(PROFILES) and p['ratios']==list(RATIOS)
expected={(sid,e,profile) for sid in samples for e in RATIOS for profile in PROFILES}
assert len(r['rows'])==54 and {(x['sample_id'],x['epsilon_ratio'],x['profile']) for x in r['rows']}==expected
expected_groups={(sid,e,profile) for sid in samples for e in RATIOS for profile in (*PROFILES,None)}
assert len(r['groups'])==72 and {(g['sample_id'],g['epsilon_ratio'],g['profile']) for g in r['groups']}==expected_groups
assert all(g['status']==('complete' if g['profile'] is None else 'pass') and g['process_returncode']==0
    and not g['supervisor_timeout'] and g['source_unchanged'] and g['evidence_unchanged'] for g in r['groups'])
assert all(s['pilot_identity']['source_shape']==[8,64,3] and s['pilot_identity']['raw_bytes']==6688 for s in samples.values())
old_samples={s['id']:s for s in old['protocol']['samples']}
for sid,s in samples.items():
    for key in ('initial_bbox_diagonal','prepared_sha256','pilot_identity','pilot_sample'):
        assert s[key]==old_samples[sid][key],(sid,key)
old_dp={(x['sample_id'],x['epsilon_ratio']):x for x in old['rows'] if x['method']=='native' and x['profile']=='dp-mixed'}
assert len(old_dp)==18
assert p['lp_options']==dict(lp_candidate_budget=256,lp_solver_call_budget=768,lp_time_limit=.1,lp_wall_time=10.)
assert p['temporal_options']==dict(max_span=64,max_run_samples=64,threads=1,chunk_tracks=8,
    quantization_ratio=.5,max_candidate_evaluations=16128,max_sample_evaluations=365568)
assert p['limits']['max_work_bytes']==64<<20 and p['limits']['worker_hard_address_space_bytes']==768<<20
assert p['limits']['parent_soft_address_space_bytes']==384<<20 and p['limits']['study_wall_seconds']==900
assert p['limits']['trial_cpu_upper_bound_seconds']==60 and p['limits']['trial_wall_seconds']==60
assert p['decode_wall_seconds']==30 and p['policy_wall_seconds']==40
assert len(p['hardware']['affinity'])==1
assert all(value=='1' for key,value in p['hardware']['thread_environment'].items() if key!='NUMBA_THREADING_LAYER')
assert r['elapsed_seconds']<900
for g in r['groups']:
    bound=30 if g['profile'] is None else 60
    assert g['elapsed_seconds']<bound and g['resources']['cpu_seconds']<=bound
    assert g['resources']['max_individual_process_rss_mib']<768
    if g['profile'] is not None:
        assert g['verified_encode_seconds']<=40 and g['warmup_seconds']>=0
with zipfile.ZipFile(PRIMARY/'measured-source.zip') as z:
    infos=z.infolist()
    assert len(infos)==len(p['source_sha256']) and {i.filename for i in infos}==set(p['source_sha256'])
    assert sum(i.file_size for i in infos)<8<<20
    for i in infos:assert hashlib.sha256(z.read(i)).hexdigest()==p['source_sha256'][i.filename]
assert sha(PRIMARY/'measured-source.zip')==p['measured_source_zip_sha256']
requests=list((PRIMARY/'trials').glob('*/request.json'));assert len(requests)==72
assert {(read(a)['sample']['id'],read(a)['epsilon_ratio'],read(a)['profile']) for a in requests}==expected_groups
for path in requests:
    q=read(path);assert q['source_sha256']==p['source_sha256']
    assert q['sample']==samples[q['sample']['id']]
    assert q['epsilon']==q['epsilon_ratio']*q['sample']['initial_bbox_diagonal']
    assert q['phase']==('decode' if q['profile'] is None else 'encode')
    for artifact in ('protocol.json','measured-source.zip'):
        assert q['evidence_sha256'][str(PRIMARY/artifact)]==sha(PRIMARY/artifact)
archive_checks=0;baseline_hash_checks=0;decode_replay_checks=0;entropy_regressions=[];improvements=[];lp_states=[]
groups={(g['sample_id'],g['epsilon_ratio'],g['profile']):g for g in r['groups']}
for row in r['rows']:
    key=(row['sample_id'],row['epsilon_ratio']);epsilon=row['epsilon']
    assert epsilon==row['epsilon_ratio']*samples[row['sample_id']]['initial_bbox_diagonal']
    assert row['status']=='pass' and row['full_coverage'] and row['source_loaded_after_all_decode_timers']
    a,b=row['encoding'],row['decoding'];m=a['metrics'];audit=row['independent_audit']
    assert a==groups[(*key,row['profile'])]
    assert b==next(v for v in groups[(*key,None)]['candidates'] if v['profile']==row['profile'])
    assert a['complete_bytes']==b['complete_bytes']==m['complete_bytes']==row['complete_bytes']
    assert a['archive_sha256']==b['archive_sha256']==m['archive_sha256']
    assert a['encode_decoded_sha256']==b['decoded_sha256']==m['decoded_sha256']
    assert row['trial_result']['complete_bytes']==row['complete_bytes'] and row['trial_result']['status']=='pass'
    assert audit==b['independent_audit']
    assert audit['audit_passed'] and audit['full_coverage'] and audit['visible_samples']==512
    assert audit['exact_original_track_ids'] and audit['exact_original_timestamps']
    assert 0<=audit['rms_error']<=audit['max_error']<=epsilon
    assert m['max_error']==audit['max_error'] and m['rms_error']==audit['rms_error']
    for kind, metric in (('baseline','baseline'),('raw_proposal','raw_proposal')):
        v=a['witnesses'][kind];m2=m[metric];path=Path(v['archive_path'])
        assert path.is_file() and not path.is_symlink() and path.stat().st_size==v['complete_bytes']==m2['complete_bytes']
        assert sha(path)==v['archive_sha256']==m2['archive_sha256'];archive_checks+=1
        q=m['baseline_audit' if kind=='baseline' else 'raw_proposal_audit']
        assert q['audit_passed'] and q['full_coverage'] and q['visible_samples']==512
        assert q['max_error']<=epsilon and q['max_error']==m2['max_error'] and q['rms_error']==m2['rms_error']
    path=Path(a['archive_path']);assert path.is_file() and path.stat().st_size==row['complete_bytes'] and sha(path)==a['archive_sha256'];archive_checks+=1
    assert m['baseline']['archive_sha256']==old_dp[key]['encoding']['archive_sha256']
    assert m['baseline']['complete_bytes']==old_dp[key]['complete_bytes'];baseline_hash_checks+=1
    assert m['raw_proposal']['additive_arc_bytes']<=m['baseline']['additive_arc_bytes']
    assert row['complete_bytes']==min(m['baseline']['complete_bytes'],m['raw_proposal']['complete_bytes'])
    strict=m['raw_proposal']['complete_bytes']<m['baseline']['complete_bytes']
    assert m['selected']==('proposal' if strict else 'ls-incumbent')
    chosen=m['raw_proposal' if strict else 'baseline']
    for name in ('archive_sha256','decoded_sha256','additive_arc_bytes','segments','stored_control_vectors','parameter_scalars','degree_histogram'):
        assert m[name]==chosen[name],name
    if not strict:assert a['archive_sha256']==m['baseline']['archive_sha256']
    if m['raw_proposal']['complete_bytes']>m['baseline']['complete_bytes']:
        entropy_regressions.append(dict(sample_id=key[0],epsilon_ratio=key[1],profile=row['profile'],
            raw_bytes=m['raw_proposal']['complete_bytes'],baseline_bytes=m['baseline']['complete_bytes']))
    if strict:improvements.append(dict(sample_id=key[0],epsilon_ratio=key[1],profile=row['profile'],saved_bytes=m['baseline']['complete_bytes']-row['complete_bytes']))
    reps=b['decode_repetitions'];assert len(reps)==3
    assert row['decode_seconds']==b['decode_seconds']
    values=[v['decode_seconds'] for v in reps]
    assert all(math.isfinite(t) and t>=0 for t in values)
    assert b['decode_seconds']['median']==statistics.median(values)
    assert b['decode_seconds']['minimum']==min(values) and b['decode_seconds']['maximum']==max(values)
    assert b['decode_seconds']['samples']==values
    for v in [b['warmup'],*reps]:
        assert v['decoded_sha256']==a['encode_decoded_sha256'];decode_replay_checks+=1
    if row['profile']=='ls-dp':assert m['lp'] is None
    else:
        lp=m['lp'];lp_states.append(lp)
        assert lp['strategy']==('scan' if row['profile']=='scan-lp' else 'incumbent')
        assert 0<=lp['accepted']<=lp['trials']<=256 and 0<=lp['optimal_calls']<=lp['calls']<=768
        assert lp['accepted']==lp['replaced_arcs'] and lp['calls']<=3*lp['trials']
        assert lp['workspace_estimate_bytes']+lp['baseline_work_bytes']==64<<20
        assert lp['dispatch_seconds']<=10.1 and lp['stop_reason'] in ('candidate-budget','solver-call-budget','dispatch-deadline','eligible-queue-exhausted')
        assert m['options']['lp']==dict(p['lp_options'],strategy=lp['strategy'])
assert archive_checks==162 and baseline_hash_checks==54 and decode_replay_checks==216
assert len(improvements)==3 and sum(v['saved_bytes'] for v in improvements)==18
assert all(v['profile']=='scan-lp' for v in improvements)
assert sum(s['accepted'] for row,s in [(a,a['encoding']['metrics']['lp']) for a in r['rows'] if a['profile']=='incumbent-lp'])==0
spec=importlib.util.spec_from_file_location('minimax_report_review',BUILDER);builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
assert builder.validate(r,PRIMARY/'measured-source.zip')==samples
actual=builder.summarize(r,samples);assert len(actual)==9
checked=0;independent=[]
for profile,label in zip(PROFILES,('LS DP','LP scan','LP guided')):
    for ratio in RATIOS:
        rows=[v for v in r['rows'] if (v['profile'],v['epsilon_ratio'])==(profile,ratio)]
        metrics=[v['encoding']['metrics'] for v in rows];lp=[v['lp'] for v in metrics if v['lp']]
        expected=dict(complete_bytes=sum(v['complete_bytes'] for v in rows),
            raw_proposal_bytes=sum(v['raw_proposal']['complete_bytes'] for v in metrics),
            baseline_bytes=sum(v['baseline']['complete_bytes'] for v in metrics),
            additive_arc_bytes=sum(v['additive_arc_bytes'] for v in metrics),
            baseline_additive_arc_bytes=sum(v['baseline']['additive_arc_bytes'] for v in metrics),
            segments=sum(v['segments'] for v in metrics),controls=sum(v['stored_control_vectors'] for v in metrics),
            verified_encode_seconds=sum(v['verified_encode_seconds'] for v in rows),
            decode_seconds=sum(statistics.median([v['decode_seconds'] for v in x['decoding']['decode_repetitions']]) for x in rows),
            rms_over_D0=math.sqrt(sum((v['independent_audit']['rms_error']/samples[v['sample_id']]['initial_bbox_diagonal'])**2 for v in rows)/6),
            lp_trials=sum(v['trials'] for v in lp),lp_calls=sum(v['calls'] for v in lp),lp_accepted=sum(v['accepted'] for v in lp),
            skipped_low_cost_runs=sum(v['skipped_low_cost_runs'] for v in lp),truncated_cases=sum(v['truncated'] for v in lp),
            improved_cases=sum(v['selected']=='proposal' for v in metrics),
            raw_entropy_regressions=sum(v['raw_proposal']['complete_bytes']>v['baseline']['complete_bytes'] for v in metrics))
        expected['savings_percent']=100*(1-expected['complete_bytes']/expected['baseline_bytes'])
        selected=next(v for v in actual if (v['profile'],v['epsilon_ratio'])==(profile,ratio))
        assert selected['complete'] and selected['passed']==selected['expected']==6
        for key,val in expected.items():assert selected[key]==val,(profile,ratio,key);checked+=1
        independent.append(dict(profile=profile,label=label,epsilon_ratio=ratio,**expected))
generated=read(DOC/'summary.json')
assert generated['summary']==actual
assert generated['passed']==54 and generated['expected']==54 and generated['points']==18 and generated['workers']==72
assert generated['elapsed_seconds']==r['elapsed_seconds']
assert generated['peak_individual_process_rss_mib']==max(g['resources']['max_individual_process_rss_mib'] for g in r['groups'])
build=read(DOC/'build.json')
assert build['builder_sha256']==sha(BUILDER) and build['input_sha256']==sha(DOC/'evidence/report.json.gz')
assert not build['codecs_run'] and not build['source_arrays_loaded']
assert build['measured_source_sha256']==sha(DOC/'evidence/measured-source.zip')==sha(PRIMARY/'measured-source.zip')
assert read(DOC/'evidence/report.json.gz')==r and read(DOC/'evidence/protocol.json.gz')==p
for name,h in read(DOC/'evidence/SHA256SUMS.json').items():assert sha(DOC/'evidence'/name)==h
lines=(DOC/'table.md').read_text().splitlines()
assert len(lines)==11
for row,line in zip(independent,lines[2:]):
    # Table groups ceilings first, while the independent list groups profiles.
    fields=[v.strip() for v in line.strip('|').split('|')]
    chosen=next(v for v in independent if float(fields[0])==v['epsilon_ratio'] and fields[1]==v['label'])
    assert fields[2:]==[f"{chosen['complete_bytes']:,}",f"{chosen['savings_percent']:.2f}%",f"{chosen['controls']:,}",
        f"{chosen['verified_encode_seconds']:.3f}",f"{1000*chosen['decode_seconds']:.2f}",f"{chosen['lp_calls']:,}",f"{chosen['lp_accepted']:,}"]
current_changes=[name for name,h in p['source_sha256'].items() if sha(PRODUCT/name)!=h]
assert set(current_changes)=={'trajectory_codec/temporal_refinement.py','trajectory_common/capabilities.py'}
with zipfile.ZipFile(PRIMARY/'measured-source.zip') as z:
    prior_recipe=z.read('trajectory_codec/temporal_refinement.py').decode()
    assert prior_recipe.count("lp_strategy='incumbent'")==1
    assert (PRODUCT/'trajectory_codec/temporal_refinement.py').read_text()==prior_recipe.replace("lp_strategy='incumbent'","lp_strategy='scan'")
    prior_card=z.read('trajectory_common/capabilities.py').decode()
    assert prior_card.count("lp_strategy={'default':'incumbent'")==1
    assert (PRODUCT/'trajectory_common/capabilities.py').read_text()==prior_card.replace("lp_strategy={'default':'incumbent'","lp_strategy={'default':'scan'")
    assert 'temporal_refinement' not in z.read('benchmarks/minimax_allocation.py').decode()
disk=sum(p.stat().st_size for p in PRIMARY.rglob('*') if p.is_file())
assert disk+p['limits']['trial_disk_reserve_bytes']<=p['limits']['study_disk_cap_bytes']
assert all(sha(Path(name))==digest for name,digest in before.items())
review=dict(status='pass',codecs_run=False,source_arrays_loaded=False,accepted_rows=54,groups=72,
    archive_witnesses_checked=archive_checks,baseline_packet_hashes_matching_previous_study=baseline_hash_checks,
    source_free_replays_checked=decode_replay_checks,summary_numeric_fields_checked=checked,
    input_hashes=before,study_wall_seconds=r['elapsed_seconds'],
    peak_individual_process_rss_mib=max(g['resources']['max_individual_process_rss_mib'] for g in r['groups']),
    disk_bytes=disk,scan_improvements=improvements,raw_entropy_regressions=entropy_regressions,
    guided_accepted_proposals=0,independent_summary=independent,elapsed_seconds=time.monotonic()-started,
    generated_table_rows_checked=9,compressed_evidence_and_build_hashes_verified=True,
    post_study_source_changes=current_changes,review_script_sha256=sha(Path(__file__)),
    post_study_change_scope='Only the new explicit temporal_refinement recipe and matching capability preferred default change incumbent to scan; neither recipe is used by these benchmark fits. Fitter/harness source and measured snapshot remain unchanged.',
    interpretation=[
        'LS baseline packets match the previous matched knot study exactly in all 54 current policy calls.',
        'Complete-byte fallback chooses an already accepted exact LS packet on ties/regressions and retains raw proposal evidence.',
        'All fitting and lazy SciPy startup are charged to each LP policy; LS warmup is excluded but charged to worker resources.',
        'Existing scan yields only 18 aggregate bytes across 18 cases; guided yields no accepted proposal. Neither supports a throughput-default promotion.',
        'Selected-control, timing, byte and RMS summaries use the accepted representation; raw proposals remain a distinct diagnostic.',
        'E sums six verified searches, D sums six three-replay medians; each window has equal sample count512.'
    ])
target=Path(__file__).parent/'metadata-review.json';target.write_text(json.dumps(review,indent=2,sort_keys=True)+'\n')
print(json.dumps(dict(status='pass',archive_checks=archive_checks,baseline_hash_checks=baseline_hash_checks,
    source_free_replays=decode_replay_checks,summary_fields=checked,elapsed_seconds=review['elapsed_seconds']),indent=2))
