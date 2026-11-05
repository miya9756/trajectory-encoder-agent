"""Independent, standard-library-only review; no codec or source-array loads."""
from pathlib import Path
import gzip
import hashlib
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
DOC=ROUND/'product/docs/benchmarks/knot-allocation'
PRIMARY=ROUND/'primary'
ratios=(.0001,.0005,.001)
native=('uniform-linear','greedy-linear','dp-linear','uniform-mixed','greedy-mixed','dp-mixed','dp-count')
author=('observed','jitter5')
methods=[('native',name) for name in native]+[('splineop',name) for name in author]

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    raw=gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes()
    assert len(raw)<32<<20
    return json.loads(raw)

paths=[PRIMARY/'report.json',PRIMARY/'protocol.json',DOC/'summary.json',DOC/'table.md',
       DOC/'build.json',ROUND/'product/scripts/build_knot_comparison_report.py']
before={str(p):sha(p) for p in paths}
r=read(PRIMARY/'report.json');p=r['protocol'];summary=read(DOC/'summary.json')
assert read(PRIMARY/'protocol.json')==p
assert hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==r['protocol_sha256']
assert r['status']=='complete' and r['source_unchanged'] and r['evidence_unchanged']
samples={s['id']:s for s in p['samples']}
assert len(samples)==6 and len(r['rows'])==162 and len(r['groups'])==54
expected={(sid,e,f,m) for sid in samples for e in ratios for f,m in methods}
actual={(x['sample_id'],x['epsilon_ratio'],x['method'],x['profile']) for x in r['rows']}
assert actual==expected and len(actual)==162
assert all(s['pilot_identity']['source_shape']==[8,64,3] and s['pilot_identity']['raw_bytes']==6688 for s in samples.values())
assert {(g['sample_id'],g['epsilon_ratio'],g['phase']) for g in r['groups']}=={
    (sid,e,phase) for sid in samples for e in ratios for phase in ('native','splineop','decode')}
assert all(g['status']=='complete' and g['process_returncode']==0 and not g['supervisor_timeout']
    and g['source_unchanged'] and g['evidence_unchanged'] for g in r['groups'])
assert len(p['hardware']['affinity'])==1
assert all(value=='1' for name,value in p['hardware']['thread_environment'].items() if name!='NUMBA_THREADING_LAYER')
assert r['elapsed_seconds']<p['limits']['study_wall_seconds']
assert all(g['elapsed_seconds']<p['limits']['trial_wall_seconds']
    and g['resources']['cpu_seconds']<=p['limits']['trial_cpu_upper_bound_seconds']
    and g['resources']['max_individual_process_rss_mib']<p['limits']['worker_hard_address_space_bytes']/(1<<20)
    for g in r['groups'])
disk_bytes=sum(path.stat().st_size for path in PRIMARY.rglob('*') if path.is_file())
assert disk_bytes<p['limits']['study_disk_cap_bytes']

lookup={}
packet_count=0
for x in r['rows']:
    lookup[x['sample_id'],x['epsilon_ratio'],x['profile']]=x
    a,b=x['encoding'],x['decoding'];m=a['metrics'];audit=x['independent_audit']
    assert x['status']=='pass' and x['full_coverage'] and x['source_loaded_after_all_decode_timers']
    assert x['epsilon']==x['epsilon_ratio']*samples[x['sample_id']]['initial_bbox_diagonal']
    assert audit['audit_passed'] and audit['full_coverage'] and audit['visible_samples']==512
    assert audit['exact_original_timestamps'] and audit['exact_original_track_ids']
    assert 0<=audit['max_error']<=x['epsilon']
    assert m['source_shape']==[8,64,3] and m['source_dtype']=='<f4' and m['visible_samples']==512
    assert x['complete_bytes']==a['complete_bytes']==b['complete_bytes']==m['complete_bytes']
    assert x['complete_bytes']==m['header_bytes']+m['compressed_payload_bytes']
    assert a['archive_sha256']==b['archive_sha256']
    assert a['encode_decoded_sha256']==b['decoded_sha256']
    path=Path(a['archive_path'])
    assert path.stat().st_size==x['complete_bytes'] and sha(path)==a['archive_sha256']
    packet_count+=1
    times=[v['decode_seconds'] for v in b['decode_repetitions']]
    assert len(times)==3 and statistics.median(times)==x['decode_seconds']['median']
    assert all(v['decoded_sha256']==b['decoded_sha256'] for v in b['decode_repetitions'])
    assert b['warmup']['decoded_sha256']==b['decoded_sha256']
    assert x['verified_encode_seconds']==a['verified_encode_seconds'] and x['verified_encode_seconds']>=0

summary_index={(s['method'],s['profile'],s['epsilon_ratio']):s for s in summary['summary']}
assert len(summary_index)==27
checked_fields=0
for family,profile in methods:
    for e in ratios:
        xs=[lookup[sid,e,profile] for sid in samples]
        ms=[x['encoding']['metrics'] for x in xs]
        calculated=dict(complete_bytes=sum(x['complete_bytes'] for x in xs),
            segments=sum(m['segments'] for m in ms),controls=sum(m['stored_control_vectors'] for m in ms),
            parameter_scalars=sum(m.get('parameter_scalars',3*m['stored_control_vectors']) for m in ms),
            additive_arc_bytes=sum(m['additive_arc_bytes'] for m in ms),
            verified_encode_seconds=sum(x['verified_encode_seconds'] for x in xs),
            decode_seconds=sum(statistics.median(v['decode_seconds'] for v in x['decoding']['decode_repetitions']) for x in xs),
            rms_over_D0=math.sqrt(sum((x['independent_audit']['rms_error']/samples[x['sample_id']]['initial_bbox_diagonal'])**2 for x in xs)/6),
            max_error_over_epsilon=max(x['independent_audit']['max_error']/x['epsilon'] for x in xs))
        actual=summary_index[family,profile,e]
        assert actual['complete'] and actual['passed']==actual['expected']==6
        for field,value in calculated.items():
            assert math.isclose(actual[field],value,rel_tol=1e-13,abs_tol=1e-15),(family,profile,e,field)
            checked_fields+=1
table=(DOC/'table.md').read_text().splitlines()
for row in summary['summary']:
    if row['epsilon_ratio']!=.0005:continue
    formatted=[f"{row['complete_bytes']:,}",f"{row['segments']:,}",f"{row['controls']:,}",
        f"{row['verified_encode_seconds']:.3f}",f"{row['decode_seconds']:.4f}",f"{row['rms_over_D0']:.3g}"]
    assert '| '+row['label']+' | 6/6 | '+' | '.join(formatted)+' |' in table

pairwise=[];entropy_exceptions=[]
for grammar in ('linear','mixed'):
    for rival in ('greedy','uniform'):
        wins=ties=0
        for sid in samples:
            for e in ratios:
                a=lookup[sid,e,'dp-'+grammar];b=lookup[sid,e,rival+'-'+grammar]
                aa=a['encoding']['metrics']['additive_arc_bytes'];bb=b['encoding']['metrics']['additive_arc_bytes']
                assert aa<=bb,(sid,e,grammar,rival,aa,bb)
                wins+=aa<bb;ties+=aa==bb
                if a['complete_bytes']>b['complete_bytes']:
                    entropy_exceptions.append(dict(sample_id=sid,epsilon_ratio=e,grammar=grammar,rival=rival,
                        dp_bytes=a['complete_bytes'],rival_bytes=b['complete_bytes'],
                        final_byte_difference=a['complete_bytes']-b['complete_bytes'],
                        dp_additive_bytes=aa,rival_additive_bytes=bb))
        pairwise.append(dict(grammar=grammar,rival=rival,cases=18,strict_additive_improvements=wins,additive_ties=ties,violations=0))

catalogue=[];operating=[];choices={}
for x in r['rows']:
    if x['method']!='splineop':continue
    m=x['encoding']['metrics'];cat=m['catalogue'];ops=m['operating_points']
    assert m['catalogue_complete'] and m['completed_fit_count']==m['expected_fit_count']==48
    assert len(cat)==48 and len(ops)==6 and x['encoding']['catalogue_receipt']['complete']
    assert {(v['track'],v['beta_index']) for v in cat}=={(i,j) for i in range(8) for j in range(6)}
    assert len(m['commands'])==len(m['child_limits'])==48
    for limits in m['child_limits']:
        assert limits['known'] and limits['actual']['stage']=='limits-applied-before-author-exec'
        actual=limits['actual']
        assert len(actual['affinity'])==1 and all(v=='1' for v in actual['thread_env'].values())
        assert max(actual['limits']['address_space_bytes'])<=p['limits']['author_child_address_space_bytes']
        assert max(actual['limits']['cpu_seconds'])<=p['limits']['trial_cpu_upper_bound_seconds']
    ids=samples[x['sample_id']]['pilot_sample']['original_track_ids']
    for v in cat:
        assert v['original_track_id']==ids[v['track']]
        assert v['objective_certificate_error']<=v['objective_certificate_tolerance']
        assert v['hard_error_passed']==(v['max_error']<=x['epsilon'])
    for op in ops:
        selected=[v for v in cat if v['beta_index']==op['beta_index']]
        assert op['segments']==sum(v['segments'] for v in selected)
        assert math.isclose(op['sse'],sum(v['sse'] for v in selected),rel_tol=1e-12,abs_tol=1e-20)
        assert math.isclose(op['sse'],op['rms_error']**2*512,rel_tol=1e-12,abs_tol=1e-20)
        assert op['hard_error_passed']==(op['max_error']<=x['epsilon'])
        assert (type(op['complete_bytes']) is int and op['complete_bytes']>0) if op['hard_error_passed'] else op['complete_bytes'] is None
    catalogue.extend(cat);operating.extend(ops)
    mode=m['selected_catalogue_policy'];choices[mode]=choices.get(mode,0)+1
assert len(catalogue)==1728 and len(operating)==216
assert sum(v['hard_error_passed'] for v in operating)==153

assert read(DOC/'evidence/report.json.gz')==r
assert read(DOC/'evidence/protocol.json.gz')==p
manifest=read(DOC/'evidence/SHA256SUMS.json')
assert all(sha(DOC/'evidence'/name)==digest for name,digest in manifest.items())
assert sha(PRIMARY/'measured-source.zip')==p['measured_source_zip_sha256']==sha(DOC/'evidence/measured-source.zip')
with zipfile.ZipFile(PRIMARY/'measured-source.zip') as archive:
    assert set(archive.namelist())==set(p['source_sha256'])
    assert all(hashlib.sha256(archive.read(name)).hexdigest()==digest for name,digest in p['source_sha256'].items())
build=read(DOC/'build.json')
assert not build['codecs_run'] and not build['source_arrays_loaded']
assert build['input_sha256']==sha(DOC/'evidence/report.json.gz')
assert build['builder_sha256']==sha(ROUND/'product/scripts/build_knot_comparison_report.py')
assert all(sha(path)==digest for path,digest in ((Path(name),digest) for name,digest in before.items()))

review=dict(status='pass',independent=True,codecs_run=False,source_arrays_loaded=False,
    report_sha256=sha(PRIMARY/'report.json'),reviewer_sha256=sha(Path(__file__)),input_sha256=before,
    accepted_rows=162,worker_groups=54,points=18,archive_witnesses_checked=packet_count,
    summary_numeric_fields_checked=checked_fields,middle_table_rows_checked=9,
    pairwise_additive_checks=pairwise,entropy_exceptions=entropy_exceptions,
    author_catalogue_fits=len(catalogue),author_global_beta_points=len(operating),
    author_global_beta_hard_bound_eligible=153,author_global_beta_hard_bound_ineligible=63,
    selected_author_packet_modes=choices,
    author_child_limit_receipts_checked=1728,study_disk_bytes=disk_bytes,
    catalogue_actual_sse_matches_summed_track_sse=True,
    provenance_and_source_snapshot_hashes_verified=True,
    group_peak_individual_rss_mib=max(g['resources']['max_individual_process_rss_mib'] for g in r['groups']),
    elapsed_seconds=time.monotonic()-started,
    interpretation=[
        'Summary arithmetic and table formatting match all preserved hard-bound rows.',
        'RMS is root-mean-square of six normalized per-window RMS values; equal 512-observation windows justify equal weights.',
        'E sums six separately verified searches; D sums six three-replay medians. Neither is a repeated encoding-time estimate.',
        'Native JIT warmup is excluded from policy E; SplineOP repeats construction in 48 child launches/profile. Documentation explicitly limits speed interpretation to these adapters.',
        'Native versus SplineOP changes model family, continuity, coefficient storage and attained RMS. Documentation avoids same-family allocation superiority.',
        'Current generated figures plot selected hard-bound operating points, not the full retained objective-native beta catalogue.'
    ])
target=Path(__file__).parent/'metadata-review.json'
target.write_text(json.dumps(review,indent=2,sort_keys=True)+'\n')
print(json.dumps(dict(status='pass',review=str(target),numeric_fields=checked_fields,
    additive_comparisons=72,entropy_exceptions=len(entropy_exceptions),author_fits=len(catalogue),
    beta_points=len(operating),eligible_beta_points=153,elapsed_seconds=review['elapsed_seconds']),indent=2))
