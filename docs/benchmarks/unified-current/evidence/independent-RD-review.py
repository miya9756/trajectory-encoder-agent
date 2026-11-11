"""Independent raw-witness point arithmetic and exact supporting-line review.

This does not import the aggregator, a codec, NumPy or original arrays. Counts,
bytes, error summaries and timings are rebuilt from manifest cases and hashed
cold phase receipts. Hull membership is checked by feasible supporting slopes,
independently of the publication producer's sorted cross-product algorithm.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

COUNTS={'selector':169,'retained-prefix':660,'retained-tail':179,'byteplanes':13}
DATASETS={'growfields':1,'cloth':6,'dt4d':6}
POINT_COUNTS={'growfields':37,'cloth':82,'dt4d':82}
PREFIX_SHA='c497d78857a8aa1bc3aa7e7cf0bcfea7a6bbba7443b03ce33c209a0c2a206682'
MAX_JSON=16<<20


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1<<20),b''):result.update(block)
    return result.hexdigest()


def read(path,expected=None):
    with Path(path).open('rb') as handle:raw=handle.read(MAX_JSON+1)
    if not raw or len(raw)>MAX_JSON:raise ValueError('Bounded metadata required')
    if expected is not None and hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError('Metadata witness changed: '+str(path))
    return json.loads(raw)


def require(value,message):
    if not value:raise ValueError(message)


def close(actual,expected,message):
    require(type(actual) in (int,float) and math.isfinite(actual) and actual>=0,message)
    require(actual==expected if expected==0 else math.isclose(actual,expected,rel_tol=1.5e-14,abs_tol=0),message)
    return abs(actual-expected)/expected if expected else 0.


def route(case,label):
    dataset=case['dataset'];cohort=case.get('cohort')
    if label=='selector':return dataset,'selector',repr((case['cohort_id'],case['ceiling_index']))
    if label=='byteplanes':return dataset,'hevc-byteplanes-v4','middle'
    if cohort=='native8-retained':return dataset,'hevc8-'+case['sample_layout'],'L' if case['crf'] is None else str(case['crf'])
    if cohort=='native12-lossless-controls':return dataset,'hevc12-lossless','L'
    if cohort in ('mesh-baselines','grow-safe-plain-baselines'):
        return dataset,case['method'],str(case['epsilon'] if dataset=='growfields' else case['epsilon_ratio'])
    raise ValueError('Unknown declared measured group')


def within(path,root):
    path=Path(path)
    require(not path.is_symlink() and path.resolve().is_relative_to(root/'trials'),'Evidence escaped its own study')
    return path


def raw_case(row,case,root,protocol_sha,label,hash_packets):
    require(row['case_id']==case['case_id'] and row['status']=='pass','Unaccepted or mismatched case')
    for key in ('dataset','sample_id','field_id','epsilon','epsilon_ratio'):
        require(row.get(key)==case.get(key),'Case metadata differs: '+key)
    require(row['visible_samples']==case['visibility']['visible_samples'],'Observation count differs')
    require(row['initial_bbox_diagonal']==case['initial_bbox_diagonal'],'Original normalizer differs')
    raw={}
    for key,phase in (('formed',row.get('encode') or row.get('formation')),('decoded',row['decode'])):
        require(phase is not None,'Both formation and cold decode required')
        path=within(phase['result_path'],root)
        result=read(path,phase['result_sha256']);request=read(path.parent/'request.json')
        expected='decode' if key=='decoded' else 'adapt' if label.startswith('retained-') else 'encode'
        require(result['status']=='pass' and result['case_id']==case['case_id'] and result['phase']==expected,'Raw phase identity differs')
        require(phase['process_returncode']==0 and phase['supervisor_timeout'] is False,'Supervisor did not accept phase')
        require(request['protocol_sha256']==protocol_sha and request['case']==case and request['phase']==expected,'Raw request is bound to another case/protocol')
        require(Path(request['measurement_root']).resolve()==root,'Raw request belongs to another study')
        raw[key]=result
    formed,decoded=raw['formed'],raw['decoded']
    require(formed['decoded_sha256']==decoded['decoded_sha256'],'Cold record differs from formation')
    require(formed['archive_sha256']==decoded['archive_sha256']==row['archive_sha256'],'Archive identity differs')
    packet=within(row['archive_path'],root);size=packet.stat().st_size
    require(type(size) is int and size>0 and size==row['complete_bytes']==formed['complete_bytes']==decoded['complete_bytes'],'Complete bytes differ')
    if hash_packets:require(digest(packet)==row['archive_sha256'],'Packet checksum differs')
    require(Path(formed['archive_path']).resolve()==packet.resolve(),'Formed packet path differs')
    quality=decoded['independent_audit']
    require(quality['audit_passed'] is True and quality['full_coverage'] is True,'Independent source audit did not pass')
    require(quality==row['independent_audit'],'Summary changed its scientific audit')
    for key in ('rms_error','max_error'):
        require(type(quality[key]) in (int,float) and math.isfinite(quality[key]) and quality[key]>=0,'Nonfinite/negative source error')
        require(row[key]==quality[key],'Summary changed source error')
    require(quality['max_error']<=case['epsilon'],'Own maximum-error bound failed')
    require(decoded['decode_seconds']==row['sourcefree_decode_seconds'],'Decode timing changed')
    encoding=formed.get('verified_encode_seconds')
    if label.startswith('retained-'):
        require(encoding is None and row.get('verified_encode_seconds') is None,'Retained adaptation was relabeled as encoding')
        require(formed['old_geometry_clock_unchanged'] is True,'Retained geometry was not preserved')
        require(formed['position_time_identity']==decoded['position_time_identity'],'Retained position/clock witness differs')
        require(row['adaptation_seconds']==formed['adaptation_seconds'],'Adaptation timing changed')
    else:
        require(type(encoding) in (float,int) and math.isfinite(encoding) and encoding>0 and row['verified_encode_seconds']==encoding,'Fresh encoding timing absent/changed')
    n=case['visibility']['visible_samples'];diagonal=case['initial_bbox_diagonal']
    require(type(n) is int and n>0 and type(diagonal) in (float,int) and math.isfinite(diagonal) and diagonal>0,'Invalid original sample extent/normalizer')
    if 'visible_samples' in quality:require(quality['visible_samples']==n,'Raw audit sample count differs')
    return dict(case_id=case['case_id'],dataset=case['dataset'],sample_id=case['sample_id'],n=n,bytes=size,
        diagonal=diagonal,rms=quality['rms_error'],maximum=quality['max_error'],epsilon=case['epsilon'],
        encode=encoding,decode=decoded['decode_seconds'],group=route(case,label))


def support_members(points,coordinate):
    """Find lower Pareto-envelope points by supporting-slope feasibility."""
    values=[(Fraction(p[coordinate]),Fraction(8*p['complete_bytes'],p['visible_samples']),p['point_id']) for p in points]
    accepted=set();constraints=0;support_proofs=[]
    for x,y,identifier in values:
        if any(qx<=x and qy<=y and (qx<x or qy<y) for qx,qy,_ in values):continue
        lower=None;upper=Fraction(0);feasible=True
        for qx,qy,_ in values:
            dx=qx-x;dy=qy-y;constraints+=1
            if dx==0:
                if dy<0:feasible=False;break
            elif dx<0:
                slope=dy/dx;lower=slope if lower is None or slope>lower else lower
            else:
                slope=dy/dx
                if slope<upper:upper=slope
        if not feasible or lower is not None and lower>upper:continue
        slope=upper if lower is None else (lower+upper)/2
        require(all(qy-y-slope*(qx-x)>=0 for qx,qy,_ in values),'Exact supporting line has a point below it')
        accepted.add(identifier);support_proofs.append((identifier,str(slope)))
    return accepted,constraints,hashlib.sha256(json.dumps(sorted(support_proofs),separators=(',',':')).encode()).hexdigest()


def review(aggregate_path,hash_packets=True):
    start=time.monotonic();aggregate_sha=digest(aggregate_path);published=read(aggregate_path,aggregate_sha)
    require(published['schema']=='unified-field-rd-v1' and published['complete_cases']==1021 and published['complete_points']==201,'Wrong final aggregate matrix')
    require(set(published['input_paths'])==set(COUNTS),'Require four distinct accepted cohorts')
    groups=defaultdict(list);inputs=None;field_sets=defaultdict(set);observed_cases=[];studies={};protocols={};manifests={}
    closure_path=Path(published['witnesses']['retained-prefix']['prefix_closure']['path'])
    closure=read(closure_path,PREFIX_SHA)
    require(closure['status']=='closed-valid-prefix' and closure['original_batch_status']=='failed' and closure['original_batch_complete'] is False,'Failed batch was relabeled complete')
    for label,count in COUNTS.items():
        root=Path(published['input_paths'][label]).resolve();witness=published['witnesses'][label]
        summary=read(root/'summary.json',witness['summary_sha256']);protocol=read(root/'protocol.json',witness['protocol_sha256'])
        manifest=read(root/'manifest.json',protocol['manifest_sha256'])
        require(Path(protocol['measurement_root']).resolve()==root,'Protocol root differs')
        require(digest(root/'measured-source.zip')==protocol['source_zip_sha256']==witness['source_zip_sha256'],'Frozen source ZIP differs')
        pins={p['path']:(p['bytes'],p['sha256']) for p in protocol['input_files']}
        require(len(pins)==47 and (inputs is None or pins==inputs),'Original47 input pins differ')
        inputs=pins;protocols[label]=protocol;manifests[label]=manifest
        if label=='retained-prefix':
            require(summary['status']=='failed' and summary['recorded_cases']==662 and summary['passed_cases']==660 and summary['all_cases_passed'] is False,'Original prefix batch status changed')
            for name,pin in closure['metadata'].items():
                require((root/name).stat().st_size==pin['bytes'] and digest(root/name)==pin['sha256'],'Closed metadata changed')
            rows=summary['rows'][:660];cases=manifest['cases'][:660]
            require([r['case_id'] for r in rows]==closure['canonical_case_ids'],'Closed prefix case membership changed')
            require(all(r['status']=='failed' and r['complete_bytes'] is None for r in summary['rows'][660:]),'Failed original rows were accepted')
        else:
            require(summary['status']=='complete' and summary['all_cases_passed'] is True and summary['recorded_cases']==count and summary['source_inputs_binaries_unchanged'] is True,'Incomplete normal study')
            rows=summary['rows'];cases=manifest['cases']
        require(len(rows)==len(cases)==count and witness['cases']==count,'Accepted cohort count differs')
        by={c['case_id']:c for c in cases}
        require(len(by)==count and len({r['case_id'] for r in rows})==count and {r['case_id'] for r in rows}==set(by),'Duplicate/substituted case')
        for row in rows:
            case=by[row['case_id']];member=raw_case(row,case,root,witness['protocol_sha256'],label,hash_packets)
            groups[member['group']].append(member);field_sets[case['dataset']].add(case['sample_id']);observed_cases.append(member)
        studies[label]=dict(accepted_cases=count,original_batch_status=summary['status'],original_recorded_cases=summary['recorded_cases'],
            protocol_sha256=witness['protocol_sha256'],source_zip_sha256=witness['source_zip_sha256'])
    original=manifests['retained-prefix']['cases'];tail=manifests['retained-tail']['cases']
    require([c['case_id'] for c in original[660:]]==[c['case_id'] for c in tail] and [c['original_universe_index'] for c in tail]==list(range(660,839)),'Original839 case partition differs')
    require(len(observed_cases)==1021 and len(groups)==201,'Wrong independent accepted matrix')
    require({d:len(field_sets[d]) for d in DATASETS}==DATASETS,'Original field sets differ')
    lookup={p['point_id']:p for p in published['points']}
    require(len(lookup)==201,'Published point identities duplicate')
    error_limits=dict(normalized_mse=0.,rms_percent_D0=0.,max_error_percent_D0=0.,encode_seconds=0.,decode_seconds=0.)
    independent=[]
    for (dataset,series,setting),members in groups.items():
        require(len(members)==DATASETS[dataset] and {r['sample_id'] for r in members}==field_sets[dataset],'Partial/substituted field aggregate')
        identifier=dataset+':'+series+':'+setting;point=lookup[identifier]
        n=sum(r['n'] for r in members);size=sum(r['bytes'] for r in members)
        exact=sum((Fraction(r['n'])*Fraction(r['rms'])**2/Fraction(r['diagonal'])**2 for r in members),Fraction(0))/n
        maximum=max(Fraction(r['maximum'])/Fraction(r['diagonal']) for r in members)*100
        require(point['complete_bytes']==size and point['visible_samples']==n and point['fields']==DATASETS[dataset],'Published N/B/coverage differs')
        require(point['complete'] is True and point['full_coverage'] is True and point['passes_own_caps'] is True,'Published acceptance differs')
        close(point['rate_bits_per_observed_XYZ'],float(Fraction(size*8,n)),'Published rate differs')
        for key,value in (('normalized_mse',float(exact)),('rms_percent_D0',100*math.sqrt(float(exact))),('max_error_percent_D0',float(maximum))):
            error_limits[key]=max(error_limits[key],close(point[key],value,'Published '+key+' differs'))
        earlier=all(r['maximum']<=(2. if dataset=='growfields' else .001*r['diagonal']) for r in members)
        require(point['passes_original_maximum_caps']==earlier,'Earlier max-error cap flag differs')
        require(all(r['maximum']<=r['epsilon'] for r in members),'Own declared caps failed')
        if series in ('selector','hevc-byteplanes-v4'):
            encoding=float(sum((Fraction(r['encode']) for r in members),Fraction(0)))
            error_limits['encode_seconds']=max(error_limits['encode_seconds'],close(point['verified_encode_seconds'],encoding,'Published fresh E differs'))
        else:require(point['verified_encode_seconds'] is None,'Retained point advertises fresh E')
        decoding=float(sum((Fraction(r['decode']) for r in members),Fraction(0)))
        error_limits['decode_seconds']=max(error_limits['decode_seconds'],close(point['sourcefree_decode_seconds'],decoding,'Published new cold D differs'))
        independent.append(dict(point_id=identifier,n=n,bytes=size,exact_normalized_mse=str(exact),exact_max_percent_D0=str(maximum)))
    require({d:sum(k[0]==d for k in groups) for d in DATASETS}==POINT_COUNTS,'Independent point counts differ')
    hulls={};total_support_constraints=0
    for dataset in DATASETS:
        points=[p for p in published['points'] if p['dataset']==dataset];checks={}
        for name,coordinate,flag in (('mse_hull','normalized_mse','on_combined_mse_hull'),
                                    ('rms_hull','rms_percent_D0','on_combined_rms_hull'),
                                    ('max_error_hull','max_error_percent_D0','on_combined_max_error_hull')):
            expected,constraints,proof=support_members(points,coordinate);total_support_constraints+=constraints
            actual={p['point_id'] for p in points if p[flag]}
            listed=[identifier for row in published['datasets'][dataset][name] for identifier in row['point_ids']]
            require(expected==actual==set(listed) and len(listed)==len(set(listed)),'Independent '+dataset+'/'+name+' membership differs')
            for row in published['datasets'][dataset][name]:
                for identifier in row['point_ids']:
                    p=lookup[identifier]
                    require(Fraction(row['distortion'])==Fraction(p[coordinate]) and row['rate_bits_per_observed_XYZ']==p['rate_bits_per_observed_XYZ'],'Hull coordinates differ from measured vertices')
            checks[name]=dict(points=len(expected),support_constraints=constraints,support_witness_sha256=proof,coordinate=coordinate)
        hulls[dataset]=checks
    require(digest(aggregate_path)==aggregate_sha,'Aggregate changed during independent review')
    return dict(schema='independent-unified-rd-review-v1',status='pass',metadata_only=True,source_arrays_loaded=False,decoders_called=False,
        aggregator_imported=False,method='Exact rational raw-error pooling; per-point complete field/byte checks; independent supporting-slope interval feasibility',
        aggregate_sha256=aggregate_sha,retained_prefix_closure_sha256=PREFIX_SHA,studies=studies,accepted_cases=1021,complete_points=201,
        points_per_dataset=POINT_COUNTS,fields_per_dataset=DATASETS,input_pins=47,packet_hashes_checked=1021 if hash_packets else 0,
        raw_phase_receipts_checked=2042,retained_points_without_fresh_encoding_time=159,fresh_points=42,
        maximum_relative_float_roundoff=error_limits,hulls=hulls,support_constraints_checked=total_support_constraints,
        independent_point_arithmetic_sha256=hashlib.sha256(json.dumps(sorted(independent,key=lambda x:x['point_id']),sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        original_prefix_batch_status='failed',original_failed_prefix_diagnostics_excluded=2,
        elapsed_seconds=time.monotonic()-start,producer_sha256=digest(__file__))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--aggregate',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS,(512<<20,512<<20));resource.setrlimit(resource.RLIMIT_CPU,(90,90));signal.alarm(180)
    if args.output.exists():raise FileExistsError('Fresh independent review receipt required')
    result=review(args.aggregate);result['verification_limits']=dict(one_cpu=True,address_space_bytes=512<<20,cpu_seconds=90,wall_seconds=180)
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(dict(status=result['status'],points=result['complete_points'],cases=result['accepted_cases'],seconds=result['elapsed_seconds'])))


if __name__=='__main__':main()
