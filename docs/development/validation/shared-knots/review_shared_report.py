"""Independent public tables/figures/provenance audit, using no numerical runtime."""
from pathlib import Path
import argparse
import base64
import csv
import hashlib
from html.parser import HTMLParser
import json
import math
import os
import resource
import signal
import time
import zipfile

BASE=Path(__file__).resolve().parents[1]
METHODS=['independent-greedy','independent-dp','shared-additive','shared-entropy','mdz','selector-four']
RATIOS=[.0001,.0005,.001]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def read(path):
    p=Path(path);assert p.is_file() and not p.is_symlink() and p.stat().st_size<64<<20,p
    return json.loads(p.read_text())

def same(actual,expected,where):
    if type(expected) is float:
        assert type(actual) in (int,float) and math.isfinite(actual) and math.isclose(actual,expected,rel_tol=2e-12,abs_tol=1e-15),(where,actual,expected)
    elif type(expected) is bool:assert actual is expected,(where,actual,expected)
    else:assert actual==expected,(where,actual,expected)

def check_csv(path,rows):
    with path.open(newline='') as f:actual=list(csv.DictReader(f))
    assert len(actual)==len(rows),path
    for a,e in zip(actual,rows):
        assert set(a)==set(e),path
        for key,v in e.items():assert a[key]==('' if v is None else str(v)),(str(path),key,a[key],v)
    assert b'\r\n' not in path.read_bytes(),path

class Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True);self.tables=[];self.current=None;self.row=None;self.cell=None
        self.inscript=False;self.jsonpieces=[];self.images=[];self.external_scripts=[];self.case_attrs=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='table':assert self.current is None;self.current=[]
        elif tag=='tr' and self.current is not None:
            self.row=[]
            if 'data-ratio' in a:self.case_attrs.append(a['data-ratio'])
        elif tag in ('td','th') and self.row is not None:self.cell=[]
        elif tag=='script':
            self.inscript=a.get('id')=='shared-knots-data'
            if 'src' in a:self.external_scripts.append(a['src'])
        elif tag=='img':self.images.append(a)
    def handle_data(self,data):
        if self.inscript:self.jsonpieces.append(data)
        if self.cell is not None:self.cell.append(data)
    def handle_endtag(self,tag):
        if tag in ('td','th') and self.cell is not None:
            self.row.append(''.join(self.cell).strip());self.cell=None
        elif tag=='tr' and self.row is not None:
            self.current.append(self.row);self.row=None
        elif tag=='table' and self.current is not None:self.tables.append(self.current);self.current=None
        elif tag=='script':self.inscript=False

def fmt(x,digits=3):return '—' if x is None else f'{x:,.{digits}f}'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--public-dir',type=Path,default=BASE/'product/docs/benchmarks/shared-temporal-knots')
    parser.add_argument('--study',type=Path,default=BASE/'studies/primary');args=parser.parse_args()
    began=time.monotonic();os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS,(384<<20,384<<20));resource.setrlimit(resource.RLIMIT_CPU,(90,90));signal.alarm(120)
    public=args.public_dir.resolve();study=args.study.resolve()
    science_path=BASE/'validation/shared-study-review.json';science=read(science_path)
    assert science['status']=='pass' and science['cases_checked']==science['passing_cases']==72
    assert science['study_report_sha256']==sha(study/'report.json') and science['protocol_sha256']==sha(study/'protocol.json')
    raw=read(study/'report.json');protocol=read(study/'protocol.json');summary=read(public/'summary.json')
    assert summary['schema']==1 and summary['study_status']=='complete'
    assert summary['independent_study_review_sha256']==sha(science_path)
    assert summary['expected_cases']==summary['recorded_cases']==summary['passing_cases']==72
    assert summary['failed_cases']==summary['missing_cases']==0
    assert summary['methods']==METHODS and summary['epsilon_ratios']==RATIOS
    assert summary['samples']==protocol['samples'] and summary['limits']==protocol['limits']
    assert summary['hardware']==protocol['hardware'] and summary['live_selector_choices']==science['selector_decisions']
    assert summary['elapsed_study_seconds']==raw['elapsed_seconds']
    assert summary['protocol_sha256']==raw['protocol_sha256'] and summary['measured_source_zip_sha256']==science['source_snapshot_sha256']
    assert summary['maximum_measured_individual_rss_mib']==science['max_individual_process_rss_mib']
    samples={s['id']:s for s in protocol['samples']};expected_points={(p['method'],p['epsilon_ratio']):p for p in science['points']}
    assert len(summary['points'])==18 and {(p['method'],p['epsilon_ratio']) for p in summary['points']}==set(expected_points)
    for p in summary['points']:
        expected=expected_points[p['method'],p['epsilon_ratio']]
        for key,value in expected.items():same(p[key],value,('point',p['method'],p['epsilon_ratio'],key))
        same(p['raw_to_complete_ratio'],p['raw_geometry_bytes']/p['complete_bytes'],'raw/packet')
    expected_cases={(c['sample_id'],c['method'],c['epsilon_ratio']):c for c in science['cases']}
    original_cases={(c['sample_id'],c['method'],c['epsilon_ratio']):c for c in raw['rows']}
    assert len(summary['cases'])==72 and {(c['sample_id'],c['method'],c['epsilon_ratio']) for c in summary['cases']}==set(expected_cases)
    for case in summary['cases']:
        key=(case['sample_id'],case['method'],case['epsilon_ratio']);expected=expected_cases[key];row=original_cases[key]
        for name,value in expected.items():same(case[name],value,('case',key,name))
        assert case['visible_samples']==math.prod(samples[case['sample_id']]['shape'][:2])
        assert case['failure_phase'] is None and case['selected_label']==row.get('selected_label')
        if case['method'] in METHODS[:4]:
            m=row['metrics'];g=m['groups'];assert case['groups']==len(g) and case['inner_field_bytes']==m['inner_field_bytes']
            if case['method'].startswith('independent'):
                assert case['stored_control_vectors']==sum(x['control_vectors'] for x in g)
                assert case['stored_piece_records']==sum(x['pieces'] for x in g)
                assert case['nonzero_rank_groups'] is case['shared_boundary_records'] is None
            else:
                spans=pieces=controls=changed=0
                for index,group in enumerate(g):
                    c=group['candidates'][0 if m['field_fallback'] else group['selected_rank']]
                    tracks=min(32,samples[case['sample_id']]['shape'][0]-index*32);s=c['shared_spans']
                    width={'<i4':4,'<i8':8}[group['integer_dtype']]
                    scalar=c['additive_bytes']-(4+tracks)*s
                    assert scalar%(3*width)==0
                    controls+=tracks+scalar//(3*width);pieces+=tracks*s;spans+=s
                    changed+=int(group['selected_rank']>0 and not m['field_fallback'])
                assert case['stored_control_vectors']==controls and case['stored_piece_records']==pieces
                assert case['shared_boundary_records']==spans and case['nonzero_rank_groups']==changed
                assert case['seed_inner_field_bytes']==m['additive_complete_bytes'] and case['field_fallback']==m['field_fallback']
                assert case['fitted_track_intervals']==m['fitted_track_intervals']
                assert case['conservative_fit_error_sample_visits']==m['conservative_fit_error_sample_visits']
        else:
            for name in ('stored_control_vectors','stored_piece_records','shared_boundary_records','groups','nonzero_rank_groups'):
                assert case[name] is None
    assert len(summary['comparisons'])==15
    expected_comparisons={}
    gates=[]
    for ratio in RATIOS:
        entropy=expected_points['shared-entropy',ratio]
        for ref in ('shared-additive','independent-dp','independent-greedy','mdz','selector-four'):
            control=expected_points[ref,ratio]
            pair=dict(epsilon_ratio=ratio,candidate='shared-entropy',reference=ref,comparison_complete=True,
                complete_byte_saving_fraction=1-entropy['complete_bytes']/control['complete_bytes'],
                verified_encode_time_ratio=entropy['verified_encode_seconds']/control['verified_encode_seconds'],
                isolated_decode_time_ratio=entropy['isolated_decode_seconds']/control['isolated_decode_seconds'])
            expected_comparisons[ratio,ref]=pair
            if ref=='selector-four':gates.append(dict(epsilon_ratio=ratio,comparison_complete=True,
                complete_byte_saving_fraction=pair['complete_byte_saving_fraction'],verified_encode_time_ratio=pair['verified_encode_time_ratio'],
                gate_met=pair['complete_byte_saving_fraction']>=.05 and pair['verified_encode_time_ratio']<=2,
                required_byte_saving_fraction=.05,maximum_verified_encode_time_ratio=2))
    assert {(p['epsilon_ratio'],p['reference']) for p in summary['comparisons']}==set(expected_comparisons)
    for p in summary['comparisons']:
        expected=expected_comparisons[p['epsilon_ratio'],p['reference']]
        assert set(p)==set(expected)
        for k,v in expected.items():same(p[k],v,('comparison',p['epsilon_ratio'],p['reference'],k))
    assert len(summary['engineering_gate'])==3
    for a,e in zip(summary['engineering_gate'],gates):
        for k,v in e.items():same(a[k],v,('gate',k))
    assert summary['engineering_gate_met_ceilings']==sum(g['gate_met'] for g in gates)
    assert summary['engineering_gate_unknown_ceilings']==0
    for filename,key in (('aggregate.csv','points'),('cases.csv','cases'),('comparisons.csv','comparisons')):
        check_csv(public/filename,summary[key])
    aggregate_rows=[[p['label'],f'{100*p["epsilon_ratio"]:.2g}%',f'{p["passing"]}/4',f'{p["complete_bytes"]:,}',
        fmt(p['bits_per_observed_position']),fmt(p['rms_percent_D0'],6),fmt(p['verified_encode_seconds']),fmt(p['isolated_decode_seconds'],4)] for p in summary['points']]
    case_rows=[[c['sample_id'],c['label'],f'{100*c["epsilon_ratio"]:.2g}%',c['status'],f'{c["complete_bytes"]:,}',
        fmt(c['rms_percent_D0'],6),fmt(c['max_over_epsilon'],5),fmt(c['verified_encode_seconds']),fmt(c['isolated_decode_seconds'],4),
        '—' if c['stored_control_vectors'] is None else f'{c["stored_control_vectors"]:,}',
        '—' if c['nonzero_rank_groups'] is None else f'{c["nonzero_rank_groups"]}/{c["groups"]}'] for c in summary['cases']]
    gate_rows=[[f'{100*g["epsilon_ratio"]:.2g}%',fmt(100*g['complete_byte_saving_fraction'],2)+'%',
        fmt(g['verified_encode_time_ratio'],2)+'×','yes' if g['gate_met'] else 'no'] for g in gates]
    page=Page();page.feed((public/'report.html').read_text());assert json.loads(''.join(page.jsonpieces))==summary
    assert not page.external_scripts and len(page.images)==2 and len(page.tables)==3
    assert page.tables[0][1:]==aggregate_rows and page.tables[1][1:]==gate_rows and page.tables[2][1:]==case_rows
    assert page.case_attrs==[str(c['epsilon_ratio']) for c in summary['cases']]
    for image,name in zip(page.images,('rd-performance','allocation-ablation')):
        prefix='data:image/svg+xml;base64,';assert image['src'].startswith(prefix)
        assert base64.b64decode(image['src'][len(prefix):],validate=True)==(public/'figures'/(name+'.svg')).read_bytes()
    markdown=[];labels={p['label'] for p in summary['points']}
    for line in (public/'README.md').read_text().splitlines():
        if line.startswith('|'):
            cells=[s.strip() for s in line.split('|')[1:-1]]
            if cells and cells[0] in labels:markdown.append(cells)
    assert markdown==aggregate_rows
    manifest=read(public/'source-manifest.json');assert manifest['schema']==1
    assert manifest['protocol_sha256']==summary['protocol_sha256'] and manifest['measured_source_zip_sha256']==science['source_snapshot_sha256']
    builder=BASE/'product/scripts/build_shared_knots_report.py';assert manifest['builder_sha256']==sha(builder)
    for name,spec in manifest['outputs'].items():
        path=(public/name).resolve();assert path.is_relative_to(public)
        assert path.stat().st_size==spec['bytes'] and sha(path)==spec['sha256'],name
    with zipfile.ZipFile(public/'evidence/study-metadata.zip') as archive:
        assert len(archive.namelist())==len(set(archive.namelist())) and set(archive.namelist())==set(manifest['inputs'])
        assert sum(i.file_size for i in archive.infolist())<=128<<20
        for name,spec in manifest['inputs'].items():
            assert not name.startswith('/') and '..' not in Path(name).parts
            data=archive.read(name);assert len(data)==spec['bytes'] and hashlib.sha256(data).hexdigest()==spec['sha256'],name
        for name in ('report.json','protocol.json','measured-source.zip'):
            assert hashlib.sha256(archive.read(name)).hexdigest()==sha(study/name)
        assert hashlib.sha256(archive.read('input-metadata/scientific-review.json')).hexdigest()==sha(science_path)
    receipt=dict(schema=1,status='pass',reviewer_source_sha256=sha(__file__),scientific_review_sha256=sha(science_path),
        public_source_manifest_sha256=sha(public/'source-manifest.json'),public_summary_sha256=sha(public/'summary.json'),
        aggregate_points_checked=18,case_rows_checked=72,paired_comparisons_checked=15,engineering_gate=gates,
        csv_cells_and_markdown_and_visible_html_checked=True,embedded_summary_exact=True,
        standalone_svg_images_exact=True,output_hashes_checked=len(manifest['outputs']),
        bundled_metadata_inputs_checked=len(manifest['inputs']),
        no_numerical_imports=True,no_source_array_loads=True,no_fits_or_decodes=True,
        one_cpu=True,address_space_bytes=384<<20,cpu_limit_seconds=90,wall_limit_seconds=120,
        elapsed_seconds=time.monotonic()-began,peak_individual_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    target=BASE/'validation/shared-report-review.json';target.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:receipt[k] for k in ('status','aggregate_points_checked','case_rows_checked','paired_comparisons_checked',
        'output_hashes_checked','bundled_metadata_inputs_checked','elapsed_seconds','peak_individual_rss_mib')},indent=2))

if __name__=='__main__':main()
