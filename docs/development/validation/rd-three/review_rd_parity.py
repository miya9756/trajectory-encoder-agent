"""Read-only source/data preflight for RD extension; no numerical imports/fits.

Run with --repo-root pointing to the exact product/measurement copy. The output
is suitable for pinning as immutable study evidence. Fresh anchor comparison
is deliberately a separate later receipt and must not rewrite this file.
"""
from pathlib import Path
import argparse
import ast
import collections
import gc
import hashlib
import io
import json
import os
import resource
import time
import zipfile


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def functions(source):
    return {n.name:n for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}


class PackingNames(ast.NodeTransformer):
    def visit_Name(self,node):
        names={'x':'X','clock':'clock','valid':'mask','ids':'track_ids','labels':'organ_labels'}
        return ast.copy_location(ast.Name(id=names.get(node.id,node.id),ctx=node.ctx),node)
    def visit_Subscript(self,node):
        if isinstance(node.value,ast.Name) and isinstance(node.slice,ast.Constant):
            if node.value.id=='definition' and node.slice.value in ('profile','options'):
                return ast.copy_location(ast.Name(id='method' if node.slice.value=='profile' else 'options',ctx=ast.Load()),node)
            if node.value.id=='LIMITS' and node.slice.value=='max_work_bytes':
                return ast.copy_location(ast.Name(id='budget',ctx=ast.Load()),node)
        return self.generic_visit(node)
    def visit_Constant(self,node):
        if type(node.value) is int and node.value==128:
            return ast.copy_location(ast.Name(id='batch_tracks',ctx=ast.Load()),node)
        return node


def assignment(function,name):
    for node in function.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):
            return node.value
    raise ValueError('Missing packing assignment '+name)


def run(args):
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS,(384<<20,384<<20))
    resource.setrlimit(resource.RLIMIT_CPU,(40,40))
    started=time.monotonic();root=args.repo_root.resolve(strict=True)
    bundle=root/'docs/benchmarks/matched-three-dataset/evidence/source-metadata.zip'
    if not bundle.is_file() or bundle.stat().st_size>64<<20:raise ValueError('Need bounded original evidence bundle')
    z=zipfile.ZipFile(bundle)
    if sum(i.file_size for i in z.infolist())>256<<20:raise ValueError('Legacy evidence exceeds metadata cap')
    protocols={c:json.loads(z.read(c+'/protocol.json')) for c in ('cloth','dt4d','growfields')}
    first=protocols['cloth'];old_sources=first['source_sha256']
    assert all(p['source_sha256']==old_sources for p in protocols.values()),'Main source cohorts differ'
    source_zip=zipfile.ZipFile(io.BytesIO(z.read('cloth/measured-source.zip')))
    assert set(source_zip.namelist())==set(old_sources)
    for name,h in old_sources.items():assert hashlib.sha256(source_zip.read(name)).hexdigest()==h,name
    equal=[];changed={};missing=[]
    current_hashes={}
    for name,h in old_sources.items():
        p=root/name
        if not p.is_file():missing.append(name);continue
        current_hashes[name]=sha(p)
        if current_hashes[name]==h:equal.append(name)
        else:changed[name]=dict(legacy=h,current=current_hashes[name])
    expected_changed={'benchmarks/growfields_study.py','trajectory_codec/temporal_lp.py','trajectory_common/capabilities.py'}
    assert not missing and set(changed)==expected_changed,(missing,changed)
    # Conservative explicit participating-module witness set. More modules
    # are also equal; these cover the public main encoders/decoders and shared
    # prediction, ordering, temporal, container, reference and runtime owners.
    required_equal=[
        'benchmarks/unified.py','benchmarks/matched_study.py','benchmarks/dt4d_study.py',
        'benchmarks/cloth_mesh.py','benchmarks/dt4d_data.py','benchmarks/component_study.py',
        'benchmarks/mdz_pipeline.py','benchmarks/mdz_reference.py','benchmarks/mdz_models.py',
        'benchmarks/mdz_ordered.py','benchmarks/mdz_ordered_models.py','benchmarks/sperr_models.py',
        'benchmarks/hrtc_reference.py','benchmarks/pfpl_reference.py','benchmarks/sperr_reference.py',
        'benchmarks/mixpiece_reference.py','benchmarks/observed_reference.py','benchmarks/growfields_bake.py',
        'trajectory_agent/mesh.py','trajectory_codec/api.py','trajectory_codec/container.py',
        'trajectory_codec/mesh_archive.py','trajectory_codec/_temporal_kernels.py','trajectory_codec/temporal.py',
        'trajectory_codec/temporal_layout.py','trajectory_codec/grouped_sparse.py','trajectory_codec/affine_field.py',
        'trajectory_codec/rigid_groups.py','trajectory_codec/baselines.py','trajectory_codec/motion_model.py',
        'trajectory_codec/search.py','trajectory_common/reference_encoding.py',
        'trajectory_common/reference_transport.py','trajectory_common/reference_runtime.py',
        'trajectory_common/reference_exec.py','trajectory_common/experiment_runtime.py','trajectory_common/contracts.py']
    assert set(required_equal)<=set(equal),sorted(set(required_equal)-set(equal))
    old_grow=source_zip.read('benchmarks/growfields_study.py').decode()
    new_grow=(root/'benchmarks/growfields_study.py').read_text()
    old_functions,new_functions=functions(old_grow),functions(new_grow)
    assert set(old_functions)==set(new_functions)
    unchanged_grow_functions=[]
    for name in old_functions:
        if name in ('encode_native','decode_native'):continue
        assert ast.dump(old_functions[name],include_attributes=False)==ast.dump(new_functions[name],include_attributes=False),name
        unchanged_grow_functions.append(name)
    assert first['methods']==protocols['dt4d']['methods']
    current_observed=(root/'trajectory_codec/observed_archive.py').read_text()
    new_encoder=functions(current_observed)['encode_candidate'];old_encoder=old_functions['encode_native']
    statements=[]
    for name in ('remaining','packets','native','identity','blob'):
        old=PackingNames().visit(assignment(old_encoder,name));new=assignment(new_encoder,name)
        a=ast.dump(old,include_attributes=False);b=ast.dump(new,include_attributes=False)
        assert a==b,'Native packing expression changed: '+name
        statements.append(dict(assignment=name,normalized_ast_sha256=hashlib.sha256(a.encode()).hexdigest(),equal=True))
    current_codec_names={p.relative_to(root).as_posix() for pkg in ('trajectory_agent','trajectory_codec','trajectory_common','benchmarks') for p in (root/pkg).glob('*.py')}
    added=sorted(current_codec_names-set(old_sources))
    # Original observations, route identities, exact clocks, topology, author
    # decoder executables and their recorded runtime dependencies all stay pinned.
    files={};data=[];choice={};old_studies={}
    for corpus,p in protocols.items():
        report=json.loads(z.read(corpus+'/report.json'))
        assert report['status']=='complete' and report['all_cases_passed']
        assert report['protocol']==p
        old_studies[corpus]=dict(path=str(args.legacy_studies/corpus),report_sha256=hashlib.sha256(z.read(corpus+'/report.json')).hexdigest(),protocol_sha256=hashlib.sha256(z.read(corpus+'/protocol.json')).hexdigest(),source_zip_sha256=hashlib.sha256(z.read(corpus+'/measured-source.zip')).hexdigest(),cases=len(report['rows']))
        ext=args.legacy_studies/corpus
        for name in ('report.json','protocol.json','measured-source.zip'):
            assert sha(ext/name)==hashlib.sha256(z.read(corpus+'/'+name)).hexdigest(),str(ext/name)
        counts=collections.Counter();by_bound=collections.defaultdict(collections.Counter)
        for row in report['rows']:
            if row['method']=='selector-four':
                label=row['metrics']['selected_label'];counts[label]+=1;by_bound[str(row['epsilon_ratio'])][label]+=1
                assert all(e['selected_label']==label for e in row['encode_repetitions'])
        choice[corpus]=dict(first_accepted_choices=dict(counts),by_bound={k:dict(v) for k,v in by_bound.items()},count_repetitions_as_independent=False)
        for author in p['authors'].values():files.update(author['decoder_files_sha256'])
        for s in p['samples']:
            if 'source_files' in s:
                files.update({v['path']:v['sha256'] for v in s['source_files'].values()})
            else:files.update({str(Path(s['positions_path']).parent/n):v['sha256'] for n,v in s['prepared_files'].items()})
            data.append(dict(dataset=corpus,id=s['id'],shape=s['shape'],initial_bbox_diagonal=s['initial_bbox_diagonal']))
        del report;gc.collect()
    assert len(files)==61,len(files)
    for name,h in files.items():assert Path(name).is_file() and sha(name)==h,name
    methods=args.methods.resolve(strict=True);config=json.loads(methods.read_text())
    assert sha(methods)==first['methods_config_sha256']
    for c in protocols.values():assert c['authors']==first['authors']
    calibration=config['calibration_evidence_sha256']
    assert len(calibration)==7
    for name,h in calibration.items():assert sha(name)==h,name
    grow=protocols['growfields']['samples'][0]
    assert grow['shape']==[2981,97,3] and grow['visible_positions']==236045
    assert grow['initial_bbox_diagonal']==101.59707538909203
    receipt=dict(schema=1,status='pass',status_scope='Pre-measurement source/data parity; fresh GrowFields anchor comparison remains separately required',
        legacy_bundle=dict(path=str(bundle),sha256=sha(bundle)),legacy_studies=old_studies,
        methods_config=dict(path=str(methods),sha256=sha(methods)),calibration_evidence_sha256=calibration,
        verified_input_dependency_sha256=files,verified_input_dependency_files=len(files),data=data,
        source_parity=dict(legacy_inventory_count=len(old_sources),legacy_inventory=old_sources,current_hashes=current_hashes,
            byte_equal=sorted(equal),explicit_participating_modules_byte_equal=required_equal,changed=changed,new_modules=added,
            classifications={
                'trajectory_codec/temporal_lp.py':'Changed experimental LP proposal backend; no mesh/Grow main catalogue profile selects it',
                'trajectory_common/capabilities.py':'Changed static descriptive metadata; it does not encode or decode main catalogue packets',
                'benchmarks/growfields_study.py':'Native transport entry points now delegate to observed_archive; definitions and normalized packing expressions agree; stricter validation is not a numerical parity theorem'}),
        grow_native_packing=dict(all_normalized_expressions_equal=True,statements=statements,
            old_encoder='benchmarks.growfields_study:encode_native',new_encoder='trajectory_codec.observed_archive:encode_candidate',
            unchanged_other_grow_functions=sorted(unchanged_grow_functions),
            current_observed_archive_sha256=sha(root/'trajectory_codec/observed_archive.py'),batch_tracks=128,common_work_bytes=256<<20,
            variable_mapping=dict(x='X',valid='mask',ids='track_ids',labels='organ_labels',definition_profile='method',definition_options='options',LIMITS_max_work_bytes='budget',literal_128='batch_tracks'),
            scope='Source-level equality of five encoding expressions on already valid original arrays; current validator/record class has additional checks',
            fresh_epsilon_half_anchor_required=True,fresh_epsilon_half_anchor_checked=False,
            native_anchor_expectation='Exact plain archive SHA/bytes and decoded content/audits when controls/options match',
            author_anchor_expectation='Fresh accepted source audit; retain original byte/error ranges and any valid nondeterminism without falsely failing the method'),
        approved_rd_plan=dict(mesh_ratios=[.0001,.0002,.0005,.00075,.001],mesh_reused_ratios=[.0001,.0005,.001],mesh_new_ratios=[.0002,.00075],mesh_fields_per_corpus=6,mesh_profiles=12,
            grow_absolute_epsilons=[.125,.25,.5,1.,2.],grow_profiles=13,grow_transports=['plain','compact'],mesh_compaction=False,
            new_encode_repetitions=1,new_decode_repetitions=3,decode_warmups=1,historical_encode_repetitions=3,
            timing_mix_forbidden=True,lossless_wrapping_is_not_a_new_fit=True),
        legacy_selector_choices=choice,
        observed_rate_axis='8 * complete_archive_bytes / observed_3D_positions',
        distortion_axis='100 * sqrt(sum(n_i*(RMS_i/D0_i)^2)/sum(n_i)); actual decoded source-dtype RMS',
        numerical_imports=False,numerical_fits=False,elapsed_seconds=time.monotonic()-started)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(dict(status='pass',receipt=str(args.output),source_files_equal=len(equal),changed_files=list(changed),input_dependencies=len(files),calibration_files=len(calibration),packing_expressions=5,elapsed_seconds=receipt['elapsed_seconds']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root',type=Path,default=Path.cwd())
    p.add_argument('--legacy-studies',type=Path,default=Path('/home/mingyang/Documents/Codex/2026-10-27/i-s/work/matched-three-round/studies'))
    p.add_argument('--methods',type=Path,default=Path('/home/mingyang/Documents/Codex/2026-10-27/i-s/work/unified-benchmark/methods.json'))
    p.add_argument('--output',type=Path,default=Path(__file__).with_name('parity.json'))
    run(p.parse_args())
