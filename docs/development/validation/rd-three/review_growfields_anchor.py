"""Compare fresh epsilon=.5 GrowFields witnesses with immutable old records.

Metadata-only: no numerical imports, fitting, decoding or source-array loads.
Do not run until the fresh report has all thirteen .5 cases. Write a NEW receipt
rather than modifying source/data preflight evidence pinned by running jobs.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import resource
import zipfile


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def read(path):
    if path.stat().st_size>64<<20:raise ValueError('Anchor report exceeds metadata cap')
    return json.loads(path.read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root',type=Path,default=Path.cwd())
    p.add_argument('--fresh-report',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path(__file__).with_name('growfields-anchor.json'))
    a=p.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS,(384<<20,384<<20));resource.setrlimit(resource.RLIMIT_CPU,(30,30))
    bundle=a.repo_root/'docs/benchmarks/matched-three-dataset/evidence/source-metadata.zip'
    z=zipfile.ZipFile(bundle);old=json.loads(z.read('growfields/report.json'))
    old_wrap=json.loads(z.read('framing/report.json'))
    if a.fresh_report.stat().st_size>64<<20:raise ValueError('Fresh report exceeds metadata cap')
    fresh_bytes=a.fresh_report.read_bytes();fresh=json.loads(fresh_bytes);byprevious={r['method']:r for r in old['rows']}
    anchors=[r for r in fresh['rows'] if r['epsilon']==.5]
    if len(anchors)!=13 or len({r['method'] for r in anchors})!=13:
        raise ValueError('Need all thirteen completed fresh .5 cases; partial anchor is not a pass')
    assert {r['method'] for r in anchors}==set(byprevious)
    oldp=old['protocol'];newp=fresh['protocol']
    assert newp['corpus']=='growfields' and newp['methods']==oldp['methods'] and newp['authors']==oldp['authors']
    for key in ('shape','source_files','visible_positions','total_positions','initial_bbox_diagonal'):
        assert newp['samples'][0][key]==oldp['samples'][0][key],key
    w={r['method']:r for r in old_wrap['rows']};comparisons=[]
    required=('audit_passed','full_coverage','exact_original_timestamps','exact_original_identities',
              'exact_original_visibility','exact_original_organ_labels','hidden_samples_are_nan')
    for r in sorted(anchors,key=lambda r:r['method']):
        o=byprevious[r['method']];quality=r['independent_audit'];oq=o['independent_audit']
        assert r['status']=='pass' and r['source_loaded_after_all_decode_timers']
        assert all(quality[k] is True for k in required)
        assert quality['source_dtype']=='float32' and quality['visible_samples']==236045
        assert 0<=quality['max_error']<=.5
        assert len(r['encode_repetitions'])==1 and len(r['decode_repetitions'])==3
        fresh_digest=r.get('encode_decoded_sha256') or r['decode_repetitions'][0]['decoded_sha256']
        assert all(q['decoded_sha256']==fresh_digest for q in r['decode_repetitions'])
        assert r['warmup_decoded_sha256']==fresh_digest
        compact=r['compact']
        compact_valid=(compact.get('status')=='pass' and compact.get('decoded_bitwise_equal') is True
            and compact.get('exact_inner_bytes') is True and compact.get('source_loaded_after_all_decode_timers') is True)
        if compact_valid:
            assert len(compact['decode_repetitions'])==3
            assert all(q['decoded_sha256']==fresh_digest for q in compact['decode_repetitions'])
            assert compact['independent_audit']['decoded_sha256']==fresh_digest
        byte_same=r['complete_bytes']==o['complete_bytes'] and r['archive_sha256']==o['archive_sha256']
        decoded_same=fresh_digest==o['warmup_decoded_sha256']
        error_same=all(quality[k]==oq[k] for k in ('max_error','rms_error','p99_error','visible_samples'))
        native=newp['methods'][r['method']]['module']=='native-observed'
        historical_bytes=[v['complete_bytes'] for v in o['encode_repetitions']]
        historical_errors={k:[v['audit'][k] for v in o['encode_repetitions']] for k in ('max_error','rms_error')}
        comparisons.append(dict(method=r['method'],native=native,plain_complete_bytes=r['complete_bytes'],old_first_bytes=o['complete_bytes'],
            plain_archive_sha256=r['archive_sha256'],old_first_archive_sha256=o['archive_sha256'],
            exact_first_plain_packet=byte_same,exact_old_decoded_content=decoded_same,exact_old_error_values=error_same,
            old_byte_repetition_range=[min(historical_bytes),max(historical_bytes)],
            fresh_bytes_within_old_range=min(historical_bytes)<=r['complete_bytes']<=max(historical_bytes),
            historical_errors=historical_errors,fresh_errors={k:quality[k] for k in ('max_error','rms_error')},
            old_decoded_sha256=o['warmup_decoded_sha256'],fresh_decoded_sha256=fresh_digest,
            compact_valid=compact_valid,compact_bytes=compact.get('complete_bytes'),
            compact_archive_sha256=compact.get('archive_sha256'),
            exact_old_compact_packet=(compact.get('complete_bytes')==w[r['method']]['complete_bytes'] and compact.get('archive_sha256')==w[r['method']]['archive_sha256']) if compact_valid else None,
            passed=(byte_same and decoded_same and error_same and compact_valid) if native else compact_valid,
            author_nondeterminism_policy='Record any accepted new byte/error variation; exact old first packet is not required for author cores'))
    native=[r for r in comparisons if r['native']]
    assert len(native)==8
    passed=all(r['passed'] for r in comparisons)
    # Preserve exactly the observed anchor inputs even if a running study adds
    # later operating points to its atomic report after this metadata read.
    a.output.parent.mkdir(parents=True,exist_ok=True)
    snapshot_path=a.output.with_name(a.output.stem+'-input.json')
    snapshot=dict(schema=1,protocol=newp,anchor_rows=anchors,source_report_status=fresh['status'],source_report_sha256=hashlib.sha256(fresh_bytes).hexdigest())
    snapshot_path.write_text(json.dumps(snapshot,indent=2,sort_keys=True)+'\n')
    result=dict(schema=1,status='pass' if passed else 'failed',scope='Fresh absolute epsilon=.5 anchor; native exact legacy packet/content/source-error check, valid authored variations allowed; compact source-free equality required',
        legacy_bundle_sha256=sha(bundle),fresh_report=dict(path=str(a.fresh_report.resolve()),sha256_at_read=hashlib.sha256(fresh_bytes).hexdigest()),anchor_input_snapshot=dict(path=str(snapshot_path.resolve()),sha256=sha(snapshot_path)),
        old_report_sha256=hashlib.sha256(z.read('growfields/report.json')).hexdigest(),
        native_cases=8,native_exact_legacy_matches=sum(r['passed'] for r in native),author_cases=5,all_author_fresh_valid=all(r['passed'] for r in comparisons if not r['native']),
        compact_cases_passed=sum(r['compact_valid'] for r in comparisons),comparisons=comparisons,
        numerical_imports=False,numerical_fits=False,decodes_run=False,source_arrays_loaded=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(status=result['status'],receipt=str(a.output),native_exact_matches=result['native_exact_legacy_matches'],compact_passed=result['compact_cases_passed']),indent=2))
    return 0 if passed else 2


if __name__=='__main__':raise SystemExit(main())
