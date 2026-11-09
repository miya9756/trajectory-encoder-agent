"""Prove that report regeneration only normalizes SVG line whitespace."""
from pathlib import Path
import base64
import gzip
import hashlib
import json
import os
import resource
import signal
import time

BASE=Path(__file__).resolve().parents[1]
PUBLIC=BASE/'product/docs/benchmarks/shared-temporal-knots'
V=BASE/'validation'

def sha(data):return hashlib.sha256(data).hexdigest()

def main():
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20));resource.setrlimit(resource.RLIMIT_CPU,(30,30));signal.alarm(60)
    began=time.monotonic()
    old_bytes=(V/'source-manifest-before-svg.json').read_bytes();old=json.loads(old_bytes)
    new_bytes=(PUBLIC/'source-manifest.json').read_bytes();new=json.loads(new_bytes)
    prior_review=json.loads((V/'shared-report-review-before-svg.json').read_text())
    final_review=json.loads((V/'shared-report-review.json').read_text())
    assert sha(old_bytes)==prior_review['public_source_manifest_sha256']
    assert sha(new_bytes)==final_review['public_source_manifest_sha256']
    assert old['inputs']==new['inputs'] and set(old['outputs'])==set(new['outputs'])
    assert old['protocol_sha256']==new['protocol_sha256'] and old['measured_source_zip_sha256']==new['measured_source_zip_sha256']
    assert prior_review['scientific_review_sha256']==final_review['scientific_review_sha256']
    assert final_review['scientific_review_sha256']==sha((V/'shared-study-review.json').read_bytes())
    changed=[name for name in sorted(old['outputs']) if old['outputs'][name]!=new['outputs'][name]]
    expected=['figures/allocation-ablation.svg','figures/rd-performance.svg','report.html']
    assert changed==expected,changed
    old_html=gzip.decompress((V/'report-before-svg.html.gz').read_bytes())
    assert sha(old_html)==old['outputs']['report.html']['sha256']
    expected_html=old_html
    svg_proofs=[]
    for stem in ('rd-performance','allocation-ablation'):
        name='figures/'+stem+'.svg'
        before=gzip.decompress((V/(stem+'-before-svg.svg.gz')).read_bytes())
        after=(PUBLIC/name).read_bytes()
        assert sha(before)==old['outputs'][name]['sha256']
        assert sha(after)==new['outputs'][name]['sha256']
        normalized=('\n'.join(line.rstrip() for line in before.decode('utf-8').splitlines())+'\n').encode('utf-8')
        assert normalized==after
        old64=base64.b64encode(before);new64=base64.b64encode(after)
        assert expected_html.count(old64)==1
        expected_html=expected_html.replace(old64,new64)
        svg_proofs.append(dict(path=name,before_sha256=sha(before),after_sha256=sha(after),
            before_bytes=len(before),after_bytes=len(after),exact_line_rstrip_only=True))
    assert expected_html==(PUBLIC/'report.html').read_bytes()
    stable=[name for name in sorted(old['outputs']) if name not in expected]
    assert len(stable)==8
    for name in stable:
        assert sha((PUBLIC/name).read_bytes())==old['outputs'][name]['sha256']
    receipt=dict(schema=1,status='pass',reviewer_source_sha256=sha(Path(__file__).read_bytes()),
        prior_source_manifest_sha256=sha(old_bytes),new_source_manifest_sha256=sha(new_bytes),
        scientific_review_sha256=final_review['scientific_review_sha256'],
        changed_public_outputs=changed,unchanged_public_outputs=stable,
        input_inventory_unchanged=True,all_scientific_json_csv_evidence_and_png_byte_identical=True,
        svg_changes=svg_proofs,html_exactly_old_document_with_two_reembedded_normalized_svgs=True,
        no_numerical_imports=True,no_source_array_loads=True,no_fits_or_decodes=True,
        one_cpu=True,address_space_bytes=128<<20,cpu_limit_seconds=30,wall_limit_seconds=60,
        elapsed_seconds=time.monotonic()-began,peak_individual_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (V/'shared-svg-normalization-review.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:receipt[k] for k in ('status','changed_public_outputs','unchanged_public_outputs','elapsed_seconds','peak_individual_rss_mib')},indent=2))

if __name__=='__main__':main()
