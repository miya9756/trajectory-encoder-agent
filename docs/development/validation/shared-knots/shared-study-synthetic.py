"""Six-arm worker smoke test on generated geometry; never a held-out result."""
from pathlib import Path
import fcntl
import json
import os
import sys
import time

BASE = Path(__file__).resolve().parents[1]
PRODUCT = BASE/'product'
sys.path.insert(0, str(PRODUCT))
from trajectory_common import experiment_runtime as rt
from benchmarks import shared_knots_study as study, unified

rt.install_limits(limits=study.LIMITS, parent_cpu_seconds=300)
OUT = BASE/'validation/shared-study-synthetic'
if OUT.exists():
    raise ValueError('Synthetic smoke needs a fresh directory')
OUT.mkdir()
os.environ['NUMBA_CACHE_DIR'] = str(OUT/'numba-cache')
began = time.monotonic()
with rt.LOCK.open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    import numpy as np
    t = np.linspace(0, .4, 12, dtype=np.float64)
    x = np.empty((32, 12, 3), np.float32)
    for i in range(32):
        x[i, :, 0] = i % 4 + .2*t + .05*t*t
        x[i, :, 1] = i // 4 + .1*t*t
        x[i, :, 2] = (i % 4)*.001 + .03*t*t*t
    faces = []
    for row in range(7):
        for col in range(3):
            a = row*4+col
            faces.extend([[a, a+1, a+4], [a+1, a+5, a+4]])
    faces = np.asarray(faces, np.uint32)
    initial = x[:, 0].astype(np.float64)
    diagonal = float(np.linalg.norm(initial.max(axis=0)-initial.min(axis=0)))
    files = {}
    for name, value in [('X.npy', x), ('times.npy', t), ('triangles.npy', faces)]:
        path = OUT/name; np.save(path, value, allow_pickle=False)
        files[name] = dict(bytes=path.stat().st_size, sha256=rt.sha(path))
    sample = dict(id='synthetic-shared-smoke', split='evaluation', corpus='dt4d',
        shape=list(x.shape), dtype=x.dtype.str, initial_bbox_diagonal=diagonal,
        raw_geometry_bytes=int(x.nbytes+t.nbytes+faces.nbytes), prepared_files=files,
        positions_path=str(OUT/'X.npy'), times_path=str(OUT/'times.npy'),
        triangles_path=str(OUT/'triangles.npy'),
        sourceidentity=dict(kind='generated synthetic; not an unseen-source claim'))
    methods_path = BASE.parent/'unified-benchmark/methods.json'
    methods = study.definitions()
    authors, evidence = unified.validate_authors(json.loads(methods_path.read_text()), methods)
    evidence.update(study.prepared_evidence([sample])); evidence[str(methods_path)] = rt.sha(methods_path)
    sources = unified.source_hashes()
    plan = dict(purpose='Generated32x12 synthetic worker integration only; not part of72 real cases',
        source_sha256=sources, sample=sample, methods=methods, limits=study.LIMITS,
        expected_cases=6, epsilon_ratio=.0005, numerical_holdout_arrays_loaded=False)
    rt.dump(OUT/'protocol.json', plan)
    evidence[str(OUT/'protocol.json')] = rt.sha(OUT/'protocol.json')
    rows = []
    for index, method in enumerate(methods):
        entry = dict(phase='encode', definition=methods[method], authors=authors, evidence_sha256=evidence)
        a = rt.run_trial(OUT, index*2, method, 'encode', sample, .0005, entry, sources,
            root=PRODUCT, worker_module='benchmarks.shared_knots_study', limits=study.LIMITS)
        b = None
        if a['status'] == 'pass':
            entry = dict(entry, phase='decode', **{key:a[key] for key in
                ('archive_path', 'archive_sha256', 'complete_bytes', 'encode_decoded_sha256')})
            b = rt.run_trial(OUT, index*2+1, method, 'decode', sample, .0005, entry, sources,
                root=PRODUCT, worker_module='benchmarks.shared_knots_study', limits=study.LIMITS)
        row = study.merge_case(a, b); rows.append(row)
        rt.dump(OUT/'report.json', dict(plan=plan, rows=rows))
        print(json.dumps(dict(method=method, status=row['status'], complete_bytes=row['complete_bytes'])), flush=True)
    passed = len(rows) == 6 and all(row['status'] == 'pass' for row in rows)
    result = dict(status='pass' if passed else 'failed', purpose=plan['purpose'],
        expected_cases=6, passed_cases=sum(row['status']=='pass' for row in rows),
        elapsed_seconds=time.monotonic()-began, original_holdout_arrays_loaded=False,
        numerical_source_unchanged=unified.source_hashes()==sources,
        limits=study.LIMITS, max_individual_process_rss_mib=max(
            process.get('max_individual_process_rss_mib', 0)
            for row in rows for process in (row['encode_process'], row.get('decode_process')) if process),
        study_protocol_sha256=rt.sha(OUT/'protocol.json'))
    rt.dump(BASE/'validation/shared-study-synthetic.json', result)
    print(json.dumps(result), flush=True)
    raise SystemExit(not passed)
