"""Bounded complete preparation from the pre-geometry, subject-disjoint plan."""
from pathlib import Path
import fcntl
import hashlib
import json
import math
import os
import resource
import signal
import struct
import sys
import time

BASE = Path(__file__).resolve().parents[1]
PLAN = BASE/'holdout-plan.json'
EXPECTED_PLAN = 'ec54b2e3aec6b1cb34a8a905b132d36c8289cd4f8d762fc54927ef0a906cd6c2'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

with open('/tmp/trajectory-baseline-one-build.lock', 'a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT'):
        os.environ[key] = '1'
    resource.setrlimit(resource.RLIMIT_AS, (384 << 20, 384 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
    signal.alarm(120)
    began = time.monotonic()
    assert sha(PLAN) == EXPECTED_PLAN
    plan = json.loads(PLAN.read_text())
    assert plan['status'] == 'frozen-before-coordinate-decoding-and-compression'
    audit_path = BASE/'validation/holdout-audit.json'
    assert sha(audit_path) == plan['audit_sha256']
    audit = json.loads(audit_path.read_text())
    assert audit['status'] == 'pass' and audit['selected'] == plan['selected']
    assert not audit['geometry_arrays_loaded'] and not audit['compression_results_used_for_selection']
    assert len(plan['selected']) == 4
    predicted = sum(s['vertices']*s['frames']*12+s['triangles']*12+s['frames']*8+4096 for s in plan['selected'])
    assert predicted + (2 << 20) < 256 << 20
    out = BASE/'prepared'
    assert not out.exists(), 'Preparation requires a new directory'
    out.mkdir()
    # Numerical imports follow the full resource setup and immutable plan check.
    import numpy as np
    from numpy.lib.format import open_memmap
    sys.path.insert(0, str(BASE/'product'))
    from benchmarks.dt4d_data import validate_prepared_sample
    samples = []
    for row in plan['selected']:
        source = Path(row['path'])
        assert not source.is_symlink() and source.stat().st_size == row['source_bytes']
        assert sha(source) == row['source_sha256']
        n, t, nf = row['vertices'], row['frames'], row['triangles']
        folder = out/row['id']; folder.mkdir()
        with source.open('rb') as stream:
            assert struct.unpack('<iii', stream.read(12)) == (t, n, nf)
            initial = np.fromfile(stream, '<f4', n*3).reshape(n,3)
            faces = np.fromfile(stream, '<i4', nf*3).reshape(nf,3)
            assert np.all(np.isfinite(initial)) and np.all((faces >= 0) & (faces < n))
            x = open_memmap(folder/'X.npy', mode='w+', dtype='<f4', shape=(n,t,3))
            x[:,0] = initial
            for frame in range(1,t):
                offset = np.fromfile(stream, '<f4', n*3).reshape(n,3)
                assert np.all(np.isfinite(offset))
                x[:,frame] = np.add(initial, offset, dtype=np.float32)
                assert np.all(np.isfinite(x[:,frame]))
            assert stream.tell() == row['source_bytes']
            x.flush(); del x
        assert sha(source) == row['source_sha256']
        np.save(folder/'times.npy', np.arange(t,dtype=np.float64), allow_pickle=False)
        np.save(folder/'triangles.npy', faces.astype(np.uint32), allow_pickle=False)
        diagonal = float(np.hypot.reduce(np.ptp(initial.astype(np.float64),axis=0)))
        assert math.isfinite(diagonal) and diagonal > 0
        sample = dict(id=row['id'], split='evaluation', corpus='dt4d', subject=row['subject'],
            dtype='<f4', shape=[n,t,3], faces=nf, all_vertices_and_frames_retained=True,
            source_anime_path=str(source), source_anime_sha256=row['source_sha256'],
            source_header=dict(frames=t,vertices=n,triangles=nf),
            sourceidentity=dict(id=row['id'],subject=row['subject'],path=str(source),sha256=row['source_sha256']),
            positions_path=str(folder/'X.npy'), times_path=str(folder/'times.npy'),
            triangles_path=str(folder/'triangles.npy'), initial_bbox_diagonal=diagonal,
            raw_geometry_bytes=n*t*12+t*8+nf*12,
            prepared_files={name:dict(bytes=(folder/name).stat().st_size,sha256=sha(folder/name))
                for name in ('X.npy','times.npy','triangles.npy')},
            clock_semantics=plan['recipe']['clock'], unseen_basis=row['unseen_basis'])
        validate_prepared_sample(sample)
        samples.append(sample)
        assert sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) < 256 << 20
        print(json.dumps({'id':row['id'],'shape':sample['shape'],'D0':diagonal,'status':'prepared'}),flush=True)
    manifest = dict(schema=1,status='frozen',dataset=plan['dataset'],samples=samples,
        holdout_receipt_sha256=sha(audit_path),holdout_plan_sha256=EXPECTED_PLAN,
        holdout_recipe_sha256=plan['recipe_sha256'],round_plan_sha256=sha(BASE/'round-plan.json'),
        preparation_source_sha256=sha(__file__),numpy_version=np.__version__,
        preparation='Complete float32 initial coordinates plus independent float32 offsets; original row/frame/triangle order',
        all_vertices_and_frames_retained=True)
    target = out/'manifest.json'
    target.write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    u=resource.getrusage(resource.RUSAGE_SELF)
    receipt=dict(status='pass',manifest_path=str(target),manifest_sha256=sha(target),
        holdout_plan_sha256=EXPECTED_PLAN,holdout_audit_sha256=sha(audit_path),
        elapsed_seconds=time.monotonic()-began,cpu_seconds=u.ru_utime+u.ru_stime,
        peak_individual_rss_mib=u.ru_maxrss/1024,address_space_bytes=384<<20,
        cpu_limit_seconds=90,wall_limit_seconds=120,one_cpu=True,
        disk_bytes=sum(f.stat().st_size for f in out.rglob('*') if f.is_file()),
        original_fields=len(samples),fit_calls=0,all_vertices_and_frames_retained=True)
    (BASE/'validation/preparation.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps(receipt),flush=True)
