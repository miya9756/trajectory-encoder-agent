"""Independent full source-to-NPY preparation review; no compressor calls."""
from pathlib import Path
import fcntl
import hashlib
import json
import math
import os
import resource
import signal
import struct
import time

BASE = Path(__file__).resolve().parents[1]
EXPECTED_MANIFEST = '5eacaf98087be6aabc6508d6898b6768aa516670f87fd7729d818da68cf82a74'
EXPECTED_PLAN = 'ec54b2e3aec6b1cb34a8a905b132d36c8289cd4f8d762fc54927ef0a906cd6c2'
EXPECTED_AUDIT = 'b10da0281636ab50992a8dcdb473e5ce10384455794342b81ecf721663e2561d'
OLD_MANIFEST = BASE.parent/'mesh-sequence-round/prepared/manifest.json'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def read(path, maximum=16 << 20):
    path = Path(path)
    assert path.is_file() and not path.is_symlink() and path.stat().st_size <= maximum, path
    return json.loads(path.read_text())

def main():
    with open('/tmp/trajectory-baseline-one-build.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
                    'NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT'):
            os.environ[key] = '1'
        resource.setrlimit(resource.RLIMIT_AS, (384 << 20, 384 << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
        signal.alarm(120)
        began = time.monotonic()
        manifest_path = BASE/'prepared/manifest.json'
        plan_path = BASE/'holdout-plan.json'
        audit_path = BASE/'validation/holdout-audit.json'
        assert sha(manifest_path) == EXPECTED_MANIFEST
        assert sha(plan_path) == EXPECTED_PLAN
        assert sha(audit_path) == EXPECTED_AUDIT
        manifest, plan, audit = read(manifest_path), read(plan_path), read(audit_path)
        recipe_path = BASE/'holdout-selection-recipe.json'
        recipe = read(recipe_path)
        assert plan['recipe'] == recipe == audit['recipe']
        assert sha(recipe_path) == plan['recipe_sha256'] == manifest['holdout_recipe_sha256']
        assert plan['audit_sha256'] == manifest['holdout_receipt_sha256'] == EXPECTED_AUDIT
        assert manifest['holdout_plan_sha256'] == EXPECTED_PLAN
        assert manifest['round_plan_sha256'] == sha(BASE/'round-plan.json')
        assert manifest['all_vertices_and_frames_retained'] is True
        assert manifest['status'] == 'frozen'
        assert plan['selected'] == audit['selected'] and len(plan['selected']) == 4
        assert [r['id'] for r in manifest['samples']] == [r['id'] for r in plan['selected']]
        preparation_source = BASE/'validation/prepare_holdout.py'
        assert manifest['preparation_source_sha256'] == sha(preparation_source)
        preparation = read(BASE/'validation/preparation.json')
        assert preparation['status'] == 'pass' and preparation['manifest_sha256'] == EXPECTED_MANIFEST
        assert preparation['holdout_audit_sha256'] == EXPECTED_AUDIT

        old = read(OLD_MANIFEST)
        old_x = {r['prepared_files']['X.npy']['sha256'] for r in old['samples']}
        old_raw = {r['source_anime_sha256'] for r in old['samples']}
        prior_subjects = set(audit['previous_humanoid_subjects'])
        assert prior_subjects == {'AJ', 'TY', 'arissa'}
        eligible = [r for r in audit['header_inventory'] if r['header_eligible']
                    and r['group'] == 'humanoids' and r['id'] not in audit['previous_prepared_or_measured_ids']
                    and r['id'].split('_', 1)[0] not in prior_subjects]
        subjects = sorted({r['id'].split('_', 1)[0] for r in eligible})[:4]
        recalculated = [min((r for r in eligible if r['id'].split('_', 1)[0] == subject),
                           key=lambda r: (r['frames'], r['id']))['id'] for subject in subjects]
        assert recalculated == [r['id'] for r in plan['selected']]
        assert len(set(subjects)) == 4 and set(subjects).isdisjoint(prior_subjects)

        # Independent reader uses double-precision addition followed by an f32
        # cast; it does not import the producer or its validate_prepared_sample.
        import numpy as np
        records = []
        for chosen, sample in zip(plan['selected'], manifest['samples']):
            source = Path(chosen['path'])
            n, frames, nf = chosen['vertices'], chosen['frames'], chosen['triangles']
            assert sample['shape'] == [n, frames, 3] and sample['dtype'] == '<f4'
            assert sample['subject'] == chosen['subject'] and sample['corpus'] == 'dt4d'
            assert sample['split'] == 'evaluation' and sample['faces'] == nf
            assert sample['all_vertices_and_frames_retained'] is True
            assert sample['source_anime_path'] == str(source)
            assert chosen['source_sha256'] == sample['source_anime_sha256'] == sha(source)
            assert sha(source) not in old_raw and sample['subject'] not in prior_subjects
            identity = dict(id=chosen['id'], path=str(source), sha256=chosen['source_sha256'], subject=chosen['subject'])
            assert sample['sourceidentity'] == identity
            assert sample['source_header'] == dict(frames=frames, vertices=n, triangles=nf)
            paths = {name:Path(sample[key]) for name, key in
                     (('X.npy','positions_path'),('times.npy','times_path'),('triangles.npy','triangles_path'))}
            for name, path in paths.items():
                assert path.is_file() and not path.is_symlink() and path.name == name
                assert path.stat().st_size == sample['prepared_files'][name]['bytes']
                assert sha(path) == sample['prepared_files'][name]['sha256']
            assert sample['prepared_files']['X.npy']['sha256'] not in old_x
            x = np.load(paths['X.npy'], mmap_mode='r', allow_pickle=False)
            times = np.load(paths['times.npy'], mmap_mode='r', allow_pickle=False)
            faces = np.load(paths['triangles.npy'], mmap_mode='r', allow_pickle=False)
            assert x.dtype.str == '<f4' and x.shape == (n,frames,3) and x.flags.c_contiguous
            assert times.dtype.str == '<f8' and times.shape == (frames,)
            assert times.tobytes() == np.arange(frames,dtype='<f8').tobytes()
            assert faces.dtype.str == '<u4' and faces.shape == (nf,3)
            frame_hashes = []
            with source.open('rb') as stream:
                assert struct.unpack('<iii',stream.read(12)) == (frames,n,nf)
                base = np.frombuffer(stream.read(n*3*4),dtype='<f4').reshape(n,3).copy()
                source_faces = np.frombuffer(stream.read(nf*3*4),dtype='<i4').reshape(nf,3)
                assert np.all(np.isfinite(base)) and np.all((source_faces >= 0)&(source_faces < n))
                assert source_faces.astype('<u4').tobytes() == faces.tobytes()
                assert x[:,0].tobytes() == base.tobytes()
                frame_hashes.append(hashlib.sha256(x[:,0].tobytes()).hexdigest())
                for frame in range(1,frames):
                    delta = np.frombuffer(stream.read(n*3*4),dtype='<f4').reshape(n,3)
                    assert np.all(np.isfinite(delta))
                    expected = (base.astype(np.float64) + delta.astype(np.float64)).astype('<f4')
                    actual = x[:,frame]
                    assert np.all(np.isfinite(actual)) and actual.tobytes() == expected.tobytes(), (sample['id'],frame)
                    frame_hashes.append(hashlib.sha256(actual.tobytes()).hexdigest())
                assert stream.tell() == chosen['source_bytes'] == source.stat().st_size
                assert stream.read(1) == b''
            ranges = base.astype(np.float64).max(axis=0)-base.astype(np.float64).min(axis=0)
            canonical_d0 = float(np.hypot.reduce(ranges))
            independent_hypot = math.hypot(*map(float,ranges))
            assert canonical_d0 == sample['initial_bbox_diagonal']
            assert abs(independent_hypot-canonical_d0) <= 2*math.ulp(canonical_d0)
            assert sample['raw_geometry_bytes'] == n*frames*12+frames*8+nf*12
            assert sha(source) == chosen['source_sha256']
            for name, path in paths.items():
                assert sha(path) == sample['prepared_files'][name]['sha256']
            records.append(dict(id=sample['id'], subject=sample['subject'], shape=list(x.shape),
                faces=nf, observed_xyz_positions=n*frames, all_frames_checked=frames,
                source_sha256=sha(source), prepared_files=sample['prepared_files'],
                source_positions_bitwise_equal=True, source_faces_bitwise_equal=True,
                exact_frame_clock=True, C_order_float32=True, D0=canonical_d0,
                independent_math_hypot_D0=independent_hypot, decoded_frame_sha256=frame_hashes,
                distinct_from_prior_source_and_prepared_hashes=True))
            del x, times, faces, base, source_faces
        assert sha(manifest_path) == EXPECTED_MANIFEST and sha(plan_path) == EXPECTED_PLAN
        assert sha(audit_path) == EXPECTED_AUDIT
        u = resource.getrusage(resource.RUSAGE_SELF)
        receipt = dict(schema=1,status='pass',manifest_sha256=EXPECTED_MANIFEST,
            holdout_receipt_sha256=EXPECTED_AUDIT,holdout_plan_sha256=EXPECTED_PLAN,
            holdout_recipe_sha256=sha(recipe_path),round_plan_sha256=sha(BASE/'round-plan.json'),
            reviewer_source_sha256=sha(__file__),preparation_source_sha256=sha(preparation_source),
            producer_helper_sha256={str(path.relative_to(BASE/'product')):sha(path) for path in
                (BASE/'product/benchmarks/dt4d_data.py',BASE/'product/trajectory_common/experiment_runtime.py')},
            old_prepared_manifest_sha256=sha(OLD_MANIFEST),prior_ids=sorted(audit['previous_prepared_or_measured_ids']),
            prior_humanoid_subjects=sorted(prior_subjects),selection_recomputed_from_headers=True,
            fields=records,original_fields=4,frames_checked=sum(r['all_frames_checked'] for r in records),
            observed_positions_checked=sum(r['observed_xyz_positions'] for r in records),
            all_vertices_and_frames_retained=True,source_frames_bitwise_equal=True,
            no_compressor_or_decoder_calls=True,fit_calls=0,numpy_version=np.__version__,
            one_cpu=True,address_space_bytes=384<<20,cpu_limit_seconds=90,wall_limit_seconds=120,
            elapsed_seconds=time.monotonic()-began,cpu_seconds=u.ru_utime+u.ru_stime,
            peak_individual_rss_mib=u.ru_maxrss/1024)
        target = BASE/'validation/preparation-review.json'
        target.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
        print(json.dumps({k:receipt[k] for k in ('status','manifest_sha256','original_fields','frames_checked',
            'observed_positions_checked','elapsed_seconds','peak_individual_rss_mib')},indent=2))

if __name__ == '__main__':
    main()
