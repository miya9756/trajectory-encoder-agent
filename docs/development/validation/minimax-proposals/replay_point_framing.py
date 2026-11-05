from pathlib import Path
import fcntl,hashlib,json,os,resource,sys,time
base=Path(__file__).resolve().parents[1];root=base/'product'
sys.path.insert(0,str(root))
with open('/tmp/trajectory-baseline-one-build.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','OMP_THREAD_LIMIT'):os.environ[k]='1'
 os.environ['NUMBA_CACHE_DIR']=str(base/'validation/full-suite-numba-cache')
 resource.setrlimit(resource.RLIMIT_AS,(768<<20,768<<20));resource.setrlimit(resource.RLIMIT_CPU,(60,60))
 import numpy as np
 from benchmarks import knot_allocation as pilot,minimax_allocation as study
 from trajectory_codec import temporal_refinement as recipe
 from trajectory_agent.archive import decode_archive
 r=json.loads((base/'primary/report.json').read_text());samples={s['id']:s for s in r['protocol']['samples']};rows=[];began=time.monotonic()
 for row in r['rows']:
  if row['profile']!='scan-lp':continue
  X,times,ids=study.load_source(samples[row['sample_id']]);mask=np.ones(X.shape[:2],bool);packets=[];details=None
  for name in ('baseline','raw_proposal'):
   witness=row['encoding']['witnesses'][name];blob=Path(witness['archive_path']).read_bytes()
   assert len(blob)==witness['complete_bytes'] and hashlib.sha256(blob).hexdigest()==witness['archive_sha256']
   arrays,meta=pilot._unpack(blob,64<<20)
   details=dict(meta,epsilon=row['epsilon']);payload={k:arrays[k] for k in pilot.PAYLOAD_NAMES}
   point=recipe._packet(payload,details,X,times,mask)
   quality=recipe._audit(point,X,times,mask,row['epsilon'],64<<20)
   decoded=decode_archive(point,max_work_bytes=64<<20)
   assert decoded.positions.dtype==X.dtype and decoded.times.tobytes()==times.tobytes()
   np.testing.assert_array_equal(decoded.valid,mask)
   packets.append(dict(name=name,complete_bytes=len(point),sha256=hashlib.sha256(point).hexdigest(),audit=quality))
  chosen=min(range(2),key=lambda i:packets[i]['complete_bytes'])
  rows.append(dict(sample_id=row['sample_id'],epsilon_ratio=row['epsilon_ratio'],source_shape=list(X.shape),original_track_ids=ids.tolist(),point_row_identity='original selected array order; globalIDs retained in this validation receipt, not the point packet',packets=packets,selected=packets[chosen]['name']))
 usage=resource.getrusage(resource.RUSAGE_SELF)
 result=dict(status='pass',cases=len(rows),packet_audits=2*len(rows),numerical_fits_run=False,source_arrays_loaded=True,scope='Reuse measured fitted parameters and validate existing native point framing/unified decoder; not a new encode benchmark',rows=rows,elapsed_seconds=time.monotonic()-began,peak_individual_rss_mib=usage.ru_maxrss/1024)
 assert len(rows)==18
 (base/'validation/point-framing.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
 print('18 measured-window parameter pairs validated through product point framing; no fits',flush=True)
