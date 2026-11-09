from pathlib import Path
import fcntl,json,os,resource,sys,time
b=Path(__file__).resolve().parents[1];root=b/'synthetic-measurement';sys.path.insert(0,str(root))
with open('/tmp/trajectory-baseline-one-build.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT'):os.environ[n]='1'
 resource.setrlimit(resource.RLIMIT_AS,(384<<20,2<<30));resource.setrlimit(resource.RLIMIT_CPU,(60,300))
 import numpy as np
 from benchmarks import rd_sweep as rd,unified
 from trajectory_common import experiment_runtime as rt
 out=b/'synthetic-rd-approved';out.mkdir();os.environ['NUMBA_CACHE_DIR']=str(out/'numba-cache')
 sources=unified.source_hashes();began=time.monotonic();phases=[]
 def run_phase(corpus,sample,method,epsilon,phase,accepted=None):
  folder=out/(corpus+'-'+phase);folder.mkdir();scratch=folder/'scratch';scratch.mkdir()
  q=dict(corpus=corpus,phase=phase,sample=sample,method=method,definition=rd.definitions(corpus)[method],authors={},epsilon=epsilon,epsilon_ratio=rd.MESH_RATIOS[0] if corpus=='cloth' else epsilon/sample['initial_bbox_diagonal'],trial_dir=str(folder),source_sha256=sources,evidence_sha256={},pair_index=1)
  if accepted:q.update({k:accepted[k] for k in ('archive_path','archive_sha256','complete_bytes','encode_decoded_sha256','compact') if k in accepted})
  rt.dump(folder/'request.json',q)
  e=rt.execute_worker(folder,root=root,worker_module='benchmarks.rd_sweep',wall_seconds=90,scratch=scratch)
  r=rd.read(folder/'result.json');r.update(process_returncode=e['returncode'],method=method,sample_id=sample['id'],epsilon_ratio=q['epsilon_ratio'],epsilon=epsilon)
  rt.dump(folder/'row.json',r);phases.append(r)
  assert r['status']=='pass' and e['returncode']==0,(corpus,phase,r)
  return r
 for corpus in ('cloth','growfields'):
  data=out/(corpus+'-data');data.mkdir();frames=8
  t=np.arange(frames,dtype=np.float64);base=np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0]],np.float32)
  x=np.repeat(base[:,None,:],frames,axis=1);x[:,:,2]=np.sin(t)[None,:]*.02
  if corpus=='growfields':
   v=np.ones((4,frames),bool);v[1,:2]=False;v[2,3:5]=False;x[~v]=np.nan
   arrays={'X.npy':x,'times.npy':t,'valid.npy':v,'organ_ids.npy':np.array([1,2,3,4],np.uint32)}
  else:arrays={'X.npy':x,'times.npy':t,'triangles.npy':np.array([[0,1,2],[1,2,3]],np.uint32)}
  for name,a in arrays.items():np.save(data/name,a)
  if corpus=='growfields':
   (data/'provenance.json').write_text('{}\n')
   source={name:dict(path=str(data/name),bytes=(data/name).stat().st_size,sha256=rt.sha(data/name)) for name in rd.grow.SOURCE_NAMES}
   sample=dict(id='synthetic-grow',split='evaluation',shape=list(x.shape),visible_positions=int(v.sum()),source_files=source,initial_bbox_diagonal=float(np.sqrt(2)))
   method='temporal';eps=.125
  else:
   sample=dict(id='synthetic-cloth',split='evaluation',scenario='synthetic',source_npz_sha256='0'*64,shape=list(x.shape),faces=2,initial_bbox_diagonal=float(np.sqrt(2)),positions_path=str(data/'X.npy'),times_path=str(data/'times.npy'),triangles_path=str(data/'triangles.npy'),prepared_files={name:dict(bytes=(data/name).stat().st_size,sha256=rt.sha(data/name)) for name in arrays})
   method='native-bitplanes';eps=.0002*sample['initial_bbox_diagonal']
  a=run_phase(corpus,sample,method,eps,'encode');d=run_phase(corpus,sample,method,eps,'decode',a)
  merged=rd.merge_case(a,d,corpus);assert merged['status']=='pass',merged
  if corpus=='growfields':assert merged['compact']['status']=='pass' and merged['compact']['decoded_bitwise_equal']
 rt.dump(out/'report.json',dict(status='pass',phases=phases,elapsed_seconds=time.monotonic()-began,source_sha256=sources,source_unchanged=sources==unified.source_hashes()))
 print(json.dumps(dict(status='pass',seconds=time.monotonic()-began,phases=len(phases),peak_individual_rss_mib=max(p['max_individual_process_rss_mib'] for p in phases))),flush=True)
