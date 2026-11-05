import fcntl,json,os,resource,sys,time,unittest
from pathlib import Path
base=Path(__file__).resolve().parent
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'tests')]
with open('/tmp/trajectory-baseline-one-build.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT'):os.environ[name]='1'
 # These explicit identity tests request 2/8 Numba workers, sharing one CPU.
 os.environ['NUMBA_NUM_THREADS']='8'
 os.environ['NUMBA_CACHE_DIR']=str(base/'numba-cache')
 resource.setrlimit(resource.RLIMIT_AS,(1536<<20,1536<<20));resource.setrlimit(resource.RLIMIT_CPU,(90,90))
 started=time.monotonic()
 names=['test_spatial_anchors.SpatialAnchorContracts.test_independent_blocks_and_parallel_packet_identity','test_control_field.ControlFieldContracts.test_one_and_eight_threads_have_identical_records','test_spatial_basis.SpatialBasisContracts.test_one_and_eight_threads_produce_identical_packets']
 result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
 u=resource.getrusage(resource.RUSAGE_SELF)
 receipt=dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),elapsed_seconds=time.monotonic()-started,cpu_seconds=u.ru_utime+u.ru_stime,max_individual_process_rss_mib=u.ru_maxrss/1024,one_cpu=True,max_numba_worker_threads=8,numerical_libraries_threads=1,reason='Explicit thread-identity tests require Numba maximum >=8; full-suite maximum1 prevented requested alternate path',test_names=names)
 (base/'thread-tests.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
 raise SystemExit(not result.wasSuccessful())
