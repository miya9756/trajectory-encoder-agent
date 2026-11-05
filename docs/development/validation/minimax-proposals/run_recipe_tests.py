from pathlib import Path
import fcntl,json,os,resource,sys,time,unittest
base=Path(__file__).resolve().parent
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'tests')]
with open('/tmp/trajectory-baseline-one-build.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','OMP_THREAD_LIMIT'):os.environ[k]='1'
 resource.setrlimit(resource.RLIMIT_AS,(768<<20,768<<20));resource.setrlimit(resource.RLIMIT_CPU,(60,60))
 started=time.monotonic();result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('test_temporal_refinement'))
 u=resource.getrusage(resource.RUSAGE_SELF)
 (base/'recipe-tests.json').write_text(json.dumps(dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),elapsed_seconds=time.monotonic()-started,peak_rss_mib=u.ru_maxrss/1024),indent=2)+'\n')
 raise SystemExit(not result.wasSuccessful())
