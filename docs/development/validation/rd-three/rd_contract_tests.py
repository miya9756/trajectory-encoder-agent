import fcntl,json,os,resource,sys,time,unittest
from pathlib import Path
base=Path(__file__).resolve().parents[1];root=base/'product'
sys.path[:0]=[str(root),str(root/'tests')]
with open('/tmp/trajectory-baseline-one-build.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','OMP_THREAD_LIMIT'):os.environ[n]='1'
 resource.setrlimit(resource.RLIMIT_AS,(768<<20,768<<20));resource.setrlimit(resource.RLIMIT_CPU,(60,60))
 began=time.monotonic();r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('test_rd_sweep'));u=resource.getrusage(resource.RUSAGE_SELF)
 (base/'validation/rd-contract-tests.json').write_text(json.dumps(dict(tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),elapsed_seconds=time.monotonic()-began,peak_rss_mib=u.ru_maxrss/1024),indent=2)+'\n')
 raise SystemExit(not r.wasSuccessful())
