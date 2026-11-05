import fcntl,json,os,resource,sys,time,unittest
from pathlib import Path
base=Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))
with open('/tmp/trajectory-baseline-one-build.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT'):os.environ[name]='1'
 os.environ['NUMBA_CACHE_DIR']=str(base/'numba-cache')
 os.environ['PYTHONDONTWRITEBYTECODE']='1'
 resource.setrlimit(resource.RLIMIT_AS,(1536<<20,1536<<20))
 resource.setrlimit(resource.RLIMIT_CPU,(240,240))
 started=time.monotonic()
 suite=unittest.defaultTestLoader.discover('tests')
 result=unittest.TextTestRunner(verbosity=2).run(suite)
 u=resource.getrusage(resource.RUSAGE_SELF)
 receipt=dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),passed=result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),elapsed_seconds=time.monotonic()-started,cpu_seconds=u.ru_utime+u.ru_stime,max_individual_process_rss_mib=u.ru_maxrss/1024,one_cpu=True,address_space_bytes=1536<<20,cpu_limit_seconds=240,wall_limit_seconds=300)
 (base/'tests.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
 raise SystemExit(not result.wasSuccessful())
