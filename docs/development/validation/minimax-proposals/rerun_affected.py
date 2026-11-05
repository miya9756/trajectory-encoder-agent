from pathlib import Path
import fcntl,json,os,resource,sys,time,unittest
base=Path(__file__).resolve().parent
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'tests')]
with open('/tmp/trajectory-baseline-one-build.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT','NUMBA_NUM_THREADS'):os.environ[k]='1'
 os.environ['NUMBA_CACHE_DIR']=str(base/'full-suite-numba-cache')
 resource.setrlimit(resource.RLIMIT_AS,(1536<<20,1536<<20));resource.setrlimit(resource.RLIMIT_CPU,(120,120))
 names=json.loads((base/'failed-checks.json').read_text());began=time.monotonic()
 result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
 u=resource.getrusage(resource.RUSAGE_SELF)
 (base/'affected-checks.json').write_text(json.dumps(dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),elapsed_seconds=time.monotonic()-began,cpu_seconds=u.ru_utime+u.ru_stime,peak_rss_mib=u.ru_maxrss/1024,one_cpu=True,max_numba_workers=1,address_space_bytes=1536<<20,test_names=names),indent=2,sort_keys=True)+'\n')
 raise SystemExit(not result.wasSuccessful())
