from pathlib import Path
import fcntl,json,os,resource,sys,time,unittest
base=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()))
with open('/tmp/trajectory-baseline-one-build.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT'):os.environ[k]='1'
 # Pool permits the existing explicit 2/8-thread identity tests; affinity
 # confines all of those workers to one physical CPU throughout this action.
 os.environ['NUMBA_NUM_THREADS']='8'
 os.environ['NUMBA_CACHE_DIR']=str(base/'full-suite-numba-cache')
 os.environ['PYTHONDONTWRITEBYTECODE']='1'
 resource.setrlimit(resource.RLIMIT_AS,(1536<<20,1536<<20));resource.setrlimit(resource.RLIMIT_CPU,(240,240))
 began=time.monotonic();result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover('tests'))
 u=resource.getrusage(resource.RUSAGE_SELF)
 data=dict(tests=result.testsRun,passed=result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),elapsed_seconds=time.monotonic()-began,cpu_seconds=u.ru_utime+u.ru_stime,max_individual_process_rss_mib=u.ru_maxrss/1024,one_cpu=True,max_numba_workers=8,blas_threads=1,address_space_bytes=1536<<20,cpu_limit_seconds=240,wall_limit_seconds=300)
 (base/'full-suite.json').write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
 raise SystemExit(not result.wasSuccessful())
