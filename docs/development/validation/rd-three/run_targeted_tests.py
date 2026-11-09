from pathlib import Path
import fcntl,json,os,resource,sys,time,unittest
base=Path(__file__).resolve().parents[1];root=base/'product';sys.path[:0]=[str(root),str(root/'tests'),str(root/'scripts')]
with open('/tmp/trajectory-baseline-one-build.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT'):os.environ[k]='1'
 resource.setrlimit(resource.RLIMIT_AS,(768<<20,768<<20));resource.setrlimit(resource.RLIMIT_CPU,(60,60))
 names=['test_rd_sweep','test_rd_three_report','test_matched_study','test_matched_report','test_matched_three_plot']
 began=time.monotonic();result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names));u=resource.getrusage(resource.RUSAGE_SELF)
 receipt=dict(modules=names,tests=result.testsRun,passed=result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),elapsed_seconds=time.monotonic()-began,cpu_seconds=u.ru_utime+u.ru_stime,peak_individual_rss_mib=u.ru_maxrss/1024,one_cpu=True,address_space_bytes=768<<20)
 (base/'validation/targeted-tests.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
 raise SystemExit(not result.wasSuccessful())
