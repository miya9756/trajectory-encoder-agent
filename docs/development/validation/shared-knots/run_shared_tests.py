from pathlib import Path
import fcntl,hashlib,json,os,resource,signal,sys,time,unittest
base=Path(__file__).resolve().parents[1];root=base/'product';sys.path[:0]=[str(root),str(root/'tests')]
with open('/tmp/trajectory-baseline-one-build.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT'):os.environ[key]='1'
 resource.setrlimit(resource.RLIMIT_AS,(768<<20,768<<20));resource.setrlimit(resource.RLIMIT_CPU,(90,90));signal.alarm(120)
 identities=['trajectory_codec/shared_temporal.py','tests/test_shared_temporal.py']
 before={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in identities}
 began=time.monotonic();suite=unittest.defaultTestLoader.loadTestsFromName('test_shared_temporal')
 result=unittest.TextTestRunner(verbosity=2).run(suite);u=resource.getrusage(resource.RUSAGE_SELF)
 receipt=dict(status='pass' if result.wasSuccessful() else 'fail',tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),elapsed_seconds=time.monotonic()-began,cpu_seconds=u.ru_utime+u.ru_stime,peak_individual_rss_mib=u.ru_maxrss/1024,one_cpu=True,address_space_bytes=768<<20)
 after={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in identities}
 receipt.update(pre_test_source_sha256=before,post_test_source_sha256=after,tested_sources_sha256=after,source_unchanged=before==after)
 if before!=after:receipt['status']='fail'
 (base/'validation/shared-codec-tests.json').write_text(json.dumps(receipt,indent=2)+'\n');raise SystemExit(not (result.wasSuccessful() and before==after))
