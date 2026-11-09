from pathlib import Path
import fcntl,json,os,resource,sys,time,unittest
base=Path(__file__).resolve().parents[1];sys.path[:0]=[str(base/'product/tests')]
with open('/tmp/trajectory-baseline-one-build.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 resource.setrlimit(resource.RLIMIT_AS,(256<<20,256<<20));resource.setrlimit(resource.RLIMIT_CPU,(30,30))
 began=time.monotonic();result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('test_shared_knots_report'))
 u=resource.getrusage(resource.RUSAGE_SELF);receipt=dict(status='pass' if result.wasSuccessful() else 'fail',tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),elapsed_seconds=time.monotonic()-began,peak_individual_rss_mib=u.ru_maxrss/1024,one_cpu=True,address_space_bytes=256<<20,forbidden_imports=[n for n in ('numpy','scipy','numba','matplotlib','trajectory_codec') if n in sys.modules])
 (base/'validation/shared-report-tests.json').write_text(json.dumps(receipt,indent=2)+'\n');raise SystemExit(not result.wasSuccessful())
