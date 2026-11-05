from pathlib import Path
import fcntl,os,resource,runpy,sys
base=Path(__file__).resolve().parents[1];root=base/'product';out=root/'docs/benchmarks/minimax-proposals'
with open('/tmp/trajectory-baseline-one-build.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
 os.environ['MPLCONFIGDIR']=str(base/'plot-cache');os.environ['XDG_CACHE_HOME']=str(base/'presentation-cache')
 resource.setrlimit(resource.RLIMIT_AS,(512<<20,512<<20));resource.setrlimit(resource.RLIMIT_CPU,(60,60))
 os.chdir(root)
 sys.argv=['scripts/build_minimax_report.py','--report',str(out/'evidence/report.json.gz'),'--output-dir',str(out)]
 runpy.run_path(sys.argv[0],run_name='__main__')
 print('metadata-only report built',flush=True)
