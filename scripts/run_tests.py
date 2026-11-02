#!/usr/bin/env python3
"""Run codec and agent tests on one CPU with hard memory and time ceilings."""
from pathlib import Path
import argparse,os,resource,sys,unittest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--memory-mib',type=int,default=2048)
    p.add_argument('--cpu-seconds',type=int,default=240)
    a=p.parse_args()
    if a.memory_mib<512 or a.cpu_seconds<1:p.error('Require memory >=512MiB and CPU time >=1s')
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
    # Existing tests exercise changing Numba's thread count. Affinity still
    # restricts this process and its child tests to ONE occupied CPU core.
    os.environ['NUMBA_NUM_THREADS']='8'
    if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS,(a.memory_mib<<20,a.memory_mib<<20))
    resource.setrlimit(resource.RLIMIT_CPU,(a.cpu_seconds,a.cpu_seconds+5))
    root=Path(__file__).resolve().parents[1]
    os.chdir(root);sys.path.insert(0,str(root))
    os.environ.setdefault('NUMBA_CACHE_DIR',str(root/'.cache/numba'))
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover('tests'))
    return 0 if result.wasSuccessful() else 1

if __name__=='__main__':raise SystemExit(main())
