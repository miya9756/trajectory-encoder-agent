"""Targeted synthetic contracts; one CPU and a finite process budget."""
from pathlib import Path
import fcntl
import json
import os
import resource
import signal
import sys
import time
import unittest

base=Path(__file__).resolve().parents[1]
root=base/'product'
sys.path[:0]=[str(root),str(root/'tests')]
names=['test_shared_temporal','test_shared_knots_study','test_shared_temporal_integration',
       'test_archive_dispatch','test_capabilities','test_mesh_archive','test_trajectory_temporal']
with open('/tmp/trajectory-baseline-one-build.lock','a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT'):
        os.environ[key]='1'
    resource.setrlimit(resource.RLIMIT_AS,(768<<20,768<<20))
    resource.setrlimit(resource.RLIMIT_CPU,(90,90))
    signal.alarm(120)
    began=time.monotonic()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
    u=resource.getrusage(resource.RUSAGE_SELF)
    receipt=dict(status='pass' if result.wasSuccessful() else 'fail',modules=names,
        tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skips=len(result.skipped),
        elapsed_seconds=time.monotonic()-began,cpu_seconds=u.ru_utime+u.ru_stime,
        peak_individual_rss_mib=u.ru_maxrss/1024,address_space_bytes=768<<20,
        cpu_limit_seconds=90,wall_limit_seconds=120,one_cpu=True,
        numerical_scope='Synthetic fixtures only; no holdout source paths supplied')
    (base/'validation/integration-tests.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    raise SystemExit(not result.wasSuccessful())
