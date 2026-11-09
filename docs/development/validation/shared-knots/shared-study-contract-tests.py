"""Run only the shared-knot harness contracts under fixed process limits."""
from pathlib import Path
import fcntl
import json
import os
import resource
import sys
import time
import unittest

BASE = Path(__file__).resolve().parents[1]
PRODUCT = BASE/'product'
with open('/tmp/trajectory-baseline-one-build.lock', 'a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMBA_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OMP_THREAD_LIMIT'):
        os.environ[key] = '1'
    resource.setrlimit(resource.RLIMIT_AS, (768 << 20, 768 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    sys.path[:0] = [str(PRODUCT), str(PRODUCT/'tests')]
    began = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromName('test_shared_knots_study'))
    receipt = dict(status='pass' if result.wasSuccessful() else 'failed',
        tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        elapsed_seconds=time.monotonic()-began, one_cpu=True,
        address_space_bytes=768 << 20,
        max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        numerical_fits_run=False)
    (BASE/'validation/shared-study-contract-tests.json').write_text(
        json.dumps(receipt, indent=2, sort_keys=True)+'\n')
    raise SystemExit(not result.wasSuccessful())
