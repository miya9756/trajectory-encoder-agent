"""Wait for one already-running study, then perform metadata-only review."""
from pathlib import Path
import json
import os
import resource
import subprocess
import sys
import time
base=Path(__file__).resolve().parents[1]
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
resource.setrlimit(resource.RLIMIT_AS,(384<<20,384<<20))
resource.setrlimit(resource.RLIMIT_CPU,(60,60))
path=base/'studies/dt4d/report.json';deadline=time.monotonic()+600;previous=None
while time.monotonic()<deadline:
    assert path.stat().st_size<=64<<20
    report=json.loads(path.read_text())
    state=(report['status'],report['finished_cases'],report['failed_cases'])
    if state!=previous:
        print(json.dumps(dict(status=state[0],finished=state[1],failed=state[2])),flush=True)
        previous=state
    if report['status']=='complete':
        with (base/'validation/dt4d-complete-review.log').open('w') as log:
            result=subprocess.run([sys.executable,str(base/'validation/review_mesh_rd.py'),
                '--repo-root',str(base/'product'),'--study',str(base/'studies/dt4d'),
                '--corpus','dt4d','--parity',str(base/'validation/parity.json'),
                '--runtime-parity',str(base/'validation/runtime-parity.json'),
                '--output',str(base/'validation/dt4d-complete-review.json')],
                cwd=base,stdout=log,stderr=subprocess.STDOUT,timeout=60,check=False)
        raise SystemExit(result.returncode)
    if report['status']!='running':raise RuntimeError('Study stopped without completion; no numerical retries are authorized by this watcher')
    time.sleep(5)
raise TimeoutError('Metadata watcher reached its finite 600-second wait budget')
