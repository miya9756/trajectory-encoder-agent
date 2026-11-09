"""Compare the runtime identity actually recorded by the original main studies.

This does not claim historic package/shared-library binary parity: those hashes
were not in the old protocols. External decoder binaries are separately pinned.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import zipfile

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--repo-root',type=Path,default=Path.cwd())
p.add_argument('--output',type=Path,default=Path(__file__).with_name('runtime-parity.json'))
a=p.parse_args()
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
resource.setrlimit(resource.RLIMIT_AS,(256<<20,256<<20));resource.setrlimit(resource.RLIMIT_CPU,(20,20))
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT'):os.environ[name]='1'
model=None
for line in Path('/proc/cpuinfo').read_text().splitlines():
 if line.startswith('model name'):model=line.split(':',1)[1].strip();break
current=dict(python=platform.python_version(),platform=platform.platform(),machine=platform.machine(),cpu_model=model,
 affinity=sorted(os.sched_getaffinity(0)),thread_environment={name:os.environ.get(name) for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_THREAD_LIMIT','NUMBA_THREADING_LAYER')},runtime_versions={name:importlib.metadata.version(name) for name in ('numpy','scipy','numba','zstandard','threadpoolctl')})
bundle=a.repo_root/'docs/benchmarks/matched-three-dataset/evidence/source-metadata.zip';z=zipfile.ZipFile(bundle)
old={c:json.loads(z.read(c+'/protocol.json'))['hardware'] for c in ('cloth','dt4d','growfields')}
assert all(v==current for v in old.values()),dict(current=current,old=old)
result=dict(schema=1,status='pass',legacy_bundle_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),recorded_runtime_fields_equal=True,current=current,legacy=old,numerical_imports=False,numerical_fits=False,scope='Equality of recorded Python/platform/CPU/affinity/package versions and configured thread fields; historic unrecorded package binary hashes are not recovered')
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(json.dumps(dict(status='pass',receipt=str(a.output),current=current),indent=2))
