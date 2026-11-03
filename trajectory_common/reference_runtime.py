"""Neutral bounded runtime for optional external reference codecs.

Algorithm choices, native stream validation and archive metadata remain in the
individual adapters. Numeric imports occur only inside input validation.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

@dataclass(frozen=True)
class ReferencePolicy:
    label: str
    cpu_seconds: int = 90
    child_address_space_bytes: int = 1 << 30
    max_stream_bytes: int = 32 << 20
    max_transient_bytes: int = 96 << 20
    max_binary_bytes: int = 64 << 20
    max_work_bytes: int = 2 << 30
    input_copies: int = 4
    little_endian: bool = False
    return_source_bound: bool = False
    max_scalar_trajectories: int | None = None

    def __post_init__(self):
        if not isinstance(self.label,str) or not self.label.strip():raise ValueError('Reference policy requires an engine label')
        for name in ('cpu_seconds','child_address_space_bytes','max_stream_bytes','max_transient_bytes','max_binary_bytes','max_work_bytes','input_copies'):
            value=getattr(self,name)
            if type(value) is not int or value<=0:raise ValueError(name+' must be a positive integer')
        if type(self.little_endian) is not bool or type(self.return_source_bound) is not bool:raise ValueError('Reference policy flags must be booleans')
        if self.max_scalar_trajectories is not None and (type(self.max_scalar_trajectories) is not int or self.max_scalar_trajectories<=0):raise ValueError('max_scalar_trajectories must be a positive integer')

class Budget:
    def __init__(self, wall_seconds, *, label='Reference', cpu_seconds=90):
        if isinstance(wall_seconds, bool) or not isinstance(wall_seconds, (int, float)) or not math.isfinite(wall_seconds) or wall_seconds <= 0:
            raise ValueError('wall_seconds must be finite and positive')
        self.deadline = time.monotonic() + wall_seconds
        self.start_cpu = self.cpu()
        self.commands = []
        self.label, self.cpu_seconds = label, cpu_seconds

    @staticmethod
    def cpu():
        a,b = resource.getrusage(resource.RUSAGE_SELF),resource.getrusage(resource.RUSAGE_CHILDREN)
        return a.ru_utime+a.ru_stime+b.ru_utime+b.ru_stime

    def remaining(self):
        wall = self.deadline-time.monotonic()
        cpu = self.cpu_seconds-(self.cpu()-self.start_cpu)
        if wall <= 0 or cpu < 1:
            raise TimeoutError(self.label+' whole-candidate CPU/wall budget exhausted')
        return wall,max(1,math.floor(cpu))

def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1<<20),b''):result.update(block)
    return result.hexdigest()

@dataclass(frozen=True)
class ReferenceRuntime:
    policy: ReferencePolicy

    def __post_init__(self):
        if not isinstance(self.policy,ReferencePolicy):raise TypeError('Expected ReferencePolicy')

    def budget(self, wall_seconds):
        return Budget(wall_seconds,label=self.policy.label,cpu_seconds=self.policy.cpu_seconds)

    def binary(self, path):
        path=Path(path).resolve(strict=True)
        if not path.is_file() or not os.access(path,os.X_OK) or not 0<path.stat().st_size<=self.policy.max_binary_bytes:
            raise ValueError('Expected a bounded executable '+self.policy.label+' author binary')
        return path,sha(path)

    def work(self, value):
        if type(value) is not int or not 1<<20<=value<=self.policy.max_work_bytes:
            raise ValueError('max_work_bytes must be an integer from 1 MiB to '+str(self.policy.max_work_bytes//(1<<20))+' MiB')
        return value

    def shape(self, shape):
        if not isinstance(shape,(list,tuple)) or len(shape)!=3 or any(type(v) is not int for v in shape):
            raise ValueError('Expected an explicit mesh source shape')
        n,t,d=shape
        if not 1<=n<=8192 or not 1<=t<=4096 or n*t>1_048_576 or d!=3 or self.policy.max_scalar_trajectories is not None and 3*n>self.policy.max_scalar_trajectories:
            raise ValueError(self.policy.label+' mesh shape exceeds the bounded reference interface')
        return n,t,d

    def inputs(self,X,times,triangles,epsilon,max_work_bytes):
        import numpy as np
        p=self.policy
        if p.little_endian and sys.byteorder!='little':raise ValueError('Pinned '+p.label+' binary I/O requires a little-endian host')
        if not isinstance(X,np.ndarray) or X.dtype!=np.float32 or X.ndim!=3:
            raise ValueError(p.label+' reference requires float32 XYZ ndarray input')
        n,t,_=self.shape(list(X.shape))
        if not isinstance(triangles,np.ndarray) or triangles.ndim!=2 or triangles.shape[1]!=3 or triangles.dtype.kind not in 'iu' or not 1<=len(triangles)<=16384:
            raise ValueError('Expected bounded integer triangle connectivity')
        own=X.nbytes*p.input_copies+n*t*16+len(triangles)*t*16+(16<<20)
        if own>max_work_bytes:raise MemoryError(p.label+' full-field audit preflight exceeds workspace')
        if isinstance(epsilon,(bool,np.bool_)) or not isinstance(epsilon,(int,float,np.number)) or not math.isfinite(float(epsilon)) or epsilon<=0:
            raise ValueError('epsilon must be finite and positive')
        if triangles.min()<0 or triangles.max()>=n or np.any(triangles[:,0]==triangles[:,1]) or np.any(triangles[:,1]==triangles[:,2]) or np.any(triangles[:,0]==triangles[:,2]):
            raise ValueError('Triangle indices must name distinct original vertices')
        clock=np.asarray(times)
        if clock.shape!=(t,) or clock.dtype!=np.float64 or not np.all(np.isfinite(clock)) or not np.all(clock[1:]>clock[:-1]):
            raise ValueError('Expected exact float64 strictly increasing timestamps')
        peak=0.
        for first in range(0,n,128):
            chunk=X[first:first+128]
            if not np.all(np.isfinite(chunk)):raise ValueError(p.label+' mesh reference requires every vertex at every time')
            if p.return_source_bound:peak=max(peak,float(np.max(np.abs(chunk))))
        result=(np.ascontiguousarray(clock,dtype='<f8'),np.ascontiguousarray(triangles,dtype='<u4'))
        return (*result,math.nextafter(max(1.,peak),math.inf),own) if p.return_source_bound else (*result,own)

    def run(self,command,directory,budget,file_limit):
        wall,cpu=budget.remaining();p=self.policy
        file_limit=min(p.max_stream_bytes,int(file_limit))
        if file_limit<1:raise MemoryError(p.label+' stream/disk allowance exhausted')
        file_limit=max(64<<10,file_limit)
        def child_limits():
            os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
            for what,requested in ((resource.RLIMIT_AS,p.child_address_space_bytes),(resource.RLIMIT_CPU,cpu),(resource.RLIMIT_FSIZE,file_limit)):
                _,hard=resource.getrlimit(what);value=requested if hard==resource.RLIM_INFINITY else min(requested,hard)
                resource.setrlimit(what,(value,value))
        env=dict(os.environ)
        for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','OMP_THREAD_LIMIT'):env[name]='1'
        log=Path(directory)/'author.log'
        if log.exists():raise ValueError(p.label+' log path must be fresh')
        budget.commands.append([str(a) for a in command]);started=time.monotonic()
        try:
            with log.open('xb') as handle:
                run=subprocess.run([str(a) for a in command],cwd=directory,env=env,stdin=subprocess.DEVNULL,stdout=handle,stderr=subprocess.STDOUT,timeout=wall,preexec_fn=child_limits,check=False)
            elapsed=time.monotonic()-started
            if run.returncode:
                with log.open('rb') as handle:
                    handle.seek(max(0,log.stat().st_size-2048));reason=handle.read(2048).decode(errors='replace')
                raise RuntimeError(f'{p.label} author executable exited {run.returncode}: {reason}')
            if sum(q.stat().st_size for q in Path(directory).iterdir() if q.is_file())>p.max_transient_bytes:
                raise MemoryError(p.label+' temporary files exceed '+str(p.max_transient_bytes//(1<<20))+' MiB')
            budget.remaining();return elapsed
        except subprocess.TimeoutExpired as error:
            raise TimeoutError(p.label+' author command exceeded whole-candidate wall deadline') from error
        finally:log.unlink(missing_ok=True)
