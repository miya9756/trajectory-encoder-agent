"""Bounded HRTC author-core reference with an external binary-I/O driver.

The pinned upstream numerical compressor/decompressor and integer-coding sources
are unchanged. The external GPL driver restores real binary input/output omitted
by the checked-in benchmarking CLI. No author code/binary is vendored here.
The caller installs overall process limits; all accepted complete archives are
freshly decoded and audited at every original float32 XYZ sample.
"""
from __future__ import annotations
import hashlib,json,math,os,resource,subprocess,sys,tempfile,time
from pathlib import Path
PROFILES = ("qp10", "qp25", "qp50", "qp75")
QP_RATIOS = {"qp10":.1,"qp25":.25,"qp50":.5,"qp75":.75}
DEFAULT_WORK_BYTES=256<<20
MAX_STREAM_BYTES=64<<20
MAX_ARCHIVE_BYTES=MAX_STREAM_BYTES+(2<<20)
MAX_TRANSIENT_BYTES=192<<20
MAX_BINARY_BYTES=64<<20
AUTHOR_COMMIT="2281eb34dca09f067ea77b1906cfac15d7b8955c"
DEPENDENCY_COMMIT="6473bc232af1160538095daf598d6cb545323e5c"
BLOCK_SIZE=1024
INTEGER_ENCODING=14

def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _binary(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file() or not os.access(path, os.X_OK) or not 0 < path.stat().st_size <= MAX_BINARY_BYTES:
        raise ValueError("Expected a bounded executable HRTC author binary")
    return path, _sha(path)


def _work(value):
    if type(value) is not int or not 1 << 20 <= value <= 2 << 30:
        raise ValueError("max_work_bytes must be an integer from 1 MiB to 2 GiB")
    return value


class _Budget:
    def __init__(self, wall_seconds):
        if isinstance(wall_seconds, bool) or not isinstance(wall_seconds, (int, float)) or not math.isfinite(wall_seconds) or wall_seconds <= 0:
            raise ValueError("wall_seconds must be finite and positive")
        self.deadline = time.monotonic() + wall_seconds
        self.start_cpu = self.cpu()
        self.commands = []

    @staticmethod
    def cpu():
        a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
        return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime

    def remaining(self):
        wall = self.deadline - time.monotonic()
        cpu = 90 - (self.cpu() - self.start_cpu)
        if wall <= 0 or cpu < 1:
            raise TimeoutError("HRTC whole-candidate CPU/wall budget exhausted")
        return wall, max(1, math.floor(cpu))


def _run(command, directory, budget, file_limit):
    wall, cpu = budget.remaining()
    file_limit = min(MAX_STREAM_BYTES, int(file_limit))
    if file_limit < 1:
        raise MemoryError("HRTC stream/disk allowance exhausted")
    # The author CLI also writes diagnostics: tiny numerical fixtures still
    # need a bounded log allowance independent of their decoded byte count.
    file_limit = max(64 << 10, file_limit)

    def child_limits():
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        for what, requested in ((resource.RLIMIT_AS, 1 << 30),
                                (resource.RLIMIT_CPU, cpu),
                                (resource.RLIMIT_FSIZE, file_limit)):
            _, hard = resource.getrlimit(what)
            value = requested if hard == resource.RLIM_INFINITY else min(requested, hard)
            resource.setrlimit(what, (value, value))

    env = dict(os.environ)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "OMP_THREAD_LIMIT"):
        env[name] = "1"
    log = directory / "author.log"
    if log.exists():
        raise ValueError("HRTC log path must be fresh")
    budget.commands.append([str(a) for a in command])
    started = time.monotonic()
    try:
        with log.open("xb") as handle:
            run = subprocess.run([str(a) for a in command], cwd=directory, env=env,
                                 stdin=subprocess.DEVNULL, stdout=handle,
                                 stderr=subprocess.STDOUT, timeout=wall,
                                 preexec_fn=child_limits, check=False)
        elapsed = time.monotonic() - started
        if run.returncode:
            with log.open("rb") as handle:
                handle.seek(max(0, log.stat().st_size - 2048))
                reason = handle.read(2048).decode(errors="replace")
            raise RuntimeError(f"HRTC author executable exited {run.returncode}: {reason}")
        if sum(p.stat().st_size for p in directory.iterdir() if p.is_file()) > MAX_TRANSIENT_BYTES:
            raise MemoryError("HRTC temporary files exceed 192 MiB")
        budget.remaining()
        return elapsed
    except subprocess.TimeoutExpired as error:
        raise TimeoutError("HRTC author command exceeded whole-candidate wall deadline") from error
    finally:
        log.unlink(missing_ok=True)


def _shape(value):
    if (not isinstance(value,(list,tuple)) or len(value)!=3
            or any(type(n) is not int for n in value)):
        raise ValueError('Expected explicit (vertices,frames,3) shape')
    n,t,d=value
    if not 1<=n<=8192 or not 1<=t<=4096 or n*t>1_048_576 or d!=3 or 3*n>65535:
        raise ValueError('HRTC reference shape exceeds bounded dimensions')
    return n,t,d


def _inputs(X,times,triangles,epsilon,max_work_bytes):
    import numpy as np
    if sys.byteorder!='little':raise ValueError('Pinned HRTC binary I/O requires a little-endian host')
    if not isinstance(X,np.ndarray) or X.ndim!=3 or X.dtype!=np.float32:
        raise ValueError('HRTC reference requires float32 XYZ ndarray input')
    n,t,_=_shape(list(X.shape))
    if (not isinstance(triangles,np.ndarray) or triangles.ndim!=2 or triangles.shape[1]!=3
            or triangles.dtype.kind not in 'iu' or not 1<=len(triangles)<=16384):
        raise ValueError('Expected bounded integer static triangle connectivity')
    own=X.nbytes*6+n*t*16+len(triangles)*t*16+(16<<20)
    if own>max_work_bytes:raise MemoryError('HRTC full-field audit/transport exceeds workspace')
    if (isinstance(epsilon,(bool,np.bool_)) or not isinstance(epsilon,(int,float,np.number))
            or not math.isfinite(float(epsilon)) or epsilon<=0):
        raise ValueError('epsilon must be finite and positive')
    if (triangles.min()<0 or triangles.max()>=n or np.any(triangles[:,0]==triangles[:,1])
            or np.any(triangles[:,0]==triangles[:,2]) or np.any(triangles[:,1]==triangles[:,2])):
        raise ValueError('Triangles must retain distinct original vertex indices')
    clock=np.asarray(times)
    if clock.shape!=(t,) or clock.dtype!=np.float64 or not np.all(np.isfinite(clock)) or not np.all(clock[1:]>clock[:-1]):
        raise ValueError('Expected exact strictly increasing float64 timestamps')
    peak=0.
    for first in range(0,n,128):
        chunk=X[first:first+128]
        if not np.all(np.isfinite(chunk)):raise ValueError('HRTC requires every vertex at every original time')
        peak=max(peak,float(np.max(np.abs(chunk))))
    bound=math.nextafter(max(1.,peak),math.inf)
    return np.ascontiguousarray(clock,dtype='<f8'),np.ascontiguousarray(triangles,dtype='<u4'),bound,own


def _settings(epsilon,profile,bound):
    if profile not in PROFILES:raise ValueError('Unknown HRTC calibration profile')
    scalar=math.nextafter(float(epsilon)/math.sqrt(3),0.)
    if scalar<=0:raise ValueError('epsilon too small for positive coordinate tolerance')
    quantum=2*scalar*QP_RATIOS[profile]
    if not math.isfinite(bound) or bound<=0 or bound/quantum>=2**29:
        raise ValueError('HRTC source range exceeds safe signed-integer representation')
    return scalar,dict(qp_ratio=QP_RATIOS[profile],block_size=BLOCK_SIZE,integer_encoding=INTEGER_ENCODING)


def _command(binary,mode,m,source,target):
    return [binary,mode,m['shape'][1],m['numtraj'],format(m['scalar_tolerance'],'.17g'),
            format(m['qp_ratio'],'.17g'),format(m['source_bound'],'.17g'),
            m['block_size'],m['integer_encoding'],source,target]


def _unpack(blob,max_work_bytes):
    import numpy as np
    from trajectory_codec import container,mesh_archive
    if not isinstance(blob,bytes) or len(blob)>MAX_ARCHIVE_BYTES:
        raise ValueError('Expected bounded HRTC complete archive')
    info,descriptors=mesh_archive._layout(blob)
    _,header_size,_=container.PREFIX.unpack_from(blob)
    header=json.loads(blob[container.PREFIX.size:container.PREFIX.size+header_size]);m=info['metadata']
    if (header.get('compression')!='none' or not isinstance(m,dict)
            or m.get('schema')!=1 or m.get('kind')!='hrtc-mesh-reference'
            or m.get('dtype')!='<f4' or m.get('full_coverage') is not True
            or m.get('binary_transport')!='little-endian-frame-major-f64' or m.get('driver_abi')!=1):
        raise ValueError('Unsupported HRTC complete archive identity')
    n,t,_=_shape(m.get('shape'))
    if (type(m.get('numtraj')) is not int or m['numtraj']!=3*n
            or isinstance(m.get('epsilon'),bool) or not isinstance(m.get('epsilon'),(int,float))
            or not math.isfinite(m['epsilon']) or m['epsilon']<=0
            or isinstance(m.get('source_bound'),bool) or not isinstance(m.get('source_bound'),(int,float))):
        raise ValueError('Malformed HRTC shape or quality settings')
    scalar,settings=_settings(m['epsilon'],m.get('profile'),m['source_bound'])
    if m.get('scalar_tolerance')!=scalar or any(m.get(k)!=v for k,v in settings.items()):
        raise ValueError('HRTC archived decoder settings differ from fixed profile')
    for key,length in [('binary_sha256',64),('author_commit',40),('dependency_commit',40)]:
        value=m.get(key)
        if not isinstance(value,str) or len(value)!=length or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Malformed HRTC source or binary identity')
    if (set(descriptors)!={'stream','times','topology'}
            or descriptors['times']!=((t,),np.dtype('<f8'),t*8)):
        raise ValueError('HRTC clock or stream descriptors differ')
    for key in ['stream','topology']:
        shape,dtype,length=descriptors[key]
        if len(shape)!=1 or dtype!=np.uint8 or not 0<length<=MAX_STREAM_BYTES:
            raise ValueError('HRTC streams must be bounded byte vectors')
    raw=info['uncompressed_payload_bytes']
    if (raw!=info['payload_bytes'] or raw>MAX_ARCHIVE_BYTES
            or n*t*3*4*6+raw*4+(16<<20)>max_work_bytes):
        raise MemoryError('HRTC decode/transports exceed workspace')
    arrays,_=container.unpack(blob,max_bytes=raw)
    topology=arrays['topology'].tobytes();ti,td=mesh_archive._layout(topology);tm=ti['metadata']
    if not isinstance(tm,dict) or tm.get('schema')!=1 or tm.get('vertices')!=n or set(td)!={'triangles'}:
        raise ValueError('Malformed exact HRTC mesh topology')
    shape,dtype,length=td['triangles']
    if len(shape)!=2 or shape[1]!=3 or not 1<=shape[0]<=16384 or dtype!=np.dtype('<u4'):
        raise ValueError('Malformed original triangle identity')
    faces,_=container.unpack(topology,max_bytes=length);faces=faces['triangles']
    if (faces.max()>=n or np.any(faces[:,0]==faces[:,1]) or np.any(faces[:,0]==faces[:,2]) or np.any(faces[:,1]==faces[:,2])):
        raise ValueError('HRTC triangle indices leave original vertex domain')
    clock=arrays['times']
    if not np.all(np.isfinite(clock)) or not np.all(clock[1:]>clock[:-1]):raise ValueError('Malformed HRTC exact timestamps')
    return arrays,m,faces


def _decode(blob,binary,digest,max_work_bytes,budget):
    import numpy as np
    from trajectory_codec.mesh_archive import MeshRecord
    if sys.byteorder!='little':raise ValueError('Pinned HRTC binary I/O requires little endian')
    arrays,m,faces=_unpack(blob,max_work_bytes)
    if digest!=m['binary_sha256']:raise ValueError('HRTC decoder binary differs from archived identity')
    n,t,_=m['shape'];expected=n*t*3*8
    with tempfile.TemporaryDirectory(prefix='hrtc-decode-') as temp:
        directory=Path(temp);source=directory/'stream.hrtc';target=directory/'restored.f64'
        source.write_bytes(arrays['stream'].tobytes())
        _run(_command(binary,'decompress',m,source,target),directory,budget,expected)
        if not target.is_file() or target.stat().st_size!=expected:
            raise ValueError('HRTC decoder returned wrong full source frame count/output size')
        values=np.fromfile(target,dtype='<f8').reshape(t,n,3)
        if not np.all(np.isfinite(values)):raise ValueError('HRTC decoder returned nonfinite positions')
        with np.errstate(over='ignore',invalid='ignore'):
            positions=np.ascontiguousarray(values.transpose(1,0,2),dtype='<f4')
        if not np.all(np.isfinite(positions)):raise ValueError('HRTC source-dtype cast became nonfinite')
    if _sha(binary)!=digest:raise ValueError('HRTC decoder binary changed during fresh decode')
    return MeshRecord(positions,arrays['times'].copy(),faces.copy(),m)


def decode_archive(blob,*,binary,max_work_bytes=DEFAULT_WORK_BYTES,wall_seconds=120):
    """Decode from the complete archived settings and stream, with no source data."""
    budget=_Budget(wall_seconds);binary,digest=_binary(binary)
    return _decode(blob,binary,digest,_work(max_work_bytes),budget)


def encode_candidate(X,times,triangles,epsilon,*,binary,profile='qp10',author_commit=AUTHOR_COMMIT,
                     max_work_bytes=DEFAULT_WORK_BYTES,wall_seconds=120):
    """Run original HRTC numerical core, count complete bytes, freshly audit XYZ."""
    import numpy as np
    from trajectory_codec import api,container,mesh_metrics
    budget=_Budget(wall_seconds);work=_work(max_work_bytes)
    clock,faces,bound,own=_inputs(X,times,triangles,epsilon,work)
    epsilon=float(epsilon);scalar,settings=_settings(epsilon,profile,bound)
    if (not isinstance(author_commit,str) or len(author_commit)!=40
            or any(c not in '0123456789abcdef' for c in author_commit)):
        raise ValueError('Expected pinned 40-hex HRTC author commit')
    binary,digest=_binary(binary)
    metadata=dict(schema=1,kind='hrtc-mesh-reference',shape=list(X.shape),dtype='<f4',full_coverage=True,
        profile=profile,epsilon=epsilon,scalar_tolerance=scalar,source_bound=bound,numtraj=3*len(X),
        binary_transport='little-endian-frame-major-f64',driver_abi=1,author_commit=author_commit,
        dependency_commit=DEPENDENCY_COMMIT,binary_sha256=digest,method='HRTC author core + binary I/O',
        external_decoder_required=True,**settings)
    started=time.monotonic()
    with tempfile.TemporaryDirectory(prefix='hrtc-encode-') as temp:
        directory=Path(temp);source=directory/'input.f64';target=directory/'stream.hrtc'
        values=np.ascontiguousarray(X.transpose(1,0,2),dtype='<f8');values.tofile(source);del values
        _run(_command(binary,'compress',metadata,source,target),directory,budget,MAX_STREAM_BYTES)
        if not target.is_file() or not 0<target.stat().st_size<=MAX_STREAM_BYTES:
            raise ValueError('HRTC author core produced no bounded complete stream')
        stream=target.read_bytes()
    if _sha(binary)!=digest:raise ValueError('HRTC author binary changed while encoding')
    topology=container.pack({'triangles':faces},dict(schema=1,vertices=len(X)),compression='zstd')
    if own+(len(stream)+len(topology)+clock.nbytes)*4>work:raise MemoryError('HRTC archive serialization exceeds workspace')
    blob=container.pack(dict(stream=np.frombuffer(stream,np.uint8),times=clock,
        topology=np.frombuffer(topology,np.uint8)),metadata,compression='none')
    if len(blob)>MAX_ARCHIVE_BYTES:raise MemoryError('HRTC complete archive exceeds declared byte cap')
    encode_seconds=time.monotonic()-started;started=time.monotonic()
    restored=_decode(blob,binary,digest,work,budget);decode_seconds=time.monotonic()-started;started=time.monotonic()
    if (restored.positions.dtype!=X.dtype or restored.positions.shape!=X.shape
            or not np.array_equal(restored.times,clock) or not np.array_equal(restored.triangles,faces)):
        raise ValueError('HRTC archive changed shape/dtype/times/original triangles')
    quality=api.audit(X,restored.positions,np.ones(X.shape[:2],bool),epsilon)
    if not quality['passed']:raise ValueError(f"HRTC source-dtype Euclidean error {quality['max_error']} exceeds epsilon {epsilon}")
    normals=mesh_metrics.compare_mesh(X,restored.positions,faces,times=clock,max_work_bytes=work)
    if normals['max_error']>epsilon:raise ValueError('HRTC independent full mesh audit exceeded epsilon')
    audit_seconds=time.monotonic()-started;budget.remaining()
    metrics=dict(method='HRTC author core + binary I/O',profile=profile,options=dict(**settings,scalar_tolerance=scalar),
        author_commit=author_commit,dependency_commit=DEPENDENCY_COMMIT,binary_sha256=digest,
        complete_bytes=len(blob),author_stream_bytes=len(stream),raw_coordinate_bytes=int(X.nbytes),
        raw_geometry_bytes=int(X.nbytes+clock.nbytes+faces.nbytes),source_shape=list(X.shape),source_dtype=X.dtype.str,
        visible_samples=int(X.shape[0]*X.shape[1]),full_coverage=True,audit_passed=True,
        epsilon=epsilon,max_error=quality['max_error'],rms_error=quality['rms_error'],
        encode_seconds=encode_seconds,decode_seconds=decode_seconds,audit_seconds=audit_seconds,
        normal_metrics=normals,total_including_author_child_cpu_seconds=budget.cpu()-budget.start_cpu,
        prediction_context='Every scalar trajectory encoded independently by HRTC; one full-field framed stream',
        scalar_error_scope='epsilon/sqrt(3) rounded toward zero; source float32 Euclidean audit is authoritative',
        error_scope='all original float32 XYZ samples at original times',
        byte_scope='actual author core stream + all decoder parameters, exact float64 times, static faces and wrapper',
        author_core_unchanged=True,external_io_driver=True)
    metrics.update({key:value for key,value in normals.items() if key.startswith('normal_')})
    return blob,metrics
