import fcntl, hashlib, json, os, resource, signal, subprocess, time
from pathlib import Path

base = Path(__file__).resolve().parent
source = base / 'source'
start = time.monotonic()
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
signal.alarm(900)
for k in (
    'OPENBLAS_NUM_THREADS',
    'OMP_NUM_THREADS',
    'MKL_NUM_THREADS',
    'OMP_THREAD_LIMIT',
    'NUMEXPR_NUM_THREADS',
):
    os.environ[k] = '1'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


before = {str(p.relative_to(source)): sha(p) for p in sorted(source.rglob('*')) if p.is_file()}
(base / 'source-sha256.json').write_text(json.dumps(before, indent=2) + '\n')
commands = [
    [
        'cmake',
        '-S',
        str(source),
        '-B',
        str(base / 'build'),
        '-DBBSOLVER_FORCE_THIRD_PARTY_ARCHIVES=ON',
        '-DBBSOLVER_BUILD_TESTS=OFF',
        '-DBBSOLVER_BUILD_CLI=ON',
        '-DCMAKE_BUILD_TYPE=MinSizeRel',
        '-DCMAKE_CXX_FLAGS_MINSIZEREL=-Os -DNDEBUG',
        '-DCMAKE_CXX_COMPILER=/usr/bin/g++',
    ],
    ['cmake', '--build', str(base / 'build'), '--target', 'bbsolver', '-j1'],
]
result = dict(
    schema=1,
    status='running',
    author_commit=json.loads((base / 'fetch-ledger.json').read_text())['author_commit'],
    commands=commands,
    limits=dict(
        one_cpu=True,
        process_address_space_bytes=2 << 30,
        process_cpu_seconds=600,
        wall_seconds=900,
        disk_bytes=256 << 20,
    ),
    source_files=len(before),
    started_unix=time.time(),
)


def save():
    (base / 'build-provenance.json').write_text(json.dumps(result, indent=2) + '\n')


save()
p = None
try:
    with Path('/tmp/trajectory-baseline-one-build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with (base / 'build.log').open('w') as log:
            for command in commands:
                p = subprocess.Popen(
                    command, cwd=base, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
                while p.poll() is None:
                    used = sum(f.stat().st_size for f in base.rglob('*') if f.is_file())
                    if used > 256 << 20:
                        raise MemoryError('256MiB external build workspace cap exceeded')
                    if time.monotonic() - start >= 890:
                        raise TimeoutError('900s build wall deadline')
                    time.sleep(0.5)
                if p.returncode:
                    raise RuntimeError('Build command returned ' + str(p.returncode))
        binary = base / 'build/bbsolver'
        after = {
            str(p.relative_to(source)): sha(p) for p in sorted(source.rglob('*')) if p.is_file()
        }
        if before != after:
            raise ValueError('Author source changed')
        result.update(
            status='complete', binary=str(binary), binary_sha256=sha(binary), source_unchanged=True
        )
except Exception as e:
    if p is not None:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
    result.update(
        status='failed',
        error_type=type(e).__name__,
        error=str(e),
        source_unchanged=before
        == {str(p.relative_to(source)): sha(p) for p in sorted(source.rglob('*')) if p.is_file()},
    )
finally:
    result.update(
        elapsed_seconds=time.monotonic() - start,
        disk_bytes=sum(f.stat().st_size for f in base.rglob('*') if f.is_file()),
    )
    save()
print(json.dumps(result))
raise SystemExit(0 if result['status'] == 'complete' else 2)
