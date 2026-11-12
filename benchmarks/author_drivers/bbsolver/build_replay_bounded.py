import fcntl, hashlib, json, os, resource, shlex, signal, subprocess, time
from pathlib import Path

base = Path(__file__).resolve().parent
project = base.parents[1] / 'project'
source = base / 'source'
build = base / 'build'
replay_source = project / 'benchmarks/bbsolver_replay.cpp'
started = time.monotonic()
process = None
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
signal.alarm(120)
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_THREAD_LIMIT'):
    os.environ[name] = '1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def disk():
    return sum(p.stat().st_size for p in base.rglob('*') if p.is_file())


record = dict(
    schema=1,
    status='running',
    commands=[],
    limits=dict(
        one_cpu=True,
        address_space_bytes=2 << 30,
        cpu_seconds=90,
        wall_seconds=120,
        disk_bytes=256 << 20,
    ),
)
try:
    if json.loads((base / 'build-provenance.json').read_text())['status'] != 'complete':
        raise ValueError('Author build not complete')
    flags = (build / 'CMakeFiles/bbsolver.dir/flags.make').read_text().splitlines()
    includes = shlex.split(
        next(x.partition('=')[2] for x in flags if x.startswith('CXX_INCLUDES ='))
    )
    link = shlex.split((build / 'CMakeFiles/bbsolver.dir/link.txt').read_text())
    object_path = base / 'bbsolver_replay.o'
    executable = base / 'bbsolver-replay'
    commands = [
        [
            '/usr/bin/g++',
            '-std=c++17',
            '-Os',
            '-DNDEBUG',
            *includes,
            '-c',
            str(replay_source),
            '-o',
            str(object_path),
        ]
    ]
    link[link.index('CMakeFiles/bbsolver.dir/src/app/main.cpp.o')] = str(object_path)
    link[link.index('-o') + 1] = str(executable)
    commands.append(link)
    record['commands'] = commands
    with Path('/tmp/trajectory-baseline-one-build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with (base / 'replay-build.log').open('w') as log:
            for command in commands:
                process = subprocess.Popen(
                    command, cwd=build, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
                while process.poll() is None:
                    if disk() > 256 << 20:
                        raise MemoryError('Combined256MiBauthor+replayworkspace cap')
                    if time.monotonic() - started > 110:
                        raise TimeoutError('Replay120swallcap')
                    time.sleep(0.2)
                if process.returncode:
                    raise RuntimeError('Replay build returned' + str(process.returncode))
        old = json.loads((base / 'source-sha256.json').read_text())
        after = {
            str(p.relative_to(source)): sha(p) for p in sorted(source.rglob('*')) if p.is_file()
        }
        if old != after:
            raise ValueError('Author source changed')
        libraries = {}
        for line in subprocess.check_output(['ldd', str(executable)], text=True).splitlines():
            parts = line.strip().split()
            path = parts[2] if len(parts) > 2 and parts[1] == ' =>' else None
            if '=>' in parts and len(parts) > 2:
                path = parts[parts.index('=>') + 1]
            elif parts and parts[0].startswith('/'):
                path = parts[0]
            if path and Path(path).is_file():
                libraries[str(Path(path).resolve())] = sha(path)
        encoder = build / 'bbsolver'
        manifest = dict(
            schema=1,
            status='complete',
            author='Ilya Gusinski',
            license='MIT',
            source_url='https://github.com/ivg-design/bbsolver',
            paper_url='https://arxiv.org/abs/2606.09741',
            author_commit='0a3478593cf16f08a3078c65281afa4acd0780dc',
            source_unchanged=True,
            source_file_hashes=str(base / 'source-sha256.json'),
            source_file_hashes_sha256=sha(base / 'source-sha256.json'),
            source_archive_sha256=sha(base / 'source.tar.gz'),
            download_bytes=json.loads((base / 'fetch-ledger.json').read_text())['received_bytes'],
            binary=str(encoder),
            binary_sha256=sha(encoder),
            replay_binary=str(executable),
            replay_binary_sha256=sha(executable),
            decoder_files_sha256={str(executable): sha(executable), **libraries},
            replay_source=str(replay_source),
            replay_source_sha256=sha(replay_source),
            profile='dp-hold-linear-bezier',
            pilot_tracks_max=8,
            pilot_frames_max=64,
            author_build_provenance=str(base / 'build-provenance.json'),
            replay_build_provenance=str(base / 'replay-build-provenance.json'),
            attribution='Unchanged author CLI/parser/evaluator; first-party replay I/O and complete Zstd packet packaging',
            disk_bytes=disk(),
        )
        (base / 'author_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    record.update(
        status='complete', replay_binary=str(executable), replay_binary_sha256=sha(executable)
    )
except Exception as error:
    if process is not None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    record.update(status='failed', error_type=type(error).__name__, error=str(error))
finally:
    record.update(elapsed_seconds=time.monotonic() - started, disk_bytes=disk())
    (base / 'replay-build-provenance.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record))
raise SystemExit(0 if record['status'] == 'complete' else 2)
