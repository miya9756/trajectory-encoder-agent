"""External-only bounded serial build monitor; never installs or fetches."""

import fcntl, hashlib, json, os, pathlib, resource, subprocess, sys, time

base = pathlib.Path(__file__).resolve().parent
name = sys.argv[1]
root = base / name


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tree():
    return {
        str(p.relative_to(root / 'source')): digest(p)
        for p in sorted((root / 'source').rglob('*'))
        if p.is_file()
    }


def disk():
    return sum(p.stat().st_size for p in root.rglob('*') if p.is_file())


start = time.monotonic()
before = tree()
commands = []
usage0 = resource.getrusage(resource.RUSAGE_CHILDREN)
deadline = start + 900
lock = open('/tmp/trajectory-baseline-one-build.lock', 'a')
fcntl.flock(lock, fcntl.LOCK_EX)
if name == 'sperr':
    specs = [
        [
            'cmake',
            '-S',
            str(root / 'source'),
            '-B',
            str(root / 'build'),
            '-DBUILD_UNIT_TESTS=OFF',
            '-DBUILD_CLI_UTILITIES=ON',
            '-DBUILD_SHARED_LIBS=OFF',
            '-DUSE_OMP=OFF',
            '-DENABLE_AVX2=OFF',
            '-DFETCHCONTENT_FULLY_DISCONNECTED=ON',
            f'-DFETCHCONTENT_SOURCE_DIR_CLI11={root/"cli11"}',
            '-DCMAKE_CXX_STANDARD=17',
            '-DCLI11_BUILD_TESTS=OFF',
        ],
        ['cmake', '--build', str(root / 'build'), '--target', 'sperr2d', '-j1'],
    ]
elif name == 'pfpl':
    (root / 'build').mkdir(exist_ok=True)
    specs = [
        [
            'g++',
            '-O3',
            '-march=native',
            '-mno-fma',
            '-ffp-contract=off',
            '-std=c++17',
            '-I' + str(root / 'source' / 'src'),
            str(root / 'encode.cpp'),
            str(root / 'decode.cpp'),
            str(root / 'transport.cpp'),
            '-o',
            str(root / 'build' / 'pfpl_transport'),
        ]
    ]
else:
    raise ValueError(name)
result = {
    'baseline': name,
    'commands': specs,
    'status': 'running',
    'caps': {
        'cpu_seconds': 600,
        'wall_seconds': 900,
        'address_space_bytes': 2 << 30,
        'disk_bytes': 256 << 20,
        'cpu_count': 1,
    },
    'source_files_sha256': before,
}
try:
    for index, cmd in enumerate(specs):
        u = resource.getrusage(resource.RUSAGE_CHILDREN)
        used = u.ru_utime + u.ru_stime - usage0.ru_utime - usage0.ru_stime
        remaining = max(1, int(600 - used))

        def limits():
            os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
            for key, value in [
                (resource.RLIMIT_AS, 2 << 30),
                (resource.RLIMIT_CPU, remaining),
                (resource.RLIMIT_FSIZE, 64 << 20),
            ]:
                resource.setrlimit(key, (value, value))

        env = dict(
            os.environ,
            OMP_NUM_THREADS='1',
            OMP_THREAD_LIMIT='1',
            OPENBLAS_NUM_THREADS='1',
            MKL_NUM_THREADS='1',
            CMAKE_BUILD_PARALLEL_LEVEL='1',
        )
        tic = time.monotonic()
        with (root / f'build-{index}.log').open('wb') as log:
            p = subprocess.Popen(
                cmd,
                cwd=root,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                preexec_fn=limits,
                start_new_session=True,
            )
            while p.poll() is None:
                if time.monotonic() > deadline or disk() > 256 << 20:
                    import signal

                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                    raise RuntimeError('build wall/disk budget exhausted')
                time.sleep(0.2)
            commands.append(
                {'argv': cmd, 'seconds': time.monotonic() - tic, 'returncode': p.returncode}
            )
            if p.returncode:
                raise RuntimeError(f'build command {index} failed: {p.returncode}')
    if tree() != before:
        raise RuntimeError('author source bytes changed')
    result['status'] = 'complete'
except Exception as e:
    result['status'] = 'failed'
    result['error'] = str(e)
finally:
    u = resource.getrusage(resource.RUSAGE_CHILDREN)
    result.update(
        command_results=commands,
        elapsed_seconds=time.monotonic() - start,
        cpu_seconds=u.ru_utime + u.ru_stime - usage0.ru_utime - usage0.ru_stime,
        max_individual_rss_kib=u.ru_maxrss,
        disk_bytes=disk(),
        source_unchanged=tree() == before,
    )
    (root / 'build_manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ('source_files_sha256', 'commands', 'command_results')
            }
        ),
        flush=True,
    )
    fcntl.flock(lock, fcntl.LOCK_UN)
if result['status'] != 'complete':
    sys.exit(1)
