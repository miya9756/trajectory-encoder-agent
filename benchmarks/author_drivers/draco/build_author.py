"""Build unchanged selected Draco source and its first-party transport once."""

from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import time

COMMIT = '554628821c3448319d7d4ae48db170b8c63e1aaf'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--author-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    directory = args.author_dir.resolve(strict=True)
    fetch_path = directory / 'selected-fetch.json'
    fetch = json.loads(fetch_path.read_text())
    if (
        fetch.get('status') != 'pass'
        or fetch.get('author_commit') != COMMIT
        or not fetch.get('selected_tree_complete')
    ):
        raise ValueError('Need the complete Git-verified selected-source gate')
    inventory_path = directory / 'selected-source-inventory.json'
    if sha(inventory_path) != fetch['source_inventory_sha256']:
        raise ValueError('Selected source inventory changed')
    source = Path(fetch['source_root'])
    inventory = json.loads(inventory_path.read_text())
    if any(sha(source / name) != item['sha256'] for name, item in inventory.items()):
        raise ValueError('Pinned selected author source changed')
    build = directory / 'build'
    if build.exists() or (directory / 'build.json').exists():
        raise ValueError('The single bounded build attempt already exists')
    build.mkdir()
    driver = Path(__file__).with_name('driver.cpp').resolve()
    started = time.monotonic()
    commands = []
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (768 << 20, 768 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
    for name in (
        'OPENBLAS_NUM_THREADS',
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS',
        'NUMBA_NUM_THREADS',
        'OMP_THREAD_LIMIT',
    ):
        os.environ[name] = '1'
    report = dict(
        schema=1,
        status='running',
        author_commit=COMMIT,
        selected_fetch_sha256=sha(fetch_path),
        source_inventory_sha256=sha(inventory_path),
        driver_sha256=sha(driver),
        commands=commands,
        limits=dict(
            threads=1,
            address_space_bytes=768 << 20,
            cpu_seconds=600,
            wall_seconds=900,
            disk_bytes=512 << 20,
        ),
        source_unchanged=None,
    )
    cpu = lambda: sum(
        getattr(resource.getrusage(who), key)
        for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
        for key in ('ru_utime', 'ru_stime')
    )

    def run(command):
        remaining = 900 - (time.monotonic() - started)
        need_cpu = max(1, int(600 - cpu()))
        if remaining <= 0 or need_cpu < 1:
            raise TimeoutError('Build whole-action budget exhausted')

        def limits():
            resource.setrlimit(resource.RLIMIT_CPU, (need_cpu, need_cpu))
            resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))

        commands.append([str(a) for a in command])
        process = None
        with (directory / 'build.log').open('ab') as log:
            try:
                process = subprocess.Popen(
                    [str(a) for a in command],
                    cwd=directory,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    preexec_fn=limits,
                )
                while process.poll() is None:
                    if time.monotonic() - started > 900:
                        raise TimeoutError('900 second build wall deadline')
                    if (
                        sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())
                        > 512 << 20
                    ):
                        raise MemoryError('512MiB whole-build disk cap')
                    # Sum current group CPU plus already reaped command CPU.
                    group_cpu = 0.0
                    for stat in Path('/proc').glob('[0-9]*/stat'):
                        try:
                            fields = stat.read_text().rsplit(')', 1)[1].split()
                            if int(fields[2]) == process.pid:
                                group_cpu += sum(
                                    int(fields[i]) for i in (11, 12, 13, 14)
                                ) / os.sysconf('SC_CLK_TCK')
                        except (OSError, ValueError, IndexError):
                            pass
                    if cpu() + group_cpu > 600:
                        raise TimeoutError('600 second cumulative build CPU deadline')
                    time.sleep(0.2)
                if process.returncode:
                    raise RuntimeError(
                        'Author build command failed with exit ' + str(process.returncode)
                    )
            finally:
                if process is not None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()

    try:
        with Path('/tmp/trajectory-baseline-one-build.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(
                [
                    'cmake',
                    '-S',
                    source,
                    '-B',
                    build,
                    '-DCMAKE_BUILD_TYPE=Release',
                    '-DCMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG',
                    '-DDRACO_TESTS=OFF',
                    '-DDRACO_TRANSCODER_SUPPORTED=OFF',
                    '-DBUILD_SHARED_LIBS=OFF',
                ]
            )
            run(['cmake', '--build', build, '--target', 'draco_static', '--parallel', '1'])
            run(
                [
                    'g++',
                    '-std=c++17',
                    '-O2',
                    '-DNDEBUG',
                    '-I' + str(source / 'src'),
                    '-I' + str(build),
                    driver,
                    build / 'libdraco.a',
                    '-o',
                    directory / 'draco_codec',
                ]
            )
        unchanged = all(sha(source / name) == item['sha256'] for name, item in inventory.items())
        if not unchanged:
            raise ValueError('Author source changed during build')
        binary = directory / 'draco_codec'
        report.update(
            status='pass',
            source_unchanged=True,
            binary=str(binary),
            binary_sha256=sha(binary),
            binary_bytes=binary.stat().st_size,
            license_sha256=sha(source / 'LICENSE'),
        )
    except Exception as error:
        report.update(status='deferred', error_type=type(error).__name__, error=str(error))
    finally:
        report.update(
            elapsed_seconds=time.monotonic() - started,
            cpu_seconds=cpu(),
            max_individual_process_rss_mib=max(
                resource.getrusage(who).ru_maxrss
                for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
            )
            / 1024,
        )
        (directory / 'build.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
        print(json.dumps(report, sort_keys=True), flush=True)
    return 0 if report['status'] == 'pass' else 2


if __name__ == '__main__':
    raise SystemExit(main())
