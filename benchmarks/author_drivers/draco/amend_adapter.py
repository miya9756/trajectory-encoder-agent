"""One pre-freeze mathematical quantizer amendment; recompile transport only."""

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

OLD_FORMULA = 'q0=clamp(ceil(log2(1+sqrt(3)*R/epsilon)),1,30)'
NEW_FORMULA = 'q0=clamp(ceil(log2(1+sqrt(3)*R/(2*epsilon))),1,30)'
REASON = 'Before any fresh-data codec run: use the tight ideal Euclidean quantization ceiling instead of an unnecessary ideal half-budget margin; preserve at most three total upward attempts and mandatory fresh float32 acceptance. Mathematical fairness amendment, without held-out-data tuning.'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--author-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    directory = args.author_dir.resolve(strict=True)
    build = json.loads((directory / 'build.json').read_text())
    if (directory / 'adapter-amendment.json').exists() or (
        directory / 'adapter-amendment.log'
    ).exists():
        raise ValueError('Single adapter amendment already exists')
    if (
        build.get('status') != 'pass'
        or sha(directory / 'draco_codec-original') != build['binary_sha256']
    ):
        raise ValueError(
            'Need unchanged original successful build and preserved original executable'
        )
    source = directory / 'selected-source'
    library = directory / 'build/libdraco.a'
    inventory = json.loads((directory / 'selected-source-inventory.json').read_text())
    if any(sha(source / name) != item['sha256'] for name, item in inventory.items()):
        raise ValueError('Original author source changed')
    library_sha = sha(library)
    driver = Path(__file__).with_name('driver.cpp').resolve()
    target = directory / 'draco_codec-next'
    if target.exists():
        raise ValueError('Fresh adapter output required')
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (768 << 20, 768 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    started = time.monotonic()
    process = None
    command = [
        'g++',
        '-std=c++17',
        '-O2',
        '-DNDEBUG',
        '-I' + str(source / 'src'),
        '-I' + str(directory / 'build'),
        str(driver),
        str(library),
        '-o',
        str(target),
    ]
    report = dict(
        schema=1,
        status='running',
        reason=REASON,
        old_formula=OLD_FORMULA,
        new_formula=NEW_FORMULA,
        original_build_sha256=sha(directory / 'build.json'),
        original_binary_sha256=sha(directory / 'draco_codec-original'),
        original_driver_sha256=sha(directory / 'driver-original.cpp'),
        original_methods_sha256=sha(directory / 'methods-original.json'),
        driver_sha256=sha(driver),
        unchanged_library_sha256=library_sha,
        command=command,
        heldout_geometry_read=False,
        limits=dict(
            threads=1,
            address_space_bytes=768 << 20,
            cpu_seconds=60,
            wall_seconds=90,
            disk_bytes=512 << 20,
        ),
    )
    try:
        with Path('/tmp/trajectory-baseline-one-build.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with (directory / 'adapter-amendment.log').open('xb') as log:
                process = subprocess.Popen(
                    command,
                    cwd=directory,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                while process.poll() is None:
                    if time.monotonic() - started > 90:
                        raise TimeoutError('90 second adapter-amendment wall deadline')
                    if (
                        sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())
                        > 512 << 20
                    ):
                        raise MemoryError('512MiB external disk cap')
                    time.sleep(0.1)
                if process.returncode:
                    raise RuntimeError(
                        'Adapter amendment compiler exited ' + str(process.returncode)
                    )
            if sha(library) != library_sha or any(
                sha(source / name) != item['sha256'] for name, item in inventory.items()
            ):
                raise ValueError('Official library/source changed during adapter-only amendment')
            target.replace(directory / 'draco_codec')
        report.update(
            status='pass',
            binary=str(directory / 'draco_codec'),
            binary_sha256=sha(directory / 'draco_codec'),
            binary_bytes=(directory / 'draco_codec').stat().st_size,
            author_source_unchanged=True,
            official_library_unchanged=True,
        )
    except Exception as error:
        report.update(status='deferred', error_type=type(error).__name__, error=str(error))
    finally:
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        own, child = (
            resource.getrusage(resource.RUSAGE_SELF),
            resource.getrusage(resource.RUSAGE_CHILDREN),
        )
        report.update(
            elapsed_seconds=time.monotonic() - started,
            cpu_seconds=own.ru_utime + own.ru_stime + child.ru_utime + child.ru_stime,
            max_individual_process_rss_mib=max(own.ru_maxrss, child.ru_maxrss) / 1024,
        )
        (directory / 'adapter-amendment.json').write_text(
            json.dumps(report, indent=2, sort_keys=True) + '\n'
        )
        print(json.dumps(report, sort_keys=True), flush=True)
    return 0 if report['status'] == 'pass' else 2


if __name__ == '__main__':
    raise SystemExit(main())
