"""Single bounded official-source fetch gate; no dependency or rescue fetches."""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import tarfile
import time
import urllib.request

TAG = '1.5.9'
CAP = 16 << 20
URL = 'https://codeload.github.com/google/draco/tar.gz/refs/tags/' + TAG


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (384 << 20, 384 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    signal.signal(
        signal.SIGALRM,
        lambda *_: (_ for _ in ()).throw(TimeoutError('60 second source gate deadline')),
    )
    signal.alarm(60)
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Source fetch requires a fresh external directory')
    out.mkdir(parents=True, exist_ok=True)
    received = 0
    requests = []
    started = time.monotonic()
    report = dict(
        schema=1,
        status='running',
        tag=TAG,
        source_url=URL,
        fetch_cap_bytes=CAP,
        requests=requests,
        limits=dict(cpu_seconds=30, wall_seconds=60, address_space_bytes=384 << 20, threads=1),
    )

    def fetch(url, path=None):
        nonlocal received
        entry = dict(url=url, received_bytes=0)
        requests.append(entry)
        digest = hashlib.sha256()
        data = bytearray()
        request = urllib.request.Request(
            url, headers={'User-Agent': 'trajectory-reference-source-audit'}
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            length = response.headers.get('Content-Length')
            entry['declared_content_length'] = int(length) if length else None
            if length and int(length) > CAP - received:
                raise MemoryError(
                    'Official source response exceeds remaining fixed 16 MiB fetch cap'
                )
            handle = path.open('xb') if path else None
            try:
                while received < CAP:
                    block = response.read(min(64 << 10, CAP - received))
                    if not block:
                        entry['sha256'] = digest.hexdigest()
                        return bytes(data) if path is None else None
                    received += len(block)
                    entry['received_bytes'] += len(block)
                    digest.update(block)
                    if handle:
                        handle.write(block)
                    else:
                        data.extend(block)
                raise MemoryError(
                    'Official source consumed fixed 16 MiB fetch cap; completeness unproven'
                )
            finally:
                if handle:
                    handle.close()
                entry['received_sha256'] = digest.hexdigest()

    try:
        ref = json.loads(fetch('https://api.github.com/repos/google/draco/git/ref/tags/' + TAG))
        obj = ref['object']
        if obj['type'] == 'tag':
            obj = json.loads(fetch(obj['url']))['object']
        commit = obj['sha']
        if obj['type'] != 'commit' or len(commit) != 40 or not commit.startswith('5546288'):
            raise ValueError('Official release tag changed from inspected release commit')
        report['author_commit'] = commit
        archive = out / 'draco-1.5.9.tar.gz'
        fetch(URL, archive)
        report.update(
            archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
            archive_bytes=archive.stat().st_size,
        )
        total = 0
        with tarfile.open(archive, 'r:gz') as source:
            for item in source:
                name = Path(item.name)
                if name.is_absolute() or '..' in name.parts or not (item.isdir() or item.isfile()):
                    raise ValueError('Unsafe source archive member')
                total += item.size
                if total > 256 << 20:
                    raise MemoryError('Official source extraction exceeds fixed 256 MiB allowance')
                target = out / 'source' / Path(*name.parts[1:])
                if item.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with source.extractfile(item) as stream, target.open('xb') as result:
                        while block := stream.read(64 << 10):
                            result.write(block)
        license_path = out / 'source' / 'LICENSE'
        report.update(
            status='pass',
            source_root=str(out / 'source'),
            extracted_bytes=total,
            license_sha256=hashlib.sha256(license_path.read_bytes()).hexdigest(),
            license='Apache-2.0',
        )
    except Exception as error:
        report.update(status='deferred', error_type=type(error).__name__, error=str(error))
    finally:
        report.update(received_bytes=received, elapsed_seconds=time.monotonic() - started)
        (out / 'fetch.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
        print(json.dumps(report, sort_keys=True), flush=True)
    return 0 if report['status'] == 'pass' else 2


if __name__ == '__main__':
    raise SystemExit(main())
