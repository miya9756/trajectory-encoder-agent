"""Retrieve and Git-verify only the frozen Draco native source subset."""

from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import resource
import signal
import tarfile
import time
import urllib.request

COMMIT = '554628821c3448319d7d4ae48db170b8c63e1aaf'
CAP = 16 << 20
URL = 'https://codeload.github.com/google/draco/tar.gz/' + COMMIT


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--author-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.author_dir.resolve(strict=True)
    old_path = out / 'fetch.json'
    old = json.loads(old_path.read_text())
    if old.get('author_commit') != COMMIT or old.get('status') != 'deferred':
        raise ValueError('Need the original preserved full-archive deferral')
    selected = out / 'selected-source'
    if selected.exists() or (out / 'selected-fetch.json').exists():
        raise ValueError('The single selected-source attempt already exists')
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (384 << 20, 384 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    signal.signal(
        signal.SIGALRM,
        lambda *_: (_ for _ in ()).throw(TimeoutError('90 second selected-source gate deadline')),
    )
    signal.alarm(90)
    received = old['received_bytes']
    started = time.monotonic()
    selected.mkdir()
    report = dict(
        schema=1,
        status='running',
        source_url=URL,
        author_commit=COMMIT,
        tag='1.5.9',
        received_cap_bytes=CAP,
        prior_received_bytes=received,
        full_archive_received=False,
        original_fetch_sha256=hashlib.sha256(old_path.read_bytes()).hexdigest(),
        selection='all root regular files plus cmake/** and src/** blobs; tests and transcoder disabled',
        limits=dict(
            address_space_bytes=384 << 20,
            cpu_seconds=30,
            wall_seconds=90,
            threads=1,
            expanded_write_bytes=32 << 20,
            selected_files=4096,
        ),
    )

    def request(url):
        return urllib.request.urlopen(
            urllib.request.Request(
                url, headers={'User-Agent': 'trajectory-reference-source-audit'}
            ),
            timeout=20,
        )

    class Capped(io.RawIOBase):
        def __init__(self, response):
            self.response = response
            self.digest = hashlib.sha256()

        def readable(self):
            return True

        def read(self, size=-1):
            nonlocal received
            allowance = CAP - received
            if allowance <= 0:
                raise MemoryError('Cumulative selected-source received-byte cap exhausted')
            data = self.response.read(min(64 << 10, allowance, size if size >= 0 else 64 << 10))
            received += len(data)
            self.digest.update(data)
            return data

    try:
        tree_url = 'https://api.github.com/repos/google/draco/git/trees/' + COMMIT + '?recursive=1'
        with request(tree_url) as response:
            reader = Capped(response)
            tree_data = reader.read((1 << 20) + 1)
            # urllib may return a shorter read; continue up to the metadata cap.
            while len(tree_data) <= 1 << 20:
                block = reader.read((1 << 20) + 1 - len(tree_data))
                if not block:
                    break
                tree_data += block
        if len(tree_data) > 1 << 20:
            raise MemoryError('Pinned tree metadata exceeds1MiB')
        tree = json.loads(tree_data)
        if tree.get('truncated') is not False or tree.get('sha') != COMMIT:
            raise ValueError('Pinned complete Git tree metadata required')
        (out / 'selected-tree.json').write_bytes(tree_data)
        required = {
            item['path']: item
            for item in tree['tree']
            if item['type'] == 'blob'
            and ('/' not in item['path'] or item['path'].startswith(('cmake/', 'src/')))
        }
        if (
            not required
            or len(required) > 4096
            or sum(item['size'] for item in required.values()) > 32 << 20
        ):
            raise MemoryError('Selected native source inventory exceeds fixed bounds')
        if any(item.get('mode') not in ('100644', '100755') for item in required.values()):
            raise ValueError('Selected source inventory contains links or unsupported modes')
        report.update(
            tree_metadata_sha256=hashlib.sha256(tree_data).hexdigest(),
            tree_metadata_bytes=len(tree_data),
            selected_files=len(required),
            selected_bytes=sum(item['size'] for item in required.values()),
        )
        remaining = set(required)
        inventory = {}
        expanded = 0
        with request(URL) as response:
            reader = Capped(response)
            with tarfile.open(fileobj=reader, mode='r|gz') as archive:
                for member in archive:
                    name = PurePosixPath(member.name)
                    if (
                        name.is_absolute()
                        or '..' in name.parts
                        or not name.parts
                        or not name.parts[0].startswith('draco-')
                    ):
                        raise ValueError('Unsafe selected-source archive member')
                    relative = str(PurePosixPath(*name.parts[1:]))
                    if relative not in required:
                        continue
                    if (
                        relative not in remaining
                        or not member.isfile()
                        or member.size != required[relative]['size']
                    ):
                        raise ValueError(
                            'Selected source member type/size/uniqueness differs from Git tree'
                        )
                    expanded += member.size
                    if expanded > 32 << 20:
                        raise MemoryError('Selected source expanded-write cap exceeded')
                    data = archive.extractfile(member).read(member.size + 1)
                    blob = hashlib.sha1(
                        b'blob ' + str(len(data)).encode() + b'\0' + data
                    ).hexdigest()
                    if len(data) != member.size or blob != required[relative]['sha']:
                        raise ValueError('Selected source Git blob hash mismatch: ' + relative)
                    path = selected / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                    inventory[relative] = dict(
                        bytes=len(data), git_blob_sha1=blob, sha256=hashlib.sha256(data).hexdigest()
                    )
                    remaining.remove(relative)
                    if not remaining:
                        break
            report['received_archive_prefix_sha256'] = reader.digest.hexdigest()
        if remaining:
            raise ValueError(
                'Archive stream ended before selected native source inventory completed'
            )
        inventory_data = (json.dumps(inventory, sort_keys=True, indent=2) + '\n').encode()
        (out / 'selected-source-inventory.json').write_bytes(inventory_data)
        report.update(
            status='pass',
            selected_tree_complete=True,
            source_root=str(selected),
            source_inventory_sha256=hashlib.sha256(inventory_data).hexdigest(),
            license='Apache-2.0',
            license_sha256=inventory['LICENSE']['sha256'],
        )
    except Exception as error:
        report.update(
            status='deferred',
            selected_tree_complete=False,
            error_type=type(error).__name__,
            error=str(error),
        )
    finally:
        report.update(
            received_bytes=received,
            new_received_bytes=received - old['received_bytes'],
            elapsed_seconds=time.monotonic() - started,
        )
        (out / 'selected-fetch.json').write_text(
            json.dumps(report, indent=2, sort_keys=True) + '\n'
        )
        print(json.dumps(report, sort_keys=True), flush=True)
    return 0 if report['status'] == 'pass' else 2


if __name__ == '__main__':
    raise SystemExit(main())
