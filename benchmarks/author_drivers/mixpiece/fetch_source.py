import os, resource, signal, urllib.request, json, hashlib, time, tarfile, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
resource.setrlimit(resource.RLIMIT_CPU, (30, 30))


def timeout(*a):
    raise TimeoutError('Source fetch wall cap exhausted')


signal.signal(signal.SIGALRM, timeout)
signal.alarm(180)
cap = 64 << 20
total = 0
started = time.monotonic()
records = []
meta = dict(
    status='running',
    repository='https://github.com/xkitsios/Mix-Piece_Sim-Piece',
    pinned_commit='f4e875c346d5986660a05d54a9d167a1cdfe023e',
    download_cap_bytes=cap,
    received_bytes=0,
    requests=records,
)


def save():
    meta['received_bytes'] = total
    meta['elapsed_seconds'] = time.monotonic() - started
    (ROOT / 'source-provenance.json').write_text(json.dumps(meta, indent=2) + '\n')


def fetch(url, path, limit):
    global total
    row = dict(url=url, received_bytes=0)
    records.append(row)
    request = urllib.request.Request(
        url,
        headers={
            'User-Agent': 'trajectory-encoder-agent-bounded-baseline',
            'Accept': 'application/vnd.github+json' if 'api.github.com' in url else '*/*',
        },
    )
    with urllib.request.urlopen(request, timeout=45) as response, path.open('xb') as f:
        row['http_status'] = response.status
        row['content_length'] = response.headers.get('Content-Length')
        row['etag'] = response.headers.get('ETag')
        declared = response.headers.get('Content-Length')
        if declared and int(declared) > min(limit, cap - total):
            raise ValueError('Declared download size exceeds cap')
        h = hashlib.sha256()
        while True:
            b = response.read(min(1 << 20, cap - total + 1))
            if not b:
                break
            total += len(b)
            row['received_bytes'] += len(b)
            if total > cap or row['received_bytes'] > limit:
                raise ValueError('Cumulative source download cap exhausted')
            f.write(b)
            h.update(b)
        row['sha256'] = h.hexdigest()
    return path


try:
    api = fetch(
        'https://api.github.com/repos/xkitsios/Mix-Piece_Sim-Piece/commits/f4e875c346d5986660a05d54a9d167a1cdfe023e',
        ROOT / 'commit-api.json',
        1 << 20,
    )
    item = json.loads(api.read_text())
    sha = item['sha']
    assert sha == meta['pinned_commit']
    meta['commit'] = sha
    meta['commit_url'] = item['html_url']
    meta['commit_timestamp'] = item['commit']['committer']['date']
    save()
    archive = fetch(
        'https://codeload.github.com/xkitsios/Mix-Piece_Sim-Piece/tar.gz/' + sha,
        ROOT / 'source.tar.gz',
        cap - total,
    )
    with tarfile.open(archive, 'r:gz') as t:
        entries = t.getmembers()
        assert len(entries) < 10000
        rootprefix = 'Mix-Piece_Sim-Piece-' + sha + '/'
        raw = sum(e.size for e in entries)
        assert raw < 128 << 20
        for e in entries:
            name = e.name
            assert name == 'Mix-Piece_Sim-Piece-' + sha or name.startswith(rootprefix)
            assert not name.startswith('/') and '..' not in Path(name).parts
            assert e.isdir() or e.isfile(), ('Special archive member', name)
        listing = [
            dict(name=e.name, size=e.size, type='directory' if e.isdir() else 'file')
            for e in entries
        ]
        (ROOT / 'archive-members.json').write_text(json.dumps(listing, indent=2) + '\n')
        source = ROOT / 'source'
        source.mkdir()
        for e in entries:
            if e.name == 'Mix-Piece_Sim-Piece-' + sha:
                continue
            rel = e.name[len(rootprefix) :]
            target = source / rel
            if e.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with t.extractfile(e) as src, target.open('xb') as dst:
                    while b := src.read(1 << 20):
                        dst.write(b)
        meta.update(
            status='fetched-not-executed',
            archive_raw_bytes=raw,
            archive_members=len(entries),
            source_dir=str(source),
        )
    save()
    print(json.dumps(meta, indent=2))
except BaseException as e:
    meta.update(status='failed', error_type=type(e).__name__, error=str(e))
    save()
    raise
