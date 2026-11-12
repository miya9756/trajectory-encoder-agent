import hashlib, json, os, resource, signal, tarfile, urllib.request
from pathlib import Path, PurePosixPath

AUTHOR_COMMIT = '0a3478593cf16f08a3078c65281afa4acd0780dc'
ARCHIVE_SHA256 = '91ce8f786b0b7916c7f528c0976e0b0d9396d5704d4b4a03bfdef71cf973f2ff'
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
signal.alarm(120)
base = Path(__file__).resolve().parent
ledger = base / 'fetch-ledger.json'
d = (
    json.loads(ledger.read_text())
    if ledger.exists()
    else dict(schema=1, cap_bytes=64 << 20, received_bytes=0, requests=[])
)


def save():
    ledger.write_text(json.dumps(d, indent=2) + '\n')


def fetch(url, name):
    p = base / name
    if p.exists():
        raise ValueError('Refusing existing output ' + str(p))
    entry = dict(url=url, target=str(p))
    d['requests'].append(entry)
    save()
    h = hashlib.sha256()
    got = 0
    try:
        with urllib.request.urlopen(
            urllib.request.Request(
                url, headers={'User-Agent': 'trajectory-encoder-agent-baseline'}
            ),
            timeout=30,
        ) as r, p.open('wb') as f:
            entry.update(status=r.status, content_length=r.headers.get('Content-Length'))
            while True:
                b = r.read(min(1 << 20, d['cap_bytes'] - d['received_bytes'] + 1))
                if not b:
                    break
                d['received_bytes'] += len(b)
                got += len(b)
                if d['received_bytes'] > d['cap_bytes']:
                    raise ValueError('Cumulative 64MiB download cap exceeded')
                h.update(b)
                f.write(b)
        entry.update(bytes=got, sha256=h.hexdigest(), complete=True)
        save()
        return p
    except Exception as e:
        entry.update(bytes=got, error=repr(e), complete=False)
        save()
        raise


info = json.loads(
    fetch(
        'https://api.github.com/repos/ivg-design/bbsolver/commits/' + AUTHOR_COMMIT, 'commit.json'
    ).read_text()
)
commit = info['sha']
d.update(author_commit=commit, commit_timestamp=info['commit']['committer']['date'])
save()
if commit != AUTHOR_COMMIT:
    raise ValueError('Pinned author commit differs')
p = fetch('https://codeload.github.com/ivg-design/bbsolver/tar.gz/' + commit, 'source.tar.gz')
if hashlib.sha256(p.read_bytes()).hexdigest() != ARCHIVE_SHA256:
    raise ValueError('Pinned author source archive differs')
source = base / 'source'
source.mkdir(exist_ok=False)
with tarfile.open(p, 'r:gz') as t:
    members = t.getmembers()
    raw = sum(m.size for m in members if m.isfile())
    if len(members) > 20000 or raw > 96 << 20:
        raise ValueError('Source extraction cap exceeded')
    for m in members:
        parts = PurePosixPath(m.name).parts
        if not parts or '..' in parts or PurePosixPath(m.name).is_absolute():
            raise ValueError('Unsafe source path')
        if len(parts) == 1:
            continue
        target = source.joinpath(*parts[1:])
        if m.isdir():
            target.mkdir(parents=True, exist_ok=True)
        elif m.isfile():
            target.parent.mkdir(parents=True, exist_ok=True)
            with t.extractfile(m) as f, target.open('wb') as out:
                while True:
                    b = f.read(1 << 20)
                    if not b:
                        break
                    out.write(b)
        else:
            raise ValueError('Nonregular source archive member')
d.update(
    source_archive_uncompressed_bytes=raw, source_dir=str(source), status='source-fetched-not-built'
)
save()
print(
    json.dumps(
        dict(
            commit=commit,
            received_bytes=d['received_bytes'],
            source_raw_bytes=raw,
            source_files=sum(p.is_file() for p in source.rglob('*')),
        )
    )
)
