import hashlib, json, os, resource, signal, time, urllib.request, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
signal.alarm(120)
source = json.loads((ROOT / 'source-provenance.json').read_text())
total = source['received_bytes']
cap = source['download_cap_bytes']
records = []
started = time.monotonic()
meta = dict(status='running', source_received_bytes=total, download_cap_bytes=cap, requests=records)
try:
    deps = ROOT / 'deps'
    deps.mkdir(exist_ok=True)
    for name in ['zstd-jni-1.5.4-2.jar', 'zstd-jni-1.5.4-2.pom']:
        url = 'https://repo.maven.apache.org/maven2/com/github/luben/zstd-jni/1.5.4-2/' + name
        row = dict(url=url, received_bytes=0)
        records.append(row)
        with urllib.request.urlopen(
            urllib.request.Request(
                url, headers={'User-Agent': 'trajectory-encoder-agent-bounded-baseline'}
            ),
            timeout=30,
        ) as response, (deps / name).open('xb') as f:
            row['http_status'] = response.status
            row['content_length'] = response.headers.get('Content-Length')
            if row['content_length'] and int(row['content_length']) > cap - total:
                raise ValueError('Declared dependency bytes exceed total cap')
            h = hashlib.sha256()
            while True:
                b = response.read(min(1 << 20, cap - total + 1))
                if not b:
                    break
                total += len(b)
                row['received_bytes'] += len(b)
                if total > cap:
                    raise ValueError('Total author+dependency download cap exceeded')
                f.write(b)
                h.update(b)
            row['sha256'] = h.hexdigest()
    meta.update(
        status='fetched-not-executed',
        received_bytes=total,
        elapsed_seconds=time.monotonic() - started,
    )
except BaseException as e:
    meta.update(status='failed', received_bytes=total, error_type=type(e).__name__, error=str(e))
    raise
finally:
    (ROOT / 'dependency-provenance.json').write_text(json.dumps(meta, indent=2) + '\n')
print(json.dumps(meta, indent=2))
