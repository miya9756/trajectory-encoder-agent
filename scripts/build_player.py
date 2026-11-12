#!/usr/bin/env python3
"""Build a dependency-free, offline HTML player from the packaged web assets.

The optional TVIEW preview is synthetic or explicitly supplied by the caller.
Native compressed TRC archives remain local and use the Python player server.
"""

from __future__ import annotations
import argparse, base64, hashlib, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path('trajectory_agent/web/player')


def build(output, *, source_root=ROOT, demo=None, standalone=None):
    source_root = Path(source_root).resolve()
    output = Path(output).resolve()
    assets = source_root / ASSETS
    protected = (
        'trajectory_agent',
        'trajectory_codec',
        'benchmarks',
        'tests',
        'scripts',
        'docs',
        '.agents',
    )
    if (
        output == source_root
        or source_root.is_relative_to(output)
        or any(output.is_relative_to(source_root / name) for name in protected)
    ):
        raise ValueError('Output must not overwrite source files or a repository ancestor')
    sources = {
        name: (assets / name).read_text() for name in ('index.html', 'player.css', 'player.js')
    }
    page = sources['index.html']
    css = '<style>' + sources['player.css'].replace('</style', '<\\/style') + '</style>'
    page, count = re.subn(
        r'<link\b[^>]*href=["\'](?:\./)?player\.css["\'][^>]*>', lambda m: css, page, flags=re.I
    )
    if count != 1:
        raise ValueError('Expected exactly one local player.css link')
    code = (
        '<script type="module">'
        + sources['player.js'].replace('</script', '<\\/script')
        + '</script>'
    )
    page, count = re.subn(
        r'<script\b[^>]*src=["\'](?:\./)?player\.js["\'][^>]*>\s*</script>',
        lambda m: code,
        page,
        flags=re.I,
    )
    if count != 1:
        raise ValueError('Expected exactly one local player.js module')
    default_demo = assets / 'demo.tview'
    demo = (
        Path(demo).resolve()
        if demo is not None
        else (default_demo if default_demo.exists() else None)
    )
    demo_hash = None
    if demo is not None:
        if demo.stat().st_size > 8 << 20:
            raise ValueError('Embedded preview exceeds the 8MiB build limit')
        data = demo.read_bytes()
        if not data.startswith(b'TVIEW001'):
            raise ValueError('Expected TVIEW001 preview bytes')
        demo_hash = hashlib.sha256(data).hexdigest()
        embed = (
            '<script id="trajectory-demo" type="application/octet-stream">'
            + base64.b64encode(data).decode('ascii')
            + '</script>'
        )
        page = page.replace('<script type="module">', embed + '\n<script type="module">', 1)
    if re.search(r'<(?:script|link)\b[^>]*(?:src|href)=["\']https?://', page, re.I):
        raise ValueError('The offline player must not require remote scripts or styles')
    if standalone is not None:
        standalone = Path(standalone).resolve()
        protected = [assets / name for name in sources]
        if standalone in protected or (demo is not None and standalone == demo):
            raise ValueError('Standalone path overlaps an input')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'index.html').write_text(page)
    manifest = dict(
        schema=1,
        entrypoint='index.html',
        mode='static-portable-preview',
        native_trc_decoder='local Python server',
        external_runtime_dependencies=[],
        embedded_demo_sha256=demo_hash,
        asset_sha256={n: hashlib.sha256(s.encode()).hexdigest() for n, s in sources.items()},
        output_sha256=hashlib.sha256(page.encode()).hexdigest(),
    )
    (output / 'player-build.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if standalone is not None:
        standalone.parent.mkdir(parents=True, exist_ok=True)
        standalone.write_text(page)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('public'))
    p.add_argument('--demo', type=Path)
    p.add_argument('--standalone', type=Path)
    a = p.parse_args()
    try:
        r = build(a.output, demo=a.demo, standalone=a.standalone)
    except (OSError, ValueError) as e:
        p.exit(2, 'build_player: ' + str(e) + '\n')
    print(
        json.dumps(
            dict(
                output=str(a.output.resolve()),
                embedded_demo=bool(r['embedded_demo_sha256']),
                sha256=r['output_sha256'],
            )
        )
    )


if __name__ == '__main__':
    main()
