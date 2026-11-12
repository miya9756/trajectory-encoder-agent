#!/usr/bin/env python3
"""Build offline WebGL playback from real compressed GrowFields bake records.

The comparison page optionally embeds the original reference as an additional
payload. Native archive, browser bundle and total HTML costs remain distinct.
"""

from __future__ import annotations
import argparse, base64, hashlib, html, json, re, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path('trajectory_agent/web/growfields')
MAX_BUNDLE = 32 << 20


def build(output, *, source_root=ROOT, study_dir=None, standalone=None, reference=True):
    root = Path(source_root).resolve()
    assets = root / ASSETS
    output = Path(output).resolve()
    study = Path(study_dir).resolve() if study_dir else assets
    if (
        output == root
        or root.is_relative_to(output)
        or any(
            output.is_relative_to(root / d)
            for d in (
                'trajectory_agent',
                'trajectory_codec',
                'scripts',
                'tests',
                'benchmarks',
                'docs',
                '.agents',
            )
        )
    ):
        raise ValueError('Build output cannot overwrite project sources or an ancestor')
    report = json.loads((study / 'report.json').read_text())
    if (
        report.get('status') != 'complete'
        or report.get('metrics', {}).get('audit_passed') is not True
    ):
        raise ValueError('A complete audited bake report is required')
    sources = {
        n: (assets / n).read_text()
        for n in ('index.html', 'growfields.css', 'growfields.js', 'codec.js')
    }
    data = (study / 'growth.btrj').read_bytes()
    raw = (study / 'reference.btrj').read_bytes() if reference else None
    for content in (data, raw):
        if content is not None and (
            len(content) > MAX_BUNDLE or not content.startswith(b'BTRJ001\n')
        ):
            raise ValueError('Expected bounded compressed BTRJ001 browser data')
    if (
        len(data) != report['metrics']['browser_bytes']
        or raw is not None
        and len(raw) != report['metrics']['reference_bytes']
    ):
        raise ValueError('Report and actual browser payload byte counts disagree')
    codec_url = (
        'data:text/javascript;base64,' + base64.b64encode(sources['codec.js'].encode()).decode()
    )
    module, count = re.subn(
        r"from\s+['\"]\./codec\.js['\"]",
        lambda m: 'from ' + json.dumps(codec_url),
        sources['growfields.js'],
    )
    if count != 1:
        raise ValueError('Expected one local browser decoder module import')
    page, count = re.subn(
        r'<link\b[^>]*href=["\'](?:\./)?growfields\.css["\'][^>]*>',
        lambda m: '<style>'
        + sources['growfields.css'].replace('</style', '<\\/style')
        + '</style>',
        sources['index.html'],
        flags=re.I,
    )
    if count != 1:
        raise ValueError('Expected one GrowFields style link')

    def embed(name, content):
        return (
            '<script type="application/octet-stream" id="'
            + name
            + '">'
            + base64.b64encode(content).decode()
            + '</script>'
        )

    page_report = dict(
        report,
        reference_embedded=bool(raw),
        download_scope='HTML includes application code and base64 browser data'
        + (
            ' plus a separate raw comparison reference' if raw else '; no raw reference is embedded'
        ),
    )
    payload = embed('growfields-data', data)
    if raw is not None:
        payload += '\n' + embed('growfields-reference', raw)
    payload += (
        '\n<script type="application/json" id="growfields-report">'
        + json.dumps(page_report, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
        + '</script>'
    )
    payload += '\n<script type="module">' + module.replace('</script', '<\\/script') + '</script>'
    page, count = re.subn(
        r'<script\b[^>]*src=["\'](?:\./)?growfields\.js["\'][^>]*>\s*</script>',
        lambda m: payload,
        page,
        flags=re.I,
    )
    if count != 1:
        raise ValueError('Expected one GrowFields viewer module')
    if re.search(r'<(?:script|link)\b[^>]*(?:src|href)=["\']https?://', page, re.I):
        raise ValueError('Remote runtime dependency forbidden')
    if standalone is not None:
        standalone = Path(standalone).resolve()
        if standalone.is_relative_to(assets) or standalone.is_relative_to(study):
            raise ValueError('Standalone path cannot overwrite input assets')
    manifest = dict(
        schema=1,
        entrypoint='index.html',
        external_runtime_dependencies=[],
        browser_bundle_bytes=len(data),
        comparison_reference_bytes=len(raw) if raw else 0,
        native_bytes=report['metrics']['native_bytes'],
        raw_records_bytes=report['metrics']['raw_bytes'],
        html_bytes=len(page.encode()),
        html_sha256=hashlib.sha256(page.encode()).hexdigest(),
        reference_embedded=bool(raw),
        asset_sha256={n: hashlib.sha256(s.encode()).hexdigest() for n, s in sources.items()},
        bake_report_sha256=hashlib.sha256((study / 'report.json').read_bytes()).hexdigest(),
        warning='The comparison reference and HTML/base64 overhead are separate from the compressed browser bundle.',
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / 'index.html').write_text(page)
    (output / 'build-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if standalone is not None:
        standalone.parent.mkdir(parents=True, exist_ok=True)
        standalone.write_text(page)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('public/growfields'))
    p.add_argument('--study-dir', type=Path)
    p.add_argument('--standalone', type=Path)
    p.add_argument('--without-reference', action='store_true')
    a = p.parse_args()
    try:
        m = build(
            a.output,
            study_dir=a.study_dir,
            standalone=a.standalone,
            reference=not a.without_reference,
        )
    except (OSError, ValueError, KeyError) as e:
        p.exit(2, 'build_growfields_demo: ' + str(e) + '\n')
    print(
        json.dumps(
            {
                k: m[k]
                for k in (
                    'html_bytes',
                    'browser_bundle_bytes',
                    'comparison_reference_bytes',
                    'reference_embedded',
                    'html_sha256',
                )
            }
        )
    )


if __name__ == '__main__':
    main()
