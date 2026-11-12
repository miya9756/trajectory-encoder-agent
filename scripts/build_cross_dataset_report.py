#!/usr/bin/env python3
"""Consolidate saved metadata; never runs an encoder or opens trajectory arrays."""

from __future__ import annotations
import argparse, hashlib, html, json, re, zipfile
from pathlib import Path
import cross_dataset_growfields as G
import cross_dataset_mesh as M

ROOT = Path(__file__).resolve().parents[1]
MIDDLE = 0.0005
LINKS = {
    'MDZ': 'https://github.com/szcompressor/SZ3',
    'HRTC': 'https://onlinelibrary.wiley.com/doi/10.1002/jcc.24405',
    'HPEZ': 'https://doi.org/10.1145/3639259',
    'PFPL': 'https://github.com/burtscher/PFPL',
    'SPERR': 'https://github.com/NCAR/SPERR',
    'Mix-Piece': 'https://www2.aueb.gr/users/kotidis/Publications/mixpiece.pdf',
    'Draco': 'https://github.com/google/draco',
    'TVMC': 'https://github.com/SINRG-Lab/TVMC',
    'N4MC': 'https://arxiv.org/abs/2602.20312',
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def number(v, digits=3):
    return '—' if v is None else f'{v:.{digits}f}'


def integer(v):
    return '—' if v is None else f'{v:,}'


def browser_alternative(grow):
    return min(
        (
            r
            for r in grow['rows']
            if r['browser_bytes'] is not None and r['role'] != 'shipped_browser_demo'
        ),
        key=lambda r: r['browser_bytes'],
    )


def table(headers, rows):
    return '\n'.join(
        ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
        + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]
    )


def readme_results(mesh, grow):
    shipped = next(r for r in grow['rows'] if r['role'] == 'shipped_browser_demo')
    other = browser_alternative(grow)
    rows = [
        [
            '[GrowFields browser demo](docs/cookbook/report.md#playback)',
            f"**{integer(shipped['browser_bytes'])} B ({grow['dataset']['raw_dense_bytes']/shipped['browser_bytes']:.2f}×)**",
            f"**{100*(1-shipped['browser_bytes']/other['browser_bytes']):.2f}% fewer bytes** than the best other browser candidate ({other['label']}); academic baselines unmeasured",
            'Unified timing not yet measured',
        ]
    ]
    for corpus, title, url in [
        ('cloth', 'Cloth', 'cloth/performance'),
        ('dt4d', 'DeformingThings4D', 'deformingthings4d'),
    ]:
        items = [r for r in mesh['rows'] if r['dataset'] == corpus and r['epsilon_ratio'] == MIDDLE]
        current = next(r for r in items if r['role'] == 'shipped_current')
        best = min(
            (r for r in items if r['role'] == 'authored_reference'),
            key=lambda r: r['complete_bytes'],
        )
        rows.append(
            [
                f'[{title}](docs/cookbook/report.md#evidence)',
                f"**{current['complete_bytes']/1e6:.3f} MB ({current['raw_ratio']:.2f}×)**",
                f"**{100*(1-current['complete_bytes']/best['complete_bytes']):.2f}% fewer bytes** than {best['label']}",
                f"**{current['encode_seconds']:.2f} / {current['decode_seconds']:.2f} s**",
            ]
        )
    return '\n'.join(
        [
            '[Full three-dataset scorecard and reference coverage](docs/cookbook/report.md#evidence) · '
            '[Search-cost comparison](docs/cookbook/report.md#evidence)',
            '',
            table(
                [
                    'Dataset / shipped path',
                    '★ Complete shipped output',
                    'Measured size comparison',
                    'Current encode / decode',
                ],
                rows,
            ),
            '',
            'Mesh rows use `epsilon = 0.0005 × D0`. Each dataset has six complete fields; times sum six per-field medians from three repetitions. '
            'The latest encoding/decoding times are from the paired shipped-code run; reference bytes come from the full-catalogue studies and remain comparable through exact packet equality. '
            'Current all-reference timing reruns are still missing.',
            '',
            'GrowFields is one local bake with 236,045 visible samples and a 0.5 source-unit (~mm) bound. Its browser bundle excludes application code and the optional comparison reference. '
            'Its exploratory candidate-only times do not satisfy the mesh benchmark timing contract. Browser/native objectives have different winners.',
            '',
            'All results retain full observation coverage. ★ identifies the shipped output for each input scope; the GrowFields browser path and optional MDZ mesh selector are distinct. '
            '**The evidence supports useful storage gains on both mesh corpora, with paid selection cost; it does not yet establish SOTA across all three datasets.**',
            '',
            'The latest exact search optimization preserves winning packets while reducing verified encoding time by **5.97% on cloth** and **14.30% on DT4D** against contemporaneous frozen controls. '
            'Priority gaps are GrowFields author-codec coverage, current all-method timings, and a fresh multi-sequence holdout.',
            '',
            '[Component and knot-allocation studies](docs/cookbook/report.md#evidence) · '
            '[Historical mixed-trajectory comparison](docs/cookbook/report.md#evidence) · '
            '[Mesh pipeline and attribution](docs/cookbook/report.md#recipes)',
        ]
    )


def headline(mesh, grow):
    shipped = next(r for r in grow['rows'] if r['role'] == 'shipped_browser_demo')
    other = browser_alternative(grow)
    raw = grow['dataset']['raw_dense_bytes']
    rows = [
        [
            'GrowFields',
            f"**★ Browser demo**: {integer(shipped['browser_bytes'])} B",
            f"{other['label']} browser: {integer(other['browser_bytes'])} B",
            f"{100*(1-shipped['browser_bytes']/other['browser_bytes']):.2f}% fewer; {raw/shipped['browser_bytes']:.2f}× dense/browser",
            'No matched academic baseline; one bake',
        ]
    ]
    for corpus in ('cloth', 'dt4d'):
        items = [r for r in mesh['rows'] if r['dataset'] == corpus and r['epsilon_ratio'] == MIDDLE]
        current = next(r for r in items if r['role'] == 'shipped_current')
        authored = [r for r in items if r['role'] == 'authored_reference']
        best = min(authored, key=lambda r: r['complete_bytes'])
        rows.append(
            [
                'Cloth' if corpus == 'cloth' else 'DT4D',
                f"**★ Shipped**: {current['complete_bytes']/1e6:.3f} MB",
                f"{best['label']}: {best['complete_bytes']/1e6:.3f} MB",
                f"{100*(1-current['complete_bytes']/best['complete_bytes']):.2f}% fewer; {current['raw_ratio']:.2f}× raw/archive",
                '5 matched author references; current timing rerun incomplete',
            ]
        )
    return rows


def mesh_table(rows):
    rank = {
        'shipped_current': 0,
        'paired_control': 1,
        'frozen_selector': 2,
        'authored_reference': 3,
        'static_reference': 4,
        'component': 5,
    }
    ordered = sorted(rows, key=lambda r: (r['dataset'], rank[r['role']], r['label']))
    data = []
    for r in ordered:
        label = '**★ Shipped selector (current)**' if r['role'] == 'shipped_current' else r['label']
        data.append(
            [
                r['dataset'],
                label,
                number(r['complete_bytes'] / 1e6),
                number(r['raw_ratio'], 2) + '×',
                number(r['rms_percent_D0'], 5),
                number(r['max_over_epsilon'], 3),
                number(r['encode_seconds']),
                number(r['decode_seconds']),
                r['cohort'],
            ]
        )
    return table(
        [
            'Dataset',
            'Method / tested version',
            'Complete MB',
            'Raw/archive',
            'RMS / D0 (%)',
            'max / ε',
            'Encode s',
            'Decode s',
            'Timing cohort',
        ],
        data,
    )


def markdown(mesh, grow, hpez):
    browser_ship = next(r for r in grow['rows'] if r['role'] == 'shipped_browser_demo')
    browser_other = browser_alternative(grow)
    browser_delta = next(r for r in grow['rows'] if r['codec_method'] == 'delta')
    coverage = []
    for name in ('MDZ', 'HRTC', 'PFPL', 'SPERR', 'Mix-Piece'):
        coverage.append(
            [
                f'[{name}]({LINKS[name]})',
                'Not measured',
                'Measured',
                'Measured',
                'Original-ID / max-Euclidean adapters',
            ]
        )
    coverage += [
        [
            f'[HPEZ / QoZ2]({LINKS["HPEZ"]})',
            'Not measured',
            'Historical addendum',
            'Not measured',
            'Separate study; unified timing unavailable',
        ],
        [
            f'[Draco]({LINKS["Draco"]})',
            'Not measured',
            'Not measured',
            'Measured',
            'Independent static frames',
        ],
        [
            f'[TVMC (MMSys 2025)]({LINKS["TVMC"]})',
            'Not measured',
            'Not measured',
            'Not measured',
            'Separate surface-RD contract needed',
        ],
        [
            f'[N4MC (2026)]({LINKS["N4MC"]})',
            'Not measured',
            'Not measured',
            'Not measured',
            'Separate surface-RD / GPU contract needed',
        ],
    ]
    parts = [
        '# Shipped paths versus measured reference implementations',
        '',
        '**Decision: storage evidence is strong on the two mesh corpora; a comprehensive three-dataset SOTA claim is not yet supported.** '
        'The missing GrowFields academic comparisons and noncontemporaneous current/baseline timings deserve a focused benchmark round before further algorithm expansion.',
        '',
        'This is a metadata-only evidence audit, not a new compression experiment. ★ identifies shipped output in its stated input scope. '
        'GrowFields uses a browser-demo trajectory codec; cloth and DT4D use the four-way MDZ mesh selector. '
        'There is no common measured selector across all three inputs.',
        '',
        '## At a glance',
        '',
        table(
            [
                'Dataset',
                'Shipped output',
                'Measured size comparator',
                'Storage result',
                'Evidence gap',
            ],
            headline(mesh, grow),
        ),
        '',
        'The mesh headline uses the middle ceiling `epsilon/D0 = 0.0005` and the smallest pooled authored-reference archive, MDZ. '
        'Equal maximum-error ceilings permit different measured RMS; the tables below retain distortion. '
        'GrowFields has a different error budget, visibility pattern, raw-byte denominator and browser transport. No average compression ratio is computed across these scopes.',
        '',
        '## Baseline coverage',
        '',
        table(['Reference', 'GrowFields', 'Cloth', 'DT4D', 'Comparison contract'], coverage),
        '',
        '“Measured” means the pinned author core with the project\'s complete transport and original-source audit. '
        'It is not an assertion that every current SOTA method or configuration is covered. HRTC is a classic 2016 reference; '
        'MDZ, SPERR, Mix-Piece and PFPL span 2022–2025. Draco does not exploit temporal coherence. '
        '[Primary references, TVMC naming correction and scope audit](../../cookbook/report.md#evidence).',
        '',
        '## Mesh comparison at the middle ceiling',
        '',
        '**Timing cohort key:** `C-cloth` and `C-dt4d` are the earlier full-catalogue runs; '
        '`P-current` is the latest paired run, with both the frozen control and shipped selector shown; `D-static` is the DT4D per-frame Draco supplement. '
        'Compare runtime ratios within a cohort. The current-versus-catalogue storage join is independently supported by exact winning-packet and decoded-array equality. '
        'No current selector/baseline timing speedup is inferred from different runs.',
        '',
        mesh_table(
            [r for r in mesh['rows'] if r['epsilon_ratio'] == MIDDLE and r['role'] != 'component']
        ),
        '',
        'All first-party component policies also appear in the all-ceilings appendix.',
        '',
        'MB means decimal complete-archive MB. Each mesh dataset has six complete fields; times sum six per-field medians, with three encoder and isolated-decoder repetitions. '
        'Cloth contains 5,262,480 vertex–frames and 63,673,848 raw geometry bytes; DT4D contains 2,532,020 vertex–frames and 30,988,256 bytes. '
        'All original vertices, frames, clocks and topology remain present. Encoder time includes the complete selector/API plus common fresh acceptance. '
        'Observed repetition ranges and raw witnesses remain in the source reports.',
        '',
        '### Current selector update, matched paired controls',
        '',
    ]
    paired = []
    for corpus in ('cloth', 'dt4d'):
        rows = [r for r in mesh['rows'] if r['dataset'] == corpus and r['epsilon_ratio'] == MIDDLE]
        before = next(r for r in rows if r['role'] == 'paired_control')
        after = next(r for r in rows if r['role'] == 'shipped_current')
        paired.append(
            [
                corpus,
                number(before['encode_seconds']),
                number(after['encode_seconds']),
                f"{100*(1-after['encode_seconds']/before['encode_seconds']):.2f}%",
                'Exact packet and decoded-array equality',
            ]
        )
    parts += [
        table(
            [
                'Dataset',
                'P-current frozen control encode s',
                '★ Shipped encode s',
                'Less encoding time',
                'Quality/storage check',
            ],
            paired,
        ),
        '',
        'This matched control is the timing baseline for the shipped update. The older full-catalogue selector timings are separate observations, '
        'so their absolute wall times must not substitute for the paired control.',
        '',
        '### Matched catalogue-era storage/time trade-off',
        '',
    ]
    matched = []
    for corpus in ('cloth', 'dt4d'):
        rows = [r for r in mesh['rows'] if r['dataset'] == corpus and r['epsilon_ratio'] == MIDDLE]
        old = next(r for r in rows if r['role'] == 'frozen_selector')
        ref = min(
            (r for r in rows if r['role'] == 'authored_reference'),
            key=lambda r: r['complete_bytes'],
        )
        matched.append(
            [
                corpus,
                ref['label'],
                f"{100*(1-old['complete_bytes']/ref['complete_bytes']):.2f}%",
                f"{old['encode_seconds']/ref['encode_seconds']:.2f}×",
                f"{old['decode_seconds']/ref['decode_seconds']:.2f}×",
                old['cohort'],
            ]
        )
    parts += [
        table(
            [
                'Dataset',
                'Smallest authored reference',
                'Selector fewer bytes',
                'Selector/reference encode time',
                'Selector/reference decode time',
                'Matched cohort',
            ],
            matched,
        ),
        '',
        'This trade-off table concerns the earlier selector implementation measured alongside the baselines. '
        'The latest exact optimization lowers selector cost with identical output, but its contemporary run did not rerun every baseline. '
        'PFPL also provides a faster/larger recorded operating point. The evidence does not establish universal Pareto dominance.',
        '',
        '### What selection adds beyond the fixed components',
        '',
    ]
    components = []
    for corpus in ('cloth', 'dt4d'):
        items = [r for r in mesh['rows'] if r['dataset'] == corpus and r['epsilon_ratio'] == MIDDLE]
        selector = next(r for r in items if r['role'] == 'frozen_selector')
        best = min(
            (r for r in items if r['role'] == 'component'), key=lambda r: r['complete_bytes']
        )
        components.append(
            [
                corpus,
                best['label'],
                number(best['complete_bytes'] / 1e6),
                number(selector['complete_bytes'] / 1e6),
                f"{100*(1-selector['complete_bytes']/best['complete_bytes']):.2f}%",
                f"{selector['encode_seconds']/best['encode_seconds']:.2f}×",
                selector['cohort'],
            ]
        )
    parts += [
        table(
            [
                'Dataset',
                'Best fixed project component, post hoc',
                'Component MB',
                'Selector MB',
                'Selector fewer bytes',
                'Selector/component encode time',
                'Matched cohort',
            ],
            components,
        ),
        '',
        'The strongest fixed component is chosen retrospectively from this measured grid. It is a descriptive comparator, not a newly frozen deployment policy. '
        'This separates the benefit of our compositions from the additional benefit and cost of selection.',
        '',
        '## GrowFields: browser and native objectives',
        '',
        'One locally trained reduced-model bake has 2,981 tracks, 97 times and 236,045 visible samples out of 289,157 dense slots. '
        'The ceiling is 0.5 source units (~mm) relative to the model bake; it does not measure neural-model fit to real scans. '
        'All IDs, clocks, birth times, visibility and organ labels remain. Dense records occupy 3,771,741 bytes; a visible-only packed raw alternative occupies 3,134,397 bytes.',
        '',
    ]
    grows = []
    for r in grow['rows']:
        label = (
            '**★ Shipped browser demo: ' + r['label'] + '**'
            if r['role'] == 'shipped_browser_demo'
            else r['label']
        )
        grows.append(
            [
                label,
                integer(r['native_bytes']),
                integer(r['browser_bytes']),
                number(r['encode_seconds'], 6),
                number(r['decode_seconds'], 6),
                number(r['max_error'], 6),
                number(r['rms_error'], 6),
                'G-demo',
            ]
        )
    parts += [
        table(
            [
                'Candidate',
                'Native + labels B',
                'Browser bundle B',
                'Candidate encode s',
                'Native decode s',
                'Max error',
                'RMS error',
                'Cohort',
            ],
            grows,
        ),
        '',
        '**G-demo timings are exploratory, single-pass per-candidate API times**: encoding uses `verify=False`, decoding follows immediately in the same source-resident process. '
        'The shipped row includes only that winning candidate\'s cost. '
        'They are neither repeated verified selector latency nor isolated native/browser decoding. The 24.264-second whole-study duration includes all eight candidates, export and audits; '
        'it is not a matched steady-state selector timer. Browser audit wall time includes startup/I/O/auditing and is not listed as isolated decode time.',
        '',
        'Browser bundles and native archives have different winners: grouped-motion wins browser bytes, while temporal coding wins native bytes. '
        f"The shipped browser bundle is only {integer(browser_other['browser_bytes']-browser_ship['browser_bytes'])} bytes "
        f"({100*(1-browser_ship['browser_bytes']/browser_other['browser_bytes']):.2f}%) below its closest tested browser alternative, "
        f"{browser_other['label']} ({integer(browser_other['browser_bytes'])} bytes). "
        f"The separate {100*(1-browser_ship['browser_bytes']/browser_delta['browser_bytes']):.2f}% saving is relative to the simpler Delta browser baseline "
        f"({integer(browser_delta['browser_bytes'])} bytes). "
        'Two candidates have no browser exporter. No external authored codec has been measured on this bake. '
        'The mesh selector cannot silently fill hidden samples or discard tracks: visibility/births and missing fixed topology require a separately specified compatible transport.',
        '',
        '## Where to put the next effort',
        '',
        '1. **Close the GrowFields reference gap.** Specify a visibility-preserving, fully accounted adapter and measure compatible author references on the same bake/error ceiling. '
        'Use the native archive objective for CPU author codecs; retain a separate browser-export objective.',
        '',
        '2. **Rerun current shipped code and all matched references together.** Use one pinned source/configuration, balanced method order, complete-byte accounting, three verified encoding/isolated-decoding repetitions and the existing CPU/RAM caps. '
        'This closes the timing-cohort gap.',
        '',
        '3. **Freeze a fresh multi-sequence holdout.** Keep the existing evidence intact and predeclare additional input strata, bounds and resource eligibility before codec scoring. '
        'The six-field mesh results and one GrowFields bake do not establish broad generalization or million-track mesh throughput.',
        '',
        '4. **Add a separate surface-RD panel if claiming dynamic-mesh SOTA.** TVMC/N4MC can alter surface representation and vertex correspondence, and use surface/image distortion and potentially GPU timing. '
        'Their paper bitrates/FPS must not be inserted into this original-ID, CPU table.',
        '',
        'Shared topology/clock factoring and adaptive block allocation remain promising engineering work. This audit prioritizes missing comparative evidence before claiming an all-dataset advantage. '
        'The tables also do not isolate a full-field benefit from discrete knot allocation.',
        '',
        '## All mesh error ceilings',
        '',
    ]
    for ratio in (0.0001, 0.0005, 0.001):
        parts += [
            f'### epsilon / D0 = {100*ratio:.2f}%',
            '',
            mesh_table([r for r in mesh['rows'] if r['epsilon_ratio'] == ratio]),
            '',
        ]
    parts += [
        '## Historical HPEZ cloth addendum',
        '',
        'The earlier HPEZ/QoZ2 study retained all six cloth fields and the same position ceilings. '
        'It provides additional measured author-reference coverage, with separate configuration and warmup conditions. '
        'Its costs do not follow the later repeated verified-encoding/isolated-decoding contract, so comparable timing is unavailable here.',
        '',
        table(
            [
                'epsilon / D0',
                'HPEZ complete MB',
                'Raw/archive',
                'Passing evaluation cases',
                'Timing cohort',
            ],
            [
                [
                    f"{100*r['epsilon_ratio']:.2f}%",
                    number(r['hpez_bytes'] / 1e6),
                    number(r['hpez_ratio'], 2) + '×',
                    '6/6',
                    'H-hpez (historical)',
                ]
                for r in hpez['aggregates']
            ],
        ),
        '',
        '[Original HPEZ protocol, quality and author implementation](../../cookbook/report.md#evidence).',
        '',
        '## Rebuild and provenance',
        '',
        'The source manifest records every original JSON input, SHA-256 and exporter/builder source. The evidence ZIP contains only those metadata files. '
        'Extract it into a new input root to reproduce the same table without original arrays or author binaries.',
        '',
        '```bash\npython scripts/build_cross_dataset_report.py --root /path/to/metadata-root \\\n  --output-dir /new/cross-dataset-report\n```',
        '',
        'Within the repository, add `--update-readme` to refresh the marked results region from the same validated rows; omit it for portable replay.',
        '',
        '[Machine-readable rows](summary.json) · [Source fingerprints](source-manifest.json) · [Input metadata](evidence/source-metadata.zip) · '
        '[Latest paired study](../../cookbook/report.md#evidence) · [GrowFields study](../../cookbook/report.md#playback)',
        '',
    ]
    return '\n'.join(parts)


def html_report(text):
    def inline(value):
        value = html.escape(value)
        value = re.sub(r'`([^`]+)`', r'<code>\1</code>', value)
        value = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', value)
        return re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'<a href="\2">\1</a>', value)

    sections = []
    for block in text.split('\n\n'):
        if block.startswith('|'):
            rows = [
                [c.strip() for c in line.strip().strip('|').split('|')]
                for line in block.splitlines()
            ]
            head = (
                '<thead><tr>'
                + ''.join('<th>' + inline(c) + '</th>' for c in rows[0])
                + '</tr></thead>'
            )
            body = ''.join(
                ('<tr class="shipped">' if any('★' in c for c in row) else '<tr>')
                + ''.join('<td>' + inline(c) + '</td>' for c in row)
                + '</tr>'
                for row in rows[2:]
            )
            sections.append(
                '<div class="table-wrap"><table>'
                + head
                + '<tbody>'
                + body
                + '</tbody></table></div>'
            )
        elif block.startswith('#'):
            level = min(len(block) - len(block.lstrip('#')), 3)
            sections.append(f'<h{level}>' + inline(block.lstrip('#').strip()) + f'</h{level}>')
        elif block.startswith('```'):
            sections.append(
                '<pre>' + html.escape(block.split('\n', 1)[1].rsplit('\n```', 1)[0]) + '</pre>'
            )
        else:
            sections.append('<p>' + inline(block).replace('\n', '<br>') + '</p>')
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        + '<title>Cross-dataset evidence scorecard</title><style>body{max-width:1500px;margin:32px auto;padding:0 24px;font:15px/1.6 system-ui,sans-serif;color:#243b53}h1,h2,h3{color:#172b4d;line-height:1.3}h2{margin-top:2em}p{max-width:110ch}.table-wrap{overflow:auto;margin:1.2em 0}table{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}th,td{padding:8px 10px;border-bottom:1px solid #d9e2ec;text-align:right}th:first-child,td:first-child{text-align:left}thead{background:#eef4f8}.shipped td{background:#eff9f7}.shipped td:first-child{border-left:3px solid #007f8b}a{color:#006b79}pre{overflow:auto;background:#f4f7f9;padding:16px}</style><body>'
        + ''.join(sections)
        + '</body></html>\n'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--update-readme',
        action='store_true',
        help='Refresh the marked repository results scorecard from the same validated rows',
    )
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.output_dir.resolve()
    mesh = M.extract(root)
    grow = G.extract(root)
    other = browser_alternative(grow)
    winner = next(r for r in grow['rows'] if r['role'] == 'shipped_browser_demo')
    grow['selection'].update(
        closest_other_browser_method=other['method_id'],
        closest_other_browser_bytes=other['browser_bytes'],
        closest_browser_margin_bytes=other['browser_bytes'] - winner['browser_bytes'],
        closest_browser_saving_percent=100 * (1 - winner['browser_bytes'] / other['browser_bytes']),
    )
    hpez_path = 'docs/demos/cloth/academic-baselines/summary.json'
    hp = root / hpez_path
    assert hp.is_file() and not hp.is_symlink() and hp.stat().st_size < 8 << 20
    hpez = json.loads(hp.read_text())
    assert (
        hpez['status'] == 'complete'
        and hpez['passing_rows'] == 27
        and hpez['evaluation_rows'] == 18
    )
    assert (
        hpez['evaluation_clips'] == 6
        and hpez['frames_per_clip'] == 240
        and len(hpez['pairs']) == 18
    )
    assert {r['epsilon_ratio'] for r in hpez['aggregates']} == {0.0001, 0.0005, 0.001}
    assert all(r['raw_geometry_bytes'] == 63673848 for r in hpez['aggregates'])
    sources = {r['path']: r['sha256'] for r in mesh['sources'] + grow['sources']}
    sources[hpez_path] = sha(hp)
    assert len(sources) == 7, 'Expected exactly seven frozen JSON sources'
    for name, digest in sources.items():
        p = root / name
        assert p.resolve().is_relative_to(root) and not p.is_symlink() and sha(p) == digest
    result = dict(
        schema=1,
        title='Shipped paths versus measured reference implementations',
        audit_date='2026-11-05',
        new_experiments=False,
        sota_claim_supported=False,
        mesh=mesh,
        growfields=grow,
        historical_hpez=hpez,
        source_sha256=sources,
        builder_sha256=sha(Path(__file__)),
        helper_sha256={p.name: sha(p) for p in (Path(M.__file__), Path(G.__file__))},
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / 'evidence').mkdir(exist_ok=True)
    with zipfile.ZipFile(
        out / 'evidence/source-metadata.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for name in sorted(sources):
            item = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(item, (root / name).read_bytes())
    (out / 'summary.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    (out / 'source-manifest.json').write_text(
        json.dumps(
            dict(
                schema=1,
                sources=sources,
                builder_sha256=result['builder_sha256'],
                helper_sha256=result['helper_sha256'],
                metadata_archive_sha256=sha(out / 'evidence/source-metadata.zip'),
            ),
            indent=2,
            sort_keys=True,
        )
        + '\n'
    )
    text = markdown(mesh, grow, hpez)
    (out / 'README.md').write_text(text)
    (out / 'report.html').write_text(html_report(text))
    if args.update_readme:
        path = root / 'README.md'
        original = path.read_text()
        start = '<!-- cross-dataset-results:start -->'
        end = '<!-- cross-dataset-results:end -->'
        assert (
            original.count(start) == original.count(end) == 1
        ), 'Need exactly one marked README results region'
        before, tail = original.split(start, 1)
        _, after = tail.split(end, 1)
        path.write_text(before + start + '\n' + readme_results(mesh, grow) + '\n' + end + after)
    assert all(sha(root / name) == digest for name, digest in sources.items())
    print(
        json.dumps(
            dict(
                output=str(out),
                sources=len(sources),
                mesh_rows=len(mesh['rows']),
                growfields_rows=len(grow['rows']),
                new_experiments=False,
            )
        )
    )


if __name__ == '__main__':
    main()
