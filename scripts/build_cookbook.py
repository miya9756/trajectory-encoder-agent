#!/usr/bin/env python3
"""Build one authored Markdown cookbook into offline HTML and a LaTeX PDF.

Metadata-only: reads preserved aggregate JSON and diagram files, never imports
trajectory packages or opens source arrays. Execute under the documented hard
process limits. The supported Markdown subset is checked, not silently dropped.
"""

from __future__ import annotations
import argparse
import base64
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import unquote, urlsplit

ANCHORS = (
    'conclusions',
    'data-contract',
    'architecture',
    'codec-families',
    'temporal-allocation',
    'selection',
    'recipes',
    'observed-field',
    'archive-decoding',
    'mesh-sequences',
    'playback',
    'evidence',
    'hevc-crf',
    'extension',
    'resources',
    'reproduction',
    'references',
)
EVIDENCE = {
    'matched': 'docs/benchmarks/matched-three-dataset/summary.json',
    'rd': 'docs/benchmarks/rd-three/summary.json',
    'shared': 'docs/benchmarks/shared-temporal-knots/summary.json',
    'observed': 'docs/benchmarks/observed-field/summary.json',
    'observed_rd': 'docs/benchmarks/observed-field-rd/summary.json',
    'rate_time': 'docs/benchmarks/rate-time/summary.json',
    'hevc': 'docs/benchmarks/plas-hevc/summary.json',
    'hevc_crf': 'docs/benchmarks/hevc-crf/frontier.json',
    'hevc_diagnostic': 'docs/benchmarks/hevc-crf/frontier-diagnostic.json',
}
COLORS = {
    'temporal': '#2374ab',
    'hrtc': '#cc650c',
    'mdz': '#6745a6',
    'selector-four': '#14795a',
    'native-bitplanes': '#2374ab',
}
LABELS = {
    'temporal': 'Native temporal',
    'hrtc': 'HRTC',
    'mdz': 'MDZ',
    'selector-four': 'Shipped MDZ selector',
    'native-bitplanes': 'Native bitplanes',
}
MAX_INPUT_BYTES = 16 << 20
GENERATED_PREFIXES = ('rd-overview', 'rate-encoding', 'rate-decoding', 'hevc-crf', 'math-')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_bounded(path, limit=MAX_INPUT_BYTES):
    if path.stat().st_size > limit:
        raise ValueError(f'Report input too large: {path}')
    return path.read_bytes()


def normalize_svg(data):
    """Trim line endings only; keep source evidence figures untouched."""
    return ('\n'.join(line.rstrip() for line in data.decode('utf-8').splitlines()) + '\n').encode()


def _table(headers, rows):
    return '\n'.join(
        ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
        + ['| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows]
    )


def _number(row, key):
    value = row.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not __import__('math').isfinite(value)
    ):
        raise ValueError(f'Incomplete/nonfinite report value: {key}')
    return value


def evidence_tables(evidence):
    """Select a declared subset; refuse incomplete results instead of pooling."""
    selected = []
    rows = []
    for dataset, methods in [
        ('growfields', ('temporal', 'hrtc')),
        ('cloth', ('selector-four', 'mdz')),
        ('dt4d', ('selector-four', 'mdz')),
    ]:
        for method in methods:
            found = [
                r
                for r in evidence['matched']['rows']
                if r['dataset'] == dataset
                and r['method'] == method
                and (dataset == 'growfields' or r['epsilon_ratio'] == 0.0005)
            ]
            if len(found) != 1:
                raise ValueError('Matched scorecard selection is not unique')
            r = found[0]
            if not r.get('complete') or r['passing'] != r['cases']:
                raise ValueError('Incomplete matched scorecard')
            selected.append(r)
            label = 'Shipped MDZ selector' if method == 'selector-four' else LABELS[method]
            rows.append(
                [
                    {'growfields': 'GrowFields', 'cloth': 'Cloth', 'dt4d': 'DT4D'}[dataset],
                    label,
                    f"{_number(r,'complete_bytes')/1e6:.3f}",
                    f"{_number(r,'rms_percent_D0'):.4f}",
                    f"{_number(r,'encode_seconds'):.3f}",
                    f"{_number(r,'decode_seconds'):.3f}",
                ]
            )
    matched = _table(['Cohort', 'Method', 'MB', 'RMS (% D0)', 'E (s)', 'D (s)'], rows)
    selected_shared = []
    rows = []
    for method in (
        'independent-greedy',
        'independent-dp',
        'shared-additive',
        'shared-entropy',
        'mdz',
        'selector-four',
    ):
        found = [
            r
            for r in evidence['shared']['points']
            if r['method'] == method and r['epsilon_ratio'] == 0.0005
        ]
        if len(found) != 1:
            raise ValueError('Shared scorecard selection is not unique')
        r = found[0]
        if not r.get('comparison_complete') or r['passing'] != r['expected_fields']:
            raise ValueError('Incomplete shared scorecard')
        selected_shared.append(r)
        label = {
            'independent-greedy': 'Independent greedy',
            'independent-dp': 'Independent byte DP',
            'shared-additive': 'Shared additive',
            'shared-entropy': 'Shared entropy',
            'mdz': 'MDZ',
            'selector-four': 'Shipped MDZ selector',
        }[method]
        rows.append(
            [
                label,
                f"{_number(r,'complete_bytes')/1e6:.3f}",
                f"{_number(r,'rms_percent_D0'):.5f}",
                f"{_number(r,'verified_encode_seconds'):.3f}",
                f"{_number(r,'isolated_decode_seconds'):.3f}",
            ]
        )
    shared = _table(['Method (middle ceiling)', 'MB', 'RMS (% D0)', 'E (s)', 'D (s)'], rows)
    shared += '\n\nBoth scorecards use decimal MB (1,000,000 bytes). The held-out table is at `epsilon / D0 = 0.0005`; its E is one verified encode per field and D is the sum of three-replay medians. Its timing cohort is separate from the matched table.'
    observed = evidence['observed']
    if (
        not observed.get('all_cases_passed')
        or observed.get('passing_cases') != 12
        or observed.get('expected_cases') != 12
        or not observed.get('source_inputs_binaries_unchanged')
    ):
        raise ValueError('Incomplete observed-field validation')
    selected_observed = []
    rows = []
    for case, label in [
        ('observed-selector-plain', 'Plain / temporal'),
        ('observed-selector-compact', 'Compact / grouped motion'),
    ]:
        found = [r for r in observed['points'] if r['case_id'] == case]
        if len(found) != 1 or found[0]['status'] != 'pass':
            raise ValueError('Missing observed-field winner')
        r = found[0]
        selected_observed.append(r)
        expected_member = 'native-temporal' if case.endswith('-plain') else 'native-grouped-motion'
        if r.get('selected') != expected_member:
            raise ValueError('Observed-field scorecard label needs review')
        rows.append(
            [
                label,
                str(int(_number(r, 'complete_bytes'))),
                f"{_number(r,'max_error'):.6f}",
                f"{_number(r,'rms_error'):.6f}",
                f"{_number(r,'verified_encode_seconds'):.3f}",
                f"{_number(r,'sourcefree_decode_median_seconds'):.3f}",
            ]
        )
    observed_table = _table(
        ['Objective / chosen member', 'Bytes', 'Max L2', 'RMS', 'E (s)', 'D (s)'], rows
    )
    hevc = evidence['hevc']
    selected_hevc = []
    rows = []
    if not hevc.get('source_inputs_binaries_unchanged'):
        raise ValueError('PLAS + HEVC study identity changed')
    names = {
        'native-temporal': 'Native temporal',
        'hrtc': 'HRTC',
        'selector-balanced': 'Shipped observed selector',
        'selector-four': 'Shipped mesh selector',
        'mdz': 'MDZ',
        'plas-hevc-cuda': 'PLAS CUDA + HEVC',
    }
    for dataset, methods in [
        ('growfields', ('native-temporal', 'hrtc', 'selector-balanced', 'plas-hevc-cuda')),
        ('cloth', ('mdz', 'selector-four', 'plas-hevc-cuda')),
        ('dt4d', ('mdz', 'selector-four', 'plas-hevc-cuda')),
    ]:
        for method in methods:
            found = [p for p in hevc['points'] if p['dataset'] == dataset and p['method'] == method]
            if len(found) != 1:
                raise ValueError('PLAS + HEVC table selection is not unique')
            p = found[0]
            selected_hevc.append(p)
            if p['complete']:
                if p['passing'] != p['cases']:
                    raise ValueError('Incomplete PLAS + HEVC aggregate')
                values = [
                    f"{_number(p,'complete_bytes')/1e6:.3f}",
                    f"{_number(p,'rms_percent_D0'):.4f}",
                    f"{_number(p,'verified_encode_seconds'):.3f}",
                    f"{_number(p,'decode_seconds'):.3f}",
                ]
            else:
                if any(
                    p.get(k) is not None
                    for k in (
                        'complete_bytes',
                        'verified_encode_seconds',
                        'decode_seconds',
                        'rms_percent_D0',
                    )
                ):
                    raise ValueError('Failed PLAS + HEVC aggregate has partial winning values')
                values = [f"failed ({p['passing']}/{p['cases']})", '-', '-', '-']
            rows.append(
                [
                    {'growfields': 'GrowFields', 'cloth': 'Cloth', 'dt4d': 'DT4D'}[dataset],
                    names[method],
                    *values,
                ]
            )
    hevc_table = _table(['Cohort', 'Method', 'MB', 'RMS (% D0)', 'E (s)', 'D (s)'], rows)
    frontier = evidence['hevc_crf']
    selected_crf = []
    rows = []
    if frontier['expected_new_aggregates'] != 18:
        raise ValueError('Missing CRF aggregate inventory')
    for dataset in ('growfields', 'cloth', 'dt4d'):
        data = frontier['datasets'][dataset]
        pareto = {name for g in data['rate_distortion']['pareto_groups'] for name in g['point_ids']}
        found = [a for a in frontier['new_aggregate_admission'] if a['dataset'] == dataset]
        if len(found) != 6:
            raise ValueError('Missing CRF settings')
        for a in found:
            selected_crf.append(a)
            label = a['variant_id'].removeprefix('native12-')
            if a['complete']:
                p = a['point']
                if a['passing_fields'] != a['expected_fields']:
                    raise ValueError('Incomplete CRF aggregate')
                membership = (
                    (
                        'extension'
                        if not p['retained_baseline_comparison']['inside_baseline_envelope_support']
                        else 'yes'
                    )
                    if p['on_combined_lower_envelope']
                    else ('Pareto' if p['point_id'] in pareto else 'no')
                )
                values = [
                    f"{_number(p,'complete_bytes')/1e6:.3f}",
                    f"{_number(p,'rms_percent_D0'):.5g}",
                    f"{_number(p,'max_error_percent_D0'):.5g}",
                    membership,
                ]
            else:
                values = [
                    f"failed ({a['passing_fields']}/{a['expected_fields']})",
                    '-',
                    '-',
                    'excluded',
                ]
            rows.append(
                [
                    {'growfields': 'GrowFields', 'cloth': 'Cloth', 'dt4d': 'DT4D'}[dataset],
                    label,
                    *values,
                ]
            )
    crf_table = _table(['Cohort', 'Video mode', 'MB', 'RMS (% D0)', 'Max (% D0)', 'MSE hull'], rows)
    return {
        'matched': matched,
        'shared': shared,
        'observed': observed_table,
        'hevc': hevc_table,
        'crf': crf_table,
    }, {
        'matched': selected,
        'shared': selected_shared,
        'observed': selected_observed,
        'hevc': selected_hevc,
        'crf': selected_crf,
    }


def expand_source(source, tables, *, refresh=False):
    if len(source.encode()) > MAX_INPUT_BYTES:
        raise ValueError('Canonical source too large')
    regions = {'table:' + name: value for name, value in tables.items()}
    regions['figure:rd'] = (
        '![Measured rate versus actual distortion for plain archives. Hollow stars mark shipped selectors, including coincident baseline points. Each curve joins five measured error ceilings; cloth and DT4D retain their original measurements.](assets/rd-overview.svg)'
    )
    regions['figure:rate-encoding'] = (
        '![Rate versus verified encoding time for plain archives. Lower left means less storage and faster encoding. Numbers 1 through 5 identify shipped-selector points from the strictest to the loosest error ceiling. Open circles mark reused GrowFields half-unit standalone timings; each panel has its own workload.](assets/rate-encoding-overview.svg)'
    )
    regions['figure:rate-decoding'] = (
        '![Rate versus source-free decoding time for plain archives. Lower left means less storage and faster decoding. Numbers 1 through 5 identify shipped-selector points from the strictest to the loosest error ceiling. Open circles mark reused GrowFields half-unit standalone timings; identical archives share one decode witness.](assets/rate-decoding-overview.svg)'
    )
    regions['figure:hevc-crf'] = (
        '![Whole-sample 12-bit HEVC CRF sweep against the retained methods. L denotes lossless video on the same quantized geometry grid. Dashed envelopes are computed in normalized MSE and mapped to the displayed RMS axis; connecting segments denote ideal statistical mixtures, not available archives.](assets/hevc-crf-frontier.svg)'
    )
    regions['figure:hevc-crf-diagnostic'] = (
        '![RMS-only diagnostic sweep on a logarithmic RMS axis. Red crosses are complete produced candidates that violate the maximum-error contract and were discarded. Their apparent hull additions extend beyond the prior distortion range. Shading marks the measured reference RMS span; dashed curves describe ideal MSE mixtures only.](assets/hevc-crf-diagnostic.svg)'
    )
    for name, value in regions.items():
        start = '<!-- generated:' + name + ':start -->'
        end = '<!-- generated:' + name + ':end -->'
        expected = start + '\n\n' + value + '\n\n' + end
        if '{{' + name + '}}' in source:
            if not refresh:
                raise ValueError('Unexpanded generated block; use --refresh')
            source = source.replace('{{' + name + '}}', expected)
        else:
            pattern = re.escape(start) + r'.*?' + re.escape(end)
            found = re.findall(pattern, source, flags=re.S)
            if len(found) != 1:
                raise ValueError('Missing/duplicate generated block: ' + name)
            if found[0] != expected:
                if not refresh:
                    raise ValueError('Stale generated block; use --refresh: ' + name)
                source = re.sub(pattern, lambda _: expected, source, flags=re.S)
    if re.search(r'\{\{[a-z][a-z:-]*\}\}', source):
        raise ValueError('Unknown report include')
    for anchor in ANCHORS:
        if source.count(f'<a id="{anchor}"></a>') != 1:
            raise ValueError(f'Missing/duplicate canonical anchor: {anchor}')
    return source


def _local_target(href, source_dir, root):
    split = urlsplit(href)
    if split.scheme:
        if split.scheme not in ('https', 'http', 'mailto'):
            raise ValueError(f'Unsupported link scheme: {href}')
        return None
    if split.netloc:
        raise ValueError('Network-relative report link')
    if not split.path:
        return None
    target = (source_dir / unquote(split.path)).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f'Report link escapes repository: {href}')
    return target


def parse_document(source, source_dir, root):
    from markdown_it import MarkdownIt

    # Only exact authored anchor and pagebreak markers are supported raw HTML.
    source = re.sub(r'<a id="([a-z][a-z0-9-]*)"></a>\s*\n', r'ANCHOR-COOKBOOK-\1\n\n', source)
    source = source.replace('<!-- pagebreak -->', '\n\nPAGEBREAK-COOKBOOK\n\n')
    source = re.sub(r'<!-- generated:(?:table:[a-z]+|figure:[a-z-]+):(?:start|end) -->', '', source)
    if re.search(r'<\s*/?[A-Za-z!]', source):
        raise ValueError('Arbitrary raw HTML is not a supported authoring construct')
    parser = MarkdownIt('commonmark', {'html': False}).enable('table')
    tokens = parser.parse(source)
    pending = None
    headings = []
    links = []
    images = []
    for i, t in enumerate(tokens):
        if t.type == 'inline' and t.content.startswith('ANCHOR-COOKBOOK-'):
            pending = t.content.removeprefix('ANCHOR-COOKBOOK-')
            t.meta['anchor_marker'] = True
            tokens[i - 1].meta['skip'] = True
            tokens[i + 1].meta['skip'] = True
        if t.type == 'heading_open':
            title = tokens[i + 1].content
            anchor = pending or re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')
            t.attrs['id'] = anchor
            t.meta['title'] = title
            headings.append({'level': int(t.tag[1]), 'title': title, 'anchor': anchor})
            pending = None
        for child in t.children or []:
            if child.type == 'link_open':
                href = child.attrGet('href')
                target = _local_target(href, source_dir, root)
                if target is not None and not target.exists():
                    raise ValueError(f'Broken report link: {href}')
                links.append(href)
            if child.type == 'image':
                href = child.attrGet('src')
                target = _local_target(href, source_dir, root)
                if target is None or not target.is_file():
                    raise ValueError('Images must be existing repository-local assets')
                images.append(href)
    if pending:
        raise ValueError('Dangling anchor')
    anchors = [h['anchor'] for h in headings]
    if len(anchors) != len(set(anchors)):
        raise ValueError('Duplicate heading anchor')
    for href in links:
        if href.startswith('#') and href[1:] not in anchors:
            raise ValueError(f'Broken internal anchor: {href}')
    return parser, tokens, headings, links, images


def tex_escape(s):
    substitutions = {
        '\\': r'\textbackslash{}',
        '&': r'\&',
        '%': r'\%',
        '$': r'\$',
        '#': r'\#',
        '_': r'\_',
        '{': r'\{',
        '}': r'\}',
        '~': r'\textasciitilde{}',
        '^': r'\textasciicircum{}',
        '★': r'\textbf{*}',
        '≤': r'$\leq$',
        '≥': r'$\geq$',
        '×': r'$\times$',
        '–': '--',
        '—': '---',
    }
    return ''.join(substitutions.get(c, c) for c in s)


def _inline_tex(children):
    output = []
    links = []
    for t in children or []:
        k = t.type
        if k == 'text':
            output.append(tex_escape(t.content))
        elif k == 'code_inline':
            output.append(r'\texttt{\nolinkurl{' + t.content + r'}}')
        elif k in ('softbreak', 'hardbreak'):
            output.append(' ' if k == 'softbreak' else r'\\ ')
        elif k == 'em_open':
            output.append(r'\emph{')
        elif k == 'strong_open':
            output.append(r'\textbf{')
        elif k in ('em_close', 'strong_close'):
            output.append('}')
        elif k == 'link_open':
            href = t.attrGet('href')
            links.append(href)
            output.append(
                (
                    r'\hyperlink{' + tex_escape(href[1:]) + r'}{'
                    if href.startswith('#')
                    else r'\href{' + href.replace('%', r'\%').replace('#', r'\#') + r'}{'
                )
            )
        elif k == 'link_close':
            output.append('}')
            links.pop()
        elif k == 'image':
            path = Path(t.attrGet('src')).with_suffix('.pdf').as_posix()
            height = '0.53' if path.endswith('/selection.pdf') else '0.44'
            output.append(
                '\n\\begin{center}\n'
                + r'\includegraphics[width=\linewidth,height='
                + height
                + r'\textheight,keepaspectratio]{'
                + path
                + '}\n'
                + r'\par\vspace{3pt}{\small\color{muted} '
                + tex_escape(t.content)
                + '}\n\\end{center}\n'
            )
        else:
            raise ValueError(f'Unsupported inline Markdown token: {k}')
    return ''.join(output)


def render_tex(tokens, headings):
    out = []
    table = False
    cells = []
    row = []
    in_cell = False
    header = False
    for i, t in enumerate(tokens):
        if t.meta.get('skip') or t.meta.get('anchor_marker'):
            continue
        k = t.type
        if k == 'table_open':
            table = True
            cells = []
            continue
        if table:
            if k in ('th_open', 'td_open'):
                in_cell = True
            elif k == 'inline' and in_cell:
                row.append(_inline_tex(t.children))
            elif k in ('th_close', 'td_close'):
                in_cell = False
            elif k == 'tr_open':
                row = []
            elif k == 'tr_close':
                cells.append(row)
            elif k == 'table_close':
                n = len(cells[0])
                fractions = (
                    [0.20, 0.22, 0.12, 0.16, 0.15, 0.15]
                    if n == 6
                    else [0.36] + [0.64 / (n - 1)] * (n - 1)
                )
                cols = ''.join(
                    r'>{\raggedright\arraybackslash}p{' + f'{v:.3f}' + r'\TableWidth}'
                    for v in fractions
                )
                out.append(
                    r'\par\medskip\noindent\begin{minipage}{\linewidth}\small\setlength{\tabcolsep}{4pt}\setlength{\TableWidth}{\dimexpr\linewidth-'
                    + str(2 * n)
                    + r'\tabcolsep\relax}'
                    + '\n'
                    + r'\begin{tabular}{'
                    + cols
                    + '}\n\\toprule\n'
                )
                for j, row in enumerate(cells):
                    if j == 0:
                        row = [r'\textbf{' + v + '}' for v in row]
                    out.append(' & '.join(row) + r' \\' + '\n')
                    if j == 0:
                        out.append('\\midrule\n')
                out.append('\\bottomrule\n\\end{tabular}\n\\end{minipage}\n\\par\\medskip\n')
                table = False
            continue
        if k == 'heading_open':
            level = int(t.tag[1])
            anchor = t.attrGet('id')
            if level == 1:
                out.append(
                    r'\begin{titlepage}\vspace*{18mm}{\color{accent}\large TECHNICAL COOKBOOK}\par\vspace{9mm}'
                    + '\n'
                    + r'{\Huge\bfseries '
                )
            else:
                required = 65
                context = []
                for following in tokens[i + 3 : i + 28]:
                    if following.type == 'heading_open':
                        break
                    if following.type == 'inline':
                        context.append(following.content)
                    if following.type == 'fence':
                        required = min(
                            350,
                            65
                            + 12 * len(following.content.splitlines())
                            + len(' '.join(context)) // 7,
                        )
                        break
                out.append(
                    '\n'
                    + r'\Needspace{'
                    + str(required)
                    + r'pt}\hypertarget{'
                    + anchor
                    + '}{}\n'
                    + ('\section{' if level == 2 else '\\subsection{')
                )
        elif k == 'heading_close':
            if t.tag == 'h1':
                out.append(
                    r'}\par\vspace{8mm}{\Large Bounded compression of dense trajectory fields}\par\vspace{10mm}'
                    + '\n'
                    + r'\noindent One contract. Compatible representations. Complete-byte decisions.\par\vspace{8mm}'
                    + '\n'
                    + r'\noindent A practical guide to the implementation, measured evidence and extension interfaces. Established methods retain their attribution; experimental negative results remain visible.\vfill'
                    + '\n'
                    + r'{\small Generated from \texttt{docs/cookbook/report.md}. Numerical evidence is preserved unchanged.}\end{titlepage}'
                    + '\n'
                    + '\\tableofcontents\n\\clearpage\n'
                )
            else:
                out.append('}\n')
        elif k == 'inline':
            if t.content == 'PAGEBREAK-COOKBOOK':
                out.append('\\clearpage\n')
            else:
                out.append(_inline_tex(t.children))
        elif k == 'paragraph_open':
            pass
        elif k == 'paragraph_close':
            out.append('\n\n')
        elif k == 'fence':
            if t.info.strip() == 'math':
                out.append('\n\\[\n' + t.content.strip().rstrip('.') + '\n\\]\n')
            else:
                if r'\end{Verbatim}' in t.content:
                    raise ValueError('Unsafe Verbatim terminator')
                points = min(420, 12 * len(t.content.splitlines()) + 20)
                out.append(
                    '\n\\Needspace{'
                    + str(points)
                    + 'pt}\n\\begin{Verbatim}[fontsize=\\small,breaklines=true,breakanywhere=true,frame=single,framesep=5pt,rulecolor=\\color{border}]\n'
                    + t.content
                    + '\\end{Verbatim}\n'
                )
        elif k == 'bullet_list_open':
            out.append('\\begin{itemize}\n')
        elif k == 'bullet_list_close':
            out.append('\\end{itemize}\n')
        elif k == 'ordered_list_open':
            out.append('\\begin{enumerate}\n')
        elif k == 'ordered_list_close':
            out.append('\\end{enumerate}\n')
        elif k == 'list_item_open':
            out.append('\\item ')
        elif k == 'list_item_close':
            out.append('\n')
        elif k == 'hr':
            out.append('\\medskip\\hrule\\medskip\n')
        else:
            raise ValueError(f'Unsupported block Markdown token: {k}')
    preamble = r'''\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern,microtype,graphicx,xcolor,amsmath,amssymb,booktabs,longtable,array,fvextra,xurl,needspace,enumitem}
\usepackage[margin=23mm,headheight=14pt]{geometry}
\usepackage{fancyhdr}
\definecolor{accent}{HTML}{185D75}
\definecolor{muted}{HTML}{435360}
\definecolor{border}{HTML}{CCD5DA}
\usepackage[colorlinks=true,linkcolor=accent,urlcolor=accent,bookmarksnumbered=true]{hyperref}
\hypersetup{pdftitle={Trajectory Encoder Agent: a practical cookbook},pdfauthor={Trajectory Encoder Agent contributors}}
\pdfinfoomitdate=1
\pdftrailerid{}
\pagestyle{fancy}\fancyhf{}\fancyhead[L]{\small Trajectory Encoder Agent}\fancyhead[R]{\small Technical cookbook}\fancyfoot[C]{\thepage}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt plus 1pt}
\setlist{nosep,leftmargin=1.6em}
\setcounter{tocdepth}{1}
\setlength{\emergencystretch}{2em}
\newlength{\TableWidth}
\Urlmuskip=0mu plus 1mu
\begin{document}
'''
    return preamble + ''.join(out) + '\n\\end{document}\n'


def curve_series(evidence):
    """One complete, plain-only point set for all three comparison figures."""
    if not evidence['rate_time'].get('all_points_complete'):
        raise ValueError('Incomplete matched rate/time study')
    definitions = (
        ('growfields', 'GrowFields', ('native-temporal', 'hrtc', 'selector-balanced')),
        ('cloth', 'Cloth', ('native-bitplanes', 'hrtc', 'mdz', 'selector-four')),
        ('dt4d', 'DT4D', ('native-bitplanes', 'hrtc', 'mdz', 'selector-four')),
    )
    series = []
    for dataset, title, methods in definitions:
        source = (
            evidence['rate_time']['points'] if dataset == 'growfields' else evidence['rd']['points']
        )
        grid = (
            [0.125, 0.25, 0.5, 1.0, 2.0]
            if dataset == 'growfields'
            else [0.0001, 0.0002, 0.0005, 0.00075, 0.001]
        )
        for method in methods:
            rows = sorted(
                [
                    r
                    for r in source
                    if r['dataset'] == dataset
                    and r['method'] == method
                    and r['transport'] == 'plain'
                ],
                key=lambda r: r['ceiling'],
            )
            if [r['ceiling'] for r in rows] != grid or any(
                not r['complete']
                or r['fields'] != (1 if dataset == 'growfields' else 6)
                or r['passing'] != r['fields']
                for r in rows
            ):
                raise ValueError('Incomplete plain comparison curve: ' + dataset + '/' + method)
            for row in rows:
                for key in (
                    'bits_per_observed_position',
                    'rms_percent_D0',
                    'verified_encode_seconds',
                    'isolated_decode_seconds',
                ):
                    if _number(row, key) <= 0:
                        raise ValueError('Nonpositive comparison value: ' + key)
            shipped = method in ('selector-balanced', 'selector-four')
            color = (
                '#14795a'
                if shipped
                else '#2374ab'
                if method == 'native-temporal'
                else COLORS[method]
            )
            label = (
                '★ Shipped selector'
                if shipped
                else 'Native temporal'
                if method == 'native-temporal'
                else LABELS[method]
            )
            series.append(
                dict(
                    dataset=dataset,
                    title=title,
                    method=method,
                    shipped=shipped,
                    color=color,
                    label=label,
                    rows=rows,
                )
            )
    return series


def render_comparisons(evidence, out):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    series = curve_series(evidence)
    plt.rcParams.update(
        {
            'font.family': 'DejaVu Sans',
            'font.size': 8,
            'svg.hashsalt': 'trajectory-cookbook-comparisons-v2',
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.labelcolor': '#25343e',
            'axes.edgecolor': '#75838c',
            'xtick.color': '#435360',
            'ytick.color': '#435360',
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    specs = (
        ('rd', 'rms_percent_D0', 'Actual RMS (% D0)', 'rd-overview'),
        (
            'rate_encoding',
            'verified_encode_seconds',
            'Verified encoding time (s)',
            'rate-encoding-overview',
        ),
        (
            'rate_decoding',
            'isolated_decode_seconds',
            'Source-free decoding time (s)',
            'rate-decoding-overview',
        ),
    )
    for metric, key, xlabel, stem in specs:
        fig, axes = plt.subplots(1, 3, figsize=(6.45, 2.95), layout='constrained')
        counts = {}
        plotted = []
        for ax, dataset in zip(axes, ('growfields', 'cloth', 'dt4d')):
            for entry in [s for s in series if s['dataset'] == dataset]:
                rows = entry['rows']
                shipped = entry['shipped']
                color = entry['color']
                x = [_number(r, key) for r in rows]
                y = [_number(r, 'bits_per_observed_position') for r in rows]
                ax.plot(
                    x,
                    y,
                    marker='*' if shipped else 'o',
                    ms=7.0 if shipped else 3,
                    markerfacecolor='white' if shipped else color,
                    markeredgewidth=1.0 if shipped else 0.6,
                    linestyle='--' if shipped else '-',
                    lw=1.45 if shipped else 1.1,
                    color=color,
                    label=entry['label'],
                    zorder=5 if shipped else 2,
                )
                if dataset == 'growfields' and not shipped and metric != 'rd':
                    # Visibly retain the earlier standalone half-unit cohort.
                    index = next(i for i, r in enumerate(rows) if r['ceiling'] == 0.5)
                    ax.scatter(
                        [x[index]],
                        [y[index]],
                        s=20,
                        facecolors='white',
                        edgecolors=color,
                        linewidths=1,
                        zorder=3,
                    )
                if shipped and metric != 'rd':
                    for number, (xx, yy) in enumerate(zip(x, y), 1):
                        ax.annotate(
                            str(number),
                            (xx, yy),
                            xytext=(4, 4),
                            textcoords='offset points',
                            fontsize=6,
                            color=color,
                            zorder=6,
                        )
                curve_key = (
                    dataset + ('/plain/' if dataset == 'growfields' else '/') + entry['method']
                )
                counts[curve_key] = len(rows)
                plotted.append(
                    dict(
                        dataset=dataset,
                        method=entry['method'],
                        transport='plain',
                        x_key=key,
                        x=x,
                        rate=y,
                        ceilings=[r['ceiling'] for r in rows],
                    )
                )
            ax.set_title(
                {'growfields': 'GrowFields', 'cloth': 'Cloth', 'dt4d': 'DT4D'}[dataset],
                fontweight='bold',
                loc='left',
            )
            ax.set_xlabel(xlabel)
            ax.grid(alpha=0.18)
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.ticklabel_format(axis='x', style='plain', useOffset=False)
            ax.margins(x=0.12, y=0.12)
            ax.set_xlim(left=max(0, ax.get_xlim()[0]))
            ax.legend(loc='best', frameon=False, fontsize=5.8, handlelength=1.3, handletextpad=0.4)
        axes[0].set_ylabel('Complete bits / observed XYZ')
        for ext in ('pdf', 'svg', 'png'):
            metadata = (
                {
                    'Creator': 'Trajectory Encoder Agent cookbook',
                    'CreationDate': None,
                    'ModDate': None,
                }
                if ext == 'pdf'
                else {'Date': None}
                if ext == 'svg'
                else {'Software': 'Trajectory Encoder Agent cookbook'}
            )
            path = out / (stem + '.' + ext)
            fig.savefig(path, dpi=180, metadata=metadata)
            if ext == 'svg':
                path.write_bytes(normalize_svg(path.read_bytes()))
        plt.close(fig)
        result[metric] = dict(point_counts=counts, series=plotted)
    return result


def render_hevc_crf(frontier, out):
    """Plot only admitted complete cohorts; interpolate ideal mixtures in MSE."""
    import math
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 3, figsize=(6.45, 3.4))
    inventory = {}
    for ax, dataset in zip(axes, ('growfields', 'cloth', 'dt4d')):
        data = frontier['datasets'][dataset]
        points = data['points']
        old = [p for p in points if p['origin'] == 'retained-five-ceiling-plain']
        for method in sorted({p['method'] for p in old}):
            curve = sorted(
                [p for p in old if p['method'] == method], key=lambda p: p['normalized_mse']
            )
            shipped = curve[0]['shipped']
            color = '#15745c' if shipped else '#b3bac5'
            ax.plot(
                [p['rms_percent_D0'] for p in curve],
                [p['rate_bits_per_observed_XYZ'] for p in curve],
                color=color,
                lw=1.05 if shipped else 0.65,
                marker='*' if shipped else 'o',
                ms=6 if shipped else 2.3,
                markerfacecolor='white' if shipped else color,
                markeredgewidth=0.8,
                zorder=4 if shipped else 1,
            )
        byte = [
            p for p in points if p['origin'] == 'retained-middle-ceiling-lossless-byteplanes-v3'
        ]
        if len(byte) != 1:
            raise ValueError('Missing byte-plane HEVC plot control')
        ax.scatter(
            [byte[0]['rms_percent_D0']],
            [byte[0]['rate_bits_per_observed_XYZ']],
            marker='s',
            s=19,
            color='#d4771b',
            zorder=5,
        )
        new = [p for p in points if p['origin'] == 'new-native12-video-sweep']
        for index, p in enumerate(new):
            ax.scatter(
                [p['rms_percent_D0']],
                [p['rate_bits_per_observed_XYZ']],
                s=20,
                facecolors='#2161bc' if p['on_combined_lower_envelope'] else 'white',
                edgecolors='#2161bc',
                linewidths=0.9,
                zorder=6,
            )
            label = (
                p['variant_id']
                .removeprefix('native12-')
                .replace('lossless', 'L')
                .replace('crf', '')
            )
            ax.annotate(
                label,
                (p['rms_percent_D0'], p['rate_bits_per_observed_XYZ']),
                xytext=(3, 5 if index % 2 == 0 else -8),
                textcoords='offset points',
                color='#174b94',
                fontsize=5.5,
                zorder=7,
            )
        for segment in data['rate_distortion']['connecting_segments']:
            steps = [i / 50 for i in range(51)]
            x = [
                100
                * math.sqrt((1 - u) * segment['left_distortion'] + u * segment['right_distortion'])
                for u in steps
            ]
            y = [(1 - u) * segment['left_rate'] + u * segment['right_rate'] for u in steps]
            ax.plot(x, y, '--', color='#273342', lw=0.9, zorder=3)
        ax.set_title(
            {'growfields': 'GrowFields', 'cloth': 'Cloth', 'dt4d': 'DT4D'}[dataset],
            loc='left',
            fontweight='bold',
        )
        ax.set_xlabel('Actual RMS (% D0)')
        ax.grid(alpha=0.18)
        ax.margins(x=0.12, y=0.16)
        ax.set_xlim(left=max(0, ax.get_xlim()[0]))
        ax.set_ylim(bottom=max(0, ax.get_ylim()[0]))
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.ticklabel_format(axis='x', style='plain', useOffset=False)
        inventory[dataset] = dict(
            retained_points=len(old) + len(byte),
            new_complete_points=len(new),
            plotted_point_ids=[p['point_id'] for p in points],
            new_hull_point_ids=[p['point_id'] for p in new if p['on_combined_lower_envelope']],
        )
    axes[0].set_ylabel('Complete bits / observed XYZ')
    handles = [
        Line2D([], [], color='#b3bac5', marker='o', ms=3, label='Existing methods'),
        Line2D([], [], color='#15745c', marker='*', mfc='white', ms=7, label='Shipped selectors'),
        Line2D([], [], color='#d4771b', marker='s', ms=4, ls='', label='Byte-plane HEVC'),
        Line2D([], [], color='#2161bc', marker='o', ms=4, ls='', label='Native12 HEVC (L / CRF)'),
        Line2D([], [], color='#273342', ls='--', label='Ideal MSE envelope'),
    ]
    fig.legend(
        handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=6, handlelength=1.5
    )
    fig.tight_layout(rect=(0, 0.16, 1, 1), w_pad=0.7)
    for ext in ('pdf', 'svg', 'png'):
        metadata = (
            {'Creator': 'Trajectory Encoder Agent cookbook', 'CreationDate': None, 'ModDate': None}
            if ext == 'pdf'
            else {'Date': None}
            if ext == 'svg'
            else {'Software': 'Trajectory Encoder Agent cookbook'}
        )
        path = out / ('hevc-crf-frontier.' + ext)
        fig.savefig(path, dpi=180, metadata=metadata)
        if ext == 'svg':
            path.write_bytes(normalize_svg(path.read_bytes()))
    plt.close(fig)
    return dict(distortion_domain='normalized MSE; RMS axis display', datasets=inventory)


def render_hevc_diagnostic(frontier, diagnostic, out):
    """Show discarded RD diagnostics without treating them as accepted output."""
    import math
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(6.45, 3.45))
    inventory = {}
    for ax, dataset in zip(axes, ('growfields', 'cloth', 'dt4d')):
        refs = [
            p for p in frontier['datasets'][dataset]['points'] if p['origin'].startswith('retained')
        ]
        if any(p['rms_percent_D0'] <= 0 for p in refs):
            raise ValueError('Zero distortion needs an explicit diagnostic plot layout')
        ax.axvspan(
            min(p['rms_percent_D0'] for p in refs),
            max(p['rms_percent_D0'] for p in refs),
            color='#15745c',
            alpha=0.055,
            zorder=0,
        )
        for method in sorted({p['method'] for p in refs}):
            curve = sorted(
                [p for p in refs if p['method'] == method], key=lambda p: p['normalized_mse']
            )
            shipped = curve[0]['shipped']
            color = '#15745c' if shipped else '#b3bac5'
            ax.plot(
                [p['rms_percent_D0'] for p in curve],
                [p['rate_bits_per_observed_XYZ'] for p in curve],
                color=color,
                lw=1.0 if shipped else 0.6,
                marker='*' if shipped else 'o',
                ms=6 if shipped else 2,
                markerfacecolor='white' if shipped else color,
                markeredgewidth=0.8,
                zorder=4 if shipped else 1,
            )
        data = diagnostic['datasets'][dataset]
        cohorts = data['cohorts']
        plotted = []
        for index, p in enumerate(cohorts):
            if not p['complete_produced_cohort']:
                continue
            x = _number(p, 'rms_percent_D0')
            y = _number(p, 'diagnostic_rate_bits_per_observed_XYZ')
            if x <= 0:
                raise ValueError('Zero diagnostic distortion needs an explicit plot layout')
            rejected = p['any_max_error_rejection']
            color = '#bd403a' if rejected else '#2161bc'
            ax.scatter(
                [x], [y], marker='x' if rejected else 'o', s=21, color=color, linewidths=1, zorder=6
            )
            label = (
                p['variant_id']
                .removeprefix('native12-')
                .replace('lossless', 'L')
                .replace('crf', '')
            )
            ax.annotate(
                label,
                (x, y),
                xytext=(3, 5 if index % 2 == 0 else -8),
                textcoords='offset points',
                fontsize=5.5,
                color=color,
                zorder=7,
            )
            plotted.append(
                dict(variant=p['variant_id'], rejected=rejected, rms_percent_D0=x, rate=y)
            )
        rd = data['diagnostic_rms_only_138_reference_frontier']
        for segment in rd['connecting_segments']:
            steps = [i / 50 for i in range(51)]
            x = [
                100
                * math.sqrt((1 - u) * segment['left_distortion'] + u * segment['right_distortion'])
                for u in steps
            ]
            y = [(1 - u) * segment['left_rate'] + u * segment['right_rate'] for u in steps]
            ax.plot(x, y, '--', color='#273342', lw=0.9, zorder=3)
        ax.set_xscale('log')
        ax.set_xlabel('Actual RMS (% D0), log scale')
        ax.set_title(
            {'growfields': 'GrowFields', 'cloth': 'Cloth', 'dt4d': 'DT4D'}[dataset],
            loc='left',
            fontweight='bold',
        )
        ax.grid(alpha=0.18)
        ax.margins(x=0.18, y=0.15)
        ax.set_ylim(bottom=max(0, ax.get_ylim()[0]))
        inventory[dataset] = dict(
            reference_points=len(refs),
            produced_diagnostics=plotted,
            accepted_archive_claim_for_rejected=False,
        )
    axes[0].set_ylabel('Complete produced bits / XYZ')
    handles = [
        Line2D([], [], color='#b3bac5', marker='o', ms=3, label='Existing methods'),
        Line2D([], [], color='#15745c', marker='*', mfc='white', ms=7, label='Shipped selectors'),
        Line2D([], [], color='#2161bc', marker='o', ms=4, ls='', label='Native12 lossless video'),
        Line2D([], [], color='#bd403a', marker='x', ms=5, ls='', label='CRF: max error rejected'),
        Line2D([], [], color='#273342', ls='--', label='RMS-only ideal envelope'),
    ]
    fig.legend(
        handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=6, handlelength=1.5
    )
    fig.tight_layout(rect=(0, 0.16, 1, 1), w_pad=0.7)
    for ext in ('pdf', 'svg', 'png'):
        metadata = (
            {'Creator': 'Trajectory Encoder Agent cookbook', 'CreationDate': None, 'ModDate': None}
            if ext == 'pdf'
            else {'Date': None}
            if ext == 'svg'
            else {'Software': 'Trajectory Encoder Agent cookbook'}
        )
        path = out / ('hevc-crf-diagnostic.' + ext)
        fig.savefig(path, dpi=180, metadata=metadata)
        if ext == 'svg':
            path.write_bytes(normalize_svg(path.read_bytes()))
    plt.close(fig)
    return dict(diagnostic_only=True, xscale='log RMS', datasets=inventory)


def render_math(tokens, out):
    import matplotlib

    matplotlib.use('Agg')
    from matplotlib.mathtext import math_to_image

    formulas = {}
    for stale in out.glob('math-*.svg'):
        stale.unlink()
    for t in tokens:
        if t.type == 'fence' and t.info.strip() == 'math':
            expr = t.content.strip().rstrip('.')
            # Mathtext uses equivalent supported symbols for this display only.
            display = expr.replace(r'\widehat X', r'\widehat{X}').replace(
                r'\mathrm{admitted}', r'\mathrm{admitted}'
            )
            display = (
                display.replace(r'\left\|', r'\Vert ')
                .replace(r'\right\|', r'\Vert ')
                .replace(r'\operatorname{cast}', r'\mathrm{cast}')
            )
            display = display.replace(r'\leq', r'\leq').replace(r'\qquad', r'\quad')
            key = 'math-' + digest(expr.encode())[:12] + '.svg'
            path = out / key
            math_to_image('$' + display + '$', path, dpi=150, format='svg', color='#20323d')
            svg = path.read_text()
            svg = re.sub(r'<dc:date>[^<]+</dc:date>', '', svg)
            path.write_bytes(normalize_svg(svg.encode()))
            formulas[t.content] = path
    return formulas


def render_html(parser, tokens, headings, source_dir, formulas):
    from markdown_it.renderer import RendererHTML

    renderer = RendererHTML()

    def rule_fence(tokens, idx, options, env):
        t = tokens[idx]
        if t.info.strip() == 'math':
            data = base64.b64encode(formulas[t.content].read_bytes()).decode()
            return (
                '<div class="equation"><img alt="'
                + html.escape(t.content.strip(), quote=True)
                + '" src="data:image/svg+xml;base64,'
                + data
                + '"></div>\n'
            )
        return (
            '<pre><code class="language-'
            + html.escape(t.info, quote=True)
            + '">'
            + html.escape(t.content)
            + '</code></pre>\n'
        )

    def rule_image(tokens, idx, options, env):
        t = tokens[idx]
        p = source_dir / t.attrGet('src')
        data = base64.b64encode(read_bounded(p)).decode()
        ext = p.suffix
        mime = 'image/svg+xml' if ext == '.svg' else 'image/png'
        return (
            '<figure><img src="data:'
            + mime
            + ';base64,'
            + data
            + '" alt="'
            + html.escape(t.content, quote=True)
            + '"><figcaption>'
            + html.escape(t.content)
            + '</figcaption></figure>'
        )

    renderer.rules['fence'] = rule_fence
    renderer.rules['image'] = rule_image
    clean = []
    for t in tokens:
        if t.meta.get('skip') or t.meta.get('anchor_marker'):
            continue
        if t.type == 'inline' and t.content == 'PAGEBREAK-COOKBOOK':
            t = __import__('copy').copy(t)
            t.content = ''
            t.children = []
        clean.append(t)
    body = renderer.render(clean, parser.options, {})
    toc = ''.join(
        '<li><a href="#' + h['anchor'] + '">' + html.escape(h['title']) + '</a></li>'
        for h in headings
        if h['level'] == 2
    )
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Trajectory Encoder Agent — technical cookbook</title><style>'
        + CSS
        + '</style></head><body><nav aria-label="Contents"><a class="brand" href="#conclusions">Trajectory Encoder Agent</a><p>Technical cookbook</p><ol>'
        + toc
        + '</ol><p><a href="report.pdf">PDF</a> · <a href="report.md">Source</a> · <a href="../evidence.md">Evidence index</a></p></nav><main>'
        + body
        + '</main></body></html>\n'
    )


CSS = '''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f5f7f8;color:#20323d;font:17px/1.62 system-ui,-apple-system,sans-serif}nav{position:fixed;width:260px;padding:28px 22px;height:100vh;overflow:auto;background:#e9eff2;border-right:1px solid #d2dde2;font-size:13px;line-height:1.5}nav ol{padding-left:20px}nav li{margin:9px 0}.brand{font-size:18px;font-weight:750}main{margin-left:260px;max-width:1040px;padding:48px 55px;background:white;min-height:100vh}h1{font-size:38px;line-height:1.18;letter-spacing:-1px;color:#164f65}h2{margin-top:52px;padding-top:12px;border-top:2px solid #d9e3e8;color:#164f65;font-size:27px;line-height:1.25;scroll-margin-top:18px}h3{margin-top:30px;font-size:20px;line-height:1.35}a{color:#12627c;text-underline-offset:3px}p{margin:15px 0}code{font:0.84em/1.5 ui-monospace,SFMono-Regular,monospace;overflow-wrap:anywhere}p code,td code{background:#eff3f5;padding:2px 3px;border-radius:3px}pre{padding:17px 19px;border:1px solid #d3dee4;border-radius:6px;background:#f5f8fa;overflow:auto;line-height:1.5}pre code{font-size:12px;overflow-wrap:normal}table{border-collapse:collapse;width:100%;font-size:13px;line-height:1.4;margin:22px 0}th,td{padding:9px 8px;vertical-align:top;border-bottom:1px solid #d7e1e6;text-align:left}th{color:#164f65;background:#eef4f6}figure{margin:28px 0}figure img{display:block;width:100%;max-height:650px;object-fit:contain}figcaption{font-size:12px;color:#50616c;margin-top:9px;line-height:1.5}.equation{text-align:center;margin:22px 0;overflow:auto}.equation img{max-width:100%;max-height:65px;min-height:24px}li{margin-bottom:6px}strong{font-weight:720}@media(max-width:900px){nav{position:relative;width:auto;height:auto}nav ol{columns:2}main{margin:0;padding:25px;max-width:none}}@media print{nav{display:none}main{margin:0;padding:0}h2{break-after:avoid}pre,figure{break-inside:avoid}}'''


def build(root, output, *, skip_pdf=False, wall_seconds=150, refresh=False, diagnostics_dir=None):
    began = time.monotonic()
    root = root.resolve()
    output = output.resolve()
    source_dir = root / 'docs/cookbook'
    output.mkdir(parents=True, exist_ok=True)
    assets = output / 'assets'
    assets.mkdir(exist_ok=True)
    source = read_bounded(source_dir / 'report.md').decode()
    evidence = {k: json.loads(read_bounded(root / v)) for k, v in EVIDENCE.items()}
    tables, rows = evidence_tables(evidence)
    source = expand_source(source, tables, refresh=refresh)
    if refresh:
        (source_dir / 'report.md').write_text(source)
    # Asset input normalization applies only to our new documentation copies.
    for p in (source_dir / 'assets').glob('*'):
        if p.name.startswith(GENERATED_PREFIXES):
            continue
        data = read_bounded(p)
        if p.suffix == '.svg':
            data = normalize_svg(data)
        dest = assets / p.name
        if dest.resolve() != p.resolve() or dest.read_bytes() != data:
            dest.write_bytes(data)
    comparisons = render_comparisons(evidence, assets)
    comparisons['hevc_crf'] = render_hevc_crf(evidence['hevc_crf'], assets)
    comparisons['hevc_crf_diagnostic'] = render_hevc_diagnostic(
        evidence['hevc_crf'], evidence['hevc_diagnostic'], assets
    )
    # Resolve generated assets against the output directory and all other links against canonical source.
    if output != source_dir:
        shutil.copyfile(source_dir / 'report.md', output / 'report.md')
    parser, tokens, headings, links, images = parse_document(source, source_dir, root)
    formulas = render_math(tokens, assets)
    tex = render_tex(tokens, headings)
    (output / 'report.tex').write_text(tex)
    document = render_html(parser, tokens, headings, output, formulas)
    (output / 'report.html').write_text(document)
    compile_info = {'requested': not skip_pdf, 'passes': 0}
    if not skip_pdf:
        executable = shutil.which('pdflatex') or '/usr/local/texlive/2023/bin/x86_64-linux/pdflatex'
        if not Path(executable).exists():
            raise FileNotFoundError('pdflatex required for cookbook PDF')
        for iteration in range(2):
            remaining = wall_seconds - (time.monotonic() - began)
            if remaining <= 0:
                raise TimeoutError('Cookbook build wall limit reached')
            result = subprocess.run(
                [
                    executable,
                    '-interaction=nonstopmode',
                    '-halt-on-error',
                    '-no-shell-escape',
                    'report.tex',
                ],
                cwd=output,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=remaining,
                env={**os.environ, 'SOURCE_DATE_EPOCH': '1791504000', 'FORCE_SOURCE_DATE': '1'},
            )
            (output / f'latex-pass-{iteration+1}.log').write_bytes(result.stdout)
            if result.returncode:
                raise RuntimeError(f'LaTeX pass {iteration+1} failed; inspect {output}')
            compile_info['passes'] += 1
        log = (output / 'report.log').read_text(errors='replace')
        compile_info.update(
            overfull_boxes=re.findall(r'Overfull \\[hv]box[^\n]*', log),
            pages=int(re.search(r'Output written on report.pdf \((\d+) pages', log).group(1)),
        )
        if compile_info['overfull_boxes']:
            raise ValueError('PDF contains overfull boxes')
    input_paths = [
        root / 'scripts/build_cookbook.py',
        root / 'pyproject.toml',
        source_dir / 'report.md',
        source_dir / 'reused-assets.json',
    ] + [root / v for v in EVIDENCE.values()]
    input_paths += sorted(
        p for p in (source_dir / 'assets').glob('*') if not p.name.startswith(GENERATED_PREFIXES)
    )
    inputs = {str(p.relative_to(root)): digest(read_bounded(p)) for p in input_paths}
    output_names = ['report.html', 'report.tex'] + ([] if skip_pdf else ['report.pdf'])
    output_paths = [output / n for n in output_names] + sorted(assets.glob('*'))
    manifest = {
        'schema': 1,
        'authoring_source': 'docs/cookbook/report.md',
        'metadata_only': True,
        'numerical_fits': 0,
        'original_arrays_loaded': 0,
        'network_requests': 0,
        'inputs': inputs,
        'outputs': {
            p.relative_to(output).as_posix(): digest(read_bounded(p)) for p in output_paths
        },
        'anchors': headings,
        'local_and_external_links': links,
        'evidence_selection': rows,
        'rd_curve_point_counts': comparisons['rd']['point_counts'],
        'rate_encoding_point_counts': comparisons['rate_encoding']['point_counts'],
        'rate_decoding_point_counts': comparisons['rate_decoding']['point_counts'],
        'comparison_figures': comparisons,
        'latex': compile_info,
        'source_date_epoch': 1791504000,
        'dependencies': {
            'python': sys.version.split()[0],
            'markdown_it': __import__('markdown_it').__version__,
            'matplotlib': __import__('matplotlib').__version__,
        },
        'rebuild_note': 'Timestamps excluded. Same-source toolchain rebuilds should be byte identical; runtime/resource QA is recorded separately.',
    }
    (output / 'build-manifest.json').write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + '\n'
    )
    # Intermediate TeX logs are validation diagnostics, not independent authoring sources.
    for name in (
        'report.aux',
        'report.out',
        'report.toc',
        'report.log',
        'latex-pass-1.log',
        'latex-pass-2.log',
    ):
        diagnostic = output / name
        if diagnostic.exists() and diagnostics_dir is not None:
            diagnostics_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(diagnostic, diagnostics_dir / name)
        diagnostic.unlink(missing_ok=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('docs/cookbook'))
    parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--skip-pdf', action='store_true', help='HTML/TeX metadata validation only')
    parser.add_argument(
        '--refresh',
        action='store_true',
        help='Refresh generated table/figure regions in canonical report.md',
    )
    parser.add_argument(
        '--diagnostics-dir',
        type=Path,
        help='Keep TeX diagnostics outside the generated document directory',
    )
    parser.add_argument('--wall-seconds', type=float, default=150)
    args = parser.parse_args()
    if not 1 <= args.wall_seconds <= 300:
        parser.error('wall seconds must be in [1,300]')
    import resource, signal

    # This standalone documentation worker owns its hard limits. Library tests
    # call pure helpers; no report build imports numerical codecs.
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
    if hasattr(os, 'sched_getaffinity'):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for key in (
        'OPENBLAS_NUM_THREADS',
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS',
        'BLIS_NUM_THREADS',
        'NUMEXPR_NUM_THREADS',
    ):
        os.environ[key] = '1'
    os.environ['SOURCE_DATE_EPOCH'] = '1791504000'
    signal.alarm(int(args.wall_seconds) + 1)
    with tempfile.TemporaryDirectory(prefix='trajectory-cookbook-') as cache:
        os.environ.setdefault('MPLCONFIGDIR', str(Path(cache) / 'matplotlib'))
        os.environ.setdefault('XDG_CACHE_HOME', str(Path(cache) / 'cache'))
        result = build(
            args.repo_root,
            args.output_dir,
            skip_pdf=args.skip_pdf,
            wall_seconds=args.wall_seconds,
            refresh=args.refresh,
            diagnostics_dir=args.diagnostics_dir,
        )
    print(
        json.dumps(
            {
                'outputs': len(result['outputs']),
                'pages': result['latex'].get('pages'),
                'metadata_only': True,
            }
        )
    )


if __name__ == '__main__':
    main()
