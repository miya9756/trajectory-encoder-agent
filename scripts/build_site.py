#!/usr/bin/env python3
"""Build the home page from the repository; GitHub Pages serves the result.

The page is ``site/index.html`` filled from files the repository already
holds: the paper's title, authors and abstract (``paper/main.tex``), its
generated figure and middle-tolerance table (``paper/generated``), the
archives' manifest and the recorded Gaussian scenes. No number on the page is
typed by hand. ``site/results.json`` lists the interactive results: archives
play in the trajectory player built beside the page (``build_player.py``),
from portable previews exported here; Gaussian scenes play in the gallery's
viewer on Hugging Face.
"""

from __future__ import annotations

import argparse
import ast
import csv
import html
import importlib.util
import json
import os
import re
import shutil
import string
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = Path('site')
REPOSITORY = 'https://github.com/miya9756/trajectory-encoder-agent'
ARCHIVES = 'https://huggingface.co/datasets/Misong9756/trajectory-encoder-agent-archives'
# Rows of the paper's middle-tolerance table shown on the page, in its order.
TABLE_ROWS = {
    'Selector (default)': 'This tool (default selector)',
    'MDZ compositions + bases': 'MDZ compositions with both bases',
    'MDZ': 'MDZ',
    'HRTC': 'HRTC',
    'SPERR': 'SPERR',
    'PFPL': 'PFPL',
    'Mix-Piece': 'Mix-Piece',
    'Byte planes + lossless HEVC': 'Byte planes + lossless HEVC',
}
LFS_POINTER = b'version https://git-lfs'


def latex_text(tex):
    """The plain text of a short LaTeX passage (the title or the abstract)."""
    tex = re.sub(r'(?<!\\)%.*', '', tex)
    tex = re.sub(r'\$([^$]*)\$', r'\1', tex)
    tex = re.sub(r'\\(?:emph|textit|textbf|code)\{([^{}]*)\}', r'\1', tex)
    tex = tex.replace('\\%', '%').replace('\\times', '×').replace('~', ' ')
    tex = tex.replace('---', '—').replace('--', '–')
    text = re.sub(r'\s+', ' ', tex).strip()
    if '\\' in text or '{' in text or '}' in text:
        raise ValueError('LaTeX the page cannot render: ' + text[:120])
    return text


def paper(root):
    tex = (root / 'paper/main.tex').read_text()
    title = re.search(r'\\title\{(.+?)\}\n', tex).group(1)
    authors = re.findall(r'\\author\{([^{}]+)\}', tex)
    abstract = re.search(r'\\begin\{abstract\}(.+?)\\end\{abstract\}', tex, re.S).group(1)
    return latex_text(title), [latex_text(a) for a in authors], latex_text(abstract)


def readme_intro(root):
    """The bold first sentence of README.md and the rest of its paragraph."""
    for paragraph in (root / 'README.md').read_text().split('\n\n'):
        found = re.fullmatch(r'\*\*(.+?)\*\*\s+(.+)', paragraph.strip(), re.S)
        if found:
            return found.group(1), re.sub(r'\s+', ' ', found.group(2))
    raise ValueError('README.md has no paragraph that opens with a bold sentence')


def assignment(source, name):
    """A literal assigned at the top level of a Python file, read without running it."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, 'id', None) == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def middle_table(root):
    """The page's rows of the paper's table at the middle tolerance: bits per position."""
    source = (root / 'paper/make_assets.py').read_text()
    datasets = assignment(source, 'DATASETS')
    strict = assignment(source, 'STRICT')
    rows = {}
    for line in (root / 'paper/generated/table_middle.tex').read_text().splitlines():
        if '&' not in line:
            continue
        cells = [
            re.sub(r'\\textbf\{(.*)\}', r'\1', c).strip() for c in line.rstrip(' \\').split('&')
        ]
        rows[cells[0]] = cells[1:]
    missing = set(TABLE_ROWS) - set(rows)
    if missing:
        raise ValueError('The paper table no longer has the rows ' + ', '.join(sorted(missing)))
    head = ''.join('<th scope="col">%s</th>' % html.escape(label) for _, label in datasets)
    body = []
    for key, label in TABLE_ROWS.items():
        bits = [rows[key][2 * i + 1] for i in range(len(datasets))]
        cells = ''.join('<td>%s</td>' % ('–' if b == '--' else html.escape(b)) for b in bits)
        mark = ' class="ours"' if key == 'Selector (default)' else ''
        body.append('<tr%s><th scope="row">%s</th>%s</tr>' % (mark, html.escape(label), cells))
    mesh = strict['cloth'][2]
    points = strict['growfields'][2]
    caption = (
        'Bits per position at the middle tolerance of the study: %s of the diagonal of the '
        "first frame's bounding box (%s units for GrowFields), every position checked. Raw "
        '32-bit positions cost 96 bits. The other rows are published encoders, alone or in the '
        'strongest compositions the study built on them.' % (mesh, points)
    )
    return (
        '<p class="note" id="table-note">%s</p><div class="table-wrap"><table aria-describedby='
        '"table-note"><thead><tr><th scope="col">Encoder</th>%s</tr></thead><tbody>%s</tbody>'
        '</table></div>' % (caption, head, ''.join(body))
    )


def megabytes(count):
    return '%.2f MB' % (count / 1e6) if count >= 1e6 else '%d KB' % round(count / 1e3)


def facts(items):
    return '<ul class="facts">%s</ul>' % ''.join('<li>%s</li>' % item for item in items)


def player_result(entry, manifest, preview_bytes):
    row = manifest[entry['archive']]
    noun = 'vertices' if row['scope'] == 'mesh' else 'tracks'
    name = Path(entry['archive']).stem
    shown = [
        '<strong>%s</strong> %s × <strong>%s</strong> frames'
        % (format(row['tracks'], ','), noun, row['frames']),
        '<strong>%s</strong>' % megabytes(row['bytes']),
        '<strong>%s</strong> bits per position (raw: 96)' % format(row['bits_per_position'], '.2f'),
        'path <code>%s</code>' % html.escape(row['path']),
    ]
    note = 'Plays here'
    if preview_bytes is not None:
        note += ' · a %s preview' % megabytes(preview_bytes)
    return dict(
        src='player/index.html?preview=previews/%s.tview&embed=1&seconds=%d'
        % (name, entry['seconds']),
        open='player/index.html?preview=previews/%s.tview' % name,
        open_label='Open in the full player',
        facts=shown,
        note=note,
        tolerance='Tolerance: %s.' % html.escape(row['tolerance'].replace(' x ', ' × ')),
    )


def scene_result(entry, scenes, space):
    row = scenes[entry['scene']]
    rows, frames, size = int(row['rows']), int(row['frames']), int(row['bytes'])
    shown = [
        '<strong>%s</strong> Gaussians × <strong>%d</strong> frames' % (format(rows, ','), frames),
        '<strong>%s</strong>' % megabytes(size),
        '<strong>%.2f</strong> bits per Gaussian and frame, the whole file'
        % (size * 8 / (rows * frames)),
    ]
    viewer = '%s/splats/viewer.html?%s' % (space, entry['query'])
    return dict(
        src=viewer,
        open=viewer,
        open_label="Open in the gallery's viewer",
        facts=shown,
        note="Plays in the gallery's viewer · %s from Hugging Face" % megabytes(size),
        tolerance='',
    )


def result_html(entry, shown, featured):
    title = html.escape(entry['title'])
    if featured:
        stage = (
            '<div class="stage"><iframe src="%s" title="%s" allow="fullscreen"></iframe></div>'
            % (
                html.escape(shown['src']),
                title,
            )
        )
    else:
        stage = (
            '<div class="stage"><button class="launch" type="button" data-src="%s" data-title="%s">'
            '<span class="play" aria-hidden="true">▶</span><span class="launch-title">%s</span>'
            '<span class="launch-note">%s</span></button></div>'
            % (html.escape(shown['src']), title, title, html.escape(shown['note']))
        )
    caption = (
        '<div class="caption"><h3>%s</h3><p class="what">%s</p>%s<p class="open">'
        '<a href="%s">%s</a> %s</p><p class="credit">%s</p></div>'
        % (
            title,
            html.escape(entry['what']),
            facts(shown['facts']),
            html.escape(shown['open']),
            shown['open_label'],
            shown['tolerance'],
            html.escape(entry['credit']),
        )
    )
    return ('%s%s' if featured else '<article class="card">%s%s</article>') % (stage, caption)


def export_preview(root, archive, target):
    with open(archive, 'rb') as handle:
        if handle.read(len(LFS_POINTER)) == LFS_POINTER:
            raise ValueError('%s is a Git LFS pointer: run git lfs pull first' % archive.name)
    command = [sys.executable, '-m', 'trajectory_agent', 'player', 'export', str(archive)]
    done = subprocess.run(command + ['-o', str(target)], cwd=root, capture_output=True, text=True)
    if done.returncode:
        raise ValueError('Exporting %s failed: %s' % (archive.name, done.stderr.strip()[-500:]))
    return target.stat().st_size


def git(root, *arguments):
    return subprocess.run(
        ['git', *arguments], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()


def build(output, *, root=ROOT, previews=True):
    """Write the page into ``output``, a new or empty folder outside the sources."""
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or root.is_relative_to(output) or output.is_relative_to(root / SITE):
        raise ValueError('The page must be written outside the repository root and site/')
    if output.exists() and any(output.iterdir()):
        raise ValueError('The output folder must be new or empty')
    config = json.loads((root / SITE / 'results.json').read_text())
    manifest = {
        a['file']: a for a in json.loads((root / 'archives/manifest.json').read_text())['archives']
    }
    splats = root / 'docs/benchmarks/splat-sequences'
    scene_rows = [
        r
        for name in ('scenes.csv', 'scenes_base_colour.csv')
        for r in csv.DictReader(open(splats / name))
    ]
    scenes = {r['scene']: r for r in scene_rows}
    fever = list(csv.DictReader(open(root / 'docs/benchmarks/4ever-scenes/scenes.csv')))
    fever_totals = json.loads((root / 'docs/benchmarks/4ever-scenes/summary.json').read_text())[
        'totals'
    ]

    output.mkdir(parents=True, exist_ok=True)
    if previews:
        spec = importlib.util.spec_from_file_location(
            'build_player', root / 'scripts/build_player.py'
        )
        player = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(player)
        player.build(output / 'player', source_root=root)
        (output / 'player/previews').mkdir()
    parts = []
    for index, entry in enumerate(config['results']):
        if entry['kind'] == 'player':
            size = None
            if previews:
                target = output / 'player/previews' / (Path(entry['archive']).stem + '.tview')
                size = export_preview(root, root / 'archives' / entry['archive'], target)
            shown = player_result(entry, manifest, size)
        elif entry['kind'] == 'scene':
            shown = scene_result(entry, scenes, config['space'])
        else:
            raise ValueError('Unknown result kind: ' + entry['kind'])
        parts.append(result_html(entry, shown, featured=index == 0))

    title, authors, abstract = paper(root)
    tagline, lede = readme_intro(root)
    commit = os.environ.get('GITHUB_SHA') or git(root, 'rev-parse', 'HEAD')
    built = git(root, 'show', '-s', '--format=%cs', commit)
    surname = authors[0].split()[-1].lower()
    bibtex = (
        '@misc{%s%s%s,\n  title        = {%s},\n  author       = {%s},\n  year         = {%s},\n'
        '  howpublished = {\\url{%s}}\n}'
        % (
            surname,
            built[:4],
            title.split()[0].lower(),
            title,
            ' and '.join(authors),
            built[:4],
            REPOSITORY,
        )
    )
    share = fever_totals['archive_bytes'] / fever_totals['source_bytes']
    beyond = (
        'The same loop, with a contract per attribute, writes the %d scenes of the '
        '<a href="https://fhahlbohm.github.io/4ever">4EVER</a> release at %.1f%% of their size with '
        'every geometric value exact, and %d dynamic Gaussian scenes that a browser streams block '
        'by block.' % (len(fever), 100 * share, len(scene_rows))
    )
    page = string.Template((root / SITE / 'index.html').read_text()).substitute(
        name='Trajectory Encoder Agent',
        tagline=html.escape(tagline),
        lede=html.escape(lede),
        repository=REPOSITORY,
        gallery=config['gallery'],
        archives=ARCHIVES,
        featured=parts[0],
        cards='\n'.join(parts[1:]),
        gallery_count='%d animations and %d dynamic Gaussian scenes'
        % (len(manifest), len(scene_rows)),
        table=middle_table(root),
        beyond=beyond,
        paper_title=html.escape(title),
        authors=html.escape(', '.join(authors)),
        abstract=html.escape(abstract),
        bibtex=html.escape(bibtex),
        credits='\n'.join('<li>%s</li>' % html.escape(c) for c in config['credits']),
        commit=commit,
        commit_short=commit[:7],
        built=built,
    )
    (output / 'index.html').write_text(page)
    for name in ('style.css', 'site.js'):
        shutil.copyfile(root / SITE / name, output / name)
    shutil.copyfile(root / 'paper/generated/rd_rms.png', output / 'rd_rms.png')
    shutil.copyfile(
        root / 'paper/trajectory-encoder-agent.pdf', output / 'trajectory-encoder-agent.pdf'
    )
    (output / '.nojekyll').write_text('')
    return dict(output=str(output), commit=commit, results=len(parts), previews=previews)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--output', type=Path, default=Path('_site'))
    parser.add_argument(
        '--no-previews',
        action='store_true',
        help='skip the player and its previews (no Git LFS archives needed)',
    )
    arguments = parser.parse_args()
    try:
        print(json.dumps(build(arguments.output, previews=not arguments.no_previews)))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, 'build_site: %s\n' % error)


if __name__ == '__main__':
    main()
