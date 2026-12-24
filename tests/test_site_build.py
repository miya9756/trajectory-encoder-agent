"""The home page: built from repository files, every local link served, its numbers read, not typed."""

from html.parser import HTMLParser
from pathlib import Path
from unittest import mock
import csv, importlib.util, json, re, tempfile, unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('build_site', ROOT / 'scripts/build_site.py')
S = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(S)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        self.links += [v for k, v in attrs if k in ('href', 'src', 'data-src') and v]


def small_preview(root, archive, target):
    """Stands in for the export, which needs the archives' Git LFS content."""
    target.write_bytes(b'TVIEW001' + archive.name.encode())
    return target.stat().st_size


class SiteBuild(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / 'site'

    def build(self, **options):
        with mock.patch.object(S, 'export_preview', small_preview):
            S.build(self.out, **options)
        return (self.out / 'index.html').read_text()

    def test_every_local_link_and_preview_is_served(self):
        parser = Links()
        parser.feed(self.build())
        local = [link for link in parser.links if not re.match(r'(https?:|data:|#)', link)]
        self.assertGreater(len(local), 8)
        for link in local:
            self.assertTrue((self.out / link.split('?')[0]).is_file(), link)
            preview = re.search(r'preview=([^&]+)', link)
            if preview:
                self.assertTrue((self.out / 'player' / preview.group(1)).is_file(), link)
        config = json.loads((ROOT / 'site/results.json').read_text())
        scenes = [r for r in config['results'] if r['kind'] == 'scene']
        for scene in scenes:
            self.assertIn(
                '%s/splats/viewer.html?%s' % (config['space'], scene['query']), parser.links
            )

    def test_numbers_are_those_of_the_sources(self):
        page = self.build()
        selector = next(
            line
            for line in (ROOT / 'paper/generated/table_middle.tex').read_text().splitlines()
            if line.startswith('\\textbf{Selector (default)}')
        )
        bits = re.findall(r'\\textbf\{([^}]*)\}', selector)[2::2]
        row = re.search(r'<tr class="ours">(.*?)</tr>', page).group(1)
        self.assertEqual(bits, re.findall(r'<td>([^<]*)</td>', row))
        manifest = {
            a['file']: a
            for a in json.loads((ROOT / 'archives/manifest.json').read_text())['archives']
        }
        for entry in json.loads((ROOT / 'site/results.json').read_text())['results']:
            self.assertIn(entry['title'], page)
            if entry['kind'] == 'player':
                self.assertIn(
                    '<strong>%.2f</strong> bits per position'
                    % manifest[entry['archive']]['bits_per_position'],
                    page,
                )
        fever = list(csv.DictReader(open(ROOT / 'docs/benchmarks/4ever-scenes/scenes.csv')))
        self.assertIn('the %d scenes of' % len(fever), page)

    def test_a_page_without_previews_needs_no_archives(self):
        with mock.patch.object(S, 'export_preview', side_effect=AssertionError('exported')):
            S.build(self.out, previews=False)
        self.assertTrue((self.out / 'index.html').is_file())
        self.assertFalse((self.out / 'player').exists())

    def test_git_lfs_pointers_and_source_folders_are_refused(self):
        pointer = Path(self.tmp.name) / 'pointer.trc'
        pointer.write_bytes(b'version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 1\n')
        with self.assertRaisesRegex(ValueError, 'LFS'):
            S.export_preview(ROOT, pointer, Path(self.tmp.name) / 'x.tview')
        for output in (ROOT, ROOT / 'site', ROOT / 'site/out', ROOT.parent):
            with self.subTest(output=output), self.assertRaises(ValueError):
                S.build(output, previews=False)
        self.out.mkdir()
        (self.out / 'kept').write_text('')
        with self.assertRaises(ValueError):
            S.build(self.out, previews=False)


if __name__ == '__main__':
    unittest.main()
