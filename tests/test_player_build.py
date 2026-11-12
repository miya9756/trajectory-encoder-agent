"""Static packaging contracts: no network/runtime dependency or source overwrite."""

from pathlib import Path
import importlib.util, json, tempfile, unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('build_player', ROOT / 'scripts/build_player.py')
B = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(B)


class PlayerBuild(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.src = self.base / 'src'
        a = self.src / B.ASSETS
        a.mkdir(parents=True)
        (a / 'index.html').write_text(
            '<html><link rel="stylesheet" href="player.css"><script type="module" src="player.js"></script></html>'
        )
        (a / 'player.css').write_text('body{color:navy}')
        (a / 'player.js').write_text('export const ready=true;')

    def test_inline_module_and_css_are_offline_and_repeatable(self):
        out = self.base / 'public'
        m = B.build(out, source_root=self.src)
        h = (out / 'index.html').read_text()
        self.assertIn('<style>body{', h)
        self.assertIn('<script type="module">export const', h)
        self.assertNotIn('src="player.js"', h)
        self.assertEqual(m, B.build(out, source_root=self.src))
        self.assertEqual([], m['external_runtime_dependencies'])

    def test_embedded_preview_and_standalone_are_identical(self):
        d = self.base / 'view.tview'
        d.write_bytes(b'TVIEW001fixture')
        p = self.base / 'standalone.html'
        out = self.base / 'public'
        m = B.build(out, source_root=self.src, demo=d, standalone=p)
        self.assertIn('id="trajectory-demo"', p.read_text())
        self.assertEqual(p.read_bytes(), (out / 'index.html').read_bytes())
        self.assertTrue(m['embedded_demo_sha256'])

    def test_source_and_ancestor_outputs_are_protected(self):
        for out in (self.src, self.base, self.src / B.ASSETS):
            with self.subTest(out=out), self.assertRaises(ValueError):
                B.build(out, source_root=self.src)

    def test_bad_demo_is_rejected_before_output_creation(self):
        d = self.base / 'wrong.tview'
        d.write_bytes(b'not preview')
        out = self.base / 'public'
        with self.assertRaises(ValueError):
            B.build(out, source_root=self.src, demo=d)
        self.assertFalse(out.exists())

    def test_missing_module_is_rejected(self):
        (self.src / B.ASSETS / 'index.html').write_text('<link href="player.css">')
        with self.assertRaises(ValueError):
            B.build(self.base / 'public', source_root=self.src)
