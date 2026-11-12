from pathlib import Path
import importlib.util, json, tempfile, unittest

ROOT = Path(__file__).resolve().parents[1]
S = importlib.util.spec_from_file_location('growbuild', ROOT / 'scripts/build_growfields_demo.py')
B = importlib.util.module_from_spec(S)
S.loader.exec_module(B)


class GrowBuild(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.p = Path(self.t.name)
        self.root = self.p / 'source'
        a = self.root / B.ASSETS
        a.mkdir(parents=True)
        for name, text in [
            (
                'index.html',
                '<html><link href="growfields.css"><script type="module" src="growfields.js"></script></html>',
            ),
            ('growfields.css', 'body{}'),
            ('growfields.js', "import {decodeBrowser} from './codec.js'; export const ready=true;"),
            ('codec.js', 'export function decodeBrowser(){}'),
        ]:
            (a / name).write_text(text)
        for name in ('growth.btrj', 'reference.btrj'):
            (a / name).write_bytes(b'BTRJ001\nfixture')
        (a / 'report.json').write_text(
            json.dumps(
                dict(
                    status='complete',
                    metrics=dict(
                        audit_passed=True,
                        browser_bytes=15,
                        reference_bytes=15,
                        native_bytes=10,
                        raw_bytes=100,
                    ),
                )
            )
        )

    def test_offline_comparison_embeds_true_bundles_and_module(self):
        o = self.p / 'public'
        stand = self.p / 'demo.html'
        m = B.build(o, source_root=self.root, standalone=stand)
        h = stand.read_text()
        self.assertIn('id="growfields-data"', h)
        self.assertIn('id="growfields-reference"', h)
        self.assertIn('data:text/javascript;base64,', h)
        self.assertEqual(h, (o / 'index.html').read_text())
        self.assertEqual(m['comparison_reference_bytes'], 15)

    def test_playback_only_excludes_raw_reference(self):
        o = self.p / 'public'
        m = B.build(o, source_root=self.root, reference=False)
        self.assertNotIn('id="growfields-reference"', (o / 'index.html').read_text())
        self.assertEqual(m['comparison_reference_bytes'], 0)

    def test_missing_or_inconsistent_measurement_is_rejected(self):
        a = self.root / B.ASSETS
        p = a / 'report.json'
        d = json.loads(p.read_text())
        d['metrics']['browser_bytes'] = 99
        p.write_text(json.dumps(d))
        with self.assertRaises(ValueError):
            B.build(self.p / 'public', source_root=self.root)

    def test_sources_and_ancestors_are_protected(self):
        for p in (self.root, self.p, self.root / B.ASSETS):
            with self.subTest(p=p), self.assertRaises(ValueError):
                B.build(p, source_root=self.root)
