"""Metadata-only cookbook checks: no codec/source-array imports or fitting."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'cookbook_builder', ROOT / 'scripts/build_cookbook.py'
)
B = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(B)


class CookbookReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / 'docs/cookbook/report.md').read_text()
        cls.evidence = {k: json.loads((ROOT / v).read_text()) for k, v in B.EVIDENCE.items()}
        cls.tables, cls.selected = B.evidence_tables(cls.evidence)

    def test_one_source_has_all_github_anchors_and_current_generated_blocks(self):
        self.assertEqual(self.source, B.expand_source(self.source, self.tables))
        for anchor in B.ANCHORS:
            self.assertEqual(self.source.count(f'<a id="{anchor}"></a>'), 1)
        self.assertNotIn('{{table:', self.source)

    def test_generated_values_match_complete_source_rows(self):
        self.assertEqual(len(self.selected['matched']), 6)
        self.assertEqual(len(self.selected['shared']), 6)
        self.assertEqual(len(self.selected['observed']), 2)
        self.assertEqual(len(self.selected['hevc']), 10)
        self.assertEqual(len(self.selected['crf']), 18)
        self.assertIn('5.001', self.tables['shared'])
        self.assertIn('1.312', self.tables['shared'])
        for r in self.selected['matched']:
            self.assertEqual(r['passing'], r['cases'])

    def test_stale_generated_region_requires_explicit_refresh(self):
        stale = self.source.replace('5.001', '5.002', 1)
        self.assertNotEqual(stale, self.source)
        with self.assertRaisesRegex(ValueError, 'Stale generated'):
            B.expand_source(stale, self.tables)
        self.assertEqual(B.expand_source(stale, self.tables, refresh=True), self.source)

    def test_incomplete_case_is_not_a_partial_score(self):
        evidence = json.loads(json.dumps(self.evidence))
        for r in evidence['shared']['points']:
            if r['method'] == 'shared-entropy' and r['epsilon_ratio'] == 0.0005:
                r['comparison_complete'] = False
        with self.assertRaisesRegex(ValueError, 'Incomplete shared'):
            B.evidence_tables(evidence)

    def test_local_links_and_stable_ids_resolve(self):
        _, _, headings, links, images = B.parse_document(self.source, ROOT / 'docs/cookbook', ROOT)
        self.assertTrue(set(B.ANCHORS).issubset({h['anchor'] for h in headings}))
        self.assertGreater(len(links), 15)
        self.assertEqual(len(images), 9)
        self.assertFalse(any('/guides/' in s or '/research/' in s for s in links))

    def test_untrusted_html_and_link_schemes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'raw HTML'):
            B.parse_document('<script>alert(1)</script>', ROOT, ROOT)
        with self.assertRaisesRegex(ValueError, 'scheme'):
            B._local_target('file:///etc/passwd', ROOT, ROOT)
        with self.assertRaisesRegex(ValueError, 'escapes'):
            B._local_target('../../../../etc/passwd', ROOT, ROOT)

    def test_parser_rejects_broken_internal_anchor(self):
        with self.assertRaisesRegex(ValueError, 'internal anchor'):
            B.parse_document('[broken](#does-not-exist)', ROOT, ROOT)

    def test_tex_preserves_math_code_and_table_grammar(self):
        _, tokens, headings, _, _ = B.parse_document(self.source, ROOT / 'docs/cookbook', ROOT)
        tex = B.render_tex(tokens, headings)
        self.assertEqual(
            tex.count('\\begin{Verbatim}'),
            self.source.count('```bash') + self.source.count('```python'),
        )
        self.assertEqual(tex.count('\\[\n'), self.source.count('```math'))
        for anchor in B.ANCHORS:
            self.assertIn('\\hypertarget{' + anchor + '}', tex)
        tables = sum(line.startswith('| --- ') for line in self.source.splitlines())
        self.assertEqual(tables, 9)
        self.assertEqual(tex.count('\\begin{tabular}'), tables)
        self.assertEqual(tex.count('\\begin{minipage}'), tables)
        self.assertNotIn('{{table:', tex)
        self.assertIn('\\pdfinfoomitdate=1', tex)

    def test_tex_rejects_code_terminator(self):
        _, tokens, headings, _, _ = B.parse_document('```python\n\\end{Verbatim}\n```', ROOT, ROOT)
        with self.assertRaisesRegex(ValueError, 'Verbatim terminator'):
            B.render_tex(tokens, headings)

    def test_python_recipes_are_syntactically_valid_without_executing_them(self):
        import ast

        _, tokens, _, _, _ = B.parse_document(self.source, ROOT / 'docs/cookbook', ROOT)
        examples = [t for t in tokens if t.type == 'fence' and t.info == 'python']
        self.assertEqual(len(examples), 8)
        for example in examples:
            ast.parse(example.content)

    def test_svg_normalization_only_trims_line_whitespace(self):
        data = b'<svg>  \n  <path />\t\r\n</svg>\n'
        self.assertEqual(B.normalize_svg(data), b'<svg>\n  <path />\n</svg>\n')
        self.assertEqual(B.normalize_svg(B.normalize_svg(data)), B.normalize_svg(data))
        assets = json.loads((ROOT / 'docs/cookbook/reused-assets.json').read_text())
        for name, record in assets.items():
            self.assertEqual(
                hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), record['sha256']
            )
            self.assertIn('original_sha256', record)

    def test_build_manifest_is_offline_metadata_and_matches_outputs(self):
        manifest = json.loads((ROOT / 'docs/cookbook/build-manifest.json').read_text())
        self.assertTrue(manifest['metadata_only'])
        self.assertEqual(manifest['numerical_fits'], 0)
        self.assertEqual(manifest['original_arrays_loaded'], 0)
        self.assertEqual(manifest['network_requests'], 0)
        for name, expected in manifest['outputs'].items():
            self.assertEqual(
                hashlib.sha256((ROOT / 'docs/cookbook' / name).read_bytes()).hexdigest(), expected
            )
        for name, expected in manifest['inputs'].items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), expected)
        page = (ROOT / 'docs/cookbook/report.html').read_text()
        self.assertNotIn('<script', page)
        self.assertNotIn('src="http', page)
        self.assertIn('data:image/svg+xml;base64,', page)
        self.assertNotIn('ANCHOR-COOKBOOK-', page)

    def test_three_comparison_figures_use_complete_plain_curves(self):
        manifest = json.loads((ROOT / 'docs/cookbook/build-manifest.json').read_text())
        for key in (
            'rd_curve_point_counts',
            'rate_encoding_point_counts',
            'rate_decoding_point_counts',
        ):
            counts = manifest[key]
            for method in ('native-temporal', 'hrtc', 'selector-balanced'):
                self.assertEqual(counts['growfields/plain/' + method], 5)
            self.assertEqual(len(counts), 11)
            self.assertTrue(all(count == 5 for count in counts.values()))
            self.assertFalse(any('compact' in curve for curve in counts))
        figures = manifest['comparison_figures']
        expected = [
            (s['dataset'], s['method'], s['ceilings'], s['rate']) for s in figures['rd']['series']
        ]
        for key in ('rate_encoding', 'rate_decoding'):
            self.assertEqual(
                expected,
                [
                    (s['dataset'], s['method'], s['ceilings'], s['rate'])
                    for s in figures[key]['series']
                ],
            )

    def test_missing_standalone_time_cannot_be_plotted_as_zero(self):
        evidence = json.loads(json.dumps(self.evidence))
        row = next(r for r in evidence['rate_time']['points'] if r['method'] == 'hrtc')
        row['verified_encode_seconds'] = None
        with self.assertRaisesRegex(ValueError, 'Incomplete/nonfinite'):
            B.curve_series(evidence)

    def test_incomplete_video_comparison_never_shows_passing_subset_bytes(self):
        evidence = json.loads(json.dumps(self.evidence))
        row = next(
            r
            for r in evidence['hevc']['points']
            if r['method'] == 'plas-hevc-cuda' and r['dataset'] == 'cloth'
        )
        row.update(complete=False, passing=5)
        with self.assertRaisesRegex(ValueError, 'partial winning'):
            B.evidence_tables(evidence)
        row.update(
            complete_bytes=None,
            verified_encode_seconds=None,
            decode_seconds=None,
            rms_percent_D0=None,
        )
        tables, _ = B.evidence_tables(evidence)
        self.assertIn('failed (5/6)', tables['hevc'])


if __name__ == '__main__':
    unittest.main()
