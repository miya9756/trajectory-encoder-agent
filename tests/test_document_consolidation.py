"""Exact-byte historical documentation migration; standard library only."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile


SPEC = importlib.util.spec_from_file_location(
    'document_consolidation',
    Path(__file__).resolve().parents[1] / 'scripts/consolidate_documents.py',
)
DOCS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DOCS)


class DocumentConsolidationContracts(unittest.TestCase):
    def fixture(self, directory):
        source, project = Path(directory) / 'source', Path(directory) / 'product'
        source.mkdir()
        project.mkdir()
        files = {
            'docs/guides/archive-decoding.md': b'old recipe\n',
            'docs/benchmarks/example/report.html': b'<p>old exact report</p>\n',
            'docs/benchmarks/example/source-manifest.json': b'{"immutable":true}\n',
            'docs/benchmarks/example/evidence/raw.html': b'raw embedded witness\n',
            'docs/benchmarks/example/evidence/report.json': b'{"measured":42}\n',
            'docs/benchmarks/example/figures/curve.pdf': b'original figure bytes\n',
            'docs/demos/example/attribution.md': b'original author notice\n',
            'docs/demos/example/references.bib': b'@article{authors}\n',
            'docs/README.md': b'root-owned index\n',
            'scripts/build_codec_guide.py': b'# obsolete builder\n',
        }
        for root in (source, project):
            for name, blob in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(blob)
        baseline = Path(directory) / 'baseline.json'
        baseline.write_text(
            json.dumps(
                dict(
                    head='a' * 40,
                    files={name: hashlib.sha256(blob).hexdigest() for name, blob in files.items()},
                )
            )
        )
        return source, project, baseline, files

    def test_exact_snapshot_and_unchanged_evidence_then_detect_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            source, project, baseline, files = self.fixture(directory)
            receipt = DOCS.consolidate(project, source, baseline)
            self.assertEqual(receipt['retired_files'], 3)
            self.assertTrue(receipt['original_measured_files_unchanged'])
            manifest = json.loads((project / DOCS.MANIFEST_NAME).read_text())
            with zipfile.ZipFile(project / DOCS.ZIP_NAME) as archive:
                self.assertEqual(set(archive.namelist()), set(manifest['retired']))
                for name in archive.namelist():
                    self.assertEqual(archive.read(name), files[name])
                    self.assertFalse((project / name).exists())
            self.assertEqual(DOCS.verify(project), receipt)
            with self.assertRaisesRegex(ValueError, 'exists'):
                DOCS.consolidate(project, source, baseline)
            (project / 'docs/benchmarks/example/evidence/report.json').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Preserved evidence changed'):
                DOCS.verify(project)

    def test_baseline_drift_refuses_deletion(self):
        with tempfile.TemporaryDirectory() as directory:
            source, project, baseline, _ = self.fixture(directory)
            original = project / 'docs/guides/archive-decoding.md'
            original.write_text('concurrently edited')
            with self.assertRaisesRegex(ValueError, 'Baseline SHA-256 mismatch'):
                DOCS.consolidate(project, source, baseline)
            self.assertTrue(original.is_file())
            self.assertFalse((project / DOCS.ZIP_NAME).exists())

    def test_scope_keeps_citations_figures_and_raw_validation(self):
        for path in (
            'docs/cookbook/report.md',
            'docs/assets/figure.pdf',
            'docs/codec-guide/figures/03-temporal.pdf',
            'docs/benchmarks/knot-allocation/allocation-results.pdf',
            'docs/x/evidence/report.html',
            'docs/development/validation/x/README.md',
            'docs/x/LICENSE.md',
            'docs/x/attribution.md',
            'docs/x/references.bib',
        ):
            self.assertFalse(DOCS.retired(path), path)
        self.assertTrue(DOCS.retired('docs/research/shared-temporal-knots.md'))
        self.assertTrue(DOCS.retired('docs/codec-guide/codec-guide.pdf'))
        with tempfile.TemporaryDirectory() as directory:
            for path in ('../escape.md', '/absolute.md', 'docs/../escape.md', 'docs\\file.md'):
                with self.assertRaises(ValueError):
                    DOCS.safe_path(directory, path)


if __name__ == '__main__':
    unittest.main()
