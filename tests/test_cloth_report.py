"""Measured-source snapshots are optional, exact and bounded; no plot rendering."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

_spec = importlib.util.spec_from_file_location(
    "cloth_report_builder", Path(__file__).resolve().parents[1] / "scripts/build_cloth_report.py"
)
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)


class ClothReportSnapshot(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.files = {
            f"trajectory_codec/source{i:02}.py": f"value = {i}\n".encode() for i in range(32)
        }
        self.hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in self.files.items()}

    def archive(self, members=None):
        path = self.root / "source.zip"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name, raw in self.files.items() if members is None else members:
                    archive.writestr(name, raw)
        return path

    def test_exact_snapshot_returns_the_verified_original_bytes(self):
        path = self.archive()
        raw, metadata = report._read_measured_source(path, self.hashes)
        self.assertEqual(raw, path.read_bytes())
        self.assertEqual(metadata["source_files"], 32)
        self.assertEqual(metadata["raw_bytes"], sum(map(len, self.files.values())))
        self.assertEqual(metadata["sha256"], hashlib.sha256(raw).hexdigest())

    def test_missing_file_and_missing_extra_or_changed_members_are_rejected(self):
        with self.assertRaises(FileNotFoundError):
            report._read_measured_source(self.root / "missing.zip", self.hashes)
        for members, message in (
            (list(self.files.items())[1:], "names differ"),
            ([*self.files.items(), ("extra.py", b"extra")], "names differ"),
            ([(name, raw + b"changed") for name, raw in self.files.items()], "SHA-256 mismatch"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                report._read_measured_source(self.archive(members), self.hashes)

    def test_duplicate_and_unsafe_paths_are_rejected(self):
        members = [*self.files.items(), next(iter(self.files.items()))]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            report._read_measured_source(self.archive(members), self.hashes)
        for name in (
            "../escape.py",
            "/absolute.py",
            "part/../escape.py",
            "part\\escape.py",
            "./source.py",
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "unsafe"):
                report._read_measured_source(self.archive([(name, b"x")]), self.hashes)

    def test_compressed_and_expanded_caps_are_checked(self):
        path = self.root / "large.zip"
        with path.open("wb") as stream:
            stream.truncate(report.SOURCE_ZIP_MAX_BYTES + 1)
        with self.assertRaisesRegex(ValueError, "4 MiB compressed"):
            report._read_measured_source(path, self.hashes)
        path = self.archive()
        with patch.object(report, "SOURCE_ZIP_MAX_RAW_BYTES", 16):
            with self.assertRaisesRegex(ValueError, "16 MiB raw"):
                report._read_measured_source(path, self.hashes)
        path.write_bytes(b"not a ZIP")
        with self.assertRaisesRegex(ValueError, "Invalid measured source ZIP"):
            report._read_measured_source(path, self.hashes)

    def test_build_copies_only_verified_snapshot_and_hashes_it_when_supplied(self):
        snapshot = self.archive()
        calibration, evaluation = self.root / "cal.json", self.root / "eval.json"
        calibration.write_text("{}")
        evaluation.write_text("{}")
        summary = dict(
            status="complete", code_source_sha256=self.hashes, data_manifest_sha256="f" * 64
        )
        evidence = dict(protocol_sha256="e" * 64)
        for supplied in (False, True):
            output = self.root / ("with-source" if supplied else "without-source")
            with patch.object(report, "_read", return_value=(b"{}", evidence)), patch.object(
                report, "validate", return_value=True
            ), patch.object(report, "summarize", return_value=summary.copy()), patch.object(
                report, "plots", return_value=[]
            ), patch.object(report, "html_report", return_value="HTML"), patch.object(
                report, "tex_report", return_value="TEX"
            ):
                report.build(
                    calibration, evaluation, output, measured_source=snapshot if supplied else None
                )
            provenance = json.loads((output / "report-provenance.json").read_text())
            self.assertEqual((output / "measured-source.zip").exists(), supplied)
            self.assertEqual("measured-source.zip" in provenance["output_sha256"], supplied)
            if supplied:
                self.assertEqual(
                    (output / "measured-source.zip").read_bytes(), snapshot.read_bytes()
                )
                self.assertEqual(
                    provenance["measured_source"]["sha256"],
                    provenance["output_sha256"]["measured-source.zip"],
                )
            else:
                self.assertIsNone(provenance["measured_source"])

    def test_html_and_tex_snapshot_links_and_rebuild_flag_are_optional(self):
        summary = dict(
            status="incomplete",
            headline={},
            calibration_clips=0,
            evaluation_clips=0,
            passing_evaluation_rows=0,
            expected_evaluation_rows=0,
            epsilon_ratios=[],
            aggregates=[],
            candidate_labels=[],
            selected=[],
            runtime=[],
            failures=[],
            excluded_after_calibration={},
            dataset_repository="official/example",
            dataset_revision="a" * 40,
            data_manifest_sha256="b" * 64,
            code_source_sha256=self.hashes,
        )
        calibration = dict(protocol=dict(epsilon_ratios=[]))
        evaluation = dict(protocol=dict(all_candidates=[]))
        for supplied in (False, True):
            summary["measured_source"] = {"path": "measured-source.zip"} if supplied else None
            with patch.object(report, "_figure", return_value=""):
                html = report.html_report(summary, calibration, evaluation, self.root, None)
                tex = report.tex_report(summary, calibration, evaluation, None)
            self.assertEqual('href="measured-source.zip"' in html, supplied)
            self.assertEqual(r"\path{measured-source.zip}" in tex, supplied)
            self.assertEqual("--measured-source /path/to/measured-source.zip" in tex, supplied)


if __name__ == "__main__":
    unittest.main()
