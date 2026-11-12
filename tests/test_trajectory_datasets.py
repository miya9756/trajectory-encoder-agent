from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from benchmarks.trajectory import datasets
from benchmarks.trajectory.run import _aggregates


class DatasetContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_kubric_last_channel_is_exact_visibility_not_z(self):
        raw = np.array([[[11, 22, 1], [13, 24, 0]], [[31, 42, 0], [33, 44, 1]]], dtype=np.float32)
        path = self.root / "clip.npy"
        np.save(path, raw)
        case = datasets._numeric_case(path, "kubric", "test")
        np.testing.assert_array_equal(case.X, raw[..., :2])
        np.testing.assert_array_equal(case.valid, [[True, False], [False, True]])
        np.testing.assert_array_equal(case.times, [0.0, 1.0])
        self.assertEqual(case.units, "pixels")
        self.assertEqual(case.metadata["valid_samples"], 2)
        self.assertEqual(case.metadata["reference_rounding_max_visible_euclidean"], 0)

    def test_binary_visibility_is_validated(self):
        raw = np.zeros((2, 3, 3), dtype=np.float32)
        raw[0, 0, 2] = 0.5
        path = self.root / "clip.npy"
        np.save(path, raw)
        with self.assertRaisesRegex(ValueError, "visibility is not binary"):
            datasets._numeric_case(path, "kubric", "test")

    def test_tap_transposes_numeric_keys_without_loading_object_images(self):
        raw = np.arange(4 * 3 * 3, dtype=np.float64).reshape(4, 3, 3) / 7
        visible = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 1], [0, 0, 1]], bool)
        path = self.root / "clip.npz"
        np.savez(
            path, tracks_XYZ=raw, visibility=visible, images_jpeg_bytes=np.array([object()], object)
        )
        case = datasets._numeric_case(path, "adt", "test")
        np.testing.assert_array_equal(case.X, raw.transpose(1, 0, 2).astype(np.float32))
        np.testing.assert_array_equal(case.valid, visible.T)
        self.assertEqual(case.units, "meters")
        self.assertGreater(case.metadata["reference_rounding_max_visible_euclidean"], 0)
        self.assertEqual(case.metadata["source_position_dtype"], np.dtype("float64").str)

    def test_visible_nonfinite_fails_instead_of_dropping_sample(self):
        raw = np.zeros((2, 3, 3), dtype=np.float64)
        raw[0, 0] = np.nan
        path = self.root / "clip.npz"
        np.savez(path, tracks_XYZ=raw, visibility=np.ones((2, 3), bool))
        with self.assertRaisesRegex(ValueError, "Visible source sample"):
            datasets._numeric_case(path, "pstudio", "test")

    def test_prepared_case_roundtrip_and_identity_check(self):
        raw = np.array([[[11, 22, 1], [13, 24, 0]]], dtype=np.float32)
        path = self.root / "clip.npy"
        np.save(path, raw)
        case = datasets._numeric_case(path, "kubric", "test")
        prepared = self.root / "case.npz"
        datasets.save_case(case, prepared)
        restored = datasets.read_case(prepared)
        np.testing.assert_array_equal(restored.X, case.X)
        np.testing.assert_array_equal(restored.valid, case.valid)
        self.assertEqual(restored.metadata, case.metadata)
        restored.X[0, 0, 0] += 1
        datasets.save_case(restored, prepared)
        with self.assertRaisesRegex(ValueError, "Prepared numeric data changed"):
            datasets.read_case(prepared)

    def test_name_only_selection_excludes_nested_duplicates_and_is_frozen(self):
        roots = {}
        for name in datasets.DEFAULT_ROOTS:
            roots[name] = self.root / name
            roots[name].mkdir()
            count = 521 if name == "kubric" else 3
            suffix = ".npy" if name == "kubric" else ".npz"
            for i in range(count):
                (roots[name] / f"{i}{suffix}").touch()
            (roots[name] / "tmp").mkdir()
            (roots[name] / "tmp" / f"duplicate{suffix}").touch()
        frozen = self.root / "selection.json"
        selected = datasets.freeze_selection(frozen, roots)
        self.assertEqual(selected, datasets.freeze_selection(frozen, roots))
        kubric = selected["datasets"]["kubric"]
        self.assertEqual(kubric["inventory_count"], 521)
        self.assertEqual(len(kubric["calibration"]), 3)
        self.assertEqual(len(kubric["heldout"]), 6)
        self.assertEqual(len(kubric["million"]), 512)
        self.assertEqual(
            len(set(kubric["calibration"] + kubric["heldout"] + kubric["million"])), 521
        )
        (roots["kubric"] / "additional.npy").touch()
        with self.assertRaisesRegex(ValueError, "Frozen selection differs"):
            datasets.freeze_selection(frozen, roots)

    def test_synthetic_cases_are_deterministic_and_include_hard_mask_runs(self):
        first = list(datasets.synthetic_cases())
        second = list(datasets.synthetic_cases())
        self.assertEqual(len(first), 11)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a.X, b.X)
            np.testing.assert_array_equal(a.times, b.times)
            self.assertTrue(np.all(np.diff(a.times) > 0))
            self.assertGreater(np.ptp(np.diff(a.times)), 0)
            self.assertTrue(a.metadata["not_real_data_headline"])
        gaps = first[-1]
        self.assertFalse(gaps.valid[0].any())
        self.assertEqual(gaps.valid[1].sum(), 1)


class RunnerContracts(unittest.TestCase):
    def test_failed_measurement_not_hidden_in_aggregates(self):
        good = dict(
            dataset="test",
            method="method",
            epsilon=0.5,
            status="passed",
            visible_samples=10,
            encoded_bytes=100,
            raw_bytes=200,
            tracks=2,
            max_error=0.4,
            rms_error=0.2,
            encode_seconds=1.0,
            decode_seconds=0.1,
            audit_seconds=0.05,
            measurement_cpu_seconds=1.0,
            process_peak_rss_bytes=123,
        )
        bad = dict(good, status="audit-failed")
        summary = _aggregates([good, bad])[0]
        self.assertEqual(summary["cases_measured"], 2)
        self.assertEqual(summary["passed"], 1)
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["status"], "contains-failures")
        self.assertEqual(summary["compression_ratio_successful_only"], 2.0)

    @unittest.skipUnless(importlib.util.find_spec("zstandard"), "zstandard unavailable")
    def test_cli_smoke_has_real_packet_bytes_and_partial_label(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "smoke"
            command = [
                sys.executable,
                "-m",
                "benchmarks.trajectory.run",
                "--data-dir",
                str(root),
                "--output",
                str(target),
                "--split",
                "synthetic",
                "--methods",
                "raw,delta2",
                "--case-limit",
                "1",
                "--no-warmup",
                "--threads",
                "1",
                "--memory-mib",
                "1024",
                "--limit-address-space",
                "--cpu-seconds",
                "30",
                "--wall-seconds",
                "30",
            ]
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=40,
                cwd=Path(__file__).resolve().parents[1],
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads(target.with_suffix(".json").read_text())
            self.assertTrue(report["complete_requested_run"])
            self.assertFalse(report["full_frozen_split"])
            self.assertTrue(report["limited"])
            self.assertEqual(report["failed_measurements"], 0)
            self.assertEqual(len(report["rows"]), 2)
            for row in report["rows"]:
                self.assertTrue(row["passed"])
                self.assertTrue(row["times_exact"])
                self.assertTrue(row["mask_exact"])
                self.assertGreater(row["encoded_bytes"], row["header_bytes"])
                self.assertGreater(row["raw_bytes"], 0)
            self.assertTrue(target.with_suffix(".csv").exists())
            self.assertTrue(target.with_suffix(".jsonl").exists())


if __name__ == "__main__":
    unittest.main()
