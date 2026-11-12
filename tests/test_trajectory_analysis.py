import copy
import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.trajectory.analyze import inspect_runs, parallel_pairs, summarize
from benchmarks.trajectory.render_report import SCALE_METHODS, _repeat_section


def row(case="a", dataset="adt", threads=1, size=100, raw=1000):
    return dict(
        case=case,
        dataset=dataset,
        split="calibration",
        units="meters",
        epsilon=0.01,
        method="example",
        threads=threads,
        run="example-run",
        run_eligible=True,
        measurement_eligible=True,
        status="passed",
        passed=True,
        mask_exact=True,
        times_exact=True,
        options_fingerprint="options",
        method_options={},
        source_fingerprint="code",
        manifest_sha256="manifest",
        source_sha256="source-" + case,
        encoded_sha256="packet-" + case,
        tracks=2,
        frames=10,
        dimensions=3,
        visible_samples=20,
        raw_bytes=raw,
        encoded_bytes=size,
        header_bytes=10,
        max_error=0.009,
        rms_error=0.005,
        encode_seconds=1 / threads,
        decode_seconds=0.5 / threads,
        audit_seconds=0.1,
        measurement_cpu_seconds=2,
        process_peak_rss_bytes=100,
    )


class AnalysisContracts(unittest.TestCase):
    def test_ratio_is_sum_of_bytes_not_mean_of_ratios(self):
        rows = [
            row("a", dataset="kubric", size=100),
            row("b", dataset="kubric", size=10000),
            row("c", dataset="kubric", size=100),
        ]
        issues = []
        result = summarize(rows, issues)[0]
        self.assertAlmostEqual(result["ratio_successful_only"], 3000 / 10200)
        self.assertTrue(result["eligible"])
        self.assertFalse(issues)

    def test_failure_and_duplicate_are_ineligible_and_retained(self):
        rows = [row("a", dataset="kubric"), row("b", dataset="kubric"), row("c", dataset="kubric")]
        rows[1]["measurement_eligible"] = False
        result = summarize(rows, [])[0]
        self.assertEqual(result["failed_cases"], 1)
        self.assertFalse(result["eligible"])
        rows[1]["measurement_eligible"] = True
        rows[1]["case"] = "a"
        issues = []
        result = summarize(rows, issues)[0]
        self.assertFalse(result["eligible"])
        self.assertTrue(any(x["kind"] == "duplicate-measurements" for x in issues))

    def test_parallel_requires_exact_packet_sha_and_equal_work(self):
        one = row(threads=1)
        eight = row(threads=8)
        rows = [one, eight]
        issues = []
        summaries = summarize(rows, issues)
        result = parallel_pairs(summaries, rows, issues)[0]
        self.assertTrue(result["same_work_verified"])
        self.assertEqual(result["encode_speedup_8_over_1"], 8)
        eight["encoded_sha256"] = "different-but-same-size"
        issues = []
        result = parallel_pairs(summaries, rows, issues)[0]
        self.assertFalse(result["same_work_verified"])
        self.assertIsNone(result["encode_speedup_8_over_1"])
        self.assertEqual(issues[-1]["kind"], "parallel-work-mismatch")

    def test_methods_with_different_sources_or_raw_sizes_cannot_be_ranked(self):
        first = row()
        second = row()
        second["method"] = "other"
        second["raw_bytes"] += 1
        issues = []
        summaries = summarize([first, second], issues)
        self.assertTrue(all(not x["eligible"] for x in summaries))
        self.assertTrue(any(x["kind"] == "unequal-work" for x in issues))

    def test_missing_fingerprint_and_partial_flags_are_detected(self):
        report = dict(
            split="calibration",
            complete_requested_run=True,
            full_frozen_split=False,
            limited=True,
            case_limit=1,
            resource_controls=dict(threads=1, blas_threads=1),
            rows=[row()],
            source_hashes_start={},
            source_hashes_end={},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial.json"
            path.write_text(json.dumps(report))
            runs, rows, issues = inspect_runs([("partial", path)])
        self.assertFalse(runs[0]["eligible"])
        self.assertEqual(len(rows), 1)
        self.assertGreaterEqual(len(issues), 3)
        self.assertTrue(any("missing source hashes" in x.get("message", "") for x in issues))

    def test_different_code_versions_are_not_combined_into_one_score(self):
        rows = [row("a", dataset="kubric"), row("b", dataset="kubric"), row("c", dataset="kubric")]
        rows[-1]["source_fingerprint"] = "other-code"
        issues = []
        result = summarize(rows, issues)[0]
        self.assertFalse(result["eligible"])
        self.assertTrue(any(x["kind"] == "mixed-code" for x in issues))


class RepeatedReportContracts(unittest.TestCase):
    def _report(self):
        rows = []
        for dataset, count in (("kubric", 6), ("adt", 2), ("pstudio", 2), ("drivetrack", 2)):
            units = "pixels" if dataset == "kubric" else "meters"
            tolerances = (0.1, 0.5, 1.0) if dataset == "kubric" else (0.001, 0.01, 0.05)
            for clip in range(count):
                for epsilon in tolerances:
                    for method in SCALE_METHODS:
                        rows.append(
                            dict(
                                case=f"{dataset}-{clip}",
                                dataset=dataset,
                                units=units,
                                epsilon=epsilon,
                                method=method,
                                threads=8,
                                repeats=3,
                                status="passed",
                                passed=True,
                                repeat_sizes_equal=True,
                                mask_exact=True,
                                times_exact=True,
                                encode_seconds=2.0,
                                decode_seconds=0.2,
                                encode_seconds_repeats=[2.0, 1.0, 3.0],
                                decode_seconds_repeats=[0.2, 0.1, 0.3],
                            )
                        )
        return dict(
            rows=rows,
            complete_requested_run=True,
            failed_measurements=0,
            code_changed_during_run=False,
            source_hashes_start={"source": "hash"},
            source_hashes_end={"source": "hash"},
            full_frozen_split=True,
            limited=False,
            split="heldout",
        )

    def test_full_split_uses_sum_of_per_clip_medians_and_twenty_rows(self):
        result = _repeat_section(self._report())
        self.assertIn("180 case", result)
        self.assertIn("sum of per-clip medians", result)
        self.assertEqual(result.count("<code>"), 20)
        self.assertIn("12.000", result)

    def test_incomplete_changed_or_bad_median_is_rejected(self):
        report = self._report()
        report["rows"].pop()
        with self.assertRaisesRegex(ValueError, "Expected 12 held-out"):
            _repeat_section(report)
        report = self._report()
        report["code_changed_during_run"] = True
        with self.assertRaisesRegex(ValueError, "source code"):
            _repeat_section(report)
        report = self._report()
        report["rows"][0]["encode_seconds"] = 99
        with self.assertRaisesRegex(ValueError, "median differs"):
            _repeat_section(report)

    def test_one_declared_clip_remains_supported_and_labeled(self):
        report = self._report()
        report["rows"] = [report["rows"][0]]
        report.update(full_frozen_split=False, limited=True)
        result = _repeat_section(report)
        self.assertIn("one declared clip", result)
        self.assertIn("not full-dataset totals", result)


if __name__ == "__main__":
    unittest.main()
