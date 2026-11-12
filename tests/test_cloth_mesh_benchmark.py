"""Protocol separation, budget rejection and exact full-field witnesses."""

import copy
import unittest

from benchmarks.cloth_mesh import calibration_exclusions, summarize, validate_manifest


def manifest():
    return dict(
        status="complete",
        samples=[
            dict(
                id=f"clip{i}",
                split="calibration" if i < 3 else "evaluation",
                source_npz_sha256=f"{i:064x}",
                all_vertices_and_frames_retained=True,
            )
            for i in range(9)
        ],
    )


class ClothBenchmarkProtocol(unittest.TestCase):
    def test_calibration_and_evaluation_cannot_share_raw_source_identity(self):
        m = manifest()
        self.assertEqual(validate_manifest(m), {"calibration": 3, "evaluation": 6})
        m["samples"][5]["source_npz_sha256"] = m["samples"][0]["source_npz_sha256"]
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_manifest(m)

    def test_duplicate_ids_partial_coverage_or_split_drift_rejected(self):
        for alter in (
            lambda m: m["samples"][5].update(id="clip0"),
            lambda m: m["samples"][5].update(all_vertices_and_frames_retained=False),
            lambda m: m["samples"][5].update(split="calibration"),
        ):
            m = manifest()
            alter(m)
            with self.assertRaises(ValueError):
                validate_manifest(m)

    def test_budget_failure_on_any_calibration_clip_excludes_policy(self):
        sources = {"codec": "versionA"}
        r = dict(
            split="calibration",
            status="complete",
            source_sha256_start=sources,
            source_sha256_end=sources,
            rows=[
                dict(trial_id="a", label="slow", status="pass"),
                dict(trial_id="b", label="slow", status="budget_failure"),
                dict(trial_id="c", label="ordinary-fail", status="error"),
            ],
        )
        excluded = calibration_exclusions(r, sources)
        self.assertEqual(set(excluded), {"slow"})
        self.assertEqual(excluded["slow"]["trials"], ["b"])
        r["source_sha256_end"] = {"codec": "versionB"}
        with self.assertRaisesRegex(ValueError, "identity"):
            calibration_exclusions(r, sources)

    def test_partial_failed_bytes_never_win_or_become_successful_aggregate(self):
        p = dict(
            samples=[dict(id="clip", initial_bbox_diagonal=2.0, raw_geometry_bytes=1000)],
            epsilon_ratios=[0.001],
            candidates=[dict(label="first"), dict(label="second"), dict(label="failed")],
        )
        rows = [
            dict(
                trial_id="a",
                sample_id="clip",
                epsilon_ratio=0.001,
                label="first",
                status="pass",
                complete_bytes=100,
            ),
            dict(
                trial_id="b",
                sample_id="clip",
                epsilon_ratio=0.001,
                label="second",
                status="pass",
                complete_bytes=100,
            ),
            dict(
                trial_id="c",
                sample_id="clip",
                epsilon_ratio=0.001,
                label="failed",
                status="budget_failure",
                complete_bytes=1,
            ),
        ]
        selected, aggregates = summarize(p, rows)
        self.assertEqual(selected[0]["selected_label"], "first")
        self.assertEqual(selected[0]["complete_bytes"], 100)
        failed = next(r for r in aggregates if r["label"] == "failed")
        self.assertFalse(failed["all_clips_passed"])
        self.assertIsNone(failed["complete_bytes"])
        self.assertIsNone(failed["raw_to_complete_ratio"])

    def test_missing_clip_does_not_produce_pooled_compression_gain(self):
        p = dict(
            samples=[
                dict(id="a", initial_bbox_diagonal=1.0, raw_geometry_bytes=1000),
                dict(id="b", initial_bbox_diagonal=1.0, raw_geometry_bytes=1000),
            ],
            epsilon_ratios=[0.001],
            candidates=[dict(label="one")],
        )
        rows = [
            dict(
                trial_id="a",
                sample_id="a",
                epsilon_ratio=0.001,
                label="one",
                status="pass",
                complete_bytes=100,
            )
        ]
        selected, aggregates = summarize(p, rows)
        self.assertEqual(selected[1]["selected_label"], None)
        self.assertTrue(all(r["complete_bytes"] is None for r in aggregates))


if __name__ == "__main__":
    unittest.main()
