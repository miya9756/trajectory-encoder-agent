"""Selection and complete-coverage contracts; no codecs or datasets required."""

from __future__ import annotations

import unittest

from benchmarks.trajectory_baselines import aggregate, select_profile


CALIBRATION_IDS = ("cal-a", "cal-b", "cal-c")
PROFILES = ("first", "second")


def calibration_rows(profile, sizes, *, method="mdz", statuses=None):
    statuses = statuses or ["pass"] * len(sizes)
    return [
        dict(
            method=method,
            profile=profile,
            sample_id=sample_id,
            split="calibration",
            status=status,
            complete_bytes=size,
        )
        for sample_id, size, status in zip(CALIBRATION_IDS, sizes, statuses)
    ]


def evaluation_rows(sample_ids, *, method="mdz", ratio=0.0005, size=20):
    return [
        dict(
            method=method,
            profile="first",
            sample_id=sample_id,
            split="evaluation",
            epsilon_ratio=ratio,
            status="pass",
            complete_bytes=size,
        )
        for sample_id in sample_ids
    ]


class TrajectoryBaselineRunnerContracts(unittest.TestCase):
    def test_pooled_complete_bytes_determine_selection_not_clip_wins(self):
        # First wins two individual clips, but loses in total archive bytes.
        rows = calibration_rows("first", [1, 1, 100]) + calibration_rows("second", [20, 20, 20])
        result = select_profile(rows, "mdz", CALIBRATION_IDS, PROFILES)
        self.assertEqual(result["status"], "selected")
        self.assertEqual(result["profile"], "second")
        self.assertEqual(result["calibration_complete_bytes"], 60)

    def test_ties_use_frozen_profile_order_not_row_order(self):
        rows = calibration_rows("second", [5, 7, 3]) + calibration_rows("first", [9, 4, 2])
        result = select_profile(list(reversed(rows)), "mdz", CALIBRATION_IDS, PROFILES)
        self.assertEqual(result["profile"], "first")
        self.assertEqual(result["calibration_complete_bytes"], 15)

    def test_distinct_known_ids_and_unique_profile_rows_are_required(self):
        complete = calibration_rows("first", [1, 2, 3])
        unexpected = [dict(row) for row in complete]
        unexpected[-1]["sample_id"] = "unknown-calibration"
        wrong_profile = [dict(row) for row in complete]
        wrong_profile[-1]["profile"] = "unfrozen-profile"
        for rows, ids, profiles in (
            (complete + [dict(complete[0])], CALIBRATION_IDS, PROFILES),
            (unexpected, CALIBRATION_IDS, PROFILES),
            (wrong_profile, CALIBRATION_IDS, PROFILES),
            (complete, ("cal-a", "cal-a", "cal-b"), PROFILES),
            (complete, (*CALIBRATION_IDS, "cal-a"), PROFILES),
            (complete, CALIBRATION_IDS, ("first", "first")),
        ):
            with self.subTest(ids=ids, profiles=profiles, rows=rows):
                with self.assertRaises(ValueError):
                    select_profile(rows, "mdz", ids, profiles)

    def test_one_missing_failed_or_budget_limited_clip_excludes_profile(self):
        for bad_first in (
            calibration_rows("first", [1, 1]),
            calibration_rows("first", [1, None, 1], statuses=["pass", "failed", "pass"]),
            calibration_rows("first", [1, None, 1], statuses=["pass", "budget_failure", "pass"]),
        ):
            with self.subTest(rows=bad_first):
                result = select_profile(
                    bad_first + calibration_rows("second", [10, 11, 12]),
                    "mdz",
                    CALIBRATION_IDS,
                    PROFILES,
                )
                self.assertEqual(result["profile"], "second")
                self.assertEqual(result["calibration_complete_bytes"], 33)

    def test_codec_selection_is_independent_and_evaluation_cannot_fill_calibration(self):
        rows = calibration_rows("first", [1, 1]) + calibration_rows(
            "first", [9, 8, 7], method="hrtc"
        )
        # A passing evaluation row with the missing ID must not complete MDZ.
        rows.append(
            dict(
                method="mdz",
                profile="first",
                sample_id="cal-c",
                split="evaluation",
                status="pass",
                complete_bytes=1,
            )
        )
        mdz = select_profile(rows, "mdz", CALIBRATION_IDS, PROFILES)
        hrtc = select_profile(rows, "hrtc", CALIBRATION_IDS, PROFILES)
        self.assertEqual(mdz["status"], "ineligible")
        self.assertIsNone(mdz["profile"])
        self.assertEqual(hrtc["status"], "selected")
        self.assertEqual(hrtc["profile"], "first")
        self.assertEqual(hrtc["calibration_complete_bytes"], 24)

    def test_only_positive_integer_complete_archive_claims_are_accepted(self):
        for status, size in (
            ("pass", None),
            ("pass", 0),
            ("pass", -1),
            ("pass", 1.5),
            ("pass", True),
            ("failed", 1),
            ("budget_failure", 1),
        ):
            with self.subTest(status=status, complete_bytes=size):
                rows = calibration_rows("first", [1, size, 1], statuses=["pass", status, "pass"])
                with self.assertRaises(ValueError):
                    select_profile(rows, "mdz", CALIBRATION_IDS, PROFILES)

    def test_aggregate_matches_method_ratio_and_evaluation_split(self):
        samples = [
            dict(id="eval-a", split="evaluation", raw_geometry_bytes=100),
            dict(id="eval-b", split="evaluation", raw_geometry_bytes=200),
            dict(id="cal-a", split="calibration", raw_geometry_bytes=999),
        ]
        rows = evaluation_rows(("eval-a", "eval-b"))
        rows += evaluation_rows(("eval-a", "eval-b"), method="hrtc", size=1)
        rows += evaluation_rows(("eval-a", "eval-b"), ratio=0.001, size=1)
        rows += [dict(rows[0], split="calibration", complete_bytes=1)]
        result = aggregate(rows, samples, "mdz", 0.0005)
        self.assertTrue(result["comparison_complete"])
        self.assertEqual(result["complete_bytes"], 40)
        self.assertEqual(result["raw_geometry_bytes"], 300)
        self.assertEqual(result["raw_to_complete_ratio"], 7.5)
        self.assertEqual(result["passing_clips"], 2)
        self.assertEqual(result["expected_clips"], 2)

    def test_aggregate_never_reports_partial_failed_duplicate_or_wrong_id_totals(self):
        samples = [
            dict(id=sample_id, split="evaluation", raw_geometry_bytes=100)
            for sample_id in ("eval-a", "eval-b")
        ]
        good = evaluation_rows(("eval-a", "eval-b"))
        for rows in (
            [],
            good[:1],
            [good[0], dict(good[1], status="failed", complete_bytes=None)],
            [good[0], dict(good[1], status="budget_failure", complete_bytes=None)],
            [good[0], dict(good[0])],
            good + [dict(good[0])],
            [good[0], dict(good[1], sample_id="unexpected-evaluation")],
        ):
            with self.subTest(rows=rows):
                result = aggregate(rows, samples, "mdz", 0.0005)
                self.assertFalse(result["comparison_complete"])
                self.assertIsNone(result["complete_bytes"])
                self.assertIsNone(result["raw_to_complete_ratio"])


if __name__ == "__main__":
    unittest.main()
