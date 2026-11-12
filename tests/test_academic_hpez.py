"""Finite calibration selection contracts; no author codec or dataset required."""

from __future__ import annotations

import unittest

from benchmarks.academic_hpez import LAYOUTS, select_layout


def rows(layout, sizes, statuses=None):
    statuses = statuses or ["pass"] * len(sizes)
    return [
        dict(
            layout=layout,
            sample_id=f"cal-{i}",
            split="calibration",
            status=status,
            complete_bytes=size,
        )
        for i, (size, status) in enumerate(zip(sizes, statuses))
    ]


class AcademicHpezLayoutContracts(unittest.TestCase):
    def test_selects_pooled_complete_bytes_not_number_of_clip_wins(self):
        # NT wins two clips individually; its third archive makes its total worse.
        evidence = (
            rows("planes-nt", [1, 1, 30])
            + rows("planes-tn", [8, 8, 8])
            + rows("joint-dnt", [7, 9, 9])
        )
        result = select_layout(evidence)
        self.assertEqual(result["layout"], "planes-tn")
        self.assertEqual(result["calibration_complete_bytes"], 24)
        self.assertIn("complete", result["rule"])

    def test_exact_total_ties_use_frozen_layout_order_not_row_order(self):
        evidence = []
        for layout in reversed(LAYOUTS):
            evidence += rows(layout, [9, 4, 2])
        result = select_layout(evidence)
        self.assertEqual(result["layout"], LAYOUTS[0])
        self.assertEqual(result["calibration_complete_bytes"], 15)

    def test_one_failed_or_budget_exhausted_clip_excludes_entire_layout(self):
        for failure in ("failed", "budget_failure"):
            with self.subTest(failure=failure):
                evidence = (
                    rows("planes-nt", [1, None, 1], ["pass", failure, "pass"])
                    + rows("planes-tn", [10, 10, 10])
                    + rows("joint-dnt", [11, 11, 11])
                )
                result = select_layout(evidence)
                self.assertEqual(result["layout"], "planes-tn")
                self.assertEqual(result["calibration_complete_bytes"], 30)

    def test_missing_third_clip_cannot_win_with_a_smaller_partial_total(self):
        evidence = (
            rows("planes-nt", [1, 1])
            + rows("planes-tn", [10, 11, 12])
            + rows("joint-dnt", [11, 12, 13])
        )
        result = select_layout(evidence)
        self.assertEqual(result["layout"], "planes-tn")
        self.assertEqual(result["calibration_complete_bytes"], 33)

    def test_no_complete_passing_layout_is_an_explicit_failure(self):
        evidence = (
            rows("planes-nt", [1, 1])
            + rows("planes-tn", [1, None, 1], ["pass", "failed", "pass"])
            + rows("joint-dnt", [1])
        )
        with self.assertRaisesRegex(ValueError, "all three calibration"):
            select_layout(evidence)
        with self.assertRaisesRegex(ValueError, "all three calibration"):
            select_layout([])


if __name__ == "__main__":
    unittest.main()
