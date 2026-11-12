import unittest

from benchmarks.spatiotemporal.report import OLD, gains


class SpatiotemporalReportContracts(unittest.TestCase):
    def fixture(self):
        measurements = []
        for case in ('a', 'b'):
            for method in OLD + ('spatial-anchors',):
                if method == 'spatial-anchors':
                    size = 150
                else:
                    size = (
                        100 if (case, method) in (('a', 'delta'), ('b', 'field-predict')) else 1000
                    )
                measurements.append(
                    dict(
                        split='calibration',
                        dataset='test',
                        epsilon=0.1,
                        threads=1,
                        measurement_eligible=True,
                        run_eligible=True,
                        method=method,
                        case=case,
                        encoded_bytes=size,
                    )
                )
        summaries = [
            dict(
                eligible=True,
                split='calibration',
                dataset='test',
                epsilon=0.1,
                threads=1,
                units='meters',
                method='spatial-anchors',
                encoded_bytes_successful_only=300,
            )
        ]
        return summaries, measurements

    def test_strong_oracle_sums_best_old_packet_per_clip(self):
        summaries, measurements = self.fixture()
        result = gains(summaries, measurements)[0]
        self.assertEqual(result['old_five_oracle_bytes'], 200)
        self.assertEqual(result['best_fixed_old_bytes'], 1100)
        self.assertAlmostEqual(result['gain_over_old_five_oracle'], 2 / 3)
        self.assertAlmostEqual(result['fraction_saved_vs_oracle'], -0.5)
        self.assertEqual(result['old_oracle_selection_counts'], {'delta': 1, 'field-predict': 1})

    def test_missing_baseline_or_duplicate_profile_does_not_create_false_gain(self):
        summaries, measurements = self.fixture()
        missing = [r for r in measurements if r['method'] != 'pca']
        self.assertEqual(gains(summaries, missing), [])
        self.assertEqual(gains(summaries, measurements + [dict(measurements[0])]), [])


if __name__ == '__main__':
    unittest.main()
