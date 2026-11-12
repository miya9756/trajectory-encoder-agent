"""Exact control recovery and hostile-payload checks for storage transforms."""

import copy
import unittest

import numpy as np

from trajectory_codec import container
from trajectory_codec.native import grouped_sparse, temporal, temporal_layout as layout


def fixture(dtype=np.int32):
    # All four degrees, a second run after a gap, an invisible track, and a
    # singleton.  Only degree controls are added after each run's first point.
    valid = np.zeros((3, 12), bool)
    valid[0, :9] = True
    valid[0, 11] = True
    valid[2, 3:6] = True
    arrays = dict(
        ends=np.array([2, 4, 6, 8, 5], np.int32),
        degrees=np.array([0, 1, 2, 3, 1], np.uint8),
        controls=np.array(
            [
                [10, -20],
                [11, -25],
                [14, -24],
                [14, -24],
                [0, 12],
                [-2, -19],
                [15, -20],
                [99, -99],
                [-100, 100],
                [-102, 103],
            ],
            dtype,
        ),
        run_segments=np.array([0, 4, 4, 5], np.int64),
        run_controls=np.array([0, 7, 8, 10], np.int64),
        track_order=np.array([2, 0, 1], np.int64),
    )
    details = dict(
        v=1,
        format="polynomial-runs",
        shape=[3, 12, 2],
        q=0.02,
        origin=[0.0, 3.0],
        method="greedy-mixed",
        order_stats={"kind": "test", "unchanged": True},
    )
    return arrays, details, valid


class TemporalLayoutContracts(unittest.TestCase):
    def assert_arrays_exact(self, expected, actual):
        self.assertEqual(set(expected), set(actual))
        for name in expected:
            self.assertEqual(expected[name].dtype, actual[name].dtype, name)
            self.assertEqual(expected[name].shape, actual[name].shape, name)
            self.assertEqual(expected[name].tobytes(), actual[name].tobytes(), name)

    def assert_variants(self, arrays, details, valid):
        before = copy.deepcopy(arrays)
        original_details = copy.deepcopy(details)
        variants = list(layout.layout_candidates(arrays, details, valid))
        names = ["absolute", "absolute-shuffle", "delta", "delta-shuffle"]
        if details.get("track_ordered") is True:
            names += ["spatial-delta", "spatial-delta-shuffle"]
        self.assertEqual([v[0] for v in variants], names)
        self.assertIs(variants[0][1], arrays)
        self.assertIs(variants[0][2], details)
        for name, a, d in variants:
            with self.subTest(layout=name):
                # Cross the actual numerical container boundary, not just an
                # in-memory transform/inverse pair with shared array objects.
                packet = container.pack(a, d)
                aa, dd = container.unpack(packet)
                restored_a, restored_d = layout.restore(aa, dd, valid)
                self.assert_arrays_exact(arrays, restored_a)
                self.assertEqual(details, restored_d)
        self.assert_arrays_exact(before, arrays)
        self.assertEqual(original_details, details)
        return variants

    def test_all_degrees_run_resets_and_extra_fields(self):
        for dtype in (np.int32, np.int64):
            with self.subTest(dtype=dtype):
                a, d, v = fixture(dtype)
                variants = self.assert_variants(a, d, v)
                delta = variants[2][1]
                self.assertEqual(delta["ends"].tolist(), [2, 2, 2, 2, 2])
                self.assertEqual(delta["controls"][7:].tolist(), [[99, -99], [-100, 100], [-2, 3]])
                original = temporal.decode(a, d, np.arange(12, dtype=float), v)
                for _, aa, dd in variants:
                    aa, dd = layout.restore(aa, dd, v)
                    np.testing.assert_array_equal(
                        temporal.decode(aa, dd, np.arange(12, dtype=float), v), original
                    )

    def test_actual_source_dtypes_irregular_time_and_gaps(self):
        times = np.array([0.0, 0.01, 0.03, 0.1, 0.5, 1.0, 1.1, 3.0, 5.0])
        u = times / times[-1]
        source = np.stack([np.column_stack((u + i, u**3 - i)) for i in range(3)])
        valid = np.ones(source.shape[:2], bool)
        valid[0] = False
        valid[1, 3:6] = False
        valid[2] = False
        valid[2, 4] = True
        for dtype in (np.float32, np.float64):
            x = source.astype(dtype)
            x[~valid] = np.nan
            a, d = temporal.encode(x, times, valid, 0.005, method="greedy-mixed", threads=1)
            self.assert_variants(a, d, valid)

    def test_empty_all_invalid_and_singleton_runs(self):
        for shape in ((0, 12, 3), (2, 0, 2), (3, 7, 2)):
            x = np.full(shape, np.nan, np.float32)
            valid = np.zeros(shape[:2], bool)
            a, d = temporal.encode(x, np.arange(shape[1], dtype=float), valid, 0.01, threads=1)
            self.assert_variants(a, d, valid)
        a = dict(
            ends=np.empty(0, np.int32),
            degrees=np.empty(0, np.uint8),
            controls=np.array([[4, -8], [5, -9]], np.int64),
            run_segments=np.zeros(3, np.int64),
            run_controls=np.arange(3, dtype=np.int64),
        )
        d = dict(v=1, shape=[1, 3, 2], format="polynomial-runs", q=0.1, origin=[0.0, 0.0])
        self.assert_variants(a, d, np.array([[True, False, True]]))

    def test_raw_fallback_passes_unchanged_both_source_dtypes(self):
        v = np.array([[True, False, True]])
        d = dict(v=1, shape=[1, 3, 2], format="raw-fallback", reason="test")
        for dtype in (np.float32, np.float64):
            a = dict(raw_coordinates=np.array([[0.0, 1.0], [2.0, 3.0]], dtype))
            candidates = list(layout.layout_candidates(a, d, v))
            self.assertEqual(len(candidates), 1)
            aa, dd = layout.restore(a, d, v)
            self.assertIs(aa, a)
            self.assertIs(dd, d)
        with self.assertRaises(ValueError):
            layout.restore(a, dict(d, storage_layout={}), v)
        with self.assertRaises(ValueError):
            layout.restore(dict(raw_coordinates=np.array([[0.0, np.inf], [2.0, 3.0]])), d, v)

    def test_noncontiguous_controls_roundtrip(self):
        a, d, v = fixture()
        buffer = np.repeat(a["controls"], 2, axis=0)
        a["controls"] = buffer[::2]
        self.assertFalse(a["controls"].flags.c_contiguous)
        self.assert_variants(a, d, v)

    def test_grouped_spatial_run_seeds_use_previous_first_not_previous_last(self):
        for dtype in (np.int32, np.int64):
            a, d, v = fixture(dtype)
            d['track_ordered'] = True
            d['grouping'] = {'ordering': {'mode': 'plas', 'unchanged': True}}
            variants = self.assert_variants(a, d, v)
            temporal_delta = variants[2][1]['controls']
            spatial_delta = variants[4][1]['controls']
            seeds = a['run_controls'][:-1]
            np.testing.assert_array_equal(spatial_delta[seeds], [[10, -20], [89, -79], [-199, 199]])
            nonseeds = np.ones(len(a['controls']), bool)
            nonseeds[seeds] = False
            np.testing.assert_array_equal(spatial_delta[nonseeds], temporal_delta[nonseeds])
            with self.assertRaises(ValueError):
                layout.restore(variants[4][1], dict(variants[4][2], track_ordered=False), v)

    def test_actual_grouped_motion_and_plas_packets_recover_original_ids(self):
        times = np.array([0.0, 0.03, 0.1, 0.12, 0.5, 1.0, 2.0, 3.0, 4.0])
        u = times / times[-1]
        x = np.stack(
            [np.column_stack((u + i * 0.3, u**2 - i * 0.2)) for i in (5, 0, 4, 1, 3, 2)]
        ).astype(np.float32)
        valid = np.ones(x.shape[:2], bool)
        valid[1, 2:5] = False
        valid[3] = False
        valid[4] = False
        valid[4, 4] = True
        x[~valid] = np.nan
        for mode in ('motion', 'plas'):
            a, d = grouped_sparse.encode(
                x, times, valid, 0.02, ordering_mode=mode, plas_passes=1, threads=1
            )
            sorted_valid = valid[a['track_order']]
            variants = self.assert_variants(a, d, sorted_valid)
            expected = grouped_sparse.decode(a, d, times, valid, threads=1)
            for _, aa, dd in variants:
                restored, details = layout.restore(aa, dd, sorted_valid)
                decoded = grouped_sparse.decode(restored, details, times, valid, threads=1)
                np.testing.assert_array_equal(decoded, expected)

    def test_spatial_seed_subtraction_overflow_omits_only_spatial_variants(self):
        a, d, v = fixture(np.int64)
        d['track_ordered'] = True
        a['controls'][:] = 0
        a['controls'][7] = np.iinfo(np.int64).min
        a['controls'][8:] = np.iinfo(np.int64).max
        before = copy.deepcopy(a)
        variants = list(layout.layout_candidates(a, d, v))
        self.assertEqual(
            [item[0] for item in variants],
            ['absolute', 'absolute-shuffle', 'delta', 'delta-shuffle'],
        )
        for _, aa, dd in variants:
            restored, _ = layout.restore(aa, dd, v)
            self.assert_arrays_exact(a, restored)
        self.assert_arrays_exact(before, a)

    def test_spatial_seed_prefix_overflow_is_rejected_before_run_integration(self):
        a, d, v = fixture(np.int64)
        d['track_ordered'] = True
        _, aa, dd = list(layout.layout_candidates(a, d, v))[4]
        aa = copy.deepcopy(aa)
        aa['controls'] = aa['controls'].astype(np.int64)
        dd = copy.deepcopy(dd)
        dd['storage_layout']['stored_dtype'] = '<i8'
        for first, increment in ((np.iinfo(np.int64).max, 1), (np.iinfo(np.int64).min, -1)):
            aa['controls'][0, 0] = first
            aa['controls'][7, 0] = increment
            with self.assertRaisesRegex(ValueError, 'overflows int64'):
                layout.restore(aa, dd, v)
        for _, aa, dd in layout.layout_candidates(a, d, v):
            with self.assertRaises(ValueError):
                layout.restore(aa, dd, v, max_work_bytes=1000)

    def test_int64_difference_overflow_omits_delta_only(self):
        a, d, v = fixture(np.int64)
        a["controls"][0, 0] = np.iinfo(np.int64).min
        a["controls"][1, 0] = np.iinfo(np.int64).max
        variants = list(layout.layout_candidates(a, d, v))
        self.assertEqual([x[0] for x in variants], ["absolute", "absolute-shuffle"])
        for _, aa, dd in variants:
            restored, _ = layout.restore(aa, dd, v)
            self.assert_arrays_exact(a, restored)

    def test_wide_differences_and_wide_absolute_controls_remain_exact(self):
        a, d, v = fixture(np.int32)
        a["controls"][0, 0] = np.iinfo(np.int32).min
        a["controls"][1, 0] = np.iinfo(np.int32).max
        variants = self.assert_variants(a, d, v)
        self.assertEqual(variants[2][1]["controls"].dtype, np.dtype("int64"))
        self.assertEqual(int(variants[2][1]["controls"][1, 0]), (1 << 32) - 1)
        a, d, v = fixture(np.int64)
        a["controls"] += 1 << 55
        self.assert_variants(a, d, v)

    def test_extremes_in_separate_runs_do_not_disable_delta(self):
        a = dict(
            ends=np.empty(0, np.int32),
            degrees=np.empty(0, np.uint8),
            controls=np.array([[np.iinfo(np.int64).min, 0], [np.iinfo(np.int64).max, 0]], np.int64),
            run_segments=np.zeros(3, np.int64),
            run_controls=np.arange(3, dtype=np.int64),
        )
        d = dict(v=1, shape=[1, 3, 2], format="polynomial-runs", q=0.1, origin=[0.0, 0.0])
        self.assert_variants(a, d, np.array([[True, False, True]]))

    def test_native_validation_rejects_malformed_partition_before_transform(self):
        a, d, v = fixture()
        corruptions = []

        def alter(key, value):
            b = copy.deepcopy(a)
            b[key] = value
            corruptions.append((b, d, v))

        alter("ends", np.array([2, 4, 6, 9, 5], np.int32))
        alter("ends", a["ends"].astype(np.int64))
        alter("degrees", np.array([0, 1, 2, 4, 1], np.uint8))
        alter("controls", a["controls"][:, :1])
        alter("controls", a["controls"].astype(np.float64))
        alter("run_segments", np.array([0, 5, 4, 5], np.int64))
        alter("run_controls", np.array([0, np.iinfo(np.int64).max, -1, 10], np.int64))
        alter("run_controls", np.array([0, 6, 8, 10], np.int64))
        alter("run_controls", np.array([0, 7, 10], np.int64))
        corruptions += [
            (a, dict(d, q=0), v),
            (a, dict(d, q=1 << 2000), v),
            (a, dict(d, origin=[0.0, np.inf]), v),
            (a, dict(d, shape=[3, 11, 2]), v),
            (a, dict(d, v=True), v),
            (a, d, v.astype(np.uint8)),
        ]
        for aa, dd, vv in corruptions:
            with self.subTest(details=dd):
                with self.assertRaises(ValueError):
                    list(layout.layout_candidates(aa, dd, vv))
                with self.assertRaises(ValueError):
                    layout.restore(aa, dd, vv)

    def test_layout_metadata_and_shuffled_sizes_are_checked(self):
        a, d, v = fixture()
        _, a, d = list(layout.layout_candidates(a, d, v))[3]
        for key, value in (
            ("v", 2),
            ("v", True),
            ("name", "unknown"),
            ("controls_dtype", "float64"),
            ("stored_dtype", "|u1"),
            ("controls_shape", [10, 3]),
            ("controls_shape", [1 << 60, 2]),
            ("controls_shape", [10, True]),
        ):
            b = copy.deepcopy(d)
            b["storage_layout"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                layout.restore(a, b, v)
        for controls in (a["controls"][:, :-1], a["controls"].astype(np.int32), a["controls"].T):
            with self.assertRaises(ValueError):
                layout.restore(dict(a, controls=controls), d, v)
        b = copy.deepcopy(d)
        b["storage_layout"]["unexpected"] = 1
        with self.assertRaises(ValueError):
            layout.restore(a, b, v)

    def test_delta_inverse_checks_cumulative_overflow_and_original_width(self):
        a, d, v = fixture(np.int64)
        _, a, d = list(layout.layout_candidates(a, d, v))[2]
        b = copy.deepcopy(a)
        b["controls"] = b["controls"].astype(np.int64)
        dd = copy.deepcopy(d)
        dd["storage_layout"]["stored_dtype"] = "<i8"
        b["controls"][0, 0] = np.iinfo(np.int64).max
        b["controls"][1, 0] = 1
        with self.assertRaisesRegex(ValueError, "overflows int64"):
            layout.restore(b, dd, v)
        b["controls"][0, 0] = np.iinfo(np.int64).min
        b["controls"][1, 0] = -1
        with self.assertRaisesRegex(ValueError, "overflows int64"):
            layout.restore(b, dd, v)
        b["controls"][0, 0] = np.iinfo(np.int32).max
        b["controls"][1, 0] = 1
        dd["storage_layout"]["controls_dtype"] = "<i4"
        with self.assertRaisesRegex(ValueError, "original dtype"):
            layout.restore(b, dd, v)
        for bad in (0, -1, np.iinfo(np.int32).max):
            bb = copy.deepcopy(a)
            bb["ends"][0] = bad
            with self.assertRaises(ValueError):
                layout.restore(bb, d, v)

    def test_allocation_limit_precedes_inverse_shuffle(self):
        a, d, v = fixture()
        for budget in (0, -1, True, 1000):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                list(layout.layout_candidates(a, d, v, max_work_bytes=budget))
        for _, aa, dd in layout.layout_candidates(a, d, v):
            with self.assertRaises(ValueError):
                layout.restore(aa, dd, v, max_work_bytes=1000)


if __name__ == "__main__":
    unittest.main()
