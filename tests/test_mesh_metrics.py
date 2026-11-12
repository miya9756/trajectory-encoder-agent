"""Independent geometry cases for the bounded fixed-connectivity mesh audit."""

import json
import unittest
from unittest import mock

import numpy as np

from trajectory_codec.mesh.mesh_metrics import compare_mesh


def triangle(frames=3, dtype=np.float64):
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=dtype)
    return np.repeat(p[:, None, :], frames, axis=1), np.array([[0, 1, 2]], np.int32)


class MeshMetricContracts(unittest.TestCase):
    def test_identity_and_translation_have_zero_normal_change(self):
        x, faces = triangle(dtype=np.float32)
        out = compare_mesh(x, x.copy(), faces, times=np.array([0.0, 0.1, 0.7]))
        self.assertEqual(out["max_error"], 0)
        self.assertEqual(out["normal_max_degrees"], 0)
        self.assertEqual(out["normal_samples"], 3)
        y = x + np.array([3.0, 4.0, 0.0], dtype=x.dtype)
        out = compare_mesh(x, y, faces)
        self.assertEqual(out["max_error"], 5)
        self.assertEqual(out["rms_error"], 5)
        self.assertEqual(out["triangle_barycenter_max_error"], 5)
        self.assertEqual(out["normal_p95_degrees"], 0)
        self.assertFalse(out["self_intersections_certified"])

    def test_quarter_turn_has_independently_known_normal_angle(self):
        x, faces = triangle(frames=2)
        # Rotate the XY plane by90degrees about X: +Z normal becomes -Y.
        r = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
        y = np.einsum("ij,ntj->nti", r, x)
        out = compare_mesh(x, y, faces)
        self.assertAlmostEqual(out["normal_mean_area_weighted_degrees"], 90)
        self.assertAlmostEqual(out["normal_p95_degrees"], 90)
        self.assertAlmostEqual(out["normal_max_degrees"], 90)
        self.assertEqual(out["normal_flip_count"], 0)
        self.assertAlmostEqual(out["max_error"], 2**0.5)

    def test_inverted_triangle_counts_normal_flips(self):
        x, faces = triangle(frames=4)
        y = x.copy()
        y[[1, 2]] = y[[2, 1]]
        out = compare_mesh(x, y, faces)
        self.assertEqual(out["normal_flip_count"], 4)
        self.assertEqual(out["normal_flip_fraction"], 1)
        self.assertEqual(out["normal_max_degrees"], 180)
        # Its barycenter is unchanged despite large vertex/correspondence error.
        self.assertEqual(out["triangle_barycenter_max_error"], 0)
        self.assertGreater(out["max_error"], 1)

    def test_collinear_faces_are_counted_and_normals_are_undefined(self):
        x, faces = triangle(frames=2)
        y = x.copy()
        y[2] = y[1] * 2
        out = compare_mesh(x, y, faces)
        self.assertEqual(out["source_degenerate_faces"], 0)
        self.assertEqual(out["decoded_degenerate_faces"], 1)
        self.assertEqual(out["decoded_degenerate_face_samples"], 2)
        self.assertEqual(out["normal_skipped_face_samples"], 2)
        self.assertFalse(out["normal_metrics_defined"])
        self.assertEqual(out["normal_mean_area_weighted_degrees"], 0)
        json.dumps(out, allow_nan=False)
        out = compare_mesh(y, y, faces)
        self.assertEqual(out["source_degenerate_face_samples"], 2)
        self.assertEqual(out["decoded_degenerate_face_samples"], 2)

    def test_repeated_vertex_indices_are_degenerate_not_missing_identities(self):
        x, _ = triangle(frames=1)
        out = compare_mesh(x, x, np.array([[0, 0, 1]], np.int64))
        self.assertEqual(out["source_degenerate_faces"], 1)
        self.assertEqual(out["normal_samples"], 0)

    def test_area_weighted_mean_differs_from_unweighted_percentile(self):
        # Two separate faces, areas .5 and2, with respective normal changes0/90.
        a = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 0, 0], [5, 0, 0], [3, 2, 0]], float)[
            :, None
        ]
        b = a.copy()
        b[5, 0] = [3, 0, 2]
        faces = np.array([[0, 1, 2], [3, 4, 5]], np.int32)
        out = compare_mesh(a, b, faces)
        self.assertAlmostEqual(out["normal_mean_area_weighted_degrees"], 72)
        self.assertAlmostEqual(out["normal_p95_degrees"], 85.5)
        self.assertEqual(out["normal_max_degrees"], 90)

    def test_frame_chunks_do_not_change_pooled_metrics(self):
        x, faces = triangle(frames=17)
        theta = np.linspace(0, np.pi, 17)
        y = x.copy()
        y[2, :, 1] = np.cos(theta)
        y[2, :, 2] = np.sin(theta)
        small = compare_mesh(x, y, faces, frame_batch=1)
        large = compare_mesh(x, y, faces, frame_batch=16)
        for key in (
            "max_error",
            "rms_error",
            "triangle_barycenter_max_error",
            "normal_mean_area_weighted_degrees",
            "normal_p95_degrees",
            "normal_max_degrees",
        ):
            self.assertAlmostEqual(small[key], large[key], places=12)
        for key in ("normal_samples", "normal_flip_count", "source_degenerate_face_samples"):
            self.assertEqual(small[key], large[key])

    def test_noncontiguous_and_mixed_float_inputs_are_audited_without_silent_cast(self):
        x, faces = triangle(frames=6, dtype=np.float32)
        x = x[:, ::2]
        self.assertFalse(x.flags.c_contiguous)
        y = x.astype(np.float64) + 1e-10
        out = compare_mesh(x, y, faces)
        self.assertGreater(out["max_error"], 0)
        self.assertAlmostEqual(out["max_error"], 3**0.5 * 1e-10, delta=1e-16)
        self.assertEqual(out["reference_dtype"], x.dtype.str)
        self.assertEqual(out["decoded_dtype"], y.dtype.str)

    def test_invalid_shape_dtype_faces_and_time_rejected(self):
        x, faces = triangle()
        cases = [
            (x.tolist(), x, faces, {}),
            (x.astype(np.int32), x, faces, {}),
            (x.astype(np.float16), x, faces, {}),
            (x, x[:2], faces, {}),
            (x, x, faces.astype(float), {}),
            (x, x, np.empty((0, 3), int), {}),
            (x, x, np.array([[0, 1, 3]]), {}),
            (x, x, np.array([[0, -1, 2]]), {}),
            (x, x, np.array([[0, 1, 2**63]], dtype=np.uint64), {}),
            (x, x, faces, {"times": [0, 0, 1]}),
            (x, x, faces, {"times": [0, 1]}),
            (x, x, faces, {"times": [0, np.nan, 2]}),
            (x, x, faces, {"frame_batch": True}),
            (x, x, faces, {"frame_batch": 257}),
            (x, x, faces, {"max_work_bytes": 3.5}),
        ]
        for a, b, f, kw in cases:
            with self.subTest(kw=kw, a=np.shape(a), f=f):
                with self.assertRaises(ValueError):
                    compare_mesh(a, b, f, **kw)

    def test_nonfinite_and_unrepresentable_float64_geometry_rejected(self):
        x, faces = triangle()
        for value in (np.nan, np.inf):
            y = x.copy()
            y[1, 1, 0] = value
            with self.assertRaises(ValueError):
                compare_mesh(x, y, faces)
            with self.assertRaises(ValueError):
                compare_mesh(y, x, faces)
        huge = x * 1e200
        with self.assertRaises(ValueError):
            compare_mesh(huge, huge, faces)

    def test_workspace_guard_runs_before_quantile_allocation(self):
        # Broadcast views are cheap but advertise a clip that cannot fit.
        x = np.broadcast_to(np.array([0.0, 0.0, 0.0]), (1000, 240, 3))
        faces = np.broadcast_to(np.array([0, 1, 2]), (200_000, 3))
        with mock.patch(
            "trajectory_codec.mesh.mesh_metrics.np.empty",
            side_effect=AssertionError("allocation before guard"),
        ):
            with self.assertRaises(MemoryError):
                compare_mesh(x, x, faces, max_work_bytes=2 << 20)

    def test_smaller_chunks_respect_workspace_without_changing_metrics(self):
        x, faces = triangle(frames=32)
        # Repeat vertices/faces to make the automatic chunk shrink observable.
        x = np.tile(x, (100, 1, 1))
        faces = np.tile(faces, (100, 1))
        out = compare_mesh(x, x, faces, frame_batch=32, max_work_bytes=2 << 20)
        self.assertLess(out["effective_frame_batch"], 32)
        self.assertLessEqual(out["estimated_work_bytes"], 2 << 20)
        self.assertEqual(out["max_error"], 0)


if __name__ == "__main__":
    unittest.main()
