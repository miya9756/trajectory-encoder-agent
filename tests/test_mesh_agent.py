"""Full-mesh policy selection, decoded certificates and CLI publication contracts."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from trajectory_agent import mesh
from trajectory_codec.mesh import mesh_archive
from trajectory_codec.field import Field

ROOT = Path(__file__).resolve().parents[1]


def fixture(dtype=np.float32):
    seed = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], dtype)
    times = np.array([0.0, 0.1, 0.3, 0.6, 1.0], np.float64)
    x = np.stack(
        [seed + np.array([0.03 * t, 0.01 * t * t, 0.02 * t], dtype) for t in times], axis=1
    )
    return x, times, np.array([[0, 1, 2], [0, 2, 3]], np.uint32)


class MeshCandidateContracts(unittest.TestCase):
    def test_native_and_graph_complete_mesh_roundtrips_preserve_identity(self):
        for dtype in (np.float32, np.float64):
            x, t, f = fixture(dtype)
            for method in ("raw-zstd", "delta", "mesh-graph"):
                with self.subTest(dtype=dtype, method=method):
                    blob, row = mesh.encode_candidate(x, t, f, 0.005, method, batch_tracks=2)
                    d = mesh_archive.unpack_mesh(blob)
                    self.assertEqual(d.positions.dtype, x.dtype)
                    np.testing.assert_array_equal(d.times, t)
                    np.testing.assert_array_equal(d.triangles, f)
                    self.assertEqual(row["complete_bytes"], len(blob))
                    self.assertEqual(row["raw_geometry_bytes"], x.nbytes + t.nbytes + f.nbytes)
                    self.assertTrue(row["full_coverage"] and row["audit_passed"])
                    self.assertLessEqual(row["max_error"], 0.005)
                    self.assertEqual(row["normal_metrics"]["vertex_samples"], 20)
                    self.assertFalse(row["self_intersections_certified"])
                    self.assertEqual(row["packet_count"], 1 if method == "mesh-graph" else 2)

    def test_invalid_inputs_and_workspace_fail_before_encoder(self):
        x, t, f = fixture()
        bad = x.copy()
        bad[0, 0, 0] = np.nan
        cases = [
            (bad, t, f, {}),
            (x, t, np.array([[0, 0, 1]], np.uint32), {}),
            (x, t, np.array([[0, 1, 4]], np.uint32), {}),
            (x, t, f, {"max_work_bytes": 1 << 20}),
            (np.broadcast_to(x[:1, :1], (8193, 1, 3)), np.array([0.0]), f, {}),
        ]
        with patch(
            "trajectory_codec.api.encode", side_effect=AssertionError("backend must not run")
        ):
            for a, b, c, opts in cases:
                with self.subTest(shape=a.shape, options=opts):
                    with self.assertRaises((ValueError, MemoryError)):
                        mesh.encode_candidate(a, b, c, 0.005, "delta", **opts)

    def test_quality_and_resource_arguments_cannot_be_overridden(self):
        x, t, f = fixture()
        for key, value in (
            ("drop_fraction", 0.1),
            ("threads", 8),
            ("verify", False),
            ("epsilon", 2),
            ("method", "raw"),
        ):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "override"):
                    mesh.encode_candidate(x, t, f, 0.005, "delta", {key: value})

    def test_fresh_decode_is_the_error_certificate(self):
        x, t, f = fixture()
        decode = mesh_archive.unpack_mesh

        def shifted(blob, **kwargs):
            d = decode(blob, **kwargs)
            return Field(d.positions + 0.02, d.times, triangles=d.triangles, metadata=d.metadata)

        with patch("trajectory_codec.mesh.mesh_archive.unpack_mesh", side_effect=shifted):
            with self.assertRaisesRegex(ValueError, "exceeds epsilon"):
                mesh.encode_candidate(x, t, f, 0.005, "raw-zstd")

        def changed_clock(blob, **kwargs):
            d = decode(blob, **kwargs)
            return Field(d.positions, d.times + 1, triangles=d.triangles, metadata=d.metadata)

        with patch("trajectory_codec.mesh.mesh_archive.unpack_mesh", side_effect=changed_clock):
            with self.assertRaisesRegex(ValueError, "timestamps"):
                mesh.encode_candidate(x, t, f, 0.005, "raw-zstd")


class MeshSelectionContracts(unittest.TestCase):
    def test_full_field_trials_and_exact_byte_ties_keep_first(self):
        x, t, f = fixture()
        seen = []

        def trial(a, clock, faces, epsilon, method, options, **kwargs):
            seen.append((a.copy(), clock.copy(), faces.copy()))
            return b"same", dict(
                method=method,
                options=options,
                complete_bytes=4,
                max_error=0.0,
                rms_error=0.0,
                full_coverage=True,
                audit_passed=True,
            )

        policies = [dict(label="first", method="raw-zstd"), dict(label="second", method="delta")]
        with patch.object(mesh, "encode_candidate", side_effect=trial), patch.object(
            mesh, "_accept"
        ) as recheck:
            blob, plan = mesh.select_mesh_encoder(x, t, f, 0.005, candidates=policies)
        self.assertEqual(recheck.call_args.args[0], b"same")
        self.assertEqual(blob, b"same")
        self.assertEqual(plan["selected"]["label"], "first")
        self.assertEqual(len(seen), 2)
        for a, clock, faces in seen:
            np.testing.assert_array_equal(a, x)
            np.testing.assert_array_equal(clock, t)
            np.testing.assert_array_equal(faces, f)
        self.assertIn("complete bounded mesh", plan["comparison_scope"])

    def test_rejections_are_preserved_and_partial_bytes_never_win(self):
        x, t, f = fixture()
        policies = [dict(label="bad", method="raw-zstd"), dict(label="good", method="delta")]
        result = (
            b"good",
            dict(
                method="delta",
                options={},
                complete_bytes=4,
                max_error=0.0,
                rms_error=0.0,
                full_coverage=True,
                audit_passed=True,
            ),
        )
        with patch.object(
            mesh, "encode_candidate", side_effect=[MemoryError("budget"), result]
        ), patch.object(mesh, "_accept"):
            blob, plan = mesh.select_mesh_encoder(x, t, f, 0.005, candidates=policies)
        self.assertEqual(blob, b"good")
        self.assertFalse(plan["candidates"][0]["passed"])
        self.assertIsNone(plan["candidates"][0]["complete_bytes"])
        self.assertEqual(plan["selected"]["label"], "good")
        with patch.object(mesh, "encode_candidate", side_effect=ValueError("rejected")):
            with self.assertRaises(mesh.MeshSelectionFailure) as failed:
                mesh.select_mesh_encoder(x, t, f, 0.005, candidates=policies)
        self.assertIsNone(failed.exception.plan["selected"])
        self.assertEqual(len(failed.exception.plan["candidates"]), 2)

    def test_timeout_discards_earlier_winner_and_records_attempt(self):
        x, t, f = fixture()
        policies = [dict(label="first", method="raw-zstd"), dict(label="timeout", method="delta")]
        result = (
            b"good",
            dict(
                method="raw-zstd",
                options={},
                complete_bytes=4,
                max_error=0.0,
                rms_error=0.0,
                full_coverage=True,
                audit_passed=True,
            ),
        )
        with patch.object(mesh, "encode_candidate", side_effect=[result, TimeoutError("deadline")]):
            with self.assertRaises(mesh.MeshSelectionTimeout) as failed:
                mesh.select_mesh_encoder(x, t, f, 0.005, candidates=policies)
        self.assertEqual(failed.exception.plan["status"], "incomplete")
        self.assertIsNone(failed.exception.plan["selected"])
        self.assertEqual(failed.exception.plan["candidates"][-1]["error_type"], "TimeoutError")

    def test_any_exception_fails_only_that_candidate(self):
        x, t, f = fixture()
        policies = [dict(label="broken", method="raw-zstd"), dict(label="good", method="delta")]
        real = mesh.encode_candidate

        def trial(a, clock, faces, epsilon, method, options, **kwargs):
            if method == "raw-zstd":
                raise RuntimeError("backend crashed")
            return real(a, clock, faces, epsilon, method, options, **kwargs)

        with patch.object(mesh, "encode_candidate", side_effect=trial):
            blob, plan = mesh.select_mesh_encoder(x, t, f, 0.005, candidates=policies)
        self.assertEqual(plan["candidates"][0]["error_type"], "RuntimeError")
        self.assertEqual(plan["selected"]["label"], "good")
        self.assertEqual(mesh_archive.unpack_mesh(blob).positions.shape, x.shape)

    def test_child_timeout_inside_the_deadline_fails_only_that_candidate(self):
        x, t, f = fixture()
        policies = [dict(label="slow", method="raw-zstd"), dict(label="good", method="delta")]
        real = mesh.encode_candidate

        def trial(a, clock, faces, epsilon, method, options, **kwargs):
            if method == "raw-zstd":
                raise TimeoutError("child allowance")
            return real(a, clock, faces, epsilon, method, options, **kwargs)

        with patch.object(mesh, "encode_candidate", side_effect=trial):
            _, plan = mesh.select_mesh_encoder(
                x, t, f, 0.005, candidates=policies, wall_seconds=600
            )
        self.assertEqual(plan["candidates"][0]["error_type"], "TimeoutError")
        self.assertEqual(plan["selected"]["label"], "good")

    def test_winner_is_freshly_decoded_and_audited_again(self):
        x, t, f = fixture()
        real = mesh._accept
        calls = []

        def accept(blob, *args):
            calls.append(blob)
            if len(calls) == 2:
                raise ValueError("winner no longer decodes")
            return real(blob, *args)

        with patch.object(mesh, "_accept", side_effect=accept):
            with self.assertRaises(mesh.MeshSelectionFailure) as failure:
                mesh.select_mesh_encoder(x, t, f, 0.005, candidates=[dict(method="delta")])
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(failure.exception.plan["status"], "failed")
        self.assertIsNone(failure.exception.plan["selected"])


class MeshCliContracts(unittest.TestCase):
    def test_cli_publishes_audited_archive_and_refuses_existing_output(self):
        x, t, f = fixture()
        with tempfile.TemporaryDirectory(prefix="mesh-agent-test-") as name:
            folder = Path(name)
            for filename, value in (("x.npy", x), ("t.npy", t), ("f.npy", f)):
                np.save(folder / filename, value, allow_pickle=False)
            command = [
                sys.executable,
                "-m",
                "trajectory_agent.mesh",
                "compress",
                str(folder / "x.npy"),
                "--triangles",
                str(folder / "f.npy"),
                "--times",
                str(folder / "t.npy"),
                "--epsilon",
                "0.005",
                "--profile",
                "quick",
                "-o",
                str(folder / "mesh.mtrc"),
                "--output-dir",
                str(folder / "run"),
                "--memory-mib",
                "2048",
                "--cpu-seconds",
                "90",
                "--wall-seconds",
                "90",
            ]
            env = dict(
                os.environ,
                PYTHONPATH=str(ROOT),
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                NUMBA_NUM_THREADS="1",
                NUMBA_CACHE_DIR=str(folder / "numba"),
            )
            run = subprocess.run(
                command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=100
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            summary = json.loads((folder / "run/summary.json").read_text())
            self.assertEqual(summary["status"], "complete")
            self.assertTrue(summary["full_coverage"])
            self.assertLessEqual(summary["max_error"], 0.005)
            self.assertEqual(summary["resources"]["threads"], 1)
            self.assertEqual(summary["complete_bytes"], (folder / "mesh.mtrc").stat().st_size)
            for filename in ("decision.json", "evidence.json", "summary.json"):
                self.assertTrue((folder / "run" / filename).exists())
            before = (folder / "mesh.mtrc").read_bytes()
            retry = subprocess.run(
                command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=30
            )
            self.assertNotEqual(retry.returncode, 0)
            self.assertEqual((folder / "mesh.mtrc").read_bytes(), before)
            self.assertEqual(list(folder.glob("*.partial")), [])


if __name__ == "__main__":
    unittest.main()
