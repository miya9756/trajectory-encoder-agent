"""Reject hostile mesh headers before allocation and publish complete bundles."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zlib

import numpy as np

from trajectory_agent import mesh as agent_mesh
from trajectory_codec import api, container
from trajectory_codec.mesh import mesh_archive as mesh

ROOT = Path(__file__).resolve().parents[1]


def rewrite(blob, change):
    """Change only bounded header records, never allocate their claimed arrays."""
    _, size, _ = container.PREFIX.unpack_from(blob)
    header = json.loads(blob[container.PREFIX.size : container.PREFIX.size + size])
    change(header)
    encoded = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    payload = blob[container.PREFIX.size + size :]
    checksum = zlib.crc32(payload, zlib.crc32(encoded))
    return container.PREFIX.pack(container.MAGIC, len(encoded), checksum) + encoded + payload


def fixture():
    times = np.array([0.0, 0.1, 0.4, 0.9, 1.7], np.float64)
    seeds = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], np.float32)
    x = (
        seeds[:, None] + np.stack([times * 0.01, times**2 * 0.01, times * 0.02], axis=1)[None]
    ).astype(np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], np.uint32)
    packet = api.encode(x, times, np.ones(x.shape[:2], bool), 0.002, "raw-zstd")
    native = mesh.native_archive([packet], x.shape, x.dtype.str, batch_tracks=128)
    return mesh.pack_mesh(native, faces), packet, x, times, faces


def load_script(name):
    spec = importlib.util.spec_from_file_location(
        "mesh_preflight_" + name, ROOT / "scripts" / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MeshPreflightContracts(unittest.TestCase):
    def test_outer_identity_and_inflated_payload_fail_before_unpack(self):
        blob, *_ = fixture()

        def inflate_outer(h):
            topology, trajectories = h["arrays"]
            self.assertEqual((topology["name"], trajectories["name"]), ("topology", "trajectories"))
            topology.update(shape=[96 << 20], bytes=96 << 20)
            trajectories["offset"] = 96 << 20
            h.update(compression="zstd", raw_bytes=(96 << 20) + trajectories["bytes"])

        cases = [
            (
                rewrite(blob, lambda h: h["metadata"].update(shape=[10**30, 5, 3])),
                (ValueError, MemoryError),
            ),
            (rewrite(blob, lambda h: h["metadata"].pop("dtype")), (ValueError, MemoryError)),
            # Each claimed payload fits the nominal 256 MiB cap individually;
            # its live decompression/validation copies do not fit together.
            (rewrite(blob, inflate_outer), MemoryError),
        ]
        for bad, error in cases:
            with self.subTest(header=container.packet_info(bad)):
                with mock.patch.object(
                    container, "unpack", side_effect=AssertionError("decompression must not begin")
                ):
                    with self.assertRaises(error):
                        mesh.unpack_mesh(bad)

    def test_topology_schema_and_claimed_array_size_fail_before_nested_unpack(self):
        blob, _, x, _, _ = fixture()
        outer, metadata = container.unpack(blob)
        small = container.pack(
            {"triangles": np.array([[0, 1, 2]], np.uint32)},
            dict(schema=1, vertices=len(x)),
            compression="zstd",
        )
        wrong_dtype = container.pack(
            {"triangles": np.array([[0, 1, 2]], np.float32)},
            dict(schema=1, vertices=len(x)),
            compression="zstd",
        )
        wrong_schema = rewrite(small, lambda h: h["metadata"].update(schema=2))

        def inflate(h):
            h["raw_bytes"] = 12 * 12_000_000
            h["arrays"][0].update(shape=[12_000_000, 3], bytes=12 * 12_000_000)

        inflated = rewrite(small, inflate)
        unpack = container.unpack
        for topology in (wrong_dtype, wrong_schema, inflated):
            bad = container.pack(
                dict(outer, topology=np.frombuffer(topology, np.uint8)),
                metadata,
                compression="none",
            )

            def bounded_unpack(value, **kwargs):
                if bytes(value) == topology:
                    raise AssertionError("topology decompression must not begin")
                return unpack(value, **kwargs)

            with self.subTest(topology=container.packet_info(topology)):
                with mock.patch.object(container, "unpack", side_effect=bounded_unpack):
                    with self.assertRaises((ValueError, MemoryError)):
                        mesh.unpack_mesh(bad)

    def test_wrong_native_packet_identity_never_reaches_decoder(self):
        _, packet, x, _, faces = fixture()
        for changes in (dict(shape=[128, 5, 3]), dict(dtype="<f8")):
            bad_packet = rewrite(packet, lambda h: h["metadata"].update(changes))
            native = mesh.native_archive([bad_packet], x.shape, x.dtype.str, batch_tracks=128)
            bad = mesh.pack_mesh(native, faces)
            with self.subTest(changes=changes):
                with mock.patch.object(
                    api, "decode", side_effect=AssertionError("wrong identity must not decode")
                ):
                    with self.assertRaises(ValueError):
                        mesh.unpack_mesh(bad)

    def test_native_framing_receives_callers_workspace(self):
        _, _, x, times, faces = fixture()
        work = 96 << 20
        with mock.patch.object(mesh, "native_archive", wraps=mesh.native_archive) as frame:
            blob, row = agent_mesh.encode_candidate(
                x, times, faces, 0.002, "raw-zstd", max_work_bytes=work
            )
        self.assertEqual(frame.call_args.kwargs.get("max_work_bytes"), work)
        self.assertEqual(row["complete_bytes"], len(blob))
        decoded = mesh.unpack_mesh(blob, max_work_bytes=work)
        np.testing.assert_array_equal(decoded.times, times)
        np.testing.assert_array_equal(decoded.triangles, faces)


class MeshBundlePublicationContracts(unittest.TestCase):
    def assert_raced_last_file_is_preserved(self, output, final_name, action):
        real_link = mesh.os.link

        def race(src, dst):
            if Path(dst).name == final_name:
                Path(dst).write_bytes(b"user won publication race")
            return real_link(src, dst)

        with mock.patch.object(mesh.os, "link", side_effect=race):
            with self.assertRaises(FileExistsError):
                action()
        self.assertEqual(sorted(p.name for p in output.iterdir()), [final_name])
        self.assertEqual((output / final_name).read_bytes(), b"user won publication race")

    def test_example_rolls_back_arrays_if_metadata_cannot_publish(self):
        script = load_script("make_mesh_example")
        with tempfile.TemporaryDirectory() as name:
            output = Path(name) / "example"
            self.assert_raced_last_file_is_preserved(
                output, "example.json", lambda: script.build(output)
            )

    def test_export_rolls_back_preview_if_report_cannot_publish(self):
        script = load_script("export_mesh_demo")
        blob, _, x, _, _ = fixture()
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            source, archive, output = folder / "X.npy", folder / "mesh.mtrc", folder / "preview"
            np.save(source, x, allow_pickle=False)
            archive.write_bytes(blob)
            with mock.patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
                self.assert_raced_last_file_is_preserved(
                    output, "player.json", lambda: script.export(source, archive, output, 0.002)
                )

    def test_cli_archive_link_failure_rolls_back_summary_and_keeps_failure_evidence(self):
        _, _, x, times, faces = fixture()
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            source, topology, clock = folder / "X.npy", folder / "faces.npy", folder / "times.npy"
            output, run = folder / "mesh.mtrc", folder / "run"
            for path, value in ((source, x), (topology, faces), (clock, times)):
                np.save(path, value, allow_pickle=False)
            fingerprints = {"source.py": "frozen"}
            selected = dict(method="raw-zstd", complete_bytes=4, max_error=0.0, full_coverage=True)
            plan = dict(
                selected=selected,
                candidates=[selected],
                comparison_scope="complete mesh",
                source_sha256="source",
                source_code_sha256=fingerprints,
                source_code_end_sha256=fingerprints,
            )
            link = mesh.os.link
            attempted = []

            def fail_archive(src, dst):
                if Path(dst) == output:
                    attempted.append(dst)
                    raise OSError("simulated archive publication failure")
                return link(src, dst)

            args = [
                "compress",
                str(source),
                "--triangles",
                str(topology),
                "--times",
                str(clock),
                "--epsilon",
                ".002",
                "-o",
                str(output),
                "--output-dir",
                str(run),
                "--wall-seconds",
                "60",
                "--profile",
                "balanced",
            ]
            with mock.patch("trajectory_codec.cli.set_limits"), mock.patch.object(
                agent_mesh, "select_mesh_encoder", return_value=(b"mesh", plan)
            ), mock.patch.object(
                agent_mesh, "_source_fingerprints", return_value=fingerprints
            ), mock.patch.object(mesh.os, "link", side_effect=fail_archive), mock.patch.object(
                sys, "stderr", io.StringIO()
            ):
                status = agent_mesh.main(args)
            self.assertEqual(status, 2)
            self.assertEqual(attempted, [output])
            self.assertFalse(output.exists())
            self.assertFalse((run / "summary.json").exists())
            failure = json.loads((run / "failure.json").read_text())
            self.assertIn("simulated archive publication failure", failure["error"])
            self.assertEqual(list(folder.rglob(".mesh-*")), [])


if __name__ == "__main__":
    unittest.main()
