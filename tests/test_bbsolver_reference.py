"""Small transport-contract checks; mocks are not author compression results."""

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from benchmarks import bbsolver_reference as ref
from trajectory_codec import container


class TransparentKeys:
    def __init__(self, *, correction=0.0):
        self.correction = correction
        self.calls = []
        self.raw = None

    def __call__(self, command, directory, budget):
        args = list(map(str, command))
        self.calls.append(args)
        budget.remaining()
        if args[1] == "solve":
            source = json.loads(Path(args[2]).read_text())
            scalar = source["config"]["tolerance"]
            if args[4:] != [
                "--tolerance",
                repr(scalar),
                "--screen-px",
                "0",
                "--jobs",
                "1",
                "--solve-mode",
                "full",
            ]:
                raise AssertionError("Author CLI must receive explicit scalar tolerance and 1 job")
            config = source["config"]
            if not (config["allow_hold"] and config["allow_linear"] and config["allow_bezier"]):
                raise AssertionError("Frozen grammar changed")
            properties = []
            for item in source["properties"]:
                if item["property"]["kind"] != "ThreeD" or item["property"]["is_spatial"]:
                    raise AssertionError("Frozen value kind changed")
                keys = []
                for sample in item["samples"]:
                    value = sample["v"].copy()
                    value[0] += self.correction
                    keys.append(
                        dict(
                            t_sec=sample["t_sec"],
                            v=value,
                            interp_in="Linear",
                            interp_out="Linear",
                            temporal_ease_in=[dict(speed=0.4, influence=33.3)],
                            temporal_ease_out=[dict(speed=0.5, influence=40.0)],
                            spatial_in=[0.1, 0.2, 0.3],
                            spatial_out=[-0.1, -0.2, -0.3],
                            temporal_continuous=False,
                            spatial_continuous=False,
                            temporal_auto_bezier=False,
                            spatial_auto_bezier=False,
                            roving=False,
                        )
                    )
                properties.append(
                    dict(
                        property_id=item["property"]["id"],
                        dimensions=3,
                        keys=keys,
                        converged=True,
                        notes="All returned fields survive packing",
                    )
                )
            self.raw = json.dumps(
                dict(
                    _schema="keys",
                    schema_version=1,
                    property_results=properties,
                    diagnostics=dict(test_only=True),
                )
            ).encode()
            Path(args[3]).write_bytes(self.raw)
        else:
            if len(args) != 6 or (directory / "samples.json").exists():
                raise AssertionError("Fresh replay directory must contain no source samples")
            keys = json.loads(Path(args[1]).read_bytes())
            clock = np.fromfile(args[2], dtype="<f8")
            rows = []
            for property in keys["property_results"]:
                by_time = {item["t_sec"]: item["v"] for item in property["keys"]}
                rows.append([by_time[t] for t in clock])
            np.asarray(rows, dtype="<f8").tofile(args[3])
        return 0.001


class ClampedKeys(TransparentKeys):
    """A valid key span can be shorter than its original playback clock."""

    def __init__(self, selection):
        super().__init__()
        self.selection = selection

    def __call__(self, command, directory, budget):
        args = list(map(str, command))
        if args[1] == "solve":
            elapsed = super().__call__(command, directory, budget)
            root = json.loads(self.raw)
            for property in root["property_results"]:
                property["keys"] = property["keys"][self.selection]
            self.raw = json.dumps(root).encode()
            Path(args[3]).write_bytes(self.raw)
            return elapsed
        self.calls.append(args)
        budget.remaining()
        if len(args) != 6 or (directory / "samples.json").exists():
            raise AssertionError("Clamped replay must use only serialized keys and clock")
        root = json.loads(Path(args[1]).read_bytes())
        clock = np.fromfile(args[2], dtype="<f8")
        rows = []
        for property in root["property_results"]:
            keys = property["keys"]
            stamps = [key["t_sec"] for key in keys]
            rows.append(
                np.column_stack(
                    [np.interp(clock, stamps, [key["v"][dim] for key in keys]) for dim in range(3)]
                )
            )
        np.asarray(rows, dtype="<f8").tofile(args[3])
        return 0.001


class BbsolverPilotContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="bbsolver mock ")
        self.addCleanup(self.temp.cleanup)
        self.binary = Path(self.temp.name) / "author binary"
        self.replay = Path(self.temp.name) / "replay binary"
        for name in (self.binary, self.replay):
            name.write_bytes(b"test-only transparent mock")
            name.chmod(0o755)
        self.clock = np.arange(8, dtype=np.float64) / 60 + 0.5
        self.x = np.arange(3 * 8 * 3, dtype=np.float32).reshape(3, 8, 3) * 0.001
        self.ids = np.array([500, 4, 29], np.uint32)

    def encode(self, engine=None, **options):
        engine = engine or TransparentKeys()
        with mock.patch.object(ref, "_run", side_effect=engine):
            return ref.encode_candidate(
                self.x,
                self.clock,
                self.ids,
                0.005,
                binary=self.binary,
                replay_binary=self.replay,
                **options,
            )

    def test_complete_packet_preserves_all_key_semantics_exact_clock_and_track_order(self):
        engine = TransparentKeys()
        blob, row = self.encode(engine)
        arrays, meta = container.unpack(blob)
        self.assertEqual(set(arrays), {"keys_json", "times", "track_ids"})
        self.assertEqual(arrays["keys_json"].tobytes(), engine.raw)
        np.testing.assert_array_equal(arrays["times"], self.clock)
        np.testing.assert_array_equal(arrays["track_ids"], self.ids)
        self.assertEqual(row["complete_bytes"], len(blob))
        self.assertEqual(row["header_bytes"] + row["payload_bytes"], len(blob))
        self.assertEqual(row["raw_bytes"], self.x.nbytes + self.clock.nbytes + self.ids.nbytes)
        self.assertEqual(row["counts"]["key_count"], 24)
        self.assertEqual(row["counts"]["segment_count"], 21)
        self.assertEqual(row["scalar_epsilon"], math.nextafter(0.005 / math.sqrt(3), 0))
        self.assertTrue(row["full_coverage"] and row["audit_passed"])
        self.assertEqual(meta["author_commit"], ref.AUTHOR_COMMIT)

    def test_fresh_decode_cannot_access_source_or_refit(self):
        engine = TransparentKeys()
        blob, _ = self.encode(engine)
        expected = self.x.copy()
        self.x.fill(np.nan)
        with mock.patch.object(ref, "_run", side_effect=engine), mock.patch.object(
            ref, "_sample_bundle", side_effect=AssertionError("decoder must not fit")
        ):
            result = ref.decode_archive(blob, replay_binary=self.replay)
        np.testing.assert_array_equal(result.positions, expected)
        np.testing.assert_array_equal(result.times, self.clock)
        np.testing.assert_array_equal(result.track_ids, self.ids)
        self.assertEqual(result.positions.dtype, np.float32)

    def test_original_float32_euclidean_audit_is_authoritative(self):
        with self.assertRaisesRegex(ValueError, "Euclidean audit"):
            self.encode(TransparentKeys(correction=0.006))

    def test_authored_endpoint_clamping_keeps_the_complete_original_clock(self):
        self.x.fill(0.25)
        for selection in (slice(2, 5), slice(3, 4)):
            with self.subTest(selection=selection):
                engine = ClampedKeys(selection)
                blob, row = self.encode(engine)
                with mock.patch.object(ref, "_run", side_effect=engine):
                    decoded = ref.decode_archive(blob, replay_binary=self.replay)
                np.testing.assert_array_equal(decoded.positions, self.x)
                np.testing.assert_array_equal(decoded.times, self.clock)
                np.testing.assert_array_equal(decoded.track_ids, self.ids)
                self.assertTrue(row["audit_passed"] and row["full_coverage"])

    def test_endpoint_clamping_does_not_weaken_the_final_position_error_audit(self):
        self.x.fill(0.25)
        self.x[:, -1, 0] = 0.27
        with self.assertRaisesRegex(ValueError, "Euclidean audit"):
            self.encode(ClampedKeys(slice(2, 5)))

    def test_archive_rejects_relabelled_tracks_changed_clock_and_unknown_modes(self):
        blob, _ = self.encode()
        arrays, meta = container.unpack(blob)
        mutations = []
        swapped = dict(arrays, track_ids=self.ids[::-1].copy())
        mutations.append(swapped)
        clock = arrays["times"].copy()
        clock[2] += 0.001
        mutations.append(dict(arrays, times=clock))
        root = json.loads(arrays["keys_json"].tobytes())
        root["property_results"][0]["keys"][1]["interp_in"] = "Unknown"
        mutations.append(dict(arrays, keys_json=np.frombuffer(json.dumps(root).encode(), np.uint8)))
        for altered in mutations:
            with self.subTest(arrays=list(altered)), mock.patch.object(ref, "_run") as run:
                with self.assertRaises(ValueError):
                    ref.decode_archive(container.pack(altered, meta), replay_binary=self.replay)
                run.assert_not_called()

    def test_replay_provenance_is_checked_and_oversized_packets_never_launch(self):
        blob, _ = self.encode()
        self.replay.write_bytes(b"different test-only replay")
        with mock.patch.object(ref, "_run") as run:
            with self.assertRaisesRegex(ValueError, "provenance"):
                ref.decode_archive(blob, replay_binary=self.replay)
            with self.assertRaises(ValueError):
                ref.decode_archive(b"x" * (ref.MAX_ARCHIVE_BYTES + 1), replay_binary=self.replay)
            run.assert_not_called()

    def test_shape_clock_identity_and_budget_rejections_happen_before_execution(self):
        cases = [
            dict(profile="other"),
            dict(author_commit="other"),
            dict(max_work_bytes=1 << 20),
            dict(wall_seconds=91),
            dict(max_work_bytes=(64 << 20) + 1),
        ]
        for options in cases:
            with self.subTest(options=options), mock.patch.object(ref, "_run") as run:
                with self.assertRaises((ValueError, MemoryError)):
                    ref.encode_candidate(
                        self.x,
                        self.clock,
                        self.ids,
                        0.005,
                        binary=self.binary,
                        replay_binary=self.replay,
                        **options,
                    )
                run.assert_not_called()
        for x, clock, ids in (
            (self.x.astype(np.float64), self.clock, self.ids),
            (self.x, self.clock.astype(np.float32), self.ids),
            (self.x, self.clock, self.ids.astype(np.int64)),
            (self.x, self.clock, np.array([1, 1, 2], np.uint32)),
            (np.zeros((9, 8, 3), np.float32), self.clock, np.arange(9, dtype=np.uint32)),
        ):
            with mock.patch.object(ref, "_run") as run:
                with self.assertRaises(ValueError):
                    ref.encode_candidate(
                        x, clock, ids, 0.005, binary=self.binary, replay_binary=self.replay
                    )
                run.assert_not_called()

    def test_key_parser_rejects_nonfinite_duplicate_and_unconverged_bundles(self):
        engine = TransparentKeys()
        self.encode(engine)
        root = json.loads(engine.raw)
        root["property_results"][0]["converged"] = False
        with self.assertRaises(ValueError):
            ref._keys(json.dumps(root).encode(), self.ids, self.clock)
        for raw in (b'{"a":1,"a":2}', b'{"a":NaN}'):
            with self.assertRaises(ValueError):
                ref._json_load(raw)


if __name__ == "__main__":
    unittest.main()
