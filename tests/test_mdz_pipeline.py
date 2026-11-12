import types
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from trajectory_codec.author import reference_mdz_pipeline as pipeline


class PortfolioContracts(unittest.TestCase):
    def setUp(self):
        self.X = np.zeros((3, 2, 3), np.float32)
        self.times = np.array([0.0, 1.0])
        self.faces = np.array([[0, 1, 2]], np.uint32)

    def module(self, size=None, error=None):
        def encode(*args, **kwargs):
            if error:
                raise error
            return bytes(size), dict(
                audit_passed=True,
                full_coverage=True,
                complete_bytes=size,
                max_error=0.0,
                rms_error=0.0,
            )

        return types.SimpleNamespace(
            PROFILES=("affine", "motion", "morton-lattice"), encode_candidate=encode
        )

    def run_portfolio(self, modules, **kwargs):
        kwargs.setdefault("normal_diagnostics", False)
        # These historical public-member mocks exercise the eager ablation.
        # Private construction/dominance has separate source-audit tests.
        kwargs.setdefault("prune_dominated", False)
        with patch.object(
            pipeline.mdz, "_binary", return_value=(Path("/fake"), "a" * 64)
        ), patch.object(
            pipeline.importlib, "import_module", side_effect=lambda name: modules[name]
        ):
            return pipeline.encode_candidate(
                self.X, self.times, self.faces, 0.01, binary="/fake", **kwargs
            )

    def test_complete_archive_bytes_choose_model_and_keep_all_evidence(self):
        modules = {
            "trajectory_codec.author.reference_mdz": self.module(30),
            "trajectory_codec.author.reference_mdz_models": self.module(12),
            "trajectory_codec.author.reference_mdz_ordered": self.module(15),
        }
        blob, result = self.run_portfolio(
            modules, model_profile="affine", ordering_profile="motion"
        )
        self.assertEqual(len(blob), 12)
        self.assertEqual(result["selected_label"], "model")
        self.assertEqual([r["complete_bytes"] for r in result["candidates"]], [30, 12, 15])
        self.assertEqual(result["portfolio_wrapper_bytes"], 0)

    def test_byte_tie_keeps_direct_mdz(self):
        _, result = self.run_portfolio(
            {
                "trajectory_codec.author.reference_mdz": self.module(20),
                "trajectory_codec.author.reference_mdz_models": self.module(20),
            },
            model_profile="affine",
        )
        self.assertEqual(result["selected_label"], "MDZ")

    def test_combined_mode_competes_with_all_existing_members(self):
        modules = {
            "trajectory_codec.author.reference_mdz": self.module(30),
            "trajectory_codec.author.reference_mdz_models": self.module(20),
            "trajectory_codec.author.reference_mdz_ordered": self.module(18),
            "trajectory_codec.author.reference_mdz_ordered_models": self.module(12),
        }
        blob, result = self.run_portfolio(
            modules,
            model_profile="affine",
            ordering_profile="motion",
            combined_profile="morton-lattice",
        )
        self.assertEqual(len(blob), 12)
        self.assertEqual(result["selected_label"], "combined")
        self.assertEqual(
            [r["label"] for r in result["candidates"]], ["MDZ", "model", "ordering", "combined"]
        )

    def test_combined_decoder_dispatch_uses_its_archived_mode(self):
        from trajectory_codec import container

        blob = container.pack(
            {"dummy": np.zeros(1, np.uint8)},
            {"kind": "mdz-ordered-shared-model-reference"},
            compression="none",
        )
        from unittest.mock import Mock

        codec = types.SimpleNamespace(decode_archive=Mock(return_value="decoded"))
        with patch.object(pipeline.importlib, "import_module", return_value=codec) as imported:
            self.assertEqual(pipeline.decode_archive(blob, binary="/fake"), "decoded")
        imported.assert_called_once_with("trajectory_codec.author.reference_mdz_ordered_models")
        codec.decode_archive.assert_called_once()

    def test_model_failure_remains_visible_and_direct_witness_survives(self):
        _, result = self.run_portfolio(
            {
                "trajectory_codec.author.reference_mdz": self.module(20),
                "trajectory_codec.author.reference_mdz_models": self.module(
                    error=MemoryError("budget")
                ),
            },
            model_profile="affine",
        )
        self.assertEqual(result["selected_label"], "MDZ")
        self.assertEqual(result["candidates"][1]["status"], "failed")
        self.assertIsNone(result["candidates"][1]["complete_bytes"])

    def test_timeout_does_not_publish_a_partial_tournament(self):
        with self.assertRaises(TimeoutError):
            self.run_portfolio(
                {
                    "trajectory_codec.author.reference_mdz": self.module(20),
                    "trajectory_codec.author.reference_mdz_models": self.module(
                        error=TimeoutError("deadline")
                    ),
                },
                model_profile="affine",
            )

    def test_native_witness_is_audited_and_can_win(self):
        with patch.object(
            pipeline,
            "_audit",
            return_value=dict(
                complete_bytes=8, audit_passed=True, full_coverage=True, max_error=0.0
            ),
        ) as audit, patch(
            "trajectory_codec.container.packet_info",
            return_value={"metadata": {"kind": "fixed-topology-mesh"}},
        ):
            blob, result = self.run_portfolio(
                {"trajectory_codec.author.reference_mdz": self.module(20)}, native_witness=bytes(8)
            )
        audit.assert_called_once()
        self.assertEqual(blob, bytes(8))
        self.assertEqual(result["selected_label"], "native-witness")
        self.assertFalse(result["external_decoder_required"])

    def test_external_archive_cannot_be_mislabeled_native(self):
        with patch(
            "trajectory_codec.container.packet_info",
            return_value={"metadata": {"kind": "mdz-mesh-reference"}},
        ), patch.object(pipeline, "_audit") as audit:
            _, result = self.run_portfolio(
                {"trajectory_codec.author.reference_mdz": self.module(20)}, native_witness=bytes(8)
            )
        audit.assert_not_called()
        self.assertEqual(result["selected_label"], "MDZ")
        self.assertEqual(result["candidates"][0]["status"], "failed")

    def test_malformed_metadata_is_a_rejected_optional_witness(self):
        from trajectory_codec import container

        for metadata in (None, [], 0, "bad", {}, {"kind": None}, {"kind": []}, {"kind": {}}):
            with self.subTest(metadata=metadata), patch.object(pipeline, "_audit") as audit:
                blob = container.pack(
                    {"dummy": np.zeros(1, np.uint8)}, metadata, compression="none"
                )
                _, result = self.run_portfolio(
                    {"trajectory_codec.author.reference_mdz": self.module(20)}, native_witness=blob
                )
                audit.assert_not_called()
                self.assertEqual(result["selected_label"], "MDZ")
                self.assertEqual(result["candidates"][0]["status"], "failed")
                self.assertIsNone(result["candidates"][0]["complete_bytes"])

    def test_malformed_metadata_cannot_dispatch_a_decoder(self):
        from trajectory_codec import container

        for metadata in (None, [], 0, "bad", {}, {"kind": None}, {"kind": []}, {"kind": {}}):
            with self.subTest(metadata=metadata), patch.object(
                pipeline.importlib, "import_module"
            ) as imported:
                blob = container.pack(
                    {"dummy": np.zeros(1, np.uint8)}, metadata, compression="none"
                )
                with self.assertRaises(ValueError):
                    pipeline.decode_archive(blob, binary="/unused")
                imported.assert_not_called()

    def test_invalid_profiles_are_rejected(self):
        with self.assertRaises(ValueError):
            self.run_portfolio(
                {"trajectory_codec.author.reference_mdz_models": self.module(20)},
                model_profile="unknown",
            )

    def test_all_failures_have_no_winner(self):
        with self.assertRaisesRegex(ValueError, "No portfolio member"):
            self.run_portfolio(
                {"trajectory_codec.author.reference_mdz": self.module(error=ValueError("bad"))}
            )

    def test_native_decoder_dispatch_needs_no_external_binary(self):
        from trajectory_agent.mesh import encode_candidate

        blob, _ = encode_candidate(self.X, self.times, self.faces, 0.01, "raw-zstd")
        decoded = pipeline.decode_archive(blob, binary="/does/not/exist")
        np.testing.assert_array_equal(decoded.positions, self.X)
        np.testing.assert_array_equal(decoded.times, self.times)
        np.testing.assert_array_equal(decoded.triangles, self.faces)


if __name__ == "__main__":
    unittest.main()
