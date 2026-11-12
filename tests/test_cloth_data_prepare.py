"""Pinned data recipe, charged download budget and read-only verification."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "prepare_cloth_data", ROOT / "scripts/prepare_cloth_data.py"
)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class Response(io.BytesIO):
    def __init__(self, body):
        super().__init__(body)
        self.headers = {"ETag": '"synthetic-fixture"', "Content-Length": str(len(body))}
        self.status = 200
        self.url = "https://huggingface.co/synthetic-fixture"


class InterruptedResponse(Response):
    def __init__(self, body):
        super().__init__(body)
        self.first = True

    def read(self, size=-1):
        if not self.first:
            raise OSError("synthetic interrupted transfer")
        self.first = False
        return super().read(min(size, len(self.getvalue()) // 2))


def recipe(folder):
    positions = np.zeros((240, 4, 3), np.float32)
    positions[:] = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], np.float32)
    positions[:, :, 1] = np.arange(240, dtype=np.float32)[:, None] / 300
    triangles = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, traj=positions, triangles=triangles)
    body = buffer.getvalue()
    seed = "synthetic-preparation-contract"
    samples = []
    rows = []
    for scenario in prepare.SCENARIOS:
        for rank in range(3):
            path = f"{scenario}/sim_{rank:05d}.npz"
            samples.append(
                dict(
                    path=path,
                    scenario=scenario,
                    rank=rank,
                    split="calibration" if rank == 0 else "evaluation",
                    sample_rank_sha256=hashlib.sha256((seed + "|" + path).encode()).hexdigest(),
                )
            )
            rows.append(
                dict(
                    path=path,
                    size=len(body),
                    lfs=dict(oid=hashlib.sha256(body).hexdigest(), size=len(body)),
                )
            )
    plan = dict(
        schema=1,
        status="split-frozen-before-encoding",
        repository="YuCrazing/ClothTransformer-dataset",
        revision="a" * 40,
        seed=seed,
        budget=dict(max_cumulative_download_bytes=prepare.CAP_BYTES),
        samples=samples,
    )
    folder.mkdir()
    (folder / "frozen-selection.json").write_text(json.dumps(plan, indent=2) + "\n")
    (folder / "source-files.json").write_text(json.dumps(rows) + "\n")
    provenance = dict(
        repository=plan["repository"],
        revision=plan["revision"],
        selection_sha256=prepare.digest(folder / "frozen-selection.json"),
        charged_metadata_snapshot_bytes=123,
        metadata_accounting="Synthetic contract fixture; no real downloads",
        dataset_card_sha256="0" * 64,
    )
    (folder / "dataset-provenance.json").write_text(json.dumps(provenance) + "\n")
    return body, plan


class ClothPreparationContracts(unittest.TestCase):
    def test_packaged_recipe_is_complete_and_within_the_fixed_cap(self):
        plan, rows, provenance = prepare.read_recipe()
        self.assertEqual(len(plan["samples"]), 9)
        self.assertEqual(sum(s["split"] == "calibration" for s in plan["samples"]), 3)
        self.assertEqual(sum(s["split"] == "evaluation" for s in plan["samples"]), 6)
        self.assertEqual(provenance["charged_metadata_snapshot_bytes"], 303082)
        self.assertLess(sum(r["size"] for r in rows) + 303082, prepare.CAP_BYTES)

    def test_fresh_bootstrap_uses_no_network_and_resume_is_explicit(self):
        with tempfile.TemporaryDirectory(prefix="cloth-prepare-test-") as name:
            base = Path(name) / "data"
            with patch.object(
                prepare.urllib.request, "urlopen", side_effect=AssertionError("network forbidden")
            ):
                prepare.bootstrap(base)
                with self.assertRaisesRegex(ValueError, "explicit --resume"):
                    prepare.bootstrap(base)
                prepare.bootstrap(base, resume=True)
            ledger = json.loads((base / "download-ledger.json").read_text())
            self.assertEqual(ledger["cumulative_received_body_bytes"], 0)
            self.assertEqual(ledger["cumulative_charged_download_bytes"], 303082)
            self.assertFalse((base / "raw").exists())

    def test_mock_download_prepares_all_frames_and_verify_is_read_only(self):
        with tempfile.TemporaryDirectory(prefix="cloth-prepare-test-") as name:
            root = Path(name)
            body, _ = recipe(root / "recipe")
            base = root / "data"
            with patch.object(
                prepare.urllib.request, "urlopen", side_effect=lambda *a, **k: Response(body)
            ) as network:
                manifest = prepare.prepare(base, recipe_dir=root / "recipe")
            self.assertEqual(network.call_count, 9)
            self.assertEqual(manifest["actual_new_download_bytes"], len(body) * 9)
            self.assertEqual(manifest["charged_download_bytes"], len(body) * 9 + 123)
            for sample in manifest["samples"]:
                self.assertEqual(sample["shape"], [4, 240, 3])
                self.assertTrue(sample["all_vertices_and_frames_retained"])
            before = {n: (base / n).read_bytes() for n in ("manifest.json", "download-ledger.json")}
            with patch.object(
                prepare.urllib.request,
                "urlopen",
                side_effect=AssertionError("verification must not download"),
            ):
                verified = prepare.verify_only(base, recipe_dir=root / "recipe")
            self.assertEqual(verified["actual_new_download_bytes"], 0)
            self.assertEqual(verified["prepared_file_hashes_checked"], 36)
            for path, contents in before.items():
                self.assertEqual((base / path).read_bytes(), contents)
            with self.assertRaisesRegex(ValueError, "immutable"):
                prepare.prepare(base, resume=True, recipe_dir=root / "recipe")

    def test_failed_transfer_keeps_charges_and_only_matching_resume_is_allowed(self):
        with tempfile.TemporaryDirectory(prefix="cloth-prepare-test-") as name:
            root = Path(name)
            body, _ = recipe(root / "recipe")
            base = root / "data"
            with patch.object(
                prepare.urllib.request,
                "urlopen",
                side_effect=lambda *a, **k: InterruptedResponse(body),
            ):
                with self.assertRaises(OSError):
                    prepare.prepare(base, recipe_dir=root / "recipe")
            ledger = json.loads((base / "download-ledger.json").read_text())
            partial = len(body) // 2
            self.assertEqual(ledger["status"], "partial")
            self.assertEqual(ledger["invocations"][0]["actual_new_download_bytes"], partial)
            self.assertEqual(ledger["cumulative_charged_download_bytes"], 123 + partial)
            with patch.object(
                prepare.urllib.request, "urlopen", side_effect=lambda *a, **k: Response(body)
            ):
                result = prepare.prepare(base, resume=True, recipe_dir=root / "recipe")
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["actual_new_download_bytes"], len(body) * 9)
            self.assertEqual(result["downloaded_body_bytes"], len(body) * 9 + partial)

    def test_changed_cap_and_repo_local_data_dir_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="cloth-prepare-test-") as name:
            base = Path(name) / "data"
            prepare.bootstrap(base)
            path = base / "download-ledger.json"
            ledger = json.loads(path.read_text())
            ledger["cap_bytes"] += 1
            path.write_text(json.dumps(ledger))
            with self.assertRaisesRegex(ValueError, "same frozen selection"):
                prepare.bootstrap(base, resume=True)
        with self.assertRaisesRegex(ValueError, "outside"):
            prepare.bootstrap(ROOT / "raw-data-not-allowed")


if __name__ == "__main__":
    unittest.main()
