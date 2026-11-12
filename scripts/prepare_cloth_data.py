#!/usr/bin/env python3
"""Fetch a pre-frozen small ClothTransformer split and prepare full vertex tracks.

Raw arrays stay outside the repository. No codec or compression result enters
selection. Download bytes (including the saved metadata and partial transfers)
are charged against one fixed 256 MiB cap. One CPU / hard 2 GiB AS / 120 CPU s.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import time
import urllib.request
from urllib.parse import quote, urlsplit
import zipfile

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "docs/demos/cloth/benchmark"
CAP_BYTES = 256 << 20
SCENARIOS = ("sims_garment_anim_all", "sims_grasp_all_case1", "sims_collision_all_static_1k")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def _read_json(path, maximum=1 << 20):
    if path.stat().st_size > maximum:
        raise ValueError("Metadata file exceeds bounded size: " + str(path))
    return json.loads(path.read_text())


def _source_facts(rows):
    if not isinstance(rows, list) or len(rows) != 9:
        raise ValueError("Frozen source recipe must contain exactly nine files")
    result = {}
    for row in rows:
        path = row.get("path")
        size = row.get("size")
        lfs = row.get("lfs", {})
        if (
            not isinstance(path, str)
            or not re.fullmatch(
                r"sims_(?:garment_anim_all|grasp_all_case1|collision_all_static_1k)/sim_[0-9]{5}\.npz",
                path,
            )
            or path in result
            or type(size) is not int
            or not 1 <= size <= 64 << 20
            or not isinstance(lfs.get("oid"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", lfs["oid"])
            or lfs.get("size", size) != size
        ):
            raise ValueError("Invalid immutable source path, byte count or LFS hash")
        result[path] = dict(size=size, sha256=lfs["oid"])
    return result


def read_recipe(recipe_dir=RECIPE):
    recipe_dir = Path(recipe_dir)
    plan_path = recipe_dir / "frozen-selection.json"
    plan = _read_json(plan_path)
    rows = _read_json(recipe_dir / "source-files.json")
    provenance = _read_json(recipe_dir / "dataset-provenance.json")
    facts = _source_facts(rows)
    if (
        plan.get("schema") != 1
        or plan.get("status") != "split-frozen-before-encoding"
        or plan.get("repository") != "YuCrazing/ClothTransformer-dataset"
        or not isinstance(plan.get("revision"), str)
        or not re.fullmatch(r"[0-9a-f]{40}", plan["revision"])
        or plan.get("budget", {}).get("max_cumulative_download_bytes") != CAP_BYTES
        or not isinstance(plan.get("samples"), list)
        or len(plan["samples"]) != 9
    ):
        raise ValueError("Packaged recipe must retain the fixed nine-file experiment and256MiB cap")
    if (
        provenance.get("repository") != plan["repository"]
        or provenance.get("revision") != plan["revision"]
        or provenance.get("selection_sha256") != digest(plan_path)
    ):
        raise ValueError("Packaged provenance differs from frozen selection")
    samples = plan["samples"]
    if {s.get("path") for s in samples} != set(facts):
        raise ValueError("Frozen sample paths and immutable source facts differ")
    for scenario in SCENARIOS:
        group = [s for s in samples if s.get("scenario") == scenario]
        if sorted((s.get("rank"), s.get("split")) for s in group) != [
            (0, "calibration"),
            (1, "evaluation"),
            (2, "evaluation"),
        ]:
            raise ValueError(
                "Each scenario must preserve one calibration and two evaluation sequences"
            )
    for sample in samples:
        expected = hashlib.sha256((plan["seed"] + "|" + sample["path"]).encode()).hexdigest()
        if (
            sample.get("sample_rank_sha256") != expected
            or sample["path"].split("/")[0] != sample["scenario"]
        ):
            raise ValueError("Frozen sample rank identity changed")
    metadata_charge = provenance.get("charged_metadata_snapshot_bytes")
    if type(metadata_charge) is not int or not 0 <= metadata_charge <= 1 << 20:
        raise ValueError("Invalid fixed metadata snapshot charge")
    if sum(x["size"] for x in facts.values()) + metadata_charge > CAP_BYTES:
        raise ValueError("Frozen complete split exceeds the fixed cumulative download cap")
    return plan, rows, provenance


def _external(base):
    base = Path(base).resolve()
    if base == ROOT or base.is_relative_to(ROOT) or ROOT.is_relative_to(base):
        raise ValueError(
            "Raw dataset directory must be outside the source repository and its ancestors"
        )
    return base


def bootstrap(base, *, resume=False, recipe_dir=RECIPE):
    """Install local frozen recipe facts; never query or reselect the dataset."""
    base = _external(base)
    plan, rows, provenance = read_recipe(recipe_dir)
    manifest = base / "manifest.json"
    if manifest.exists() and _read_json(manifest, 4 << 20).get("status") == "complete":
        raise ValueError("Complete preparations are immutable; use --verify-only")
    if resume:
        if not (base / "download-ledger.json").is_file():
            raise ValueError("--resume requires the original partial download ledger")
        ledger = _read_json(base / "download-ledger.json", 4 << 20)
        if (
            ledger.get("selection_sha256") != digest(Path(recipe_dir) / "frozen-selection.json")
            or ledger.get("cap_bytes") != CAP_BYTES
            or not (base / "frozen-selection.json").is_file()
            or digest(base / "frozen-selection.json") != ledger["selection_sha256"]
            or _source_facts(_read_json(base / "metadata/selected-paths-info.json"))
            != _source_facts(rows)
        ):
            raise ValueError(
                "Partial ledger must have the same frozen selection, source hashes and256MiB cap"
            )
        return base
    if base.exists() and (not base.is_dir() or any(base.iterdir())):
        raise ValueError(
            "Data directory must be new or empty; partial ledgers require explicit --resume"
        )
    (base / "metadata").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(recipe_dir) / "frozen-selection.json", base / "frozen-selection.json")
    shutil.copyfile(
        Path(recipe_dir) / "source-files.json", base / "metadata/selected-paths-info.json"
    )
    shutil.copyfile(
        Path(recipe_dir) / "dataset-provenance.json", base / "metadata/dataset-provenance.json"
    )
    ledger = dict(
        schema=2,
        status="partial",
        selection_sha256=digest(base / "frozen-selection.json"),
        cap_bytes=CAP_BYTES,
        cumulative_received_body_bytes=0,
        actual_received_npz_bytes=0,
        actual_received_metadata_bytes=0,
        charged_metadata_snapshot_bytes=provenance["charged_metadata_snapshot_bytes"],
        cumulative_charged_download_bytes=provenance["charged_metadata_snapshot_bytes"],
        metadata_accounting=provenance.get("metadata_accounting"),
        downloads=[],
        invocations=[],
    )
    write_json(base / "download-ledger.json", ledger)
    return base


def prepare(base, *, resume=False, recipe_dir=RECIPE):
    """Bootstrap and prepare the fixed nine sources, or explicitly resume them."""
    base = bootstrap(base, resume=resume, recipe_dir=recipe_dir)
    plan, rows, provenance = read_recipe(recipe_dir)
    info = {row["path"]: row for row in rows}
    started = time.monotonic()
    ledger_path = base / "download-ledger.json"
    ledger = _read_json(ledger_path, 4 << 20)
    if (
        ledger.get("selection_sha256") != digest(base / "frozen-selection.json")
        or ledger.get("cap_bytes") != CAP_BYTES
    ):
        raise ValueError("Ledger selection or fixed cap changed")
    # Old partial ledgers include original metadata in their actual body total.
    # Fresh reproductions use local facts and charge those snapshots only to
    # the conservative budget counter, not to newly received HTTP bytes.
    legacy_metadata = sum(row["bytes"] for row in ledger.get("saved_metadata", []))
    ledger.setdefault(
        "charged_metadata_snapshot_bytes", provenance["charged_metadata_snapshot_bytes"]
    )
    ledger.setdefault("actual_received_metadata_bytes", legacy_metadata)
    ledger.setdefault(
        "actual_received_npz_bytes",
        sum(row.get("received_bytes", 0) for row in ledger.get("downloads", [])),
    )
    ledger.setdefault("cumulative_charged_download_bytes", ledger["cumulative_received_body_bytes"])
    if (
        ledger["charged_metadata_snapshot_bytes"] != provenance["charged_metadata_snapshot_bytes"]
        or not 0 <= ledger["cumulative_charged_download_bytes"] <= CAP_BYTES
        or len(ledger.get("downloads", [])) > 256
    ):
        raise ValueError(
            "Partial ledger metadata charge, received bytes or bounded history changed"
        )
    _check_ledger(ledger, plan, info, provenance)
    missing = sum(
        info[s["path"]]["size"] for s in plan["samples"] if not (base / "raw" / s["path"]).exists()
    )
    if ledger["cumulative_charged_download_bytes"] + missing > CAP_BYTES:
        raise ValueError(
            "Remaining complete pinned files no longer fit the fixed cumulative budget"
        )
    invocations = ledger.setdefault("invocations", [])
    if len(invocations) >= 256:
        raise ValueError("Partial ledger exceeds bounded invocation history")
    invocation = dict(
        id=time.time_ns(),
        mode="resume" if resume else "fresh",
        status="preparing",
        actual_new_download_bytes=0,
        charged_metadata_snapshot_bytes=ledger["charged_metadata_snapshot_bytes"],
    )
    invocations.append(invocation)
    write_json(ledger_path, ledger)
    try:
        manifest = _prepare_arrays(base, plan, info, ledger, started)
        invocation["status"] = "complete"
        ledger["status"] = "complete"
        return manifest
    except BaseException as error:
        invocation.update(status="failed", error_type=type(error).__name__, error=str(error))
        ledger["status"] = "partial"
        raise
    finally:
        invocation["elapsed_seconds"] = time.monotonic() - started
        write_json(ledger_path, ledger)


def _prepare_arrays(base, plan, info, ledger, started):
    import numpy as np

    plan_sha = digest(base / "frozen-selection.json")
    ledger_path = base / "download-ledger.json"
    manifest = dict(
        schema=1,
        status="preparing",
        repository=plan["repository"],
        revision=plan["revision"],
        dataset_url="https://huggingface.co/datasets/" + plan["repository"],
        selection=plan,
        selection_sha256=plan_sha,
        license="CC BY 4.0 according to official dataset card; underlying source assets may retain original terms",
        license_evidence="metadata/dataset-provenance.json",
        coordinate_unit="world units (no physical millimetre/metre calibration assumed)",
        up_axis="y",
        vertex_identity="zero-based source traj vertex index; no vertex selection or reordering",
        time_unit="seconds",
        timestep=1 / 60,
        topology="one fixed cloth triangle index array per sequence; all vertices and all 240 frames retained",
        compression_denominator="positions XYZ + actual timestamps + full visibility + unchanged triangle connectivity; source NPZ extras excluded",
        excluded_npz_fields="rest UVs, velocities, edges, collider geometry/velocity and redundant expanded collision triangle coordinates",
        normalized_budgets="Use dataset units for absolute epsilon; any bbox-relative epsilon must be recorded explicitly per clip",
        samples=[],
    )
    for sample in plan["samples"]:
        item = info[sample["path"]]
        filename = Path(sample["path"]).name
        name = sample["scenario"].removeprefix("sims_") + "__" + filename.removesuffix(".npz")
        local = base / "raw" / sample["scenario"] / filename
        local.parent.mkdir(parents=True, exist_ok=True)
        source_url = (
            "https://huggingface.co/datasets/"
            + plan["repository"]
            + "/resolve/"
            + plan["revision"]
            + "/"
            + quote(sample["path"], safe="/")
            + "?download=true"
        )
        expected_sha = item["lfs"]["oid"]
        prior = next(
            (
                r
                for r in ledger["downloads"]
                if r["path"] == sample["path"] and r.get("status") == "complete"
            ),
            None,
        )
        if local.exists():
            if local.stat().st_size != item["size"] or digest(local) != expected_sha:
                raise ValueError("Existing downloaded data failed immutable fingerprint")
            if prior is None:
                raise ValueError("Existing file has no charged download record")
        else:
            if ledger["cumulative_charged_download_bytes"] + item["size"] > ledger["cap_bytes"]:
                raise ValueError("Cumulative download budget exhausted; never raise it silently")
            request = urllib.request.Request(
                source_url, headers={"User-Agent": "trajectory-encoder-agent-bounded-benchmark/1"}
            )
            record = dict(
                path=sample["path"],
                source_url=source_url,
                expected_bytes=item["size"],
                expected_sha256=expected_sha,
                received_bytes=0,
                status="downloading",
            )
            ledger["downloads"].append(record)
            partial = local.with_suffix(".npz.partial")
            try:
                with urllib.request.urlopen(request, timeout=45) as response, partial.open(
                    "wb"
                ) as target:
                    record["etag"] = response.headers.get("ETag")
                    record["content_length"] = response.headers.get("Content-Length")
                    record["http_status"] = response.status
                    final_url = urlsplit(response.url)
                    record["resolved_host_and_path"] = final_url.netloc + final_url.path
                    while True:
                        remaining = (
                            ledger["cap_bytes"] - ledger["cumulative_charged_download_bytes"]
                        )
                        if remaining <= 0:
                            if record["received_bytes"] == item["size"]:
                                break
                            raise ValueError(
                                "Cumulative download cap exhausted before the pinned file ended"
                            )
                        chunk = response.read(min(1 << 20, remaining))
                        if not chunk:
                            break
                        record["received_bytes"] += len(chunk)
                        ledger["cumulative_received_body_bytes"] += len(chunk)
                        ledger["actual_received_npz_bytes"] += len(chunk)
                        ledger["cumulative_charged_download_bytes"] += len(chunk)
                        ledger["invocations"][-1]["actual_new_download_bytes"] += len(chunk)
                        if (
                            ledger["cumulative_charged_download_bytes"] > ledger["cap_bytes"]
                            or record["received_bytes"] > item["size"]
                        ):
                            raise ValueError(
                                "Network transfer exceeded pinned size or cumulative cap"
                            )
                        target.write(chunk)
                        write_json(ledger_path, ledger)
                actual_sha = digest(partial)
                if record["received_bytes"] != item["size"] or actual_sha != expected_sha:
                    raise ValueError(
                        "Downloaded bytes differ from official immutable LFS fingerprint"
                    )
                partial.replace(local)
                record.update(status="complete", sha256=actual_sha)
            except BaseException as error:
                record.update(status="failed", error=str(error))
                raise
            finally:
                write_json(ledger_path, ledger)
        with zipfile.ZipFile(local) as archive:
            entries = archive.infolist()
            if sum(i.file_size for i in entries) > 512 << 20 or len(entries) > 32:
                raise ValueError("Source NPZ decompression exceeds bounded schema preflight")
            schema = [
                {
                    "name": i.filename,
                    "uncompressed_bytes": i.file_size,
                    "compressed_bytes": i.compress_size,
                }
                for i in entries
            ]
        with np.load(local, allow_pickle=False) as z:
            positions_source = z["traj"]
            triangles = z["triangles"]
            if (
                positions_source.ndim != 3
                or positions_source.shape[0] != 240
                or positions_source.shape[2] != 3
                or positions_source.dtype != np.float32
                or positions_source.shape[1] > 8192
                or not np.all(np.isfinite(positions_source))
            ):
                raise ValueError("Unexpected finite float32 (240,vertices,3) source trajectories")
            vertices = positions_source.shape[1]
            if (
                triangles.ndim != 2
                or triangles.shape[1] != 3
                or triangles.dtype != np.int32
                or len(triangles) < 1
                or len(triangles) > 32768
                or np.any(triangles < 0)
                or np.any(triangles >= vertices)
                or np.any(np.diff(np.sort(triangles, axis=1), axis=1) == 0)
            ):
                raise ValueError("Unexpected valid int32 triangle connectivity")
            positions = np.ascontiguousarray(positions_source.transpose(1, 0, 2))
            triangles = np.ascontiguousarray(triangles)
        times = np.arange(240, dtype=np.float64) / 60
        valid = np.ones(positions.shape[:2], dtype=bool)
        target = base / "prepared" / name
        target.mkdir(parents=True, exist_ok=True)
        for filename, array in (
            ("X.npy", positions),
            ("times.npy", times),
            ("valid.npy", valid),
            ("triangles.npy", triangles),
        ):
            dst = target / filename
            if not dst.exists():
                np.save(dst, array, allow_pickle=False)
            check = np.load(dst, allow_pickle=False)
            if (
                check.dtype != array.dtype
                or check.shape != array.shape
                or not check.flags.c_contiguous
                or not np.array_equal(check.view(np.uint8), array.view(np.uint8))
            ):
                raise ValueError("Prepared output changed or failed source-dtype equality")
        low = positions.min(axis=(0, 1)).astype(float)
        high = positions.max(axis=(0, 1)).astype(float)
        record = dict(
            sample,
            id=name,
            source_url=source_url,
            source_npz_bytes=item["size"],
            source_npz_sha256=expected_sha,
            source_etag=prior.get("etag") if prior else ledger["downloads"][-1].get("etag"),
            source_local_path=str(local.resolve()),
            prepared_dir=str(target.resolve()),
            positions_path=str((target / "X.npy").resolve()),
            times_path=str((target / "times.npy").resolve()),
            valid_path=str((target / "valid.npy").resolve()),
            triangles_path=str((target / "triangles.npy").resolve()),
            shape=list(positions.shape),
            source_dtype=str(positions.dtype),
            frames=240,
            vertices=vertices,
            faces=len(triangles),
            visible_positions=int(valid.sum()),
            all_vertices_and_frames_retained=True,
            raw_coordinate_bytes=positions.nbytes,
            raw_timestamp_bytes=times.nbytes,
            raw_visibility_byte_mask_bytes=valid.nbytes,
            raw_triangle_index_bytes=triangles.nbytes,
            raw_strict_geometry_playback_bytes=positions.nbytes
            + times.nbytes
            + valid.nbytes
            + triangles.nbytes,
            bbox_min=low.tolist(),
            bbox_max=high.tolist(),
            bbox_diagonal=float(np.linalg.norm(high - low)),
            prepared_files={
                filename: dict(
                    bytes=(target / filename).stat().st_size, sha256=digest(target / filename)
                )
                for filename in ("X.npy", "times.npy", "valid.npy", "triangles.npy")
            },
            source_npz_members=schema,
        )
        manifest["samples"].append(record)
        manifest["status"] = "preparing"
        write_json(base / "manifest.json", manifest)
        print(
            json.dumps(
                {
                    "prepared": name,
                    "split": sample["split"],
                    "shape": list(positions.shape),
                    "faces": len(triangles),
                    "downloaded_total": ledger["cumulative_received_body_bytes"],
                }
            ),
            flush=True,
        )
        del positions, valid, positions_source, triangles, check
    manifest.update(
        status="complete",
        split_counts={
            s: sum(x["split"] == s for x in manifest["samples"])
            for s in ("calibration", "evaluation")
        },
        downloaded_body_bytes=ledger["cumulative_received_body_bytes"],
        actual_new_download_bytes=ledger["invocations"][-1]["actual_new_download_bytes"],
        charged_metadata_snapshot_bytes=ledger["charged_metadata_snapshot_bytes"],
        charged_download_bytes=ledger["cumulative_charged_download_bytes"],
        downloaded_npz_bytes=sum(x["source_npz_bytes"] for x in manifest["samples"]),
        download_cap_bytes=ledger["cap_bytes"],
        elapsed_seconds=time.monotonic() - started,
        resources=dict(
            one_cpu=True,
            affinity=sorted(os.sched_getaffinity(0)),
            hard_address_space_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
            cpu_seconds=resource.getrlimit(resource.RLIMIT_CPU)[0],
            wall_seconds=600,
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        ),
        preparation_script_sha256=digest(Path(__file__)),
    )
    write_json(base / "manifest.json", manifest)
    print(
        json.dumps(
            {
                "status": "complete",
                "samples": len(manifest["samples"]),
                "npz_bytes": manifest["downloaded_npz_bytes"],
                "total_downloaded_body_bytes": manifest["downloaded_body_bytes"],
                "actual_new_download_bytes": manifest["actual_new_download_bytes"],
                "charged_metadata_snapshot_bytes": manifest["charged_metadata_snapshot_bytes"],
                "charged_download_bytes": manifest["charged_download_bytes"],
                "manifest": str((base / "manifest.json").resolve()),
            }
        ),
        flush=True,
    )
    return manifest


def _check_ledger(ledger, plan, info, provenance):
    """Validate legacy/current budget accounting without mutating the ledger."""
    if (
        ledger.get("cap_bytes") != CAP_BYTES
        or ledger.get("selection_sha256") != provenance["selection_sha256"]
        or not isinstance(ledger.get("downloads"), list)
        or len(ledger["downloads"]) > 256
    ):
        raise ValueError("Download ledger differs from fixed recipe or cap")
    received = 0
    for row in ledger["downloads"]:
        item = info.get(row.get("path"))
        if (
            item is None
            or row.get("expected_bytes") != item["size"]
            or row.get("expected_sha256") != item["lfs"]["oid"]
            or type(row.get("received_bytes")) is not int
            or row["received_bytes"] < 0
        ):
            raise ValueError("Download ledger receipt differs from pinned source facts")
        received += row["received_bytes"]
    metadata_actual = ledger.get(
        "actual_received_metadata_bytes", sum(x["bytes"] for x in ledger.get("saved_metadata", []))
    )
    metadata_charge = ledger.get(
        "charged_metadata_snapshot_bytes", provenance["charged_metadata_snapshot_bytes"]
    )
    charged = ledger.get(
        "cumulative_charged_download_bytes", ledger.get("cumulative_received_body_bytes")
    )
    if (
        metadata_charge != provenance["charged_metadata_snapshot_bytes"]
        or charged != received + metadata_charge
        or not 0 <= charged <= CAP_BYTES
        or ledger.get("cumulative_received_body_bytes") != received + metadata_actual
    ):
        raise ValueError("Download ledger cumulative body bytes or metadata charge changed")
    return dict(
        actual_received_npz_bytes=received,
        actual_received_metadata_bytes=metadata_actual,
        charged_metadata_snapshot_bytes=metadata_charge,
        charged_download_bytes=charged,
    )


def verify_only(base, *, recipe_dir=RECIPE):
    """Read-only verification; never rewrite an original manifest or timings."""
    import numpy as np

    started = time.monotonic()
    base = _external(base)
    plan, rows, provenance = read_recipe(recipe_dir)
    info = {row["path"]: row for row in rows}
    manifest_path = base / "manifest.json"
    ledger_path = base / "download-ledger.json"
    manifest_sha = digest(manifest_path)
    ledger_sha = digest(ledger_path)
    manifest = _read_json(manifest_path, 4 << 20)
    ledger = _read_json(ledger_path, 4 << 20)
    if (
        manifest.get("status") != "complete"
        or manifest.get("repository") != plan["repository"]
        or manifest.get("revision") != plan["revision"]
        or manifest.get("selection") != plan
        or manifest.get("selection_sha256") != provenance["selection_sha256"]
        or digest(base / "frozen-selection.json") != provenance["selection_sha256"]
        or _source_facts(_read_json(base / "metadata/selected-paths-info.json"))
        != _source_facts(rows)
    ):
        raise ValueError("Completed preparation identity differs from the frozen recipe")
    accounting = _check_ledger(ledger, plan, info, provenance)
    for row in ledger.get("saved_metadata", []):
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "metadata":
            raise ValueError("Invalid saved metadata path")
        path = base / relative
        if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError("Original metadata snapshot fingerprint changed")
    if (base / "metadata/dataset-provenance.json").exists():
        if digest(base / "metadata/dataset-provenance.json") != digest(
            Path(recipe_dir) / "dataset-provenance.json"
        ):
            raise ValueError("Bootstrapped dataset provenance changed")
    elif digest(base / "metadata/dataset-card.md") != provenance["dataset_card_sha256"]:
        raise ValueError("Original official dataset-card fingerprint changed")
    records = {row["path"]: row for row in manifest.get("samples", [])}
    if len(records) != 9 or set(records) != set(info):
        raise ValueError("Prepared manifest sample identities changed")
    for sample in plan["samples"]:
        item = info[sample["path"]]
        record = records[sample["path"]]
        local = base / "raw" / sample["path"]
        if local.stat().st_size != item["size"] or digest(local) != item["lfs"]["oid"]:
            raise ValueError(
                "Raw source failed official immutable LFS fingerprint: " + sample["path"]
            )
        if not any(
            row["path"] == sample["path"]
            and row.get("status") == "complete"
            and row.get("sha256") == item["lfs"]["oid"]
            for row in ledger["downloads"]
        ):
            raise ValueError("Raw source has no charged complete download receipt")
        name = sample["scenario"].removeprefix("sims_") + "__" + Path(sample["path"]).stem
        if record.get("id") != name or record.get("split") != sample["split"]:
            raise ValueError("Prepared sample split or identity changed")
        with zipfile.ZipFile(local) as archive:
            members = archive.infolist()
            if len(members) > 32 or sum(row.file_size for row in members) > 512 << 20:
                raise ValueError("Pinned NPZ exceeds bounded decompression schema")
        with np.load(local, allow_pickle=False) as source:
            traj = source["traj"]
            faces = source["triangles"]
            if (
                traj.ndim != 3
                or traj.shape[0] != 240
                or traj.shape[2] != 3
                or traj.dtype != np.float32
                or traj.shape[1] > 8192
            ):
                raise ValueError("Pinned full trajectory schema changed")
            positions = np.ascontiguousarray(traj.transpose(1, 0, 2))
            faces = np.ascontiguousarray(faces)
        if list(positions.shape) != record.get("shape") or not record.get(
            "all_vertices_and_frames_retained"
        ):
            raise ValueError("Prepared array shape or complete-coverage claim changed")
        arrays = {
            "X.npy": positions,
            "times.npy": np.arange(240, dtype=np.float64) / 60,
            "valid.npy": np.ones(positions.shape[:2], bool),
            "triangles.npy": faces,
        }
        for filename, expected in arrays.items():
            path = base / "prepared" / name / filename
            witness = record.get("prepared_files", {}).get(filename, {})
            if path.stat().st_size != witness.get("bytes") or digest(path) != witness.get("sha256"):
                raise ValueError("Prepared file fingerprint changed: " + name + "/" + filename)
            actual = np.load(path, allow_pickle=False)
            if (
                actual.dtype != expected.dtype
                or actual.shape != expected.shape
                or not actual.flags.c_contiguous
                or not np.array_equal(actual.view(np.uint8), expected.view(np.uint8))
            ):
                raise ValueError(
                    "Prepared values no longer equal every original source vertex/frame"
                )
        del arrays, positions, traj, faces, actual, expected
    if digest(manifest_path) != manifest_sha or digest(ledger_path) != ledger_sha:
        raise ValueError("Manifest or ledger changed during read-only verification")
    return dict(
        status="verified",
        samples=9,
        raw_source_hashes_checked=9,
        prepared_file_hashes_checked=36,
        all_original_vertices_and_frames_verified=True,
        actual_new_download_bytes=0,
        original_manifest_sha256=manifest_sha,
        original_ledger_sha256=ledger_sha,
        original_preparation_elapsed_seconds=manifest.get("elapsed_seconds"),
        verification_elapsed_seconds=time.monotonic() - started,
        **accounting,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--verify-only",
        action="store_true",
        help="Read-only checks of the complete original preparation; no downloads or manifest/timing edits",
    )
    group.add_argument(
        "--resume",
        action="store_true",
        help="Resume only a charged partial ledger with this exact frozen plan and cap",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Bootstrap/validate the fixed recipe without any network request or raw data preparation",
    )
    args = parser.parse_args(argv)
    if args.verify_only and args.plan_only:
        parser.error("--verify-only cannot be combined with --plan-only")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    memory = 2 << 30
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    if hard != resource.RLIM_INFINITY:
        memory = min(memory, hard)
    cpu = 120
    hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
    if hard != resource.RLIM_INFINITY:
        cpu = min(cpu, hard)
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    signal.alarm(600)
    try:
        if args.verify_only:
            result = verify_only(args.data_dir)
        elif args.plan_only:
            base = bootstrap(args.data_dir, resume=args.resume)
            plan, rows, provenance = read_recipe()
            result = dict(
                status="plan-ready",
                samples=len(plan["samples"]),
                selected_npz_bytes=sum(row["size"] for row in rows),
                actual_new_download_bytes=0,
                charged_metadata_snapshot_bytes=provenance["charged_metadata_snapshot_bytes"],
                cap_bytes=CAP_BYTES,
                data_dir=str(base),
                next_step="Run again with --resume to fetch this frozen plan",
            )
        else:
            result = prepare(args.data_dir, resume=args.resume)
        if args.verify_only or args.plan_only:
            print(json.dumps(result, indent=2))
        return 0
    except (OSError, ValueError, MemoryError, TimeoutError, KeyError) as error:
        parser.exit(2, "prepare_cloth_data: " + str(error) + "\n")
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    raise SystemExit(main())
