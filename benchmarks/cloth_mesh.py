"""Frozen, subprocess-bounded full-field cloth mesh codec comparison.

Calibration: three clips at epsilon/initial-bbox-diagonal =5e-4. Evaluation:
six disjoint clips at ratios1e-4,5e-4,1e-3. Every candidate retains the full
timeline and every vertex. This is an explicit full-field codec tournament,
separate from the generic trajectory agent's bounded-pilot recommendation.

No NumPy or codec imports occur until process limits have been installed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
from trajectory_common import experiment_runtime as shared_runtime
import resource
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
RATIOS = {"calibration": (5e-4,), "evaluation": (1e-4, 5e-4, 1e-3)}
LIMITS = dict(
    one_cpu=True,
    hard_address_space_bytes=2 << 30,
    child_cpu_seconds=90,
    child_wall_seconds=120,
    max_work_bytes=256 << 20,
    batch_tracks=128,
    cumulative_experiment_wall_seconds=3600,
    cumulative_archive_bytes=768 << 20,
)


def _dump(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def source_hashes(root=ROOT):
    paths = [
        *shared_runtime.source_files(root),
        *sorted((root / "trajectory_codec").rglob("*.py")),
        *sorted((root / "trajectory_agent").glob("*.py")),
        root / "benchmarks/cloth_mesh.py",
    ]
    return {str(p.relative_to(root)): _sha(p) for p in paths}


def _limits(cpu_seconds=90):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    requested = LIMITS["hard_address_space_bytes"]
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    if hard != resource.RLIM_INFINITY:
        requested = min(requested, hard)
    resource.setrlimit(resource.RLIMIT_AS, (requested, requested))
    hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
    if hard != resource.RLIM_INFINITY:
        cpu_seconds = min(cpu_seconds, hard)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ.setdefault(
        "NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "trajectory-cloth-benchmark-numba")
    )


def validate_manifest(manifest):
    """Reject overlapping/duplicate source identities before any candidate runs."""
    if manifest.get("status") != "complete" or not isinstance(manifest.get("samples"), list):
        raise ValueError("A complete prepared-data manifest is required")
    ids, source_files = set(), set()
    counts = {"calibration": 0, "evaluation": 0}
    for row in manifest["samples"]:
        if row.get("split") not in counts or not isinstance(row.get("id"), str):
            raise ValueError("Every clip requires an explicit calibration/evaluation split and ID")
        if row["id"] in ids or row.get("source_npz_sha256") in source_files:
            raise ValueError("Calibration/evaluation source identities overlap or repeat")
        if not isinstance(row.get("source_npz_sha256"), str) or len(row["source_npz_sha256"]) != 64:
            raise ValueError("A source NPZ SHA-256 is required")
        if row.get("all_vertices_and_frames_retained") is not True:
            raise ValueError("Benchmark requires every original vertex and frame")
        ids.add(row["id"])
        source_files.add(row["source_npz_sha256"])
        counts[row["split"]] += 1
    if counts != {"calibration": 3, "evaluation": 6}:
        raise ValueError("Frozen benchmark requires three calibration and six evaluation clips")
    return counts


def calibration_exclusions(report, expected_source):
    if report.get("split") != "calibration" or report.get("status") != "complete":
        raise ValueError("Evaluation requires a completed calibration report")
    if (
        report.get("source_sha256_start") != expected_source
        or report.get("source_sha256_end") != expected_source
    ):
        raise ValueError("Calibration source identity differs; do not mix codec revisions")
    failed = {}
    for row in report.get("rows", []):
        if row.get("status") == "budget_failure":
            failed.setdefault(row["label"], []).append(row["trial_id"])
    return {
        label: dict(reason="budget failure in at least one calibration clip", trials=ids)
        for label, ids in failed.items()
    }


def _prepared_record(row):
    import numpy as np

    files = {
        name: Path(row[key]).resolve()
        for name, key in (
            ("X.npy", "positions_path"),
            ("times.npy", "times_path"),
            ("triangles.npy", "triangles_path"),
        )
    }
    for name, p in files.items():
        if _sha(p) != row["prepared_files"][name]["sha256"]:
            raise ValueError("Prepared input identity changed: " + str(p))
    x = np.load(files["X.npy"], mmap_mode="r", allow_pickle=False)
    clock = np.load(files["times.npy"], mmap_mode="r", allow_pickle=False)
    faces = np.load(files["triangles.npy"], mmap_mode="r", allow_pickle=False)
    if x.shape != tuple(row["shape"]) or x.dtype != np.float32 or x.ndim != 3 or x.shape[2] != 3:
        raise ValueError("Prepared float32 trajectory shape differs from the fixed manifest")
    if (
        clock.shape != (x.shape[1],)
        or clock.dtype != np.float64
        or faces.shape != (row["faces"], 3)
        or faces.dtype.kind not in "iu"
    ):
        raise ValueError("Prepared mesh times/connectivity differ from the fixed manifest")
    initial = x[:, 0].astype(np.float64)
    if not np.all(np.isfinite(initial)):
        raise ValueError("Initial mesh contains a nonfinite coordinate")
    extent = np.max(initial, axis=0) - np.min(initial, axis=0)
    scale = float(np.hypot.reduce(extent))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Initial mesh bounding-box diagonal must be finite and positive")
    return dict(
        id=row["id"],
        scenario=row["scenario"],
        split=row["split"],
        source_npz_sha256=row["source_npz_sha256"],
        shape=list(x.shape),
        faces=int(len(faces)),
        initial_bbox_diagonal=scale,
        initial_bbox_min=initial.min(axis=0).tolist(),
        initial_bbox_max=initial.max(axis=0).tolist(),
        raw_coordinate_bytes=int(x.nbytes),
        raw_geometry_bytes=int(x.nbytes + clock.nbytes + faces.size * 4),
        files={
            name: dict(path=str(p), sha256=row["prepared_files"][name]["sha256"])
            for name, p in files.items()
        },
    )


def make_protocol(data_manifest, split, *, calibration_report=None):
    from trajectory_agent.mesh import CANDIDATES

    path = Path(data_manifest).resolve()
    manifest = json.loads(path.read_text())
    validate_manifest(manifest)
    sources = source_hashes()
    candidates = copy.deepcopy(CANDIDATES)
    if len(candidates) != 11 or len({c["label"] for c in candidates}) != 11:
        raise ValueError("Review protocol after changing the fixed eleven mesh policies")
    excluded, calibration_debit, archive_debit = {}, 0.0, 0
    cal_id = None
    if calibration_report is not None:
        if split != "evaluation":
            raise ValueError("Calibration report applies only to evaluation")
        cal_path = Path(calibration_report).resolve()
        cal = json.loads(cal_path.read_text())
        excluded = calibration_exclusions(cal, sources)
        if cal["protocol"]["data_manifest_sha256"] != _sha(path):
            raise ValueError("Calibration used a different prepared-data manifest")
        if cal["protocol"]["limits"] != LIMITS:
            raise ValueError("Calibration resource protocol differs")
        calibration_debit = float(cal["elapsed_seconds"])
        archive_debit = int(cal["archive_bytes"])
        cal_id = dict(
            path=str(cal_path), sha256=_sha(cal_path), protocol_sha256=cal["protocol_sha256"]
        )
    active = [c for c in candidates if c["label"] not in excluded]
    if not active:
        raise ValueError("No eligible policies remain after calibration budgets")
    samples = [_prepared_record(r) for r in manifest["samples"] if r["split"] == split]
    protocol = dict(
        schema=1,
        split=split,
        seed=manifest["selection"]["seed"],
        data_manifest_path=str(path),
        data_manifest_sha256=_sha(path),
        dataset_repository=manifest["repository"],
        dataset_revision=manifest["revision"],
        coordinate_unit=manifest["coordinate_unit"],
        up_axis=manifest.get("up_axis", "y"),
        scale_rule="Euclidean diagonal of the complete source mesh bounding box at frame0; no full-sequence scale fitting",
        epsilon_ratios=list(RATIOS[split]),
        limits=copy.deepcopy(LIMITS),
        samples=samples,
        all_candidates=candidates,
        candidates=active,
        excluded_after_calibration=excluded,
        calibration_report=cal_id,
        calibration_elapsed_debit_seconds=calibration_debit,
        calibration_archive_debit_bytes=archive_debit,
        source_sha256=sources,
        measurement_scope="full-field finite candidate tournament, not the generic agent's pilot selector",
        native_policy_scope="independent 128-track native packets; every vertex and original time; no dropping",
        mesh_graph_scope="one whole-field bounded fixed-connectivity BFS graph; different model scope is explicit",
        byte_objective="complete .mtrc bytes including native framing, faces, timestamps and metadata",
        raw_denominator="float32 XYZ + float64 timestamps + one uint32 triangle array; no NPZ velocities/colliders/other extras",
        warmup="one tiny deterministic 4x4 mesh,12frames, same policy, excluded from candidate timings but included in process budgets",
        versions={
            "python": sys.version,
            "platform": sys.platform,
            **{
                name: importlib.metadata.version(name)
                for name in ("numpy", "scipy", "numba", "zstandard", "threadpoolctl")
            },
        },
    )
    return protocol


def trial_specs(protocol):
    result = []
    for sample in protocol["samples"]:
        for ratio in protocol["epsilon_ratios"]:
            for candidate in protocol["candidates"]:
                result.append(
                    dict(
                        trial_id=f"{len(result):04d}-{sample['id']}-{ratio:g}-{candidate['label']}",
                        sample=sample,
                        epsilon_ratio=ratio,
                        epsilon=sample["initial_bbox_diagonal"] * ratio,
                        **candidate,
                    )
                )
    return result


def _warmup():
    import numpy as np

    side = 4
    xx, yy = np.meshgrid(np.arange(side), np.arange(side), indexing="xy")
    seed = np.c_[xx.ravel() / 3, yy.ravel() / 3, np.zeros(side * side)]
    clock = np.linspace(0, 1, 12, dtype=np.float64)
    x = seed[:, None] + np.c_[clock * 0.07, clock**2 * 0.11, np.sin(clock) * 0.03][None]
    faces = []
    for j in range(side - 1):
        for i in range(side - 1):
            a = j * side + i
            faces.extend([[a, a + 1, a + side], [a + 1, a + side + 1, a + side]])
    return x.astype(np.float32), clock, np.asarray(faces, dtype=np.uint32)


def worker(request_path):
    _limits(LIMITS["child_cpu_seconds"])
    request = json.loads(Path(request_path).read_text())
    row_path = Path(request["row_path"])
    trial = request["trial"]
    result = {
        k: trial[k] for k in ("trial_id", "label", "method", "options", "epsilon", "epsilon_ratio")
    }
    result.update(
        sample_id=trial["sample"]["id"],
        status="error",
        complete_bytes=None,
        warmup_seconds=None,
        candidate_seconds=None,
        protocol_sha256=request["protocol_sha256"],
    )
    begin = time.monotonic()
    try:
        before = source_hashes()
        result["source_fingerprint_before"] = _identity(before)
        if before != request["source_sha256"]:
            raise RuntimeError("Source changed before candidate trial")
        import numpy as np
        from trajectory_agent.mesh import encode_candidate

        clock0 = time.monotonic()
        warm_x, warm_t, warm_faces = _warmup()
        encode_candidate(
            warm_x,
            warm_t,
            warm_faces,
            0.001,
            trial["method"],
            trial["options"],
            batch_tracks=128,
            max_work_bytes=LIMITS["max_work_bytes"],
        )
        result["warmup_seconds"] = time.monotonic() - clock0
        sample = trial["sample"]
        for item in sample["files"].values():
            if _sha(item["path"]) != item["sha256"]:
                raise RuntimeError("Prepared source array changed before trial")
        x = np.load(sample["files"]["X.npy"]["path"], mmap_mode="r", allow_pickle=False)
        clock = np.load(sample["files"]["times.npy"]["path"], mmap_mode="r", allow_pickle=False)
        faces = np.load(sample["files"]["triangles.npy"]["path"], mmap_mode="r", allow_pickle=False)
        clock0 = time.monotonic()
        blob, metrics = encode_candidate(
            x,
            clock,
            faces,
            trial["epsilon"],
            trial["method"],
            trial["options"],
            batch_tracks=128,
            max_work_bytes=LIMITS["max_work_bytes"],
        )
        result["candidate_seconds"] = time.monotonic() - clock0
        if (
            metrics.get("audit_passed") is not True
            or metrics.get("full_coverage") is not True
            or metrics.get("complete_bytes") != len(blob)
            or metrics.get("source_shape") != sample["shape"]
            or metrics.get("raw_geometry_bytes") != sample["raw_geometry_bytes"]
            or not math.isfinite(metrics.get("max_error", float("nan")))
            or metrics["max_error"] > trial["epsilon"]
        ):
            raise ValueError(
                "Complete decoded mesh failed benchmark quality/identity/accounting checks"
            )
        after = source_hashes()
        result["source_fingerprint_after"] = _identity(after)
        if after != before:
            raise RuntimeError("Source changed during candidate trial")
        for item in sample["files"].values():
            if _sha(item["path"]) != item["sha256"]:
                raise RuntimeError("Prepared source array changed during trial")
        if len(blob) > request["remaining_archive_bytes"]:
            raise MemoryError("Complete archive would exceed cumulative768MiB archive cap")
        output = Path(request["archive_path"])
        partial = output.with_suffix(".mtrc.partial")
        with partial.open("xb") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        os.link(partial, output)
        partial.unlink()
        result.update(
            status="pass",
            complete_bytes=len(blob),
            archive_sha256=_sha(output),
            archive_path=str(output),
            metrics=metrics,
            raw_geometry_bytes=sample["raw_geometry_bytes"],
            raw_to_complete_ratio=sample["raw_geometry_bytes"] / len(blob),
        )
    except MemoryError as error:
        result.update(status="budget_failure", error_type=type(error).__name__, error=str(error))
    except OSError as error:
        result.update(
            status="budget_failure" if error.errno in (12, 27, 28) else "error",
            error_type=type(error).__name__,
            error=str(error),
        )
    except Exception as error:
        result.update(error_type=type(error).__name__, error=str(error))
    finally:
        result.update(
            process_seconds=time.monotonic() - begin,
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            affinity=sorted(os.sched_getaffinity(0)),
            hard_address_space_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
            cpu_seconds=resource.getrusage(resource.RUSAGE_SELF).ru_utime
            + resource.getrusage(resource.RUSAGE_SELF).ru_stime,
        )
        _dump(row_path, result)
    return 0 if result["status"] == "pass" else 2


def summarize(protocol, rows):
    """Pick exact complete-packet witnesses; partial/failed bytes never win."""
    grouped = {}
    for row in rows:
        grouped.setdefault((row["sample_id"], row["epsilon_ratio"]), []).append(row)
    selected = []
    for sample in protocol["samples"]:
        for ratio in protocol["epsilon_ratios"]:
            options = [r for r in grouped.get((sample["id"], ratio), []) if r["status"] == "pass"]
            winner = min(options, key=lambda r: r["complete_bytes"]) if options else None
            selected.append(
                dict(
                    sample_id=sample["id"],
                    epsilon_ratio=ratio,
                    epsilon=sample["initial_bbox_diagonal"] * ratio,
                    selected_label=winner["label"] if winner else None,
                    complete_bytes=winner["complete_bytes"] if winner else None,
                    trial_id=winner["trial_id"] if winner else None,
                    raw_geometry_bytes=sample["raw_geometry_bytes"],
                    raw_to_complete_ratio=sample["raw_geometry_bytes"] / winner["complete_bytes"]
                    if winner
                    else None,
                )
            )
    aggregates = []
    for ratio in protocol["epsilon_ratios"]:
        for candidate in protocol["candidates"]:
            group = [
                r for r in rows if r["epsilon_ratio"] == ratio and r["label"] == candidate["label"]
            ]
            passing = [r for r in group if r["status"] == "pass"]
            all_pass = len(passing) == len(protocol["samples"])
            raw = sum(s["raw_geometry_bytes"] for s in protocol["samples"])
            total = sum(r["complete_bytes"] for r in passing) if all_pass else None
            aggregates.append(
                dict(
                    epsilon_ratio=ratio,
                    label=candidate["label"],
                    passing_clips=len(passing),
                    expected_clips=len(protocol["samples"]),
                    all_clips_passed=all_pass,
                    complete_bytes=total,
                    raw_geometry_bytes=raw,
                    raw_to_complete_ratio=raw / total if total else None,
                )
            )
        group = [r for r in selected if r["epsilon_ratio"] == ratio]
        all_pass = all(r["selected_label"] is not None for r in group)
        total = sum(r["complete_bytes"] for r in group) if all_pass else None
        raw = sum(r["raw_geometry_bytes"] for r in group)
        aggregates.append(
            dict(
                epsilon_ratio=ratio,
                label="full-field-tournament",
                passing_clips=sum(r["selected_label"] is not None for r in group),
                expected_clips=len(group),
                all_clips_passed=all_pass,
                complete_bytes=total,
                raw_geometry_bytes=raw,
                raw_to_complete_ratio=raw / total if total else None,
            )
        )
    return selected, aggregates


def run(args):
    started = time.monotonic()
    _limits(3600)
    protocol = make_protocol(
        args.data_manifest, args.split, calibration_report=args.calibration_report
    )
    protocol_id = _identity(protocol)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "report.json"
    previous_elapsed = 0.0
    report = dict(
        schema=1,
        status="running",
        split=args.split,
        protocol=protocol,
        protocol_sha256=protocol_id,
        source_sha256_start=protocol["source_sha256"],
        source_sha256_end=None,
        rows=[],
        elapsed_seconds=0.0,
        archive_bytes=0,
    )
    if any(output.iterdir()):
        if not args.resume or not report_path.exists():
            raise ValueError(
                "Use a fresh output directory, or --resume with an identical frozen protocol"
            )
        report = json.loads(report_path.read_text())
        if report.get("protocol_sha256") != protocol_id or report.get("protocol") != protocol:
            raise ValueError("Resume protocol, data or source identity differs")
        previous_elapsed = float(report["elapsed_seconds"])
        for row in report["rows"]:
            if row["status"] == "pass":
                p = Path(row["archive_path"])
                if p.stat().st_size != row["complete_bytes"] or _sha(p) != row["archive_sha256"]:
                    raise ValueError("Resume archive witness changed")
    else:
        _dump(output / "protocol.json", protocol)
        _dump(report_path, report)  # Frozen before the first warmup or score.
    specs = trial_specs(protocol)
    done = {r["trial_id"] for r in report["rows"]}
    deadline_debit = protocol["calibration_elapsed_debit_seconds"] + previous_elapsed
    archive_debit = protocol["calibration_archive_debit_bytes"]
    try:
        for trial in specs:
            if trial["trial_id"] in done:
                continue
            if source_hashes() != protocol["source_sha256"]:
                raise RuntimeError("Source changed during benchmark")
            remaining = (
                LIMITS["cumulative_experiment_wall_seconds"]
                - deadline_debit
                - (time.monotonic() - started)
            )
            if remaining <= 0:
                report["status"] = "budget_exhausted"
                report["stop_reason"] = "cumulative experiment wall limit"
                break
            archive_bytes = sum(
                r["complete_bytes"] for r in report["rows"] if r["status"] == "pass"
            )
            remaining_bytes = LIMITS["cumulative_archive_bytes"] - archive_debit - archive_bytes
            if remaining_bytes <= 0:
                report["status"] = "budget_exhausted"
                report["stop_reason"] = "cumulative archive disk cap"
                break
            rowdir = output / "rows" / trial["trial_id"]
            rowdir.mkdir(parents=True, exist_ok=False)
            request = dict(
                trial=trial,
                protocol_sha256=protocol_id,
                source_sha256=protocol["source_sha256"],
                row_path=str(rowdir / "row.json"),
                archive_path=str(rowdir / "native.mtrc"),
                remaining_archive_bytes=remaining_bytes,
            )
            _dump(rowdir / "request.json", request)
            wall_limit = min(LIMITS["child_wall_seconds"], remaining)
            before = time.monotonic()
            try:
                child = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "benchmarks.cloth_mesh",
                        "--_worker",
                        str(rowdir / "request.json"),
                    ],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=wall_limit,
                )
                (rowdir / "child.log").write_text(child.stdout + child.stderr)
                if (rowdir / "row.json").exists():
                    row = json.loads((rowdir / "row.json").read_text())
                else:
                    limited = child.returncode in (-signal.SIGKILL, -signal.SIGXCPU)
                    row = dict(
                        status="budget_failure" if limited else "process_failure",
                        complete_bytes=None,
                        error=f"Child exited with code{child.returncode}; no row record",
                        returncode=child.returncode,
                    )
            except subprocess.TimeoutExpired as error:
                (rowdir / "child.log").write_text(
                    (error.stdout or b"").decode(errors="replace")
                    if isinstance(error.stdout, bytes)
                    else error.stdout or ""
                )
                row = dict(
                    status="budget_failure",
                    complete_bytes=None,
                    error="Child wall deadline exceeded",
                    wall_limit_seconds=wall_limit,
                )
            row.update(
                {
                    k: trial[k]
                    for k in ("trial_id", "label", "method", "options", "epsilon", "epsilon_ratio")
                }
            )
            row.update(
                sample_id=trial["sample"]["id"], process_wall_seconds=time.monotonic() - before
            )
            if row["status"] != "pass":
                row["complete_bytes"] = None
                for p in (rowdir / "native.mtrc", rowdir / "native.mtrc.partial"):
                    if p.exists():
                        p.unlink()
            _dump(rowdir / "row.json", row)
            report["rows"].append(row)
            report["archive_bytes"] = sum(
                r["complete_bytes"] for r in report["rows"] if r["status"] == "pass"
            )
            report["elapsed_seconds"] = previous_elapsed + time.monotonic() - started
            report["selected"], report["aggregates"] = summarize(protocol, report["rows"])
            _dump(report_path, report)
            print(
                json.dumps(
                    dict(
                        trial_id=row["trial_id"],
                        status=row["status"],
                        bytes=row["complete_bytes"],
                        process_seconds=row["process_wall_seconds"],
                        progress=f"{len(report['rows'])}/{len(specs)}",
                    )
                ),
                flush=True,
            )
        else:
            report["status"] = "complete"
    except BaseException as error:
        report.update(status="incomplete", stop_reason=str(error))
        raise
    finally:
        report["elapsed_seconds"] = previous_elapsed + time.monotonic() - started
        report["source_sha256_end"] = source_hashes()
        if report["source_sha256_end"] != protocol["source_sha256"]:
            report.update(status="incomplete", stop_reason="Source changed during measurements")
        report["remaining_trials"] = len(specs) - len(report["rows"])
        report["selected"], report["aggregates"] = summarize(protocol, report["rows"])
        _dump(report_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-manifest", type=Path)
    parser.add_argument("--split", choices=("calibration", "evaluation"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--calibration-report", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--_worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args._worker is not None:
        return worker(args._worker)
    if args.data_manifest is None or args.split is None or args.output_dir is None:
        parser.error("--data-manifest, --split and --output-dir are required")
    try:
        report = run(args)
    except (ValueError, RuntimeError, OSError, MemoryError) as error:
        parser.exit(2, "cloth-mesh: " + str(error) + "\n")
    print(
        json.dumps(
            dict(status=report["status"], report=str((args.output_dir / "report.json").resolve()))
        )
    )
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
