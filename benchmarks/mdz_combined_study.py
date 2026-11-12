"""Measure one fixed Morton+lattice+MDZ composition on the frozen cloth cases.

Three calibration clips gate eligibility; the single predeclared configuration
then uses all six already-seen evaluation clips at the three original bounds.
"""

from __future__ import annotations
import argparse, fcntl, hashlib, json, math, os, resource, time
from pathlib import Path
from benchmarks import trajectory_baselines as base
from trajectory_common import experiment_runtime as runtime
from trajectory_common.contracts import MESH_CONTRACT

ROOT = Path(__file__).resolve().parents[1]
METHOD = "combined"
PROFILE = "morton-lattice"
LIMITS = dict(runtime.REFERENCE_LIMITS)


def source_hashes():
    result = base.source_hashes()
    for name in (
        "trajectory_codec/author/reference_mdz_models.py",
        "trajectory_codec/author/reference_mdz_ordered.py",
        "trajectory_codec/author/reference_mdz_pipeline.py",
        "trajectory_codec/author/reference_mdz_ordered_models.py",
        "benchmarks/mdz_combined_study.py",
    ):
        result[name] = base.sha(ROOT / name)
    return result


def worker(path):
    runtime.install_limits(True, limits=LIMITS)
    from benchmarks.cloth_mesh import _prepared_record
    from trajectory_codec.author import reference_mdz_ordered_models as codec
    import numpy as np

    q = json.loads(path.read_text())
    out = Path(q["trial_dir"])
    sample = q["sample"]
    start = time.monotonic()
    before = source_hashes()
    phase = 'preflight'
    try:
        if before != q["source_sha256"] or q["method"] != METHOD or q["profile"] != PROFILE:
            raise ValueError("Frozen configuration changed")
        _prepared_record(sample)
        x = np.load(sample["positions_path"], mmap_mode="r", allow_pickle=False)
        times = np.load(sample["times_path"], allow_pickle=False)
        faces = np.load(sample["triangles_path"], allow_pickle=False)
        phase = 'encode-decode-audit'
        blob, metrics = codec.encode_candidate(
            x,
            times,
            faces,
            q["epsilon"],
            binary=Path(q["binary"]),
            profile=PROFILE,
            author_commit=q["author_commit"],
            max_work_bytes=LIMITS["max_work_bytes"],
            wall_seconds=88,
        )
        if (
            not metrics.get("audit_passed")
            or not metrics.get("full_coverage")
            or not math.isfinite(metrics["max_error"])
            or metrics["max_error"] > q["epsilon"]
            or metrics["complete_bytes"] != len(blob)
            or metrics["source_shape"] != list(x.shape)
            or metrics["visible_samples"] != x.shape[0] * x.shape[1]
        ):
            raise ValueError("Full source-dtype geometry audit failed")
        if source_hashes() != before or base.sha(q["binary"]) != q["binary_sha256"]:
            raise ValueError("Source/binary changed during trial")
        for name, key in (
            ("X.npy", "positions_path"),
            ("times.npy", "times_path"),
            ("triangles.npy", "triangles_path"),
        ):
            if base.sha(sample[key]) != sample["prepared_files"][name]["sha256"]:
                raise ValueError("Prepared source changed")
        phase = 'artifact'
        target = out / "native.reference"
        target.write_bytes(blob)
        own, child = (
            resource.getrusage(resource.RUSAGE_SELF),
            resource.getrusage(resource.RUSAGE_CHILDREN),
        )
        row = dict(
            status="pass",
            complete_bytes=len(blob),
            archive_path=str(target),
            archive_sha256=hashlib.sha256(blob).hexdigest(),
            metrics=metrics,
            elapsed_seconds=time.monotonic() - start,
            cpu_seconds=own.ru_utime + own.ru_stime + child.ru_utime + child.ru_stime,
            max_individual_process_rss_mib=max(own.ru_maxrss, child.ru_maxrss) / 1024,
            source_sha256_before=before,
            source_sha256_after=source_hashes(),
        )
    except Exception as error:
        row = dict(
            status="budget_failure" if isinstance(error, (MemoryError, TimeoutError)) else "failed",
            complete_bytes=None,
            error_type=type(error).__name__,
            error=str(error),
            elapsed_seconds=time.monotonic() - start,
        )
    row = runtime.record_worker_result(row, contract_id=MESH_CONTRACT, phase=phase)
    base.dump(out / "result.json", row)
    return 0 if row["status"] == "pass" else 2


def run(args):
    runtime.install_limits(limits=LIMITS)
    started = time.monotonic()
    out = args.output_dir.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Output must be new or empty")
    out.mkdir(parents=True, exist_ok=True)
    from benchmarks.cloth_mesh import _prepared_record, validate_manifest
    from trajectory_codec.author import (
        reference_mdz as mdz_reference,
        reference_mdz_ordered_models as mdz_ordered_models,
    )

    data = json.loads(args.data_manifest.read_text())
    validate_manifest(data)
    reference = json.loads(args.reference_study.read_text())
    previous = json.loads(args.hybrid_study.read_text())
    if (
        reference["status"] != "complete"
        or not reference["all_evaluation_passed"]
        or not reference["source_unchanged"]
        or not all(reference["binary_unchanged"].values())
        or previous["status"] != "complete"
        or not previous["all_evaluation_passed"]
        or not previous["source_unchanged"]
        or not previous["binary_unchanged"]
        or not previous["evidence_unchanged"]
    ):
        raise ValueError("Need complete unchanged reference studies")
    if (
        previous["protocol"]["reference_study_sha256"] != base.sha(args.reference_study)
        or previous["protocol"]["data_manifest_sha256"] != base.sha(args.data_manifest)
        or reference["protocol"]["data_manifest_sha256"] != base.sha(args.data_manifest)
    ):
        raise ValueError("Reference data differs")
    author = json.loads(args.mdz_author.read_text())
    binary = args.mdz_binary.resolve(strict=True)
    digest = base.sha(binary)
    if (
        author["author_commit"] != mdz_reference.AUTHOR_COMMIT
        or author["binary_sha256"] != digest
        or previous["protocol"]["binary_sha256"] != digest
    ):
        raise ValueError("Author binary differs")
    # Only orchestration and the new combined mode change. The numerical
    # standalone MDZ/model/ordering adapters must match the earlier study.
    for name in (
        "trajectory_codec/author/reference_mdz.py",
        "trajectory_codec/author/reference_mdz_models.py",
        "trajectory_codec/author/reference_mdz_ordered.py",
    ):
        if base.sha(ROOT / name) != previous["protocol"]["source_sha256"][name]:
            raise ValueError("Earlier algorithm source changed")
    if tuple(mdz_ordered_models.PROFILES) != (PROFILE,):
        raise ValueError("Expected one predeclared profile")
    old = {s["id"]: s for s in previous["protocol"]["samples"]}
    samples = []
    for sample in data["samples"]:
        verified = _prepared_record(sample)
        frozen = old[sample["id"]]
        if (
            verified["initial_bbox_diagonal"] != frozen["initial_bbox_diagonal"]
            or verified["shape"] != frozen["shape"]
        ):
            raise ValueError("Prepared geometry differs")
        samples.append(
            dict(
                sample,
                initial_bbox_diagonal=frozen["initial_bbox_diagonal"],
                raw_geometry_bytes=frozen["raw_geometry_bytes"],
            )
        )
    sources = source_hashes()
    entry = dict(
        binary=str(binary), binary_sha256=digest, author_commit=mdz_reference.AUTHOR_COMMIT
    )
    protocol = dict(
        schema=1,
        data_manifest_sha256=base.sha(args.data_manifest),
        reference_study_sha256=base.sha(args.reference_study),
        hybrid_study_sha256=base.sha(args.hybrid_study),
        reference_native_evaluation_sha256=reference["protocol"]["native_evaluation_sha256"],
        samples=samples,
        source_sha256=sources,
        limits=LIMITS,
        author_manifest_sha256=base.sha(args.mdz_author),
        **entry,
        profiles={METHOD: [PROFILE]},
        modules={METHOD: "trajectory_codec.author.reference_mdz_ordered_models"},
        inner_mdz_profile="adp-full",
        calibration_epsilon_ratio=0.0005,
        evaluation_epsilon_ratios=list(base.RATIOS),
        selection_rule="One fixed configuration; all three calibration clips must pass before evaluation; no profile tuning",
        transform_order="Morton keys from original positions; reorder positions/remap faces; fit serialized lattice; authored MDZ codes decoded-model corrections; restore original IDs",
        evidence_scope="Same already-seen six cloth clips, not unseen-data generalization or a new authored MDZ algorithm",
        byte_scope="Complete lossless int32 permutation, lattice model, authored MDZ residual streams/settings/seeds, exact times, one topology and all mode headers",
    )
    base.dump(out / "protocol.json", protocol)
    rows = []
    report = dict(
        schema=1,
        status="running",
        protocol=protocol,
        protocol_sha256=base.identity(protocol),
        rows=rows,
        selections={},
        skipped_evaluation={},
        expected_calibration_rows=3,
        maximum_evaluation_rows=18,
    )

    def checkpoint():
        report["elapsed_seconds"] = time.monotonic() - started
        report["complete_archive_bytes"] = sum(r.get("complete_bytes") or 0 for r in rows)
        report["aggregates"] = [base.aggregate(rows, samples, METHOD, q) for q in base.RATIOS]
        base.dump(out / "report.json", report)

    def perform(sample, ratio):
        if time.monotonic() - started + 90 > LIMITS["study_wall_seconds"]:
            raise TimeoutError("Cumulative study deadline")
        if (
            sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
            + LIMITS["trial_disk_reserve_bytes"]
            > LIMITS["study_disk_cap_bytes"]
        ):
            raise MemoryError("Study disk reserve exhausted")
        if source_hashes() != sources or base.sha(binary) != digest:
            raise ValueError("Frozen source/binary changed")
        with base.LOCK.open("a") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() - started + 90 > LIMITS["study_wall_seconds"]:
                        raise TimeoutError("Heavy-job lock deadline")
                    time.sleep(0.2)
            row = runtime.run_trial(
                out,
                len(rows),
                METHOD,
                PROFILE,
                sample,
                ratio,
                entry,
                sources,
                root=ROOT,
                limits=LIMITS,
                worker_module="benchmarks.mdz_combined_study",
            )
        rows.append(row)
        checkpoint()
        print(
            json.dumps(
                dict(
                    trial=row["trial_id"],
                    status=row["status"],
                    bytes=row.get("complete_bytes"),
                    wall=row["process_wall_seconds"],
                )
            ),
            flush=True,
        )

    try:
        for sample in samples:
            if sample["split"] == "calibration":
                perform(sample, 0.0005)
        ids = [s["id"] for s in samples if s["split"] == "calibration"]
        selection = base.select_profile(rows, METHOD, ids, (PROFILE,))
        report["selections"] = {METHOD: selection}
        base.dump(out / "calibration-selection.json", report["selections"])
        report["selection_sha256"] = base.sha(out / "calibration-selection.json")
        checkpoint()
        if selection["status"] == "selected":
            for sample in samples:
                if sample["split"] == "evaluation":
                    for ratio in base.RATIOS:
                        perform(sample, ratio)
        else:
            report["skipped_evaluation"][METHOD] = 18
        report["source_unchanged"] = source_hashes() == sources
        report["binary_unchanged"] = base.sha(binary) == digest
        report["evidence_unchanged"] = (
            base.sha(args.mdz_author) == protocol["author_manifest_sha256"]
            and base.sha(args.reference_study) == protocol["reference_study_sha256"]
            and base.sha(args.hybrid_study) == protocol["hybrid_study_sha256"]
            and base.sha(args.data_manifest) == protocol["data_manifest_sha256"]
        )
        if (
            not report["source_unchanged"]
            or not report["binary_unchanged"]
            or not report["evidence_unchanged"]
        ):
            raise ValueError("Final identity changed")
        report["status"] = "complete"
        report["all_evaluation_passed"] = all(
            a["comparison_complete"] for a in report["aggregates"]
        )
    except Exception as error:
        report.update(status="incomplete", error_type=type(error).__name__, error=str(error))
    checkpoint()
    return 0 if report["status"] == "complete" else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path)
    for name in (
        "data-manifest",
        "reference-study",
        "hybrid-study",
        "mdz-binary",
        "mdz-author",
        "output-dir",
    ):
        p.add_argument("--" + name, type=Path)
    args = p.parse_args()
    if args.worker:
        return worker(args.worker)
    if any(v is None for k, v in vars(args).items() if k != "worker"):
        p.error("Provide all frozen inputs, binary/author record and a new output directory")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
