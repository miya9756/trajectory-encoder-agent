"""Bounded, calibration-frozen MDZ/domain-transform composition study.

This experiment reuses the already-seen cloth cases. It is not an unseen-data
claim, an original MDZ archive format, or an optimizer over all codecs.
"""

from __future__ import annotations
import argparse, fcntl, hashlib, importlib, json, math, os, resource, signal, subprocess, sys, time
from pathlib import Path
from benchmarks import trajectory_baselines as base
from trajectory_common import experiment_runtime as runtime
from trajectory_common.contracts import MESH_CONTRACT

ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    "model": "trajectory_codec.author.reference_mdz_models",
    "ordering": "trajectory_codec.author.reference_mdz_ordered",
}
PROFILES = {
    "model": ("translation", "affine", "lattice", "lowrank4"),
    "ordering": ("morton", "motion"),
}
LIMITS = dict(
    base.LIMITS,
    worker_soft_address_space_bytes=768 << 20,
    worker_hard_address_space_bytes=768 << 20,
    author_child_address_space_bytes=768 << 20,
)


def limits(worker=False):
    return runtime.install_limits(worker, limits=LIMITS)


def source_hashes():
    result = base.source_hashes()
    for name in (
        "trajectory_codec/author/reference_mdz_models.py",
        "trajectory_codec/author/reference_mdz_ordered.py",
        "benchmarks/mdz_hybrid_study.py",
        "trajectory_codec/author/reference_mdz_pipeline.py",
    ):
        result[name] = base.sha(ROOT / name)
    return result


def worker(path):
    limits(True)
    from benchmarks.cloth_mesh import _prepared_record
    import numpy as np

    q = json.loads(path.read_text())
    out = Path(q["trial_dir"])
    sample = q["sample"]
    start = time.monotonic()
    before = source_hashes()
    phase = 'preflight'
    try:
        if before != q["source_sha256"]:
            raise ValueError("Source identity changed")
        _prepared_record(sample)
        module = importlib.import_module(MODULES[q["method"]])
        x = np.load(sample["positions_path"], mmap_mode="r", allow_pickle=False)
        times = np.load(sample["times_path"], allow_pickle=False)
        faces = np.load(sample["triangles_path"], allow_pickle=False)
        phase = 'encode-decode-audit'
        blob, metrics = module.encode_candidate(
            x,
            times,
            faces,
            q["epsilon"],
            binary=Path(q["binary"]),
            profile=q["profile"],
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
            raise ValueError("Full source-dtype XYZ/identity audit failed")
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


def trial(
    out,
    index,
    method,
    profile,
    sample,
    ratio,
    entry,
    sources,
    *,
    worker_module="benchmarks.mdz_hybrid_study",
    contract_id=MESH_CONTRACT,
):
    return runtime.run_trial(
        out,
        index,
        method,
        profile,
        sample,
        ratio,
        entry,
        sources,
        root=ROOT,
        worker_module=worker_module,
        limits=LIMITS,
        contract_id=contract_id,
    )


def run(args):
    limits()
    started = time.monotonic()
    out = args.output_dir.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Output must be new or empty")
    out.mkdir(parents=True, exist_ok=True)
    from benchmarks.cloth_mesh import _prepared_record, validate_manifest
    from trajectory_codec.author.reference_mdz import AUTHOR_COMMIT

    data = json.loads(args.data_manifest.read_text())
    validate_manifest(data)
    reference = json.loads(args.reference_study.read_text())
    if (
        reference["status"] != "complete"
        or not reference["all_evaluation_passed"]
        or not reference.get("source_unchanged")
        or not all(reference.get("binary_unchanged", {}).values())
    ):
        raise ValueError("Need complete unchanged frozen reference study")
    if reference["protocol"]["data_manifest_sha256"] != base.sha(args.data_manifest):
        raise ValueError("Reference data differs")
    author = json.loads(args.mdz_author.read_text())
    binary = args.mdz_binary.resolve(strict=True)
    if author["author_commit"] != AUTHOR_COMMIT or author["binary_sha256"] != base.sha(binary):
        raise ValueError("Author binary identity differs")
    if reference["protocol"]["methods"]["mdz"]["binary_sha256"] != base.sha(binary):
        raise ValueError("Reference used a different binary")
    old = {s["id"]: s for s in reference["protocol"]["samples"]}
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
    for method, path in MODULES.items():
        if tuple(importlib.import_module(path).PROFILES) != PROFILES[method]:
            raise ValueError("Profile list changed")
    sources = source_hashes()
    entry = dict(binary=str(binary), binary_sha256=base.sha(binary), author_commit=AUTHOR_COMMIT)
    protocol = dict(
        schema=1,
        data_manifest_sha256=base.sha(args.data_manifest),
        reference_study_sha256=base.sha(args.reference_study),
        reference_native_evaluation_sha256=reference["protocol"]["native_evaluation_sha256"],
        samples=samples,
        source_sha256=sources,
        limits=LIMITS,
        profiles=PROFILES,
        modules=MODULES,
        inner_mdz_profile="adp-full",
        author_manifest_sha256=base.sha(args.mdz_author),
        **entry,
        calibration_epsilon_ratio=0.0005,
        evaluation_epsilon_ratios=list(base.RATIOS),
        selection_rule="One profile per family, smallest pooled complete bytes on exactly three calibration clips; no retuning on evaluation",
        evidence_scope="Incremental domain-transform experiments on the same already-seen six evaluation clips; not unseen generalization or novel MDZ predictors",
        byte_scope="Complete self-contained model/permutation plus complete authored MDZ residual/position transport; exact times and one topology",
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
        expected_calibration_rows=sum(len(p) * 3 for p in PROFILES.values()),
        maximum_evaluation_rows=len(MODULES) * 6 * len(base.RATIOS),
    )

    def checkpoint():
        report["elapsed_seconds"] = time.monotonic() - started
        report["complete_archive_bytes"] = sum(r.get("complete_bytes") or 0 for r in rows)
        report["aggregates"] = [
            base.aggregate(rows, samples, m, q) for m in MODULES for q in base.RATIOS
        ]
        base.dump(out / "report.json", report)

    def perform(method, profile, sample, ratio):
        if time.monotonic() - started + 90 > base.LIMITS["study_wall_seconds"]:
            raise TimeoutError("Cumulative study deadline")
        if (
            sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
            + base.LIMITS["trial_disk_reserve_bytes"]
            > base.LIMITS["study_disk_cap_bytes"]
        ):
            raise MemoryError("Disk reserve exhausted")
        if source_hashes() != sources or base.sha(binary) != entry["binary_sha256"]:
            raise ValueError("Frozen source/binary changed")
        with base.LOCK.open("a") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() - started + 90 > base.LIMITS["study_wall_seconds"]:
                        raise TimeoutError("Heavy-job lock deadline")
                    time.sleep(0.2)
            row = trial(out, len(rows), method, profile, sample, ratio, entry, sources)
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
        for method in MODULES:
            for sample in samples:
                if sample["split"] == "calibration":
                    for profile in PROFILES[method]:
                        perform(method, profile, sample, 0.0005)
        ids = [s["id"] for s in samples if s["split"] == "calibration"]
        selections = {m: base.select_profile(rows, m, ids, PROFILES[m]) for m in MODULES}
        base.dump(out / "calibration-selection.json", selections)
        report["selections"] = selections
        report["selection_sha256"] = base.sha(out / "calibration-selection.json")
        checkpoint()
        for method in MODULES:
            if selections[method]["status"] != "selected":
                report["skipped_evaluation"][method] = 18
                continue
            for sample in samples:
                if sample["split"] == "evaluation":
                    for ratio in base.RATIOS:
                        perform(method, selections[method]["profile"], sample, ratio)
        report["source_unchanged"] = source_hashes() == sources
        report["binary_unchanged"] = base.sha(binary) == entry["binary_sha256"]
        report["evidence_unchanged"] = (
            base.sha(args.mdz_author) == protocol["author_manifest_sha256"]
            and base.sha(args.reference_study) == protocol["reference_study_sha256"]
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
    for name in ("data-manifest", "reference-study", "mdz-binary", "mdz-author", "output-dir"):
        p.add_argument("--" + name, type=Path)
    args = p.parse_args()
    if args.worker:
        return worker(args.worker)
    if any(v is None for k, v in vars(args).items() if k != "worker"):
        p.error("Provide frozen data, reference report, author binary/manifest and new output path")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
