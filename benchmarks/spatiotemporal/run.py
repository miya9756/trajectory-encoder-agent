"""Fresh-holdout spatial/temporal codec benchmark with calibration freeze gate.

Run as ``python -m benchmarks.spatiotemporal.run --data-dir ... --output ...``.
Numeric libraries are imported only after CPU, thread, and optional address-space
limits are installed. Each completed measurement is flushed to a JSONL journal.
The measured loop is copied from the preceding validated trajectory benchmark to
leave that published experiment immutable; only data, freeze gate and identities
are changed here.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import signal
import statistics
import sys
import time
import traceback


class BudgetExceeded(RuntimeError):
    pass


DEFAULT_METHODS = (
    'delta',
    'field-predict',
    'greedy-mixed',
    'dp-mixed',
    'pca',
    'spatial-anchors',
    'spatial-basis',
    'affine-field',
    'auto-spatiotemporal',
)


def validate_freeze(config_path, manifest_path, options_path, methods):
    if config_path is None:
        raise ValueError('New holdout/scale evaluation requires --frozen-config from calibration')
    config = json.loads(Path(config_path).read_text())
    manifest = json.loads(Path(manifest_path).read_text())
    if config.get('status') != 'frozen' or config.get('calibration_only') is not True:
        raise ValueError('Frozen configuration must explicitly be calibration-only and frozen')
    if config.get('selection_frozen_sha256') != manifest['selection_frozen_sha256']:
        raise ValueError('Frozen configuration belongs to a different new holdout selection')
    if options_path is None:
        raise ValueError('Frozen evaluation requires an explicit --options-json file')
    if config.get('options_sha256') != hashlib.sha256(Path(options_path).read_bytes()).hexdigest():
        raise ValueError('Method options differ from the frozen calibration artifact')
    registered = config.get('methods', [])
    if (
        not isinstance(registered, list)
        or len(set(registered)) != len(registered)
        or any(m not in registered for m in methods)
    ):
        raise ValueError('Requested method was not included in the calibration freeze')
    return config


def _usage() -> dict:
    value = resource.getrusage(resource.RUSAGE_SELF)
    rss_bytes = value.ru_maxrss if sys.platform == "darwin" else value.ru_maxrss * 1024
    return {"cpu_seconds": value.ru_utime + value.ru_stime, "peak_rss_bytes": int(rss_bytes)}


def _virtual_bytes() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmSize:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _apply_limits(args) -> dict:
    # Set before NumPy, SciPy, Numba, or any backend imports.
    for name in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    os.environ["NUMBA_NUM_THREADS"] = str(args.threads)
    pinned = None
    if hasattr(os, "sched_getaffinity"):
        available = sorted(os.sched_getaffinity(0))
        if args.affinity:
            requested = [int(x) for x in args.affinity.split(",")]
            if not requested or any(x not in available for x in requested):
                raise ValueError("CPU affinity must select available CPU IDs")
            if len(requested) > 8:
                raise ValueError("At most eight CPU IDs can be assigned")
            pinned = requested
        else:
            pinned = available[: args.threads]
        if len(pinned) < args.threads:
            raise ValueError("Requested threads exceed the available pinned CPUs")
        os.sched_setaffinity(0, pinned)
    if args.limit_address_space:
        target = args.memory_mib << 20
        current_soft, current_hard = resource.getrlimit(resource.RLIMIT_AS)
        if current_hard != resource.RLIM_INFINITY:
            target = min(target, current_hard)
        resource.setrlimit(resource.RLIMIT_AS, (target, target))
    cpu_soft = int(math.ceil(_usage()["cpu_seconds"] + args.cpu_seconds))
    _, existing_hard = resource.getrlimit(resource.RLIMIT_CPU)
    cpu_hard = cpu_soft + 5
    if existing_hard != resource.RLIM_INFINITY:
        cpu_hard = min(cpu_hard, existing_hard)
        cpu_soft = min(cpu_soft, cpu_hard)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_soft, cpu_hard))

    def handle_cpu_limit(signum, frame):
        raise BudgetExceeded("Process CPU-time limit reached")

    signal.signal(signal.SIGXCPU, handle_cpu_limit)
    return {
        "threads": args.threads,
        "cpu_affinity": pinned,
        "blas_threads": 1,
        "memory_budget_bytes": args.memory_mib << 20,
        "address_space_hard_limit_enabled": bool(args.limit_address_space),
        "address_space_rlimit": list(resource.getrlimit(resource.RLIMIT_AS)),
        "cpu_seconds_budget": args.cpu_seconds,
        "cpu_rlimit": list(resource.getrlimit(resource.RLIMIT_CPU)),
        "wall_seconds_budget": args.wall_seconds,
        "max_packet_work_bytes": args.work_mib << 20,
        "rss_budget_policy": "stop after completed operation if process peak RSS exceeds budget; optional RLIMIT_AS prevents address-space over-allocation",
    }


def _check_budget(args, started: float) -> None:
    if time.perf_counter() - started > args.wall_seconds:
        raise BudgetExceeded("Wall-time budget reached")
    if _usage()["peak_rss_bytes"] > args.memory_mib << 20:
        raise BudgetExceeded("Peak resident memory exceeds configured budget")


def _safe(value):
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if hasattr(value, "item"):
        return _safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _hardware() -> dict:
    model = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    packages = {}
    for name in ("numpy", "scipy", "numba", "llvmlite", "zstandard", "zfpy", "threadpoolctl"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "platform": platform.platform(),
        "python": sys.version,
        "cpu_model": model,
        "logical_cpus": os.cpu_count(),
        "packages": packages,
    }


def _source_identities() -> dict:
    root = Path(__file__).resolve().parents[2]
    paths = sorted((root / "trajectory_codec").rglob("*.py"))
    paths += [Path(__file__).resolve(), Path(__file__).with_name("datasets.py").resolve()]
    paths += [root / 'benchmarks' / 'trajectory' / 'datasets.py']
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    }


def _measure_case(
    case, epsilon: float, method: str, raw_bytes: int, args, options: dict, started: float
) -> dict:
    import numpy as np
    from trajectory_codec import encode, decode, audit
    from trajectory_codec.container import packet_info

    row = {
        "case": case.name,
        "dataset": case.dataset,
        "split": case.split,
        "method": method,
        "epsilon": epsilon,
        "units": case.units,
        "threads": args.threads,
        "tracks": int(case.X.shape[0]),
        "frames": int(case.X.shape[1]),
        "dimensions": int(case.X.shape[2]),
        "visible_samples": int(case.valid.sum()),
        "total_samples": int(case.valid.size),
        "raw_bytes": raw_bytes,
        "repeats": args.repeats,
        "source_sha256": case.metadata.get("source_sha256")
        or case.metadata.get("source_manifest_sha256"),
        "source_hash_verified_this_load": case.metadata.get("source_hash_verified_this_load"),
        "status": "error",
    }
    before = _usage()
    attempt_start = time.perf_counter()
    encode_times, decode_times, audit_times, byte_sizes = [], [], [], []
    audit_result, info, decoded = None, None, None
    try:
        for repeat in range(args.repeats):
            _check_budget(args, started)
            tick = time.perf_counter()
            blob = encode(
                case.X,
                case.times,
                case.valid,
                epsilon,
                method,
                threads=args.threads,
                verify=False,
                max_work_bytes=args.work_mib << 20,
                **options,
            )
            encode_times.append(time.perf_counter() - tick)
            tick = time.perf_counter()
            decoded = decode(blob, max_work_bytes=args.work_mib << 20, threads=args.threads)
            decode_times.append(time.perf_counter() - tick)
            tick = time.perf_counter()
            mask_exact = bool(np.array_equal(decoded.valid, case.valid))
            times_exact = bool(np.array_equal(decoded.times, case.times))
            audit_result = audit(case.X, decoded.positions, case.valid, epsilon)
            audit_times.append(time.perf_counter() - tick)
            info = packet_info(blob)
            byte_sizes.append(len(blob))
            if not mask_exact or not times_exact or not audit_result["passed"]:
                row.update(
                    status="audit-failed",
                    mask_exact=mask_exact,
                    times_exact=times_exact,
                    **audit_result,
                )
                break
            row.update(
                status="passed", mask_exact=mask_exact, times_exact=times_exact, **audit_result
            )
            _check_budget(args, started)
        if byte_sizes:
            backend_details = decoded.metadata.get('details', {})
            spatial_stats = backend_details.get('stats', {})
            row.update(
                encoded_bytes=byte_sizes[-1],
                encoded_sha256=hashlib.sha256(blob).hexdigest(),
                selected_method=decoded.metadata.get('method'),
                used_spatial_modes=spatial_stats.get(
                    'selected',
                    spatial_stats.get(
                        'modes',
                        {
                            key: spatial_stats[key]
                            for key in ('selected_rank', 'selected_weight_mode')
                            if key in spatial_stats
                        },
                    ),
                ),
                zero_residual_tracks=spatial_stats.get('zero_tracks'),
                active_residual_tracks=spatial_stats.get('active_tracks'),
                spatial_stats=spatial_stats,
                header_bytes=info["header_bytes"],
                payload_bytes=info["payload_bytes"],
                uncompressed_payload_bytes=info["uncompressed_payload_bytes"],
                compression_ratio=raw_bytes / byte_sizes[-1],
                bytes_per_visible_sample=byte_sizes[-1] / max(1, row["visible_samples"]),
                encode_seconds=statistics.median(encode_times),
                decode_seconds=statistics.median(decode_times),
                audit_seconds=statistics.median(audit_times),
                encode_seconds_repeats=encode_times,
                decode_seconds_repeats=decode_times,
                audit_seconds_repeats=audit_times,
                repeat_sizes_equal=len(set(byte_sizes)) == 1,
                backend_details=backend_details,
            )
    except BudgetExceeded:
        raise
    except MemoryError as exc:
        row.update(
            error_type=type(exc).__name__,
            error=str(exc),
            error_traceback=traceback.format_exc(limit=8),
        )
        # A backend workspace guard can reject one method; an actual process RSS
        # violation is caught centrally before continuing.
    except Exception as exc:
        row.update(
            error_type=type(exc).__name__,
            error=str(exc),
            error_traceback=traceback.format_exc(limit=8),
        )
    after = _usage()
    row.update(
        measurement_wall_seconds=time.perf_counter() - attempt_start,
        measurement_cpu_seconds=after["cpu_seconds"] - before["cpu_seconds"],
        process_peak_rss_bytes=after["peak_rss_bytes"],
        process_virtual_bytes=_virtual_bytes(),
    )
    return _safe(row)


def _aggregates(rows: list[dict]) -> list[dict]:
    """Sum actual bytes, with sample-weighted RMS; failed rows remain explicit."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["method"], row["epsilon"])].append(row)
    summaries = []
    for (dataset, method, epsilon), values in sorted(groups.items()):
        good = [r for r in values if r["status"] == "passed"]
        visible = sum(r["visible_samples"] for r in good)
        encoded = sum(r.get("encoded_bytes", 0) for r in good)
        raw = sum(r["raw_bytes"] for r in good)
        summaries.append(
            {
                "dataset": dataset,
                "method": method,
                "epsilon": epsilon,
                "cases_measured": len(values),
                "passed": len(good),
                "failed": len(values) - len(good),
                "status": "passed" if len(good) == len(values) else "contains-failures",
                "tracks_successful_only": sum(r["tracks"] for r in good),
                "visible_samples_successful_only": visible,
                "encoded_bytes_successful_only": encoded,
                "raw_bytes_successful_only": raw,
                "compression_ratio_successful_only": raw / encoded if encoded else None,
                "max_error_successful_only": max((r["max_error"] for r in good), default=None),
                "rms_error_successful_only": math.sqrt(
                    sum(r["rms_error"] ** 2 * r["visible_samples"] for r in good) / visible
                )
                if visible
                else 0,
                "encode_seconds": sum(r.get("encode_seconds", 0) for r in good),
                "decode_seconds": sum(r.get("decode_seconds", 0) for r in good),
                "audit_seconds": sum(r.get("audit_seconds", 0) for r in good),
                "measurement_cpu_seconds": sum(r["measurement_cpu_seconds"] for r in values),
                "process_peak_rss_bytes": max(r["process_peak_rss_bytes"] for r in values),
            }
        )
    return summaries


def _write_outputs(output: Path, report: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    report = _safe(report)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    rows = report["rows"]
    nested = {
        "encode_seconds_repeats",
        "decode_seconds_repeats",
        "audit_seconds_repeats",
        "backend_details",
        "error_traceback",
        "used_spatial_modes",
        "spatial_stats",
    }
    fields = sorted({key for row in rows for key in row if key not in nested})
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    aggregates = report["aggregates"]
    with output.with_name(output.name + "-aggregate").with_suffix(".csv").open(
        "w", newline=""
    ) as stream:
        fields = sorted({key for row in aggregates for key in row})
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(aggregates)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="Output stem for JSON, CSV, JSONL"
    )
    parser.add_argument(
        "--split", choices=("calibration", "heldout", "synthetic", "million"), default="calibration"
    )
    parser.add_argument(
        "--methods",
        help="Comma-separated method names; default nine declared spatial/temporal comparators",
    )
    parser.add_argument(
        "--frozen-config",
        type=Path,
        help="Calibration-only frozen selection/options identity; required for heldout/million",
    )
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--memory-mib", type=int, default=2048)
    parser.add_argument("--work-mib", type=int, default=256)
    parser.add_argument(
        "--limit-address-space",
        action="store_true",
        default=True,
        help="Hard address-space ceiling is mandatory in this experiment",
    )
    parser.add_argument("--cpu-seconds", type=int, default=3600)
    parser.add_argument("--wall-seconds", type=float, default=3600)
    parser.add_argument("--affinity", help="Comma-separated available CPU IDs, at most eight")
    parser.add_argument("--case-limit", type=int, help="Smoke-test only; report marked limited")
    parser.add_argument("--tolerance-scope", choices=("middle", "all"), default=None)
    parser.add_argument("--epsilon", type=float, help="Explicit override, separately labeled")
    parser.add_argument(
        "--options-json", type=Path, help="Frozen JSON mapping method names to backend options"
    )
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument(
        "--verify-million-hashes", action="store_true", help="Count source hash I/O in loading"
    )
    args = parser.parse_args(argv)
    if min(args.memory_mib, args.work_mib, args.cpu_seconds, args.wall_seconds) <= 0:
        parser.error("Resource budgets must be positive")
    if args.memory_mib > 2048 or args.work_mib > 256 or args.work_mib > args.memory_mib:
        parser.error('Experiment ceilings are 2048 MiB address space and 256 MiB packet workspace')
    if args.case_limit is not None and args.case_limit < 1:
        parser.error("--case-limit must be positive")
    if args.epsilon is not None and (not math.isfinite(args.epsilon) or args.epsilon <= 0):
        parser.error("--epsilon must be positive and finite")
    if args.split == "million" and args.repeats != 1:
        parser.error("Million-track streaming uses one complete measurement per clip")
    if args.split == "million" and args.epsilon not in (None, 0.5):
        parser.error("Million-track tolerance is frozen at 0.5 pixels")
    started = time.perf_counter()
    rows, warmup, reason = [], [], None
    controls = _apply_limits(args)
    from trajectory_codec import METHODS, encode
    from benchmarks.spatiotemporal.datasets import load_cases, iter_million, synthetic_cases
    from trajectory_codec.container import packet_info
    import numpy as np

    registered = list(METHODS)
    methods = args.methods.split(",") if args.methods else list(DEFAULT_METHODS)
    if len(set(methods)) != len(methods) or any(
        m not in registered and m != "dp-mixed-lp" for m in methods
    ):
        parser.error("Methods must be unique registered names (or explicit dp-mixed-lp)")
    if args.split == "million" and args.methods is None:
        parser.error("Million-track mode requires an explicit frozen --methods list")
    options = json.loads(args.options_json.read_text()) if args.options_json else {}
    if not isinstance(options, dict) or any(not isinstance(v, dict) for v in options.values()):
        parser.error("--options-json must map method names to option objects")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    journal_path = args.output.with_suffix(".jsonl")
    hardware = _hardware()
    source_hashes_start = _source_identities()
    manifest_path = args.data_dir / "manifest.json"
    manifest_sha = (
        hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path.exists() else None
    )
    frozen = None
    if args.split in ('heldout', 'million'):
        frozen = validate_freeze(args.frozen_config, manifest_path, args.options_json, methods)
    report = {
        "benchmark_version": 1,
        "split": args.split,
        "methods": methods,
        "experiment": "spatiotemporal-new-holdout",
        "frozen_config": frozen,
        "frozen_config_sha256": hashlib.sha256(args.frozen_config.read_bytes()).hexdigest()
        if args.frozen_config
        else None,
        "all_registered_methods": methods == registered,
        "resource_controls": controls,
        "hardware": hardware,
        "source_hashes_start": source_hashes_start,
        "manifest_sha256": manifest_sha,
        "options": options,
        "options_file_sha256": hashlib.sha256(args.options_json.read_bytes()).hexdigest()
        if args.options_json
        else None,
        "case_limit": args.case_limit,
        "epsilon_override": args.epsilon,
        "repeats": args.repeats,
        "warmup": warmup,
        "timing_contract": "encode includes backend model selection, quantization and packet entropy coding; decode separate; independent audit separate; process CPU includes all repeats; JIT warmup separate",
        "loading_seconds": 0.0,
        "raw_reference_seconds": 0.0,
        "rows": rows,
        "complete_requested_run": False,
        "full_frozen_split": False,
        "bounded_stop_reason": None,
    }
    cpu_begin = _usage()["cpu_seconds"]
    case_count = 0
    try:
        with journal_path.open("w", buffering=1) as journal:
            if not args.no_warmup:
                tiny = np.zeros((2, 8, 2), dtype=np.float32)
                times = np.arange(8, dtype=np.float64)
                valid = np.ones((2, 8), dtype=bool)
                for method in methods:
                    _check_budget(args, started)
                    tick = time.perf_counter()
                    cpu_tick = _usage()["cpu_seconds"]
                    item = {"method": method}
                    try:
                        encode(
                            tiny,
                            times,
                            valid,
                            0.5,
                            method,
                            threads=args.threads,
                            verify=True,
                            max_work_bytes=args.work_mib << 20,
                            **options.get(method, {}),
                        )
                        item["status"] = "passed"
                    except MemoryError:
                        raise
                    except Exception as exc:
                        item.update(status="error", error_type=type(exc).__name__, error=str(exc))
                    item.update(
                        wall_seconds=time.perf_counter() - tick,
                        cpu_seconds=_usage()["cpu_seconds"] - cpu_tick,
                        process_peak_rss_bytes=_usage()["peak_rss_bytes"],
                    )
                    warmup.append(item)
                    journal.write(
                        json.dumps({"kind": "warmup", **_safe(item)}, allow_nan=False) + "\n"
                    )
            if args.split == "million":
                cases = iter(iter_million(args.data_dir, verify_hash=args.verify_million_hashes))
            elif args.split == "synthetic":
                cases = iter(synthetic_cases())
            else:
                cases = iter(load_cases(args.data_dir, args.split))
            while args.case_limit is None or case_count < args.case_limit:
                _check_budget(args, started)
                tick = time.perf_counter()
                try:
                    case = next(cases)
                except StopIteration:
                    break
                report["loading_seconds"] += time.perf_counter() - tick
                case_count += 1
                if args.split == "million":
                    epsilons = [0.5]
                elif args.epsilon is not None:
                    epsilons = [args.epsilon]
                else:
                    scope = args.tolerance_scope or ("all" if args.split == "heldout" else "middle")
                    epsilons = (
                        case.tolerances
                        if scope == "all"
                        else [case.tolerances[len(case.tolerances) // 2]]
                    )
                for epsilon in epsilons:
                    _check_budget(args, started)
                    tick = time.perf_counter()
                    raw_blob = encode(
                        case.X,
                        case.times,
                        case.valid,
                        epsilon,
                        "raw",
                        threads=args.threads,
                        verify=False,
                        max_work_bytes=args.work_mib << 20,
                    )
                    raw_bytes = len(raw_blob)
                    del raw_blob
                    report["raw_reference_seconds"] += time.perf_counter() - tick
                    for method in methods:
                        row = _measure_case(
                            case,
                            float(epsilon),
                            method,
                            raw_bytes,
                            args,
                            options.get(method, {}),
                            started,
                        )
                        rows.append(row)
                        journal.write(
                            json.dumps({"kind": "measurement", **row}, allow_nan=False) + "\n"
                        )
                        print(
                            json.dumps(
                                {
                                    "case": case_count,
                                    "name": case.name,
                                    "epsilon": epsilon,
                                    "method": method,
                                    "status": row["status"],
                                    "ratio": row.get("compression_ratio"),
                                    "encode_s": row.get("encode_seconds"),
                                }
                            ),
                            flush=True,
                        )
                        _check_budget(args, started)
            report["complete_requested_run"] = True
    except (BudgetExceeded, MemoryError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        report["runner_error_traceback"] = traceback.format_exc(limit=10)
    finally:
        source_hashes_end = _source_identities()
        report.update(
            cases_loaded=case_count,
            bounded_stop_reason=reason,
            limited=bool(args.case_limit is not None),
            full_frozen_split=bool(report["complete_requested_run"] and args.case_limit is None),
            measurements=len(rows),
            failed_measurements=sum(r["status"] != "passed" for r in rows),
            total_wall_seconds=time.perf_counter() - started,
            total_cpu_seconds=_usage()["cpu_seconds"] - cpu_begin,
            process_peak_rss_bytes=_usage()["peak_rss_bytes"],
            process_virtual_bytes=_virtual_bytes(),
            source_hashes_end=source_hashes_end,
            code_changed_during_run=source_hashes_start != source_hashes_end,
            aggregates=_aggregates(rows),
        )
        if args.split == "million":
            aggregate = report["aggregates"]
            report["full_million_tracks"] = bool(
                report["full_frozen_split"]
                and case_count == 512
                and len(aggregate) == len(methods)
                and all(
                    a["passed"] == 512 and a["tracks_successful_only"] == 1048576 for a in aggregate
                )
            )
        _write_outputs(args.output, report)
    print(
        json.dumps(
            {
                "report": str(args.output.with_suffix('.json')),
                "complete_requested_run": report["complete_requested_run"],
                "full_frozen_split": report["full_frozen_split"],
                "failed_measurements": report["failed_measurements"],
                "bounded_stop_reason": reason,
            },
            indent=2,
        )
    )
    return 0 if report["complete_requested_run"] and not report["failed_measurements"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
