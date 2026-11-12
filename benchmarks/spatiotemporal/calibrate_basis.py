"""Bounded calibration-only local-basis parameter study.

All six existing calibration files, every trajectory/valid sample, and each
dataset's frozen middle tolerance are used.  No held-out files are opened.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time


class StudyBudgetExceeded(RuntimeError):
    pass


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def profiles(include_combined=False):
    defaults = dict(
        block_size=128,
        ranks=[1, 2, 4],
        weight_modes=["int16"],
        model_error_factors=[0.5],
        basis_method="greedy-mixed",
        residual_methods=["delta", "greedy-mixed"],
        seed_quantization_ratio=1.0,
    )
    rows = [
        ("default4", {}),
        ("rank8-5", {"ranks": [1, 2, 4, 8]}),
        ("two-budgets7", {"model_error_factors": [0.25, 0.5]}),
        ("two-weight-types7", {"weight_modes": ["int16", "float32"]}),
    ]
    if include_combined:
        rows.append(
            (
                "combined13",
                {"weight_modes": ["int16", "float32"], "model_error_factors": [0.25, 0.5]},
            )
        )
    result = []
    for name, changes in rows:
        options = dict(defaults, **changes)
        trial_bound = 1 + len(options["ranks"]) * len(options["weight_modes"]) * len(
            options["model_error_factors"]
        )
        result.append(
            dict(
                id=name,
                options=options,
                total_model_trials_per_block=trial_bound,
                options_sha256=hashlib.sha256(_canonical(options).encode()).hexdigest(),
            )
        )
    return result


def _cpu():
    value = resource.getrusage(resource.RUSAGE_SELF)
    return value.ru_utime + value.ru_stime


def _save(output, document):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(output)


def _csv(output, rows):
    fields = sorted(
        {key for row in rows for key, value in row.items() if not isinstance(value, (list, dict))}
    )
    with output.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _limits(args):
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "8"
    os.environ["NUMBA_CACHE_DIR"] = str(args.output.parent / "basis-study-numba-cache")
    available = sorted(os.sched_getaffinity(0))
    chosen = available[0] if args.affinity is None else args.affinity
    if chosen not in available:
        raise ValueError("requested CPU is outside available affinity")
    os.sched_setaffinity(0, [chosen])
    resource.setrlimit(resource.RLIMIT_AS, (2048 << 20, 2048 << 20))
    limit = int(math.ceil(_cpu() + args.cpu_seconds))
    resource.setrlimit(resource.RLIMIT_CPU, (limit, limit + 5))

    def exceeded(signum, frame):
        raise StudyBudgetExceeded("CPU or wall study budget reached")

    signal.signal(signal.SIGXCPU, exceeded)
    signal.signal(signal.SIGALRM, exceeded)
    signal.alarm(int(math.ceil(args.wall_seconds)))
    return dict(
        active_cpu_cores=1,
        cpu_affinity=[chosen],
        blas_threads=1,
        codec_threads=1,
        address_space_bytes=2048 << 20,
        max_packet_work_bytes=256 << 20,
        cpu_seconds=args.cpu_seconds,
        wall_seconds=args.wall_seconds,
    )


def _inspect(blob):
    from trajectory_codec import container
    from trajectory_codec.native import hybrid_common as common

    arrays, metadata = container.unpack(blob, max_bytes=256 << 20)
    details = metadata["details"]
    _, blocks = common.unpack_blocks(arrays, details)
    modes = {}
    zero = active = shared_curves = shared_blocks = 0
    for block in blocks:
        model, config = common.deserialize_component(block)
        _, residual = common.deserialize_component(model["residual_blob"])
        name = residual["mode"] + (
            ":" + residual["codec"] if residual["mode"] == "residual" else ""
        )
        modes[name] = modes.get(name, 0) + 1
        zero += residual.get("zero_tracks", 0)
        active += residual.get("active_tracks", 0)
        shared_curves += config["rank"]
        shared_blocks += int(config["rank"] > 0)
    return dict(
        stats=details["stats"],
        mode_histogram=modes,
        zero_tracks=int(zero),
        active_tracks=int(active),
        shared_basis_curves=int(shared_curves),
        shared_model_blocks=shared_blocks,
        uncompressed_payload_bytes=container.packet_info(blob)["uncompressed_payload_bytes"],
    )


def _measure(case, profile):
    import numpy as np
    from trajectory_codec import api, container

    row = dict(
        case=case.name,
        dataset=case.dataset,
        split=case.split,
        units=case.units,
        profile=profile["id"],
        profile_options_sha256=profile["options_sha256"],
        shape=list(case.X.shape),
        dtype=case.X.dtype.str,
        tracks=len(case.X),
        frames=case.X.shape[1],
        dimensions=case.X.shape[2],
        visible_samples=int(case.valid.sum()),
        epsilon=float(case.tolerances[1]),
        source_sha256=case.metadata["source_sha256"],
        reference_positions_sha256=case.metadata["reference_positions_sha256"],
    )
    started = time.perf_counter()
    try:
        cpu = _cpu()
        wall = time.perf_counter()
        blob = api.encode(
            case.X,
            case.times,
            case.valid,
            epsilon=row["epsilon"],
            method="spatial-basis",
            threads=1,
            max_work_bytes=256 << 20,
            verify=False,
            **profile["options"],
        )
        row.update(encode_cpu_seconds=_cpu() - cpu, encode_seconds=time.perf_counter() - wall)
        cpu = _cpu()
        wall = time.perf_counter()
        restored = api.decode(blob, threads=1, max_work_bytes=256 << 20)
        row.update(decode_cpu_seconds=_cpu() - cpu, decode_seconds=time.perf_counter() - wall)
        row.update(api.audit(case.X, restored.positions, case.valid, row["epsilon"]))
        if (
            restored.positions.dtype != case.X.dtype
            or not np.array_equal(restored.times, case.times)
            or not np.array_equal(restored.valid, case.valid)
            or not np.all(np.isnan(restored.positions[~case.valid]))
        ):
            raise ValueError("dtype, timestamps, or visibility changed")
        info = container.packet_info(blob)
        row.update(
            bytes=len(blob),
            header_bytes=info["header_bytes"],
            packet_sha256=hashlib.sha256(blob).hexdigest(),
            **_inspect(blob),
        )
        row["status"] = "pass" if row["passed"] else "audit-failed"
    except StudyBudgetExceeded:
        raise
    except Exception as exc:
        row.update(status="failure", error=type(exc).__name__ + ": " + str(exc))
    row["full_operation_seconds"] = time.perf_counter() - started
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-combined", action="store_true")
    parser.add_argument("--affinity", type=int)
    parser.add_argument("--cpu-seconds", type=int, default=280)
    parser.add_argument("--wall-seconds", type=int, default=280)
    args = parser.parse_args()
    if not 1 <= args.cpu_seconds <= 295 or not 1 <= args.wall_seconds <= 295:
        raise ValueError("study budgets must be in [1,295] seconds")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    resource_limits = _limits(args)
    selected_profiles = profiles(args.include_combined)
    repo = Path(__file__).resolve().parents[2]
    modules = (
        "native/spatial_basis.py",
        "native/hybrid_common.py",
        "native/temporal.py",
        "native/_temporal_kernels.py",
        "native/baselines.py",
        "api.py",
        "container.py",
    )
    hashes = {name: _sha(repo / "trajectory_codec" / name) for name in modules}
    document = dict(
        schema=1,
        status="running",
        calibration_only=True,
        protocol="All6 old calibration files/all tracks/all valid samples; frozen middle epsilon per dataset. One global profile minimizes SUM of actual complete level3 Zstd packet bytes. Any failure disqualifies the profile. Exact byte ties prefer fewer allowed model trials, then profile ID. Encoding timings include every internal model/residual trial; single warm measurement per row, exploratory timing only. Pareto CPU/bytes is diagnostic, not an alternate selection rule.",
        profiles=selected_profiles,
        source_sha256=hashes,
        resource_limits=resource_limits,
        rows=[],
    )
    _save(args.output, document)
    started, cpu_started = time.perf_counter(), _cpu()
    try:
        import numpy as np
        from trajectory_codec import api
        from benchmarks.spatiotemporal.datasets import load_cases

        for package in ("numpy", "scipy", "numba", "zstandard", "threadpoolctl"):
            document.setdefault("versions", {})[package] = importlib.metadata.version(package)
        warm_started, warm_cpu = time.perf_counter(), _cpu()
        rng = np.random.default_rng(921)
        t = np.linspace(0, 1, 24)
        seed = rng.normal(size=(8, 3))
        motion = np.c_[np.sin(t), t * t, np.cos(t) - 1]
        warm = (seed[:, None] + rng.uniform(0.5, 1.5, (8, 1, 1)) * motion).astype(np.float32)
        api.encode(warm, t, epsilon=0.01, method="spatial-basis", threads=1)
        document["separate_warmup"] = dict(
            seconds=time.perf_counter() - warm_started, cpu_seconds=_cpu() - warm_cpu
        )
        cases = list(load_cases(args.data_dir, split="calibration"))
        if len(cases) != 6 or any(case.split != "calibration" for case in cases):
            raise ValueError("expected all six frozen calibration cases")
        for case in sorted(cases, key=lambda c: c.name):
            for profile in selected_profiles:
                row = _measure(case, profile)
                document["rows"].append(row)
                _save(args.output, document)
                print(
                    _canonical(
                        {
                            key: row.get(key)
                            for key in (
                                "case",
                                "profile",
                                "status",
                                "bytes",
                                "encode_seconds",
                                "zero_tracks",
                                "active_tracks",
                                "shared_basis_curves",
                            )
                        }
                    ),
                    flush=True,
                )
        totals = []
        for profile in selected_profiles:
            rows = [row for row in document["rows"] if row["profile"] == profile["id"]]
            if len(rows) == 6 and all(row["status"] == "pass" for row in rows):
                totals.append(
                    dict(
                        profile=profile["id"],
                        bytes=sum(row["bytes"] for row in rows),
                        encode_cpu_seconds=sum(row["encode_cpu_seconds"] for row in rows),
                        encode_seconds=sum(row["encode_seconds"] for row in rows),
                        model_trials_per_block=profile["total_model_trials_per_block"],
                    )
                )
        document["profile_totals"] = totals
        if totals:
            winner = min(
                totals, key=lambda r: (r["bytes"], r["model_trials_per_block"], r["profile"])
            )
            document["selected_profile_id"] = winner["profile"]
            document["selected_options"] = next(
                p["options"] for p in selected_profiles if p["id"] == winner["profile"]
            )
        for row in totals:
            row["cpu_byte_pareto"] = not any(
                other["bytes"] <= row["bytes"]
                and other["encode_cpu_seconds"] <= row["encode_cpu_seconds"]
                and (
                    other["bytes"] < row["bytes"]
                    or other["encode_cpu_seconds"] < row["encode_cpu_seconds"]
                )
                for other in totals
            )
        document["status"] = "complete"
    except StudyBudgetExceeded as exc:
        document.update(status="budget-partial", stop_reason=str(exc))
    except Exception as exc:
        document.update(status="failure", stop_reason=type(exc).__name__ + ": " + str(exc))
    finally:
        signal.alarm(0)
        document["source_hashes_unchanged"] = hashes == {
            name: _sha(repo / "trajectory_codec" / name) for name in modules
        }
        document["resource_observed"] = dict(
            seconds=time.perf_counter() - started,
            cpu_seconds=_cpu() - cpu_started,
            max_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        )
        _save(args.output, document)
        _csv(args.output, document["rows"])
    print(
        _canonical(
            {
                key: document.get(key)
                for key in (
                    "status",
                    "selected_profile_id",
                    "profile_totals",
                    "source_hashes_unchanged",
                    "resource_observed",
                )
            }
        ),
        flush=True,
    )
    return 0 if document["status"] == "complete" and document["source_hashes_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
