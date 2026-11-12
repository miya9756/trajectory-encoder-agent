"""Bounded calibration-parameter study and separately labelled LP pilot.

No heldout parameter search: the ratio is selected from calibration packet byte
totals before the independent LP pilot reads any heldout files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["NUMBA_NUM_THREADS"] = "8"


def _write(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _csv(path, rows):
    fields = sorted({key for row in rows for key in row if not isinstance(row[key], (dict, list))})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _load(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        return (data["X"], data["times"], data["valid"], json.loads(data["metadata"].tobytes()))


def _measure(x, times, valid, metadata, method, epsilon, **options):
    import numpy as np
    from trajectory_codec import api, container

    row = {
        "case": metadata["name"],
        "split": metadata["split"],
        "method": method,
        "epsilon": float(epsilon),
        "tracks": int(x.shape[0]),
        "frames": int(x.shape[1]),
        "dimensions": int(x.shape[2]),
        "dtype": x.dtype.str,
        "visible_samples": int(np.count_nonzero(valid)),
        "threads": 1,
        "source_sha256": metadata["metadata"]["source_sha256"],
        "reference_positions_sha256": metadata["metadata"]["reference_positions_sha256"],
        "units": metadata["units"],
    }
    try:
        wall = time.perf_counter()
        blob = api.encode(
            x,
            times,
            valid,
            epsilon=epsilon,
            method=method,
            threads=1,
            max_work_bytes=256 << 20,
            verify=False,
            **options,
        )
        row["encode_seconds"] = time.perf_counter() - wall
        wall = time.perf_counter()
        restored = api.decode(blob, threads=1, max_work_bytes=256 << 20)
        row["decode_seconds"] = time.perf_counter() - wall
        row.update(api.audit(x, restored.positions, valid, epsilon))
        if not np.array_equal(valid, restored.valid) or not np.array_equal(times, restored.times):
            raise ValueError("visibility or timestamps changed")
        if restored.positions.dtype != x.dtype:
            raise ValueError("decoded dtype changed")
        info = container.packet_info(blob)
        arrays, packet_metadata = container.unpack(blob, max_bytes=256 << 20)
        row.update(
            bytes=len(blob),
            header_bytes=info["header_bytes"],
            pre_entropy_payload_bytes=info["uncompressed_payload_bytes"],
            backend_array_bytes=sum(
                a.nbytes for name, a in arrays.items() if not name.startswith("_")
            ),
            packet_sha256=hashlib.sha256(blob).hexdigest(),
        )
        details = packet_metadata["details"]
        if "lp" in details:
            row["lp"] = details["lp"]
        row["status"] = "pass" if row["passed"] else "audit-failed"
    except Exception as exc:
        row["status"] = "failure"
        row["error"] = type(exc).__name__ + ": " + str(exc)
    return row


def parameters(data, results):
    ratios = (0.25, 0.5, 1.0)
    methods = ("dp-mixed", "greedy-mixed")
    paths = sorted((data / "calibration").glob("*.npz"))
    document = {
        "schema": 1,
        "study": "calibration-only quantization-step ablation",
        "status": "running",
        "resource_limits": {
            "cpu_threads": 1,
            "address_space_bytes": 2048 << 20,
            "cpu_seconds": 300,
            "codec_work_bytes": 256 << 20,
        },
        "protocol": "All tracks/samples; middle frozen tolerance per dataset; max_span=64; ratio in .25,.5,1.0; choose one global ratio minimizing total actual packet bytes across all 6 cases x 2 methods. Failures disqualify a ratio. Single warm measurement per row; timing exploratory, not final throughput benchmark.",
        "rows": [],
    }
    # Warm generic compiled kernels without touching the chosen calibration data.
    import numpy as np
    from trajectory_codec import api

    api.encode(np.zeros((2, 4, 2), np.float32), epsilon=0.1, method="dp-mixed")
    for path in paths:
        x, times, valid, metadata = _load(path)
        epsilon = metadata["tolerances"][1]
        for ratio in ratios:
            for method in methods:
                row = _measure(
                    x,
                    times,
                    valid,
                    metadata,
                    method,
                    epsilon,
                    quantization_ratio=ratio,
                    max_span=64,
                )
                row["quantization_ratio"] = ratio
                row["prepared_file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                document["rows"].append(row)
                _write(results / "parameter-study.json", document)
                print(
                    json.dumps(
                        {
                            key: row.get(key)
                            for key in (
                                "case",
                                "method",
                                "quantization_ratio",
                                "status",
                                "bytes",
                                "encode_seconds",
                            )
                        }
                    ),
                    flush=True,
                )
    totals = {}
    expected = len(paths) * len(methods)
    for ratio in ratios:
        rows = [row for row in document["rows"] if row["quantization_ratio"] == ratio]
        if len(rows) == expected and all(row["status"] == "pass" for row in rows):
            totals[str(ratio)] = sum(row["bytes"] for row in rows)
    document["total_packet_bytes_by_ratio"] = totals
    document["selected_quantization_ratio"] = (
        min(totals, key=lambda ratio: (totals[ratio], abs(float(ratio) - 0.5))) if totals else None
    )
    if document["selected_quantization_ratio"] is not None:
        document["selected_quantization_ratio"] = float(document["selected_quantization_ratio"])
    document["status"] = "complete" if len(document["rows"]) == len(paths) * 6 else "partial"
    document["selection_frozen_unix_seconds"] = time.time()
    _write(results / "parameter-study.json", document)
    _csv(results / "parameter-study.csv", document["rows"])
    return document["selected_quantization_ratio"]


def lp_pilot(data, results, ratio, include_pstudio=False):
    paths = sorted((data / "calibration").glob("kubric-*.npz")) + sorted(
        (data / "heldout").glob("kubric-*.npz")
    )
    if include_pstudio:
        paths += sorted((data / "calibration").glob("pstudio-*.npz"))
    document = {
        "schema": 1,
        "study": "bounded coordinate-minimax LP augmentation pilot",
        "status": "running",
        "quantization_ratio": ratio,
        "protocol": "Frozen first8 tracks of every3 calibration+6 heldout Kubric clip, all24 frames and allvalidsamples. epsilon=.5pixel; not representative full-corpus scores. Default256 LP proposed arcs/768calls/.1s per solve/10s dispatch; one CPUthread, 2048MiB AS, cumulativeCPU300s. LSarcs retained; decoded/cast Euclidean audit. PREarraypayload may fall while complete packet/header size grows.",
        "rows": [],
    }
    if include_pstudio:
        document["protocol"] += (
            " An optional separately labelled PStudio calibration prefix (first8 tracks/first64 frames, epsilon=.01m) is included without tuning or full-corpus claims."
        )
    import numpy as np
    from trajectory_codec import api

    warm_started = time.perf_counter()
    warm = np.zeros((2, 4, 2), np.float32)
    for method in ("dp-mixed", "dp-mixed-lp"):
        api.encode(warm, epsilon=0.1, method=method, quantization_ratio=ratio)
    document["separate_warmup_seconds"] = time.perf_counter() - warm_started
    for path in paths:
        x, times, valid, metadata = _load(path)
        x, valid = x[:8], valid[:8]
        subset = "first8tracks-all24frames"
        epsilon = 0.5
        if metadata["dataset"] == "pstudio":
            x, times, valid = x[:, :64], times[:64], valid[:, :64]
            epsilon = float(metadata["tolerances"][1])
            subset = "first8tracks-first64frames-optional3Dcalibration"
        for method in ("dp-mixed", "dp-mixed-lp"):
            row = _measure(
                x, times, valid, metadata, method, epsilon, quantization_ratio=ratio, max_span=64
            )
            row["quantization_ratio"] = ratio
            row["subset"] = subset
            row["subset_positions_sha256"] = hashlib.sha256(
                np.ascontiguousarray(x).tobytes()
            ).hexdigest()
            row["prepared_file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            document["rows"].append(row)
            _write(results / "lp-pilot.json", document)
            print(
                json.dumps(
                    {
                        key: row.get(key)
                        for key in (
                            "case",
                            "method",
                            "status",
                            "bytes",
                            "backend_array_bytes",
                            "encode_seconds",
                            "lp",
                        )
                    }
                ),
                flush=True,
            )
    document["status"] = "complete"
    document["observed_process"] = {
        "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        "user_cpu_seconds": resource.getrusage(resource.RUSAGE_SELF).ru_utime,
        "system_cpu_seconds": resource.getrusage(resource.RUSAGE_SELF).ru_stime,
    }
    _write(results / "lp-pilot.json", document)
    _csv(results / "lp-pilot.csv", document["rows"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--phase", choices=("parameters", "lp", "all"), default="all")
    parser.add_argument("--ratio", type=float, default=0.5)
    parser.add_argument(
        "--include-pstudio",
        action="store_true",
        help="Add separately labelled first8/first64frames PStudio calibration LP pilot",
    )
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_AS, (2048 << 20, 2048 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (300, 305))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    args.results.mkdir(parents=True, exist_ok=True)
    ratio = args.ratio
    if args.phase in ("parameters", "all"):
        ratio = parameters(args.data, args.results)
        print("FROZEN_QUANTIZATION_RATIO=" + str(ratio), flush=True)
    if args.phase in ("lp", "all"):
        if ratio is None:
            raise RuntimeError("no successful calibration ratio")
        lp_pilot(args.data, args.results, ratio, args.include_pstudio)


if __name__ == "__main__":
    main()
