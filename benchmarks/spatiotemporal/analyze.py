"""Audit fresh-holdout spatial/temporal benchmark JSON without hiding failures.

Example: python -m benchmarks.spatiotemporal.analyze --input calibration=calibration.json
  --input extra=extra.json --input heldout=heldout.json --output-dir analysis

Only measurements supplied explicitly on the command line are read. Engineering
and smoke results are never discovered or silently combined with formal results.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


EXPECTED_CASES = {
    "calibration": {"kubric": 3, "adt": 1, "pstudio": 1, "drivetrack": 1},
    "heldout": {"kubric": 6, "adt": 2, "pstudio": 2, "drivetrack": 2},
    "synthetic": {"synthetic": 15},
    "million_scale": {"kubric": 512},
    "million": {"kubric": 512},
}
PUBLICATION_METHODS = (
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


def _digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def inspect_runs(inputs: list[tuple[str, Path]]) -> tuple[list[dict], list[dict], list[dict]]:
    """Read immutable result objects and retain all successful and failed rows."""
    runs, measurements, issues = [], [], []
    for label, path in inputs:
        report = json.loads(path.read_text())
        problems = []
        if report.get('experiment') != 'spatiotemporal-new-holdout':
            problems.append('Result is not from the new spatiotemporal experiment')
        if report.get('split') in ('heldout', 'million'):
            frozen = report.get('frozen_config') or {}
            if (
                frozen.get('status') != 'frozen'
                or frozen.get('calibration_only') is not True
                or frozen.get('options_sha256') != report.get('options_file_sha256')
            ):
                problems.append('Missing or mismatched calibration freeze gate')
        for field, desired in (
            ("complete_requested_run", True),
            ("full_frozen_split", True),
            ("code_changed_during_run", False),
        ):
            if report.get(field) is not desired:
                problems.append(f"{field}={report.get(field)!r}")
        if report.get("limited") or report.get("case_limit") is not None:
            problems.append("case-limited run")
        if report.get("bounded_stop_reason"):
            problems.append("bounded stop: " + str(report["bounded_stop_reason"]))
        if report.get("failed_measurements", 0):
            problems.append(f"failed measurements: {report['failed_measurements']}")
        if report.get("split") == "million" and report.get("full_million_tracks") is not True:
            problems.append("million-track run did not verify all 1,048,576 tracks")
        source_hashes = report.get("source_hashes_start", {})
        if not source_hashes:
            problems.append("missing source hashes")
        if source_hashes != report.get("source_hashes_end", source_hashes):
            problems.append("source hashes changed during run")
        for problem in problems:
            issues.append({"kind": "run-contract", "run": label, "message": problem})
        controls = report.get("resource_controls", {})
        run = {
            "label": label,
            "path": str(path.resolve()),
            "sha256": _hash_file(path),
            "split": report.get("split"),
            "methods": report.get("methods", []),
            "cases_loaded": report.get("cases_loaded"),
            "measurements": len(report.get("rows", [])),
            "full_frozen_split": report.get("full_frozen_split", False),
            "full_million_tracks": report.get("full_million_tracks"),
            "problems": problems,
            "eligible": not problems,
            "source_hashes": source_hashes,
            "source_fingerprint": _digest(source_hashes),
            "manifest_sha256": report.get("manifest_sha256"),
            "resource_controls": controls,
            "hardware": report.get("hardware", {}),
            "peak_rss_bytes": report.get("process_peak_rss_bytes"),
            "virtual_bytes_final": report.get("process_virtual_bytes"),
            "total_cpu_seconds": report.get("total_cpu_seconds"),
            "total_wall_seconds": report.get("total_wall_seconds"),
            "loading_seconds": report.get("loading_seconds"),
            "raw_reference_seconds": report.get("raw_reference_seconds"),
            "warmup_wall_seconds": sum(x.get("wall_seconds", 0) for x in report.get("warmup", [])),
            "warmup_cpu_seconds": sum(x.get("cpu_seconds", 0) for x in report.get("warmup", [])),
            "options": report.get("options", {}),
            "options_file_sha256": report.get("options_file_sha256"),
        }
        if controls.get("blas_threads") != 1 or not 1 <= controls.get("threads", 0) <= 8:
            issue = {
                "kind": "resource-contract",
                "run": label,
                "message": "Expected BLAS1 and process thread ceiling in [1,8]",
            }
            issues.append(issue)
            run["eligible"] = False
        if (
            _finite(run["peak_rss_bytes"])
            and controls.get("memory_budget_bytes")
            and run["peak_rss_bytes"] > controls["memory_budget_bytes"]
        ):
            issues.append(
                {
                    "kind": "resource-contract",
                    "run": label,
                    "message": "Measured RSS exceeds configured process budget",
                }
            )
            run["eligible"] = False
        for row in report.get("rows", []):
            item = dict(row)
            method_options = report.get("options", {}).get(row["method"], {})
            item.update(
                run=label,
                run_eligible=run["eligible"],
                method_options=method_options,
                options_fingerprint=_digest(method_options),
                source_fingerprint=run["source_fingerprint"],
                hardware_fingerprint=_digest(run["hardware"]),
                manifest_sha256=run["manifest_sha256"],
            )
            failures = []
            if row.get("status") != "passed" or row.get("passed") is not True:
                failures.append("failed encode/decode/distortion status")
            if row.get("mask_exact") is not True or row.get("times_exact") is not True:
                failures.append("visibility or timestamps do not match exactly")
            if not _finite(row.get("max_error")) or row.get("max_error", math.inf) > row["epsilon"]:
                failures.append("maximum decoded error exceeds tolerance or is missing")
            if not isinstance(row.get("encoded_bytes"), int) or row.get("encoded_bytes", 0) <= 0:
                failures.append("actual packet byte count missing")
            if row.get("repeat_sizes_equal") is False:
                failures.append("repeated packet sizes differ")
            if failures:
                issues.append(
                    {
                        "kind": "measurement-contract",
                        "run": label,
                        "case": row.get("case"),
                        "method": row.get("method"),
                        "epsilon": row.get("epsilon"),
                        "messages": failures,
                        "error": row.get("error"),
                    }
                )
            item["measurement_eligible"] = not failures
            measurements.append(item)
        runs.append(run)
    return runs, measurements, issues


def summarize(measurements: list[dict], issues: list[dict]) -> list[dict]:
    """Correct byte totals, never arithmetic means of per-clip ratios."""
    grouped = defaultdict(list)
    for row in measurements:
        key = (
            row["split"],
            row["dataset"],
            row["units"],
            row["epsilon"],
            row["method"],
            row["threads"],
            row["options_fingerprint"],
        )
        grouped[key].append(row)
    summaries = []
    for key, rows in sorted(grouped.items()):
        split, dataset, units, epsilon, method, threads, options_id = key
        identities = [
            (
                r["case"],
                r.get("source_sha256"),
                r["tracks"],
                r["frames"],
                r["dimensions"],
                r["visible_samples"],
            )
            for r in rows
        ]
        duplicate_cases = len({r["case"] for r in rows}) != len(rows)
        code_variants = sorted({r["source_fingerprint"] for r in rows})
        manifests = sorted({r.get("manifest_sha256") or "missing" for r in rows})
        hardware_variants = sorted({r.get("hardware_fingerprint", "missing") for r in rows})
        expected = EXPECTED_CASES.get(split, {}).get(dataset)
        complete_coverage = expected is not None and len(rows) == expected and not duplicate_cases
        good = [r for r in rows if r["measurement_eligible"]]
        eligible = (
            complete_coverage
            and len(good) == len(rows)
            and all(r["run_eligible"] for r in rows)
            and len(code_variants) == 1
            and len(manifests) == 1
            and len(hardware_variants) == 1
        )
        if duplicate_cases:
            issues.append(
                {
                    "kind": "duplicate-measurements",
                    "split": split,
                    "dataset": dataset,
                    "method": method,
                    "epsilon": epsilon,
                    "threads": threads,
                    "message": "Overlapping runs would double count cases; no winner is eligible",
                }
            )
        if len(code_variants) > 1:
            issues.append(
                {
                    "kind": "mixed-code",
                    "split": split,
                    "dataset": dataset,
                    "method": method,
                    "epsilon": epsilon,
                    "threads": threads,
                    "message": "One aggregate contains measurements from different code fingerprints",
                }
            )
        if not complete_coverage:
            issues.append(
                {
                    "kind": "coverage",
                    "split": split,
                    "dataset": dataset,
                    "method": method,
                    "epsilon": epsilon,
                    "threads": threads,
                    "expected_cases": expected,
                    "actual_cases": len(rows),
                }
            )
        valid = sum(r["visible_samples"] for r in good)
        raw = sum(r["raw_bytes"] for r in good)
        size = sum(r["encoded_bytes"] for r in good)
        encode_seconds = sum(r.get("encode_seconds", 0) for r in good)
        decode_seconds = sum(r.get("decode_seconds", 0) for r in good)
        summaries.append(
            {
                "split": split,
                "dataset": dataset,
                "units": units,
                "epsilon": epsilon,
                "method": method,
                "threads": threads,
                "options_fingerprint": options_id,
                "method_options": rows[0]["method_options"],
                "runs": sorted({r["run"] for r in rows}),
                "cases": len(rows),
                "expected_cases": expected,
                "passed_cases": len(good),
                "failed_cases": len(rows) - len(good),
                "complete_coverage": complete_coverage,
                "eligible": eligible,
                "source_fingerprints": code_variants,
                "manifest_sha256_variants": manifests,
                "hardware_fingerprints": hardware_variants,
                "case_identities_fingerprint": _digest(sorted(identities)),
                "tracks_successful_only": sum(r["tracks"] for r in good),
                "visible_samples_successful_only": valid,
                "raw_bytes_successful_only": raw,
                "encoded_bytes_successful_only": size,
                "header_bytes_successful_only": sum(r.get("header_bytes", 0) for r in good),
                "ratio_successful_only": raw / size if size else None,
                "bytes_per_visible_sample_successful_only": size / valid if valid else None,
                "max_error_successful_only": max((r["max_error"] for r in good), default=None),
                "rms_error_successful_only": math.sqrt(
                    sum(r["rms_error"] ** 2 * r["visible_samples"] for r in good) / valid
                )
                if valid
                else 0,
                "max_error_fraction_of_budget": max(
                    (r["max_error"] / epsilon for r in good), default=None
                ),
                "encode_seconds": encode_seconds,
                "decode_seconds": decode_seconds,
                "audit_seconds": sum(r.get("audit_seconds", 0) for r in good),
                "encode_million_visible_samples_per_second": valid / encode_seconds / 1e6
                if encode_seconds
                else None,
                "decode_million_visible_samples_per_second": valid / decode_seconds / 1e6
                if decode_seconds
                else None,
                "measurement_cpu_seconds": sum(r.get("measurement_cpu_seconds", 0) for r in rows),
                "process_peak_rss_bytes": max(
                    (r.get("process_peak_rss_bytes", 0) for r in rows), default=0
                ),
            }
        )
    # All methods must have identical sources and raw task sizes before comparison.
    comparisons = defaultdict(list)
    for row in summaries:
        comparisons[(row["split"], row["dataset"], row["epsilon"], row["threads"])].append(row)
    for key, rows in comparisons.items():
        signatures = {r["case_identities_fingerprint"] for r in rows if r["complete_coverage"]}
        raw_sizes = {
            r["raw_bytes_successful_only"]
            for r in rows
            if r["failed_cases"] == 0 and r["complete_coverage"]
        }
        if len(signatures) > 1 or len(raw_sizes) > 1:
            issues.append(
                {
                    "kind": "unequal-work",
                    "comparison": key,
                    "message": "Methods do not cover identical sources/shapes/masks/raw baseline bytes",
                }
            )
            for row in rows:
                row["eligible"] = False
        references = {
            r["method"]: r
            for r in rows
            if r["eligible"] and r["method"] in ("raw-zstd", "raw-shuffle-zstd")
        }
        for row in rows:
            for baseline in ("raw-zstd", "raw-shuffle-zstd"):
                reference = references.get(baseline)
                row["gain_over_" + baseline.replace("-", "_")] = (
                    reference["encoded_bytes_successful_only"]
                    / row["encoded_bytes_successful_only"]
                    if row["eligible"] and reference and row["encoded_bytes_successful_only"]
                    else None
                )
    return summaries


def parallel_pairs(
    summaries: list[dict], measurements: list[dict], issues: list[dict]
) -> list[dict]:
    groups = defaultdict(dict)
    for row in summaries:
        key = (
            row["split"],
            row["dataset"],
            row["units"],
            row["epsilon"],
            row["method"],
            row["options_fingerprint"],
        )
        groups[key][row["threads"]] = row
    output = []
    for key, group in sorted(groups.items()):
        if 1 not in group or 8 not in group:
            continue
        one, eight = group[1], group[8]
        same = (
            one["eligible"]
            and eight["eligible"]
            and one["case_identities_fingerprint"] == eight["case_identities_fingerprint"]
            and one["source_fingerprints"] == eight["source_fingerprints"]
            and one["hardware_fingerprints"] == eight["hardware_fingerprints"]
            and one["encoded_bytes_successful_only"] == eight["encoded_bytes_successful_only"]
            and one["max_error_successful_only"] == eight["max_error_successful_only"]
        )
        # Aggregate equality alone could conceal per-clip changes.
        per_case = defaultdict(dict)
        for row in measurements:
            if (
                row["split"],
                row["dataset"],
                row["units"],
                row["epsilon"],
                row["method"],
                row["options_fingerprint"],
            ) == key and row["threads"] in (1, 8):
                per_case[row["case"]][row["threads"]] = row
        for case_rows in per_case.values():
            if 1 not in case_rows or 8 not in case_rows:
                same = False
                break
            if not case_rows[1].get("encoded_sha256") or not case_rows[8].get("encoded_sha256"):
                same = False
            for field in (
                "source_sha256",
                "encoded_sha256",
                "encoded_bytes",
                "raw_bytes",
                "visible_samples",
                "max_error",
            ):
                if case_rows[1].get(field) != case_rows[8].get(field):
                    same = False
        if not same:
            issues.append(
                {
                    "kind": "parallel-work-mismatch",
                    "comparison": key,
                    "message": "Cannot make a clean 1/8-thread speed comparison",
                }
            )
        output.append(
            {
                "split": key[0],
                "dataset": key[1],
                "units": key[2],
                "epsilon": key[3],
                "method": key[4],
                "same_work_verified": same,
                "encode_speedup_8_over_1": one["encode_seconds"] / eight["encode_seconds"]
                if same and eight["encode_seconds"]
                else None,
                "decode_speedup_8_over_1": one["decode_seconds"] / eight["decode_seconds"]
                if same and eight["decode_seconds"]
                else None,
                "one_thread_encode_seconds": one["encode_seconds"],
                "eight_thread_encode_seconds": eight["encode_seconds"],
                "one_thread_decode_seconds": one["decode_seconds"],
                "eight_thread_decode_seconds": eight["decode_seconds"],
                "one_thread_cpu_seconds": one["measurement_cpu_seconds"],
                "eight_thread_cpu_seconds": eight["measurement_cpu_seconds"],
                "one_thread_peak_rss_bytes": one["process_peak_rss_bytes"],
                "eight_thread_peak_rss_bytes": eight["process_peak_rss_bytes"],
            }
        )
    return output


def _write_csv(path: Path, rows: list[dict]) -> None:
    ignored = {
        key for row in rows for key, value in row.items() if isinstance(value, (dict, list, tuple))
    }
    fields = sorted({key for row in rows for key in row if key not in ignored})
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_plots(
    output: Path,
    runs: list[dict],
    summaries: list[dict],
    measurements: list[dict],
    pairs: list[dict],
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 160,
            "figure.facecolor": "white",
        }
    )
    files = []

    def save(fig, name):
        fig.tight_layout()
        for suffix in ("png", "svg"):
            path = output / f"{name}.{suffix}"
            fig.savefig(path, bbox_inches="tight")
            files.append(path.name)
        plt.close(fig)

    eligible = [
        r
        for r in summaries
        if r["eligible"]
        and r["method"] in PUBLICATION_METHODS
        and r["dataset"] != "synthetic"
        and r["split"] not in ("million_scale", "million")
    ]
    preferred = "heldout" if any(r["split"] == "heldout" for r in eligible) else "calibration"
    eligible = [r for r in eligible if r["split"] == preferred]
    chosen_threads = min((r["threads"] for r in eligible), default=1)
    eligible = [r for r in eligible if r["threads"] == chosen_threads]
    methods = sorted({r["method"] for r in eligible})
    palette = plt.get_cmap("tab20")
    colors = {m: palette(i % 20) for i, m in enumerate(methods)}
    for units in ("pixels", "meters"):
        selected = [r for r in eligible if r["units"] == units]
        datasets = sorted({r["dataset"] for r in selected})
        if not selected:
            continue
        for kind in ("ratio_tolerance", "rate_error", "speed_ratio"):
            fig, axes = plt.subplots(
                1, len(datasets), figsize=(max(7, 5 * len(datasets)), 4.3), squeeze=False
            )
            for axis, dataset in zip(axes[0], datasets):
                subset = [r for r in selected if r["dataset"] == dataset]
                tolerances = sorted({r["epsilon"] for r in subset})
                middle = tolerances[len(tolerances) // 2]
                for method in methods:
                    points = sorted(
                        [r for r in subset if r["method"] == method], key=lambda r: r["epsilon"]
                    )
                    if kind == "speed_ratio":
                        points = [r for r in points if r["epsilon"] == middle]
                    if not points:
                        continue
                    if kind == "ratio_tolerance":
                        xs = [r["epsilon"] for r in points]
                        ys = [r["ratio_successful_only"] for r in points]
                    elif kind == "rate_error":
                        xs = [r["max_error_successful_only"] for r in points]
                        ys = [r["bytes_per_visible_sample_successful_only"] for r in points]
                    else:
                        xs = [r["encode_million_visible_samples_per_second"] for r in points]
                        ys = [r["ratio_successful_only"] for r in points]
                    axis.plot(
                        xs, ys, "o-", ms=4, lw=1, color=colors[method], label=method, alpha=0.9
                    )
                axis.set_title(dataset)
                axis.grid(alpha=0.2)
                if kind == "ratio_tolerance":
                    axis.set_xscale("log")
                    axis.set_xlabel(f"Maximum allowed error ({units})")
                    axis.set_ylabel("Actual raw packet / encoded packet (×)")
                elif kind == "rate_error":
                    axis.set_xscale("symlog", linthresh=min(tolerances) * 0.01)
                    axis.set_xlabel(f"Worst decoded visible-position error ({units})")
                    axis.set_ylabel("Encoded bytes / visible position")
                else:
                    axis.set_xscale("log")
                    axis.set_xlabel("Encoding: million visible positions / second")
                    axis.set_ylabel("Actual compression ratio (×)")
                    axis.text(
                        0.02, 0.02, f"ε = {middle:g} {units}", transform=axis.transAxes, fontsize=8
                    )
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.02),
                ncol=min(6, len(labels)),
                frameon=False,
            )
            fig.suptitle(
                f"{preferred.capitalize()} · {units} · {chosen_threads} threads · passing complete results",
                y=1.03,
            )
            save(fig, f"{preferred}-{units}-{kind}")
    if runs:
        labels = [r["label"] for r in runs]
        x = np.arange(len(runs))
        fig, axes = plt.subplots(1, 2, figsize=(max(9, len(runs) * 1.2), 4.6))
        axes[0].bar(
            x, [r.get("peak_rss_bytes", 0) / 2**20 for r in runs], label="Measured process peak RSS"
        )
        axes[0].plot(
            x,
            [r["resource_controls"].get("memory_budget_bytes", 0) / 2**20 for r in runs],
            "r_",
            ms=16,
            label="Configured memory budget",
        )
        axes[0].set_ylabel("Memory (MiB)")
        axes[0].legend(fontsize=8)
        width = 0.38
        axes[1].bar(
            x - width / 2, [r.get("total_wall_seconds", 0) for r in runs], width, label="Wall"
        )
        axes[1].bar(
            x + width / 2, [r.get("total_cpu_seconds", 0) for r in runs], width, label="Process CPU"
        )
        axes[1].set_ylabel("Whole-run seconds, including warmup")
        axes[1].legend(fontsize=8)
        for axis in axes:
            axis.set_xticks(x, labels, rotation=55, ha="right")
            axis.grid(axis="y", alpha=0.2)
        fig.suptitle("Measured process resources · high-water RSS includes libraries and warmup")
        save(fig, "process-resources")
    verified = [p for p in pairs if p["same_work_verified"]]
    if verified:
        fig, axis = plt.subplots(figsize=(8, max(3, len(verified) * 0.45)))
        y = np.arange(len(verified))
        axis.barh(y - 0.17, [p["encode_speedup_8_over_1"] for p in verified], 0.34, label="Encode")
        axis.barh(y + 0.17, [p["decode_speedup_8_over_1"] for p in verified], 0.34, label="Decode")
        axis.axvline(1, color="black", lw=0.8)
        axis.set_yticks(
            y,
            [
                f"{p['split']} / {p['dataset']} / {p['method']} / ε={p['epsilon']:g}"
                for p in verified
            ],
        )
        axis.set_xlabel("One-thread wall time / eight-thread wall time (×)")
        axis.set_title(
            "Parallel speed · identical sources, packet SHA256 and decoded errors verified"
        )
        axis.legend()
        axis.grid(axis="x", alpha=0.2)
        save(fig, "parallel-speedup")
    synthetic = [
        r
        for r in measurements
        if r["dataset"] == "synthetic" and r["measurement_eligible"] and r["run_eligible"]
    ]
    if synthetic:
        # One middle tolerance and thread count are used in this diagnostic heatmap.
        tolerance = sorted({r["epsilon"] for r in synthetic})[
            len({r["epsilon"] for r in synthetic}) // 2
        ]
        synthetic_threads = min(r["threads"] for r in synthetic)
        synthetic = [
            r for r in synthetic if r["epsilon"] == tolerance and r["threads"] == synthetic_threads
        ]
        cases = sorted({r["case"] for r in synthetic})
        names = sorted({r["method"] for r in synthetic})
        matrix = np.full((len(cases), len(names)), np.nan)
        for row in synthetic:
            matrix[cases.index(row["case"]), names.index(row["method"])] = row["compression_ratio"]
        fig, axis = plt.subplots(figsize=(max(9, len(names) * 0.55), max(4, len(cases) * 0.42)))
        image = axis.imshow(np.log2(matrix), aspect="auto", cmap="viridis")
        axis.set_xticks(np.arange(len(names)), names, rotation=65, ha="right")
        axis.set_yticks(np.arange(len(cases)), [c.removeprefix("synthetic-") for c in cases])
        axis.set_title(
            f"Synthetic diagnostics · log₂(actual ratio), ε={tolerance:g} units · separate from real data"
        )
        fig.colorbar(image, ax=axis, label="log₂ compression ratio")
        save(fig, "synthetic-ratios")
    return files


def analyze(inputs: list[tuple[str, Path]], output_dir: Path, *, plots: bool = True) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    runs, measurements, issues = inspect_runs(inputs)
    summaries = summarize(measurements, issues)
    pairs = parallel_pairs(summaries, measurements, issues)
    result = {
        "analysis_version": 1,
        "analysis_source_sha256": _hash_file(Path(__file__)),
        "runs": runs,
        "issues": issues,
        "all_runs_eligible": all(r["eligible"] for r in runs),
        "no_detected_issues": not issues,
        "summary_contract": "Ratios are sums of actual raw packet bytes divided by sums of actual encoded packet bytes. Failed and partial groups are retained but ineligible; units and datasets remain separate.",
        "dataset_summaries": summaries,
        "parallel_pairs": pairs,
        "plotted_quality_methods": PUBLICATION_METHODS,
        "plots": make_plots(output_dir, runs, summaries, measurements, pairs) if plots else [],
    }
    (output_dir / "analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    _write_csv(output_dir / "dataset-summary.csv", summaries)
    _write_csv(output_dir / "measurements.csv", measurements)
    _write_csv(output_dir / "parallel-pairs.csv", pairs)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", action="append", required=True, help="Unique label=/path/to/formal-results.json"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    inputs = []
    for item in args.input:
        if "=" not in item:
            parser.error("--input expects label=/path/to/results.json")
        label, path = item.split("=", 1)
        if not label or label in {name for name, _ in inputs}:
            parser.error("Input labels must be nonempty and unique")
        inputs.append((label, Path(path)))
    result = analyze(inputs, args.output_dir, plots=not args.no_plots)
    print(
        json.dumps(
            {
                "analysis": str(args.output_dir / "analysis.json"),
                "runs": len(result["runs"]),
                "summaries": len(result["dataset_summaries"]),
                "issues": len(result["issues"]),
                "plots": len(result["plots"]),
            },
            indent=2,
        )
    )
    # An analysis of intentionally incomplete runs is still produced, but never
    # signals a clean complete experiment to an automated caller.
    return 0 if result["no_detected_issues"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
