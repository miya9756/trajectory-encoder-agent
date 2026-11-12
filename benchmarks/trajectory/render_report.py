"""Fill the trajectory report template from audited final benchmark results.

The input template is left untouched unless --overwrite-template is explicit.
This tool never invents values for pending, failed, or incomplete experiments.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import html
import json
import math
import os
from pathlib import Path
import statistics


DISPLAY_METHODS = (
    "raw-zstd",
    "delta",
    "auto-predict",
    "greedy-mixed",
    "dp-mixed",
    "dct",
    "pca",
    "zfp-delta-auto",
)
SCALE_METHODS = ("raw-zstd", "delta", "auto-predict", "greedy-mixed", "dp-mixed")
MIDDLE_EPSILON = {"pixels": 0.5, "meters": 0.01, "units": 0.01}
PLACEHOLDERS = (
    "RESULTS_INTRO",
    "QUALITY_RESULTS",
    "SCALE_RESULTS",
    "RESOURCE_RESULTS",
    "CONCLUSIONS",
)


def _escape(value) -> str:
    return html.escape(str(value), quote=True)


def _number(value, digits=3) -> str:
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "—"
    return f"{value:,.{digits}f}"


def _error(value) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    return f"{value:.5g}"


def _table(headers, rows) -> str:
    return (
        '<div class="scroll"><table><thead><tr>'
        + ''.join(f'<th>{_escape(h)}</th>' for h in headers)
        + '</tr></thead><tbody>'
        + ''.join('<tr>' + ''.join(f'<td>{cell}</td>' for cell in row) + '</tr>' for row in rows)
        + '</tbody></table></div>'
    )


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _repeat_section(repeated: dict) -> str:
    rows = repeated.get("rows", [])
    cases = sorted({r["case"] for r in rows})
    if not rows or any(r.get("repeats") != 3 for r in rows):
        raise ValueError("Repeated timing requires three repetitions for every measurement")
    if repeated.get("complete_requested_run") is not True or repeated.get("failed_measurements", 0):
        raise ValueError("Repeated timing run is incomplete or contains failures")
    if (
        repeated.get("code_changed_during_run") is not False
        or not repeated.get("source_hashes_start")
        or repeated["source_hashes_start"] != repeated.get("source_hashes_end")
    ):
        raise ValueError("Repeated timing source code is missing or changed during the run")
    for row in rows:
        if (
            row.get("status") != "passed"
            or row.get("passed") is not True
            or not row.get("repeat_sizes_equal")
            or not row.get("mask_exact")
            or not row.get("times_exact")
        ):
            raise ValueError("Repeated timing contains a failed or nonrepeatable measurement")
        for label in ("encode", "decode"):
            values = row.get(label + "_seconds_repeats", [])
            if (
                len(values) != 3
                or any(
                    not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values
                )
                or not math.isclose(
                    statistics.median(values), row[label + "_seconds"], rel_tol=1e-12, abs_tol=1e-15
                )
            ):
                raise ValueError(
                    "Repeated timing median differs from the three recorded measurements"
                )
    if len(cases) == 1:
        result = f'<h3>Repeated representative timing</h3><p>This separate timing check uses one declared clip, <code>{_escape(cases[0])}</code>, and three repetitions per selected method. Values are medians of those three measurements, not full-dataset totals.</p>'
        return result + _table(
            ("Method", "ε", "Workers", "Repetitions", "Encode median ms", "Decode median ms"),
            [
                [
                    f'<code>{_escape(r["method"])}</code>',
                    _error(r["epsilon"]),
                    str(r["threads"]),
                    str(r["repeats"]),
                    _number(r["encode_seconds"] * 1000, 2),
                    _number(r["decode_seconds"] * 1000, 2),
                ]
                for r in rows
            ],
        )
    if (
        repeated.get("full_frozen_split") is not True
        or repeated.get("limited")
        or repeated.get("split") != "heldout"
    ):
        raise ValueError("Multi-clip repeated timing must cover the complete frozen held-out split")
    if set(r["method"] for r in rows) != set(SCALE_METHODS):
        raise ValueError(
            "Repeated full-split timing must use the five calibration-selected methods"
        )
    middle = [r for r in rows if r["epsilon"] == MIDDLE_EPSILON.get(r["units"])]
    grouped = defaultdict(list)
    for row in middle:
        grouped[row["dataset"], row["method"]].append(row)
    expected = {"kubric": 6, "adt": 2, "pstudio": 2, "drivetrack": 2}
    if len(rows) != 180 or len(cases) != 12 or len(grouped) != 20:
        raise ValueError("Expected 12 held-out clips × 3 tolerances × 5 methods in repeated timing")
    case_datasets = {r["case"]: r["dataset"] for r in rows}
    actual_grid = {(r["case"], r["epsilon"], r["method"]) for r in rows}
    expected_grid = {
        (case, epsilon, method)
        for case, dataset in case_datasets.items()
        for epsilon in ((0.1, 0.5, 1.0) if dataset == "kubric" else (0.001, 0.01, 0.05))
        for method in SCALE_METHODS
    }
    if (
        actual_grid != expected_grid
        or len(actual_grid) != len(rows)
        or len({r["threads"] for r in rows}) != 1
    ):
        raise ValueError(
            "Repeated timing has missing/duplicate cases, budgets, methods, or inconsistent workers"
        )
    result = (
        '<h3>Three-repetition timing across the held-out split</h3>'
        '<p>This separate check repeats all 12 held-out clips, all three error budgets, and the five calibration-selected methods three times: 180 case–method–tolerance measurements, each containing three encoder/decoder timings. The table shows the middle budget for each source. Each value is the <b>sum of per-clip medians of three repetitions</b>, not a median of the whole data set and not a replacement for the complete single-pass quality comparison or million-track timings.</p>'
    )
    table_rows = []
    for dataset in ("kubric", "adt", "pstudio", "drivetrack"):
        for method in SCALE_METHODS:
            selected = grouped[dataset, method]
            if (
                len(selected) != expected[dataset]
                or len({r["case"] for r in selected}) != expected[dataset]
            ):
                raise ValueError("Repeated timing has duplicate or missing held-out cases")
            workers = sorted({r["threads"] for r in selected})
            table_rows.append(
                [
                    _escape(dataset),
                    f'<code>{_escape(method)}</code>',
                    f'{selected[0]["epsilon"]:g} {_escape(selected[0]["units"])}',
                    ', '.join(map(str, workers)),
                    str(len(selected)),
                    _number(sum(r["encode_seconds"] for r in selected)),
                    _number(sum(r["decode_seconds"] for r in selected)),
                ]
            )
    return result + _table(
        ("Dataset", "Method", "ε", "Workers", "Clips", "Σ encode medians s", "Σ decode medians s"),
        table_rows,
    )


def render(
    template: Path,
    analysis_file: Path,
    output: Path,
    *,
    assets_prefix: str | None = None,
    repeat_results: Path | None = None,
    allow_incomplete: bool = False,
    overwrite_template: bool = False,
    results_dir: Path | None = None,
) -> dict:
    if output.resolve() == template.resolve() and not overwrite_template:
        raise ValueError("Refusing to overwrite the template without --overwrite-template")
    source = template.read_text()
    original_template_sha256 = _file_hash(template)
    for marker in PLACEHOLDERS:
        if source.count(f"<!--{marker}-->") != 1:
            raise ValueError(f"Template must contain exactly one <!--{marker}--> marker")
    analysis = json.loads(analysis_file.read_text())
    runs = analysis["runs"]
    summaries = analysis["dataset_summaries"]
    eligible = [row for row in summaries if row["eligible"]]
    run_json = {}
    for run in runs:
        path = (results_dir / Path(run["path"]).name) if results_dir else Path(run["path"])
        if _file_hash(path) != run["sha256"]:
            raise ValueError(f"Result object changed since analysis: {path}")
        run_json[run["label"]] = json.loads(path.read_text())
    measurements = [
        dict(row, run=label) for label, report in run_json.items() for row in report.get("rows", [])
    ]
    full_heldout = [run for run in runs if run["split"] == "heldout" and run["eligible"]]
    full_calibration = [run for run in runs if run["split"] == "calibration" and run["eligible"]]
    full_synthetic = [run for run in runs if run["split"] == "synthetic" and run["eligible"]]
    million_runs = [
        run
        for run in runs
        if run["split"] == "million" and run["eligible"] and run.get("full_million_tracks")
    ]
    problems = []
    if analysis.get("issues"):
        problems.append(f"Analyzer detected {len(analysis['issues'])} issue(s)")
    if not full_heldout:
        problems.append("Missing complete held-out quality results")
    if not full_calibration:
        problems.append("Missing complete formal calibration results")
    if not full_synthetic:
        problems.append("Missing complete synthetic results")
    if {run["resource_controls"]["threads"] for run in million_runs} != {1, 8}:
        problems.append("Missing complete million-track results for both 1 and 8 workers")
    if any(
        not run["resource_controls"].get("address_space_hard_limit_enabled")
        or run["resource_controls"].get("memory_budget_bytes") != 2**31
        for run in runs
    ):
        problems.append("A formal run lacks the declared hard 2 GiB address-space policy")
    if problems and not allow_incomplete:
        raise ValueError("Final report refused: " + "; ".join(problems))

    def href(filename: str) -> str:
        if assets_prefix is not None:
            return _escape(assets_prefix.rstrip("/") + "/" + filename)
        return _escape(os.path.relpath(analysis_file.parent / filename, output.parent))

    def figure(filename: str, caption: str) -> str:
        if filename not in analysis.get("plots", []):
            return ""
        return f'<figure><img src="{href(filename)}" alt="{_escape(caption)}"><figcaption>{_escape(caption)}</figcaption></figure>'

    full_rows = [r for r in measurements if r["split"] == "heldout"]
    methods = sorted({r["method"] for r in full_rows})
    passed = sum(r.get("status") == "passed" and r.get("passed") is True for r in full_rows)
    heldout_threads = sorted({r["threads"] for r in full_rows})
    million_ok = not problems and len(million_runs) == 2
    intro = (
        f'<div class="hero"><div><b>{len(methods)}</b>methods on held-out data</div>'
        f'<div><b>{passed:,}/{len(full_rows):,}</b>held-out decode audits passed</div>'
        f'<div><b>{"1,048,576" if million_ok else "Pending"}</b>distinct tracks in the scale experiment</div>'
        '<div><b>2 GiB</b>configured hard process address-space ceiling</div></div>'
    )
    if problems:
        intro = (
            '<div class="note"><b>Incomplete research draft.</b> '
            + _escape('; '.join(problems))
            + '. No pending result is a successful measurement.</div>'
            + intro
        )
    else:
        intro += '<p class="note">Every final decoded packet passed its visible-position error test. The results compare actual self-contained packet bytes, including all packet metadata. The best compression method depends on the data; a minimum-knot spline need not produce the smallest file.</p>'
    quality = ['<h3>Held-out measurements</h3>']
    if full_heldout:
        quality.append(
            f'<p>The complete held-out comparison contains {len(methods)} methods and {len(full_rows):,} case–method–tolerance measurements; {passed:,} passed. The table below shows eight predeclared representative methods at the middle error budget. All {len(methods)} methods and all three tolerances remain in the <a href="{href("dataset-summary.csv")}">complete aggregate CSV</a> and <a href="{href("measurements.csv")}">per-case CSV</a>. Encoding and decoding columns sum the measured wall times across the same clips, with the allowed worker limit {_escape(", ".join(map(str,heldout_threads)))}. Independent audit time is separate.</p>'
        )
        for dataset in ("kubric", "adt", "pstudio", "drivetrack"):
            subset = [
                r
                for r in eligible
                if r["split"] == "heldout"
                and r["dataset"] == dataset
                and r["epsilon"] == MIDDLE_EPSILON[r["units"]]
            ]
            if not subset:
                continue
            selected_threads = min(r["threads"] for r in subset)
            subset = [r for r in subset if r["threads"] == selected_threads]
            lookup = {r["method"]: r for r in subset}
            exemplar = subset[0]
            quality.append(
                f'<h3>{_escape(dataset)} · ε = {exemplar["epsilon"]:g} {_escape(exemplar["units"])}</h3><p class="small">{exemplar["cases"]} clips, {exemplar["visible_samples_successful_only"]:,} visible positions; {selected_threads} allowed workers. Ratios divide the sum of raw packet bytes by the sum of encoded packet bytes.</p>'
            )
            rows = []
            for method in DISPLAY_METHODS:
                result = lookup.get(method)
                if result:
                    rows.append(
                        [
                            f'<code>{_escape(method)}</code>',
                            _number(result["ratio_successful_only"], 2) + '×',
                            _number(result["encoded_bytes_successful_only"] / 1024, 1),
                            _error(result["max_error_successful_only"]),
                            _number(result["encode_seconds"]),
                            _number(result["decode_seconds"]),
                        ]
                    )
            quality.append(
                _table(
                    (
                        "Method",
                        "Ratio",
                        "Encoded KiB",
                        f"Max error ({exemplar['units']})",
                        "Encode s",
                        "Decode s",
                    ),
                    rows,
                )
            )
        quality.append(
            figure(
                "heldout-pixels-ratio_tolerance.png",
                "Pixel-domain compression ratios at three fixed error budgets for eight predeclared methods; all methods remain in the CSV tables.",
            )
        )
        quality.append(
            figure(
                "heldout-meters-ratio_tolerance.png",
                "Meter-domain results remain separate for ADT, DriveTrack, and PStudio.",
            )
        )
        quality.append(
            figure(
                "heldout-meters-rate_error.png",
                "Actual worst decoded error and encoded bytes per visible position; equal error limits need not yield equal realized error.",
            )
        )
        quality.append(
            figure(
                "heldout-pixels-speed_ratio.png",
                "Measured encoding throughput against actual compression ratio for Kubric at the middle pixel budget.",
            )
        )
    else:
        quality.append('<p>Complete held-out measurements are pending.</p>')
    scale = []
    scale_summaries = [r for r in eligible if r["split"] in ("million_scale", "million")]
    pair_lookup = {
        p["method"]: p
        for p in analysis.get("parallel_pairs", [])
        if p["split"] in ("million_scale", "million")
    }
    scale_lookup = {(r["method"], r["threads"]): r for r in scale_summaries}
    if million_ok:
        exemplar = next(r for r in scale_summaries if r["threads"] == 1)
        scale.append(
            f'<p>All five selected methods completed all 512 source clips at ε = 0.5 pixels. Each worker setting audited {exemplar["visible_samples_successful_only"]:,} visible positions per method. Their common raw packet total was {_number(exemplar["raw_bytes_successful_only"]/2**20,2)} MiB. Loading, packet encoding, decoding, and auditing are timed separately in the machine-readable results.</p>'
        )
        rows = []
        for method in SCALE_METHODS:
            one = scale_lookup.get((method, 1))
            eight = scale_lookup.get((method, 8))
            pair = pair_lookup.get(method)
            if not one or not eight:
                continue
            exact = bool(pair and pair["same_work_verified"])
            rows.append(
                [
                    f'<code>{_escape(method)}</code>',
                    _number(one["encoded_bytes_successful_only"] / 2**20, 2),
                    _number(one["ratio_successful_only"], 2) + '×',
                    _error(one["max_error_successful_only"]),
                    _number(one["encode_seconds"], 2),
                    _number(eight["encode_seconds"], 2),
                    _number(pair.get("encode_speedup_8_over_1") if pair else None, 2) + '×',
                    _number(one["decode_seconds"], 2),
                    _number(eight["decode_seconds"], 2),
                    "Verified" if exact else '<b>Mismatch</b>',
                ]
            )
        scale.append(
            _table(
                (
                    "Method",
                    "Packet MiB",
                    "Ratio",
                    "Max px error",
                    "Encode 1 s",
                    "Encode 8 s",
                    "Encode speedup",
                    "Decode 1 s",
                    "Decode 8 s",
                    "All packet SHA256",
                ),
                rows,
            )
        )
        scale.append(
            '<p class="small">The 1/8 comparison requires identical source files, method options, actual packet SHA256 digests, and decoded errors. A speedup below 1 means the eight-worker allowance was slower. The native BLAS and Zstd work remain single-threaded; temporal spline fitting and decoding use the permitted parallel kernels.</p>'
        )
        scale.append(
            figure(
                "parallel-speedup.png",
                "Actual one-worker/eight-worker wall-time ratios after exact packet-identity checks; no extrapolation from a smaller data set.",
            )
        )
    else:
        scale.append(
            '<p>Both complete, independently audited million-track worker settings are required before this table is published.</p>'
        )
    scale.append(
        '<p class="small">Byte totals sum complete codec packets, including each packet header. They exclude the optional streaming archive’s additional 8-byte length prefix per packet and its one file-identity header. For 512 packets, the length prefixes add exactly 4,096 bytes; the archive identity adds its separately measurable small header.</p>'
    )
    resources = ['<h3>Measured process resources</h3>']
    resource_rows = []
    for run in runs:
        controls = run["resource_controls"]
        resource_rows.append(
            [
                _escape(run["label"]),
                str(controls.get("threads", "—")),
                _number((run.get("peak_rss_bytes") or 0) / 2**20, 1),
                _number((controls.get("memory_budget_bytes") or 0) / 2**20, 0),
                _number(run.get("total_cpu_seconds"), 2),
                _number(run.get("total_wall_seconds"), 2),
                _number(run.get("warmup_wall_seconds"), 2),
                "Complete" if run["eligible"] else "Ineligible",
            ]
        )
    resources.append(
        _table(
            (
                "Run",
                "Allowed workers",
                "Peak RSS MiB",
                "AS budget MiB",
                "Process CPU s",
                "Whole wall s",
                "Warmup wall s",
                "Checks",
            ),
            resource_rows,
        )
    )
    resources.append(
        '<p class="small">RSS is the measured process high-water mark, including libraries, compilation/cache loading, and retained allocator pages; it is not a per-method scratch estimate. Whole-run CPU and wall times include loading, warmup, raw-reference construction, all methods, audits, and reporting overhead. The codec columns above isolate encoder and decoder wall time. A warmup includes whatever compilation or cache loading actually happened in that process and must not be interpreted as universal cold-compile latency.</p>'
    )
    resources.append(
        figure(
            "process-resources.png",
            "Measured whole-process peak RSS and CPU/wall totals, alongside the configured hard address-space budget.",
        )
    )
    if repeat_results:
        repeated = json.loads(repeat_results.read_text())
        resources.append(_repeat_section(repeated))
    conclusions = []
    middle = [
        r
        for r in eligible
        if r["split"] == "heldout" and r["epsilon"] == MIDDLE_EPSILON.get(r["units"])
    ]
    best_by_dataset = {}
    for result in middle:
        current = best_by_dataset.get(result["dataset"])
        if (
            current is None
            or result["encoded_bytes_successful_only"] < current["encoded_bytes_successful_only"]
        ):
            best_by_dataset[result["dataset"]] = result
    if best_by_dataset:
        winners = '; '.join(
            f'{_escape(dataset)}: <code>{_escape(row["method"])}</code>, {_number(row["ratio_successful_only"],2)}×'
            for dataset, row in sorted(best_by_dataset.items())
        )
        conclusions.append(
            '<p>At the middle held-out tolerances, the smallest complete packets among all tested implementations were '
            + winners
            + '. This comparison uses actual total bytes within each source. Algorithms and settings were frozen before these held-out measurements.</p>'
        )
    by_case = defaultdict(dict)
    for row in full_rows:
        if row.get("status") == "passed":
            by_case[(row["case"], row["epsilon"], row["threads"])][row["method"]] = row
    comparable = [
        rows for rows in by_case.values() if "greedy-mixed" in rows and "dp-mixed" in rows
    ]
    if comparable:
        greedy_smaller = sum(
            rows["greedy-mixed"]["encoded_bytes"] < rows["dp-mixed"]["encoded_bytes"]
            for rows in comparable
        )
        conclusions.append(
            f'<p>Greedy mixed splines produced a smaller final packet than DP mixed splines in {greedy_smaller} of {len(comparable)} matched held-out case–tolerance pairs. The dynamic program minimizes additive pre-entropy record bytes in its finite candidate family; the final Zstd stream has a different objective. Neither this DP nor least-squares proposals certify a global optimum over all continuous splines.</p>'
        )
    synthetic_rows = [
        r
        for r in measurements
        if r["split"] == "synthetic" and r.get("status") == "passed" and r["epsilon"] == 0.01
    ]
    diagnostics = []
    for name in ("random_walk", "noisy_smooth", "coherent_field"):
        subset = [r for r in synthetic_rows if r["case"] == "synthetic-" + name]
        if subset:
            best = min(subset, key=lambda r: r["encoded_bytes"])
            dp = next((r for r in subset if r["method"] == "dp-mixed"), None)
            text = f'{_escape(name)}: best <code>{_escape(best["method"])}</code> {_number(best["compression_ratio"],2)}×'
            if dp:
                text += f', DP mixed {_number(dp["compression_ratio"],2)}×'
            diagnostics.append(text)
    if diagnostics:
        conclusions.append(
            '<p>The synthetic diagnostics are separate from the real benchmark. At ε = 0.01 synthetic units, '
            + '; '.join(diagnostics)
            + '. Noise and incoherent motion can change which representation wins; smooth-model success alone does not establish a dense-field compression result.</p>'
        )
        conclusions.append(
            figure(
                "synthetic-ratios.png",
                "Controlled synthetic cases, including noise and discontinuities, shown separately from the real-data compression measurements.",
            )
        )
    verified_pairs = [p for p in pair_lookup.values() if p["same_work_verified"]]
    if verified_pairs:
        improved = sum(p["encode_speedup_8_over_1"] > 1 for p in verified_pairs)
        conclusions.append(
            f'<p>Eight allowed workers improved encoder wall time for {improved} of the {len(verified_pairs)} scale methods under the measured 24-frame packet granularity. Independent tracks permit parallel work, but scheduling and serial stages still determine the observed gain. CPU time and memory are reported alongside wall time.</p>'
        )
    conclusions.append(
        '<p>A polynomial codec is useful when a downstream task needs a compact parametric curve. For storage alone, compare its actual bitstream against predictive residuals and transforms. This experiment establishes measured tradeoffs on the declared local data and tolerances; it makes no state-of-the-art claim.</p>'
    )
    chunks = dict(
        RESULTS_INTRO=intro,
        QUALITY_RESULTS='\n'.join(quality),
        SCALE_RESULTS='\n'.join(scale),
        RESOURCE_RESULTS='\n'.join(resources),
        CONCLUSIONS='\n'.join(conclusions),
    )
    for marker, value in chunks.items():
        source = source.replace(f"<!--{marker}-->", value)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(source)
    provenance = {
        "template": str(template.resolve()),
        "template_sha256": original_template_sha256,
        "analysis": str(analysis_file.resolve()),
        "analysis_sha256": _file_hash(analysis_file),
        "renderer_sha256": _file_hash(Path(__file__)),
        "output": str(output.resolve()),
        "output_sha256": _file_hash(output),
        "complete": not problems,
        "problems": problems,
        "heldout_methods": methods,
        "heldout_measurements": len(full_rows),
        "heldout_passed": passed,
        "representative_quality_methods": DISPLAY_METHODS,
        "million_methods": SCALE_METHODS,
        "repeat_results_sha256": _file_hash(repeat_results) if repeat_results else None,
    }
    output.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--assets-prefix", help="URL prefix for analysis CSV/PNG assets; default relative to output"
    )
    parser.add_argument("--repeat-results", type=Path)
    parser.add_argument(
        "--results-dir",
        type=Path,
        help="Relocated final JSON directory; uses each analysis input basename",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Research draft only; visibly marks missing final evidence",
    )
    parser.add_argument("--overwrite-template", action="store_true")
    args = parser.parse_args(argv)
    result = render(
        args.template,
        args.analysis,
        args.output,
        assets_prefix=args.assets_prefix,
        repeat_results=args.repeat_results,
        allow_incomplete=args.allow_incomplete,
        overwrite_template=args.overwrite_template,
        results_dir=args.results_dir,
    )
    print(
        json.dumps(
            {
                "output": result["output"],
                "complete": result["complete"],
                "heldout_measurements": result["heldout_measurements"],
                "problems": result["problems"],
            },
            indent=2,
        )
    )
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
