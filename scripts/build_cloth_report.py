#!/usr/bin/env python3
"""Render saved cloth-mesh measurements as HTML, plots and editable LaTeX.

No training, encoding, source arrays or benchmark subprocesses are used. Input
reports are read once, checked for matching frozen data/code identities, and
copied byte-for-byte into the output evidence directory. PNG/SVG plots describe
measurements; an optional method figure is explicitly a conceptual schematic.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import resource
import shutil
import statistics
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MEDIUM = 5e-4
SOURCE_ZIP_MAX_BYTES = 4 << 20
SOURCE_ZIP_MAX_RAW_BYTES = 16 << 20
NEW_LABELS = {"control", "mesh-graph"}
INK, TEAL, MUTED = "#173349", "#087f81", "#5d7180"
COLORS = {
    "lossless": "#718096",
    "delta": "#4b7491",
    "delta2": "#8a9cad",
    "temporal": "#23a6b7",
    "grouped-motion": "#087f81",
    "affine": "#8d84b7",
    "basis": "#af799e",
    "control": "#db8b2d",
    "rigid": "#6e9458",
    "pca": "#ba6073",
    "mesh-graph": "#6347a4",
    "prior-native-best": "#777777",
    "full-field-tournament": "#102b3e",
}
NAMES = {
    "lossless": "Lossless",
    "delta": "Delta",
    "delta2": "Delta2",
    "temporal": "Temporal",
    "grouped-motion": "Grouped motion",
    "affine": "Affine",
    "basis": "Shared basis",
    "control": "Control lattice",
    "rigid": "Rigid groups",
    "pca": "PCA",
    "mesh-graph": "Mesh graph",
    "prior-native-best": "Prior point-codec best",
    "full-field-tournament": "Full-field tournament",
}


def _identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _reject_constant(value):
    raise ValueError("Nonfinite JSON number: " + value)


def _read(path):
    raw = Path(path).read_bytes()
    return raw, json.loads(raw, parse_constant=_reject_constant)


def _read_measured_source(path, expected_sha256):
    """Verify a bounded snapshot against the measurement's complete source map.

    No ZIP member is extracted. Returning the checked archive bytes also ensures
    the copied snapshot cannot change between verification and publication.
    """

    def safe_name(name):
        return (
            isinstance(name, str)
            and bool(name)
            and "\\" not in name
            and ":" not in name
            and "\x00" not in name
            and all(part not in ("", ".", "..") for part in name.split("/"))
        )

    if not expected_sha256 or any(
        not safe_name(name)
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
        for name, digest in expected_sha256.items()
    ):
        raise ValueError("Invalid recorded source-name/SHA-256 map")
    path = Path(path)
    if path.stat().st_size > SOURCE_ZIP_MAX_BYTES:
        raise ValueError("Measured source ZIP exceeds the 4 MiB compressed limit")
    with path.open("rb") as stream:
        raw = stream.read(SOURCE_ZIP_MAX_BYTES + 1)
    if len(raw) > SOURCE_ZIP_MAX_BYTES:
        raise ValueError("Measured source ZIP exceeds the 4 MiB compressed limit")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            members = archive.infolist()
            names = [member.filename for member in members]
            if len(names) != len(set(names)):
                raise ValueError("Measured source ZIP has duplicate member names")
            if any(
                not safe_name(member.filename) or member.orig_filename != member.filename
                for member in members
            ):
                raise ValueError("Measured source ZIP has an unsafe member path")
            if set(names) != set(expected_sha256):
                raise ValueError("Measured source ZIP names differ from recorded source files")
            raw_bytes = sum(member.file_size for member in members)
            if raw_bytes > SOURCE_ZIP_MAX_RAW_BYTES:
                raise ValueError("Measured source ZIP exceeds the 16 MiB raw limit")
            for member in members:
                if member.is_dir() or member.flag_bits & 1:
                    raise ValueError("Measured source ZIP members must be unencrypted source files")
                digest = hashlib.sha256()
                count = 0
                with archive.open(member) as stream:
                    while chunk := stream.read(64 << 10):
                        count += len(chunk)
                        if count > member.file_size or count > SOURCE_ZIP_MAX_RAW_BYTES:
                            raise ValueError("Measured source ZIP expansion exceeds its limit")
                        digest.update(chunk)
                if (
                    count != member.file_size
                    or digest.hexdigest() != expected_sha256[member.filename]
                ):
                    raise ValueError("Measured source ZIP SHA-256 mismatch: " + member.filename)
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as error:
        raise ValueError("Invalid measured source ZIP: " + str(error)) from error
    return raw, dict(
        path="measured-source.zip",
        sha256=hashlib.sha256(raw).hexdigest(),
        compressed_bytes=len(raw),
        raw_bytes=raw_bytes,
        source_files=len(members),
        verified_against="code_source_sha256",
    )


def _fmt(value, digits=3):
    if value is None:
        return "—"
    return f"{value:,.{digits}f}" if isinstance(value, (int, float)) else str(value)


def _short(sample):
    name = sample["id"]
    kind = "Garment" if "garment" in name else "Grasp" if "grasp" in name else "Collision"
    return kind + " " + name.rsplit("sim_", 1)[-1].lstrip("0")


def _normal(row, name):
    metrics = row.get("metrics", {})
    return metrics.get(name, metrics.get("normal_metrics", {}).get(name))


def validate(cal, eva, cal_raw):
    """Check reports internally and across splits without opening source arrays."""
    for report, split in ((cal, "calibration"), (eva, "evaluation")):
        if report.get("schema") != 1 or report.get("split") != split:
            raise ValueError("Wrong cloth report schema or split")
        p = report["protocol"]
        if _identity(p) != report.get("protocol_sha256") or p["split"] != split:
            raise ValueError("Frozen protocol fingerprint differs")
        source = p["source_sha256"]
        if report.get("source_sha256_start") != source:
            raise ValueError("Measurement source-start identity differs")
        if report.get("source_sha256_end") is not None and report["source_sha256_end"] != source:
            raise ValueError("Codec source changed during measurements")
        if report["status"] == "complete" and report.get("source_sha256_end") != source:
            raise ValueError("Complete measurements lack a final matching source identity")
        samples = {s["id"]: s for s in p["samples"]}
        candidates = {c["label"]: c for c in p["candidates"]}
        seen = set()
        for row in report["rows"]:
            key = row["sample_id"], row["epsilon_ratio"], row["label"]
            if (
                key in seen
                or key[0] not in samples
                or key[1] not in p["epsilon_ratios"]
                or key[2] not in candidates
            ):
                raise ValueError("Duplicate or nonprotocol measurement row")
            seen.add(key)
            sample = samples[key[0]]
            candidate = candidates[key[2]]
            if (
                row["method"] != candidate["method"]
                or row["options"] != candidate["options"]
                or not math.isclose(
                    row["epsilon"],
                    key[1] * sample["initial_bbox_diagonal"],
                    rel_tol=1e-12,
                    abs_tol=0,
                )
            ):
                raise ValueError("Measurement quality/options differ from the frozen protocol")
            if row["status"] == "pass":
                metrics = row["metrics"]
                fingerprint = _identity(source)
                if (
                    row.get("source_fingerprint_before") != fingerprint
                    or row.get("source_fingerprint_after") != fingerprint
                ):
                    raise ValueError("Passing row lacks matching before/after source fingerprints")
                if (
                    type(row["complete_bytes"]) is not int
                    or row["complete_bytes"] <= 0
                    or metrics.get("complete_bytes") != row["complete_bytes"]
                    or metrics.get("raw_geometry_bytes") != sample["raw_geometry_bytes"]
                    or metrics.get("source_shape") != sample["shape"]
                    or metrics.get("visible_samples") != sample["shape"][0] * sample["shape"][1]
                    or metrics.get("audit_passed") is not True
                    or metrics.get("full_coverage") is not True
                    or not math.isfinite(metrics.get("max_error", float("nan")))
                    or not 0 <= metrics["max_error"] <= row["epsilon"]
                ):
                    raise ValueError(
                        "Passing row failed complete-byte/coverage/position validation"
                    )
            elif row.get("complete_bytes") is not None:
                raise ValueError("Failed/partial row incorrectly has successful archive bytes")
        expected = len(samples) * len(p["epsilon_ratios"]) * len(candidates)
        if report["status"] == "complete" and len(seen) != expected:
            raise ValueError("Complete report is missing planned trials")
    cp, ep = cal["protocol"], eva["protocol"]
    for key in (
        "data_manifest_sha256",
        "dataset_repository",
        "dataset_revision",
        "source_sha256",
        "limits",
        "all_candidates",
    ):
        if cp[key] != ep[key]:
            raise ValueError("Calibration/evaluation mismatch: " + key)
    cal_ids = {s["id"] for s in cp["samples"]}
    if cal_ids.intersection(s["id"] for s in ep["samples"]):
        raise ValueError("Calibration/evaluation clip IDs overlap")
    if {s["source_npz_sha256"] for s in cp["samples"]}.intersection(
        s["source_npz_sha256"] for s in ep["samples"]
    ):
        raise ValueError("Calibration/evaluation raw-source identities overlap")
    link = ep.get("calibration_report")
    if (
        link is None
        or link.get("sha256") != hashlib.sha256(cal_raw).hexdigest()
        or link.get("protocol_sha256") != cal["protocol_sha256"]
    ):
        raise ValueError("Evaluation is not linked to this exact calibration record")
    expected_excluded = {r["label"] for r in cal["rows"] if r["status"] == "budget_failure"}
    if set(ep.get("excluded_after_calibration", {})) != expected_excluded:
        raise ValueError("Evaluation budget exclusions differ from calibration failures")
    if expected_excluded.intersection(c["label"] for c in ep["candidates"]):
        raise ValueError("A calibration-budget-rejected candidate was evaluated")
    return cal["status"] == eva["status"] == "complete"


def summarize(cal, eva, complete):
    p = eva["protocol"]
    labels = [c["label"] for c in p["candidates"]]
    rank = {label: i for i, label in enumerate(labels)}
    samples = p["samples"]
    lookup = {(r["sample_id"], r["epsilon_ratio"], r["label"]): r for r in eva["rows"]}
    selected, aggregates = [], []
    for sample in samples:
        for ratio in p["epsilon_ratios"]:
            passed = [
                lookup[(sample["id"], ratio, label)]
                for label in labels
                if lookup.get((sample["id"], ratio, label), {}).get("status") == "pass"
            ]
            winner = (
                min(passed, key=lambda r: (r["complete_bytes"], rank[r["label"]]))
                if passed
                else None
            )
            prior = [r for r in passed if r["label"] not in NEW_LABELS]
            prior = (
                min(prior, key=lambda r: (r["complete_bytes"], rank[r["label"]])) if prior else None
            )
            selected.append(
                dict(
                    sample_id=sample["id"],
                    case=_short(sample),
                    epsilon_ratio=ratio,
                    epsilon=ratio * sample["initial_bbox_diagonal"],
                    raw_geometry_bytes=sample["raw_geometry_bytes"],
                    selected_label=winner["label"] if winner else None,
                    complete_bytes=winner["complete_bytes"] if winner else None,
                    raw_to_complete_ratio=sample["raw_geometry_bytes"] / winner["complete_bytes"]
                    if winner
                    else None,
                    max_error=winner["metrics"]["max_error"] if winner else None,
                    rms_error=winner["metrics"]["rms_error"] if winner else None,
                    normal_p95_degrees=_normal(winner, "normal_p95_degrees") if winner else None,
                    normal_flip_count=_normal(winner, "normal_flip_count") if winner else None,
                    prior_native_label=prior["label"] if prior else None,
                    prior_native_bytes=prior["complete_bytes"] if prior else None,
                )
            )
    for ratio in p["epsilon_ratios"]:
        for label in labels + ["prior-native-best", "full-field-tournament"]:
            raw = sum(s["raw_geometry_bytes"] for s in samples)
            if label in ("prior-native-best", "full-field-tournament"):
                key = "prior_native_bytes" if label == "prior-native-best" else "complete_bytes"
                values = [s[key] for s in selected if s["epsilon_ratio"] == ratio]
            else:
                values = [
                    lookup.get((s["id"], ratio, label), {}).get("complete_bytes") for s in samples
                ]
            passed = sum(v is not None for v in values)
            total = sum(values) if passed == len(samples) else None
            aggregates.append(
                dict(
                    label=label,
                    epsilon_ratio=ratio,
                    passing_clips=passed,
                    expected_clips=len(samples),
                    complete_bytes=total,
                    raw_geometry_bytes=raw,
                    raw_to_complete_ratio=raw / total if total else None,
                )
            )
    runtime, normals = [], []
    for label in labels:
        rows = [
            r
            for r in eva["rows"]
            if r["label"] == label and r["epsilon_ratio"] == MEDIUM and r["status"] == "pass"
        ]
        metrics = [r["metrics"] for r in rows]

        def median(key):
            values = [r[key] for r in metrics if r.get(key) is not None]
            return statistics.median(values) if values else None

        runtime.append(
            dict(
                label=label,
                clips=len(rows),
                median_encode_seconds=median("encode_seconds"),
                median_decode_seconds=median("decode_seconds"),
                median_audit_seconds=median("audit_seconds"),
                median_warmup_seconds=statistics.median(r["warmup_seconds"] for r in rows)
                if rows
                else None,
                median_peak_rss_mib=statistics.median(r["peak_rss_mib"] for r in rows)
                if rows
                else None,
                max_peak_rss_mib=max((r["peak_rss_mib"] for r in rows), default=None),
            )
        )
        normal_rows = [r for r in rows if _normal(r, "normal_metrics_defined")]
        count = sum(_normal(r, "normal_samples") for r in normal_rows)
        flip = sum(_normal(r, "normal_flip_count") for r in normal_rows)
        vals = [_normal(r, "normal_p95_degrees") for r in normal_rows]
        normals.append(
            dict(
                label=label,
                clips=len(normal_rows),
                normal_samples=count,
                normal_flip_count=flip,
                normal_flip_percent=100 * flip / count if count else None,
                median_clip_normal_p95_degrees=statistics.median(vals) if vals else None,
                worst_clip_normal_p95_degrees=max(vals) if vals else None,
            )
        )
    failures = [
        dict(
            split=rpt["split"],
            **{
                k: r.get(k)
                for k in (
                    "trial_id",
                    "sample_id",
                    "epsilon_ratio",
                    "label",
                    "status",
                    "error",
                    "error_type",
                    "process_wall_seconds",
                )
            },
        )
        for rpt in (cal, eva)
        for r in rpt["rows"]
        if r["status"] != "pass"
    ]
    medium = {a["label"]: a for a in aggregates if a["epsilon_ratio"] == MEDIUM}
    winner = medium.get("full-field-tournament", {})
    delta = medium.get("delta", {}).get("complete_bytes")
    prior = medium.get("prior-native-best", {}).get("complete_bytes")
    total = winner.get("complete_bytes")
    return dict(
        schema=1,
        status="complete" if complete else "incomplete",
        scope="fixed full-field codec tournament on frozen cloth simulations; no generic-pilot or state-of-the-art claim",
        calibration_clips=len(cal["protocol"]["samples"]),
        evaluation_clips=len(samples),
        evaluation_rows=len(eva["rows"]),
        expected_evaluation_rows=len(samples) * len(labels) * len(p["epsilon_ratios"]),
        passing_evaluation_rows=sum(r["status"] == "pass" for r in eva["rows"]),
        candidate_labels=labels,
        excluded_after_calibration=p["excluded_after_calibration"],
        epsilon_ratios=p["epsilon_ratios"],
        medium_epsilon_ratio=MEDIUM,
        selected=selected,
        aggregates=aggregates,
        runtime=runtime,
        normals=normals,
        failures=failures,
        headline=dict(
            raw_to_complete_ratio=winner.get("raw_to_complete_ratio") if complete else None,
            complete_bytes=total if complete else None,
            fewer_bytes_than_delta_percent=100 * (1 - total / delta)
            if complete and total and delta
            else None,
            fewer_bytes_than_prior_native_best_percent=100 * (1 - total / prior)
            if complete and total and prior
            else None,
        ),
        resources=p["limits"],
        calibration_elapsed_seconds=cal["elapsed_seconds"],
        evaluation_elapsed_seconds=eva["elapsed_seconds"],
        archive_bytes=cal["archive_bytes"] + eva["archive_bytes"],
        dataset_repository=p["dataset_repository"],
        dataset_revision=p["dataset_revision"],
        data_manifest_sha256=p["data_manifest_sha256"],
        code_source_sha256=p["source_sha256"],
        byte_scope=p["byte_objective"],
        raw_denominator=p["raw_denominator"],
        scale_rule=p["scale_rule"],
        self_intersections_certified=False,
    )


def plots(summary, eva, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    import numpy as np

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "svg.fonttype": "none",
            "svg.hashsalt": "cloth-compression-report-v1",
        }
    )
    output.mkdir(parents=True, exist_ok=True)
    paths = []

    def save(fig, name):
        for ext in ("png", "svg"):
            p = output / f"{name}.{ext}"
            fig.savefig(
                p, dpi=165, facecolor="white", metadata={"Date": None} if ext == "svg" else None
            )
            if ext == "svg":
                p.write_text("\n".join(s.rstrip() for s in p.read_text().splitlines()) + "\n")
            paths.append(p)
        plt.close(fig)

    def style(ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#dfe8ed", lw=0.7, alpha=0.8)
        ax.set_axisbelow(True)

    labels = summary["candidate_labels"]
    ratios = summary["epsilon_ratios"]
    values = {(a["label"], a["epsilon_ratio"]): a for a in summary["aggregates"]}
    fig, ax = plt.subplots(figsize=(11.5, 5.3))
    fig.subplots_adjust(left=0.08, right=0.73, bottom=0.20, top=0.84)
    for label in labels + ["prior-native-best", "full-field-tournament"]:
        ys = [values[(label, r)]["raw_to_complete_ratio"] or np.nan for r in ratios]
        ax.plot(
            ratios,
            ys,
            marker="o",
            color=COLORS.get(label, TEAL),
            lw=2.6 if label == "full-field-tournament" else 1.5,
            ls="--" if label == "prior-native-best" else "-",
            label=NAMES.get(label, label),
        )
    ax.set_xscale("log")
    ax.set_xticks(ratios, [f"{r:g}" for r in ratios])
    ax.set_xlabel("Maximum position budget / initial-frame bbox diagonal")
    ax.set_ylabel("Raw geometry bytes / complete archive bytes (×)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.01), fontsize=8.8, frameon=False)
    ax.set_title(
        "Aggregate held-out geometry compression",
        loc="left",
        fontsize=15,
        fontweight="bold",
        pad=17,
    )
    style(ax)
    fig.text(
        0.08,
        0.055,
        "Only candidates passing every held-out clip at a tolerance have an aggregate ratio. Missing/failed measurements are not zero bytes.",
        fontsize=9,
        color=MUTED,
    )
    save(fig, "01-rate-distortion")

    samples = eva["protocol"]["samples"]
    lookup = {(r["sample_id"], r["epsilon_ratio"], r["label"]): r for r in eva["rows"]}
    chosen = {r["sample_id"]: r for r in summary["selected"] if r["epsilon_ratio"] == MEDIUM}
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.25, top=0.82)
    series = [
        ("delta", "Delta"),
        ("prior-native-best", "Prior point-codec best"),
        ("control", "Control lattice"),
        ("mesh-graph", "Mesh graph"),
    ]
    x = np.arange(len(samples))
    width = 0.19
    for j, (label, name) in enumerate(series):
        vals = []
        for s in samples:
            value = (
                chosen[s["id"]]["prior_native_bytes"]
                if label == "prior-native-best"
                else lookup.get((s["id"], MEDIUM, label), {}).get("complete_bytes")
            )
            vals.append(value / 1e6 if value is not None else np.nan)
        ax.bar(x + (j - 1.5) * width, vals, width, color=COLORS[label], label=name)
    ax.set_xticks(x, [_short(s).replace(" ", "\n", 1) for s in samples])
    ax.set_ylabel("Complete geometry archive (decimal MB)")
    ax.legend(loc="upper left", ncol=2, fontsize=9, frameon=False)
    ax.set_title(
        f"Per-clip storage at relative epsilon {MEDIUM:g}",
        loc="left",
        fontsize=15,
        fontweight="bold",
        pad=17,
    )
    style(ax)
    fig.text(
        0.08,
        0.055,
        "Prior best excludes the new control-lattice and mesh-graph candidates; it is the smallest passing evaluated point-codec packet collection.",
        fontsize=8.8,
        color=MUTED,
    )
    save(fig, "02-per-clip-bytes")

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.4))
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.33, top=0.82, wspace=0.24)
    x = np.arange(len(labels))
    runtime = {r["label"]: r for r in summary["runtime"]}
    for offset, key, title, color in [
        (-0.18, "median_encode_seconds", "Encode", TEAL),
        (0.18, "median_decode_seconds", "Decode", "#d9902f"),
    ]:
        vals = [runtime[l][key] if runtime[l][key] is not None else np.nan for l in labels]
        a.bar(x + offset, vals, 0.34, label=title, color=color)
    if any((runtime[l]["median_encode_seconds"] or 0) > 0 for l in labels):
        a.set_yscale("log")
    a.set_ylabel("Seconds, median over passing clips (log)")
    a.legend(frameon=False, fontsize=9)
    a.set_title("Recorded encode/decode costs", loc="left", fontweight="bold")
    b.plot(
        x,
        [
            runtime[l]["median_peak_rss_mib"]
            if runtime[l]["median_peak_rss_mib"] is not None
            else np.nan
            for l in labels
        ],
        "o",
        color=TEAL,
        label="Median peak",
    )
    b.plot(
        x,
        [
            runtime[l]["max_peak_rss_mib"] if runtime[l]["max_peak_rss_mib"] is not None else np.nan
            for l in labels
        ],
        "_",
        color="#d9902f",
        ms=12,
        label="Maximum peak",
    )
    b.set_ylabel("Isolated child peak RSS (MiB)")
    b.legend(frameon=False, fontsize=9)
    b.set_title("Whole-child memory, including warm-up/audit", loc="left", fontweight="bold")
    for ax in (a, b):
        ax.set_xticks(x, [NAMES.get(l, l) for l in labels], rotation=55, ha="right", fontsize=8)
        style(ax)
    fig.text(
        0.065,
        0.055,
        "Single passes at medium epsilon. Tiny warm-up does not guarantee every real-input JIT signature is compiled; no steady-state speedup claim.",
        fontsize=8.8,
        color=MUTED,
    )
    save(fig, "03-runtime-memory")

    palette = [COLORS.get(l, TEAL) for l in labels]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    fig.subplots_adjust(left=0.22, right=0.78, bottom=0.20, top=0.81)
    matrix = np.full((len(samples), len(ratios)), np.nan)
    for i, s in enumerate(samples):
        for j, r in enumerate(ratios):
            item = next(
                z
                for z in summary["selected"]
                if z["sample_id"] == s["id"] and z["epsilon_ratio"] == r
            )
            if item["selected_label"] is not None:
                matrix[i, j] = labels.index(item["selected_label"])
    cmap = ListedColormap(palette)
    cmap.set_bad("#eeeeee")
    ax.imshow(matrix, cmap=cmap, vmin=-0.5, vmax=len(labels) - 0.5, aspect="auto")
    for i in range(len(samples)):
        for j in range(len(ratios)):
            label = labels[int(matrix[i, j])] if np.isfinite(matrix[i, j]) else "No result"
            ax.text(
                j,
                i,
                NAMES.get(label, label),
                ha="center",
                va="center",
                fontsize=8.7,
                color="white" if label != "No result" else MUTED,
                fontweight="bold",
            )
    ax.set_xticks(range(len(ratios)), [f"{r:g}" for r in ratios])
    ax.set_yticks(range(len(samples)), [_short(s) for s in samples])
    ax.set_xlabel("Relative epsilon")
    ax.set_title("Which complete archive wins?", loc="left", fontsize=15, fontweight="bold", pad=17)
    used = sorted({int(x) for x in matrix.ravel() if np.isfinite(x)})
    if used:
        ax.legend(
            handles=[
                Patch(facecolor=palette[i], label=NAMES.get(labels[i], labels[i])) for i in used
            ],
            loc="upper left",
            bbox_to_anchor=(1.02, 1.01),
            fontsize=8.5,
            frameon=False,
        )
    fig.text(
        0.08,
        0.055,
        "This is a measured full-field tournament over the frozen eligible list; it does not evaluate the generic pilot selector or untested encoders.",
        fontsize=9,
        color=MUTED,
    )
    save(fig, "04-selection-matrix")

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.1))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.32, top=0.82, wspace=0.26)
    nrm = {r["label"]: r for r in summary["normals"]}
    x = np.arange(len(labels))
    a.bar(
        x,
        [
            nrm[l]["median_clip_normal_p95_degrees"]
            if nrm[l]["median_clip_normal_p95_degrees"] is not None
            else np.nan
            for l in labels
        ],
        color=[COLORS[l] for l in labels],
    )
    a.plot(
        x,
        [
            nrm[l]["worst_clip_normal_p95_degrees"]
            if nrm[l]["worst_clip_normal_p95_degrees"] is not None
            else np.nan
            for l in labels
        ],
        "_",
        color=INK,
        ms=10,
        label="Worst clip p95",
    )
    a.set_ylabel("Normal-angle p95 (degrees)")
    a.legend(frameon=False, fontsize=8)
    a.set_title("Normals at medium position epsilon", loc="left", fontweight="bold")
    b.bar(
        x,
        [
            nrm[l]["normal_flip_percent"] if nrm[l]["normal_flip_percent"] is not None else np.nan
            for l in labels
        ],
        color=[COLORS[l] for l in labels],
    )
    b.set_ylabel("Normal dot<0 face-time samples (%)")
    b.set_title("Orientation changes among valid normal pairs", loc="left", fontweight="bold")
    for ax in (a, b):
        ax.set_xticks(x, [NAMES.get(l, l) for l in labels], rotation=55, ha="right", fontsize=8)
        style(ax)
    fig.text(
        0.07,
        0.055,
        "Degenerate faces are counted separately and excluded from normal pairs. Position tolerance does not certify collision-free or intersection-free cloth.",
        fontsize=8.8,
        color=MUTED,
    )
    save(fig, "05-normal-quality")
    return paths


def _table(headers, rows):
    return (
        '<div class="table-wrap"><table><thead><tr>'
        + ''.join('<th>' + html.escape(str(s)) + '</th>' for s in headers)
        + '</tr></thead><tbody>'
        + ''.join(
            '<tr>' + ''.join('<td>' + html.escape(str(v)) + '</td>' for v in row) + '</tr>'
            for row in rows
        )
        + '</tbody></table></div>'
    )


def _figure(path, caption):
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return (
        '<figure><img src="data:image/png;base64,'
        + data
        + '" alt="'
        + html.escape(caption, quote=True)
        + '"><figcaption>'
        + html.escape(caption)
        + '</figcaption></figure>'
    )


def html_report(summary, cal, eva, output, method_figure):
    s = summary
    p = eva["protocol"]
    h = s["headline"]
    title = "Cloth mesh compression: shared motion, sparse time, and topology"
    if s["status"] == "complete":
        lead = (
            f"At relative epsilon {MEDIUM:g}, the full-field tournament stores the held-out meshes in {_fmt(h['complete_bytes']/1e6)} MB, "
            f"{_fmt(h['raw_to_complete_ratio'],2)}× smaller than dense XYZ, timestamps and one triangle array. "
            f"It uses {_fmt(h['fewer_bytes_than_delta_percent'],2)}% fewer bytes than delta."
        )
    else:
        lead = "These measurements are incomplete. Passing rows remain visible, but no completed held-out headline is assigned."
    body = f'<div class="tag">Frozen simulation benchmark · {html.escape(s["status"])}</div><h1>{title}</h1><p class="lead">{lead}</p>'
    body += '<nav><a href="#methods">Methods</a> · <a href="#rates">Storage</a> · <a href="#cost">Costs</a> · <a href="#normals">Normals</a> · <a href="#failures">Failures</a> · <a href="#provenance">Evidence</a></nav>'
    body += f'<p>{s["calibration_clips"]} calibration clips and {s["evaluation_clips"]} disjoint held-out clips cover garments, robotic grasping and collision scenes. '
    body += f'{s["passing_evaluation_rows"]}/{s["expected_evaluation_rows"]} planned held-out trials passed. Every successful archive retains all vertices, all original frame times and exact fixed connectivity.</p>'
    body += '<div class="note"><b>Scope.</b> The graph reference uses a whole-field BFS tree over mesh edges; other native policies use independent 128-track packets. This difference is explicit, and the graph method is a new simple reference rather than a published state-of-the-art mesh codec. The tournament compares complete archives, not only trajectory payloads. No generic-pilot selection or published-codec superiority claim is made.</div>'
    body += '<h2 id="methods">Representations and the measured decision</h2>'
    if method_figure:
        body += _figure(
            method_figure,
            'Conceptual methods diagram, not a measured performance plot: virtual controls, topology prediction and the vertex-to-surface position bound.',
        )
    body += '<p><b>Control lattice.</b> Decoded first-frame seeds define implicit bilinear/trilinear corner weights. A small set of virtual control displacement curves is fitted and temporally compressed. The encoder decodes the saved model before forming per-vertex residuals, then audits final source-dtype positions. This is a cage-inspired lattice predictor, not a reproduction of closed-cage mean-value-coordinate compression.</p>'
    body += '<p><b>Mesh graph.</b> A deterministic BFS forest uses actual triangle edges. Quantized coordinates are differenced against graph parents and then through time; inverse integer operations add no new geometric loss. Tree/permutation, faces, timestamps and the complete packet all count. Raw storage competes as a safe witness.</p>'
    body += '<p><b>Surface implication.</b> With identical connectivity and all vertex identities retained, a barycentric surface point has error at most the maximum of its vertex errors. This bounds corresponding piecewise-linear surface positions at original frame times. It does not bound normals, derivatives, self-intersections or contact preservation.</p>'
    body += '<h2 id="rates">Matched position budgets and complete bytes</h2>'
    body += '<p>Epsilon is a fixed ratio of the complete initial-frame mesh bbox diagonal, in world units. It is not normalized using the later animated extent. Raw accounting includes only float32 XYZ, float64 timestamps and one uint32 triangle array; source NPZ velocities, collider data and redundant triangle coordinates are excluded. Textures and other attributes are outside this geometry experiment.</p>'
    body += _figure(
        output / 'figures/01-rate-distortion.png',
        'Aggregate raw-geometry/complete-archive ratios. A candidate is aggregated only if every held-out clip passes at that tolerance.',
    )
    ratios = s['epsilon_ratios']
    a = {(r['label'], r['epsilon_ratio']): r for r in s['aggregates']}
    body += _table(
        ['Policy'] + [f'Ratio at ε/diag={r:g}' for r in ratios],
        [
            [NAMES.get(l, l)] + [_fmt(a[(l, r)]['raw_to_complete_ratio'], 2) for r in ratios]
            for l in s['candidate_labels'] + ['prior-native-best', 'full-field-tournament']
        ],
    )
    body += _figure(
        output / 'figures/02-per-clip-bytes.png',
        'Complete archive bytes by held-out clip at the middle tolerance. Prior point-codec best excludes the two new methods.',
    )
    rows = []
    for z in s['selected']:
        rows.append(
            [
                z['case'],
                f"{z['epsilon_ratio']:g}",
                NAMES.get(z['selected_label'], z['selected_label'] or 'No result'),
                _fmt(z['complete_bytes'] / 1000 if z['complete_bytes'] else None),
                _fmt(z['max_error'], 7),
                _fmt(z['normal_p95_degrees'], 3),
                z['normal_flip_count'] if z['normal_flip_count'] is not None else '—',
            ]
        )
    body += _table(
        [
            'Held-out clip',
            'ε/diag',
            'Winner',
            'Complete kB',
            'Max position error',
            'Normal p95°',
            'Flips',
        ],
        rows,
    )
    body += _figure(
        output / 'figures/04-selection-matrix.png',
        'Winning complete representation for each held-out clip and position budget; exact byte ties follow the recorded candidate order.',
    )
    body += '<h2 id="cost">Recorded runtime and isolated process memory</h2>'
    body += _figure(
        output / 'figures/03-runtime-memory.png',
        'Single-pass costs at middle epsilon. Encode/decode times exclude tiny warm-up; whole-child peak RSS includes warm-up, decoding and audits.',
    )
    body += '<p>Each candidate runs in a fresh subprocess on one CPU, with a 2 GiB address-space limit,90 CPU-second and 120 wall-second deadlines. A tiny deterministic warm-up is recorded separately but remains inside process budgets. It does not guarantee every readonly/writable real-input Numba specialization is already compiled. Timings can include remaining specialization and cache effects; no steady-state speedup is inferred.</p>'
    body += _table(
        [
            'Policy',
            'Clips',
            'Encode median(s)',
            'Decode median(s)',
            'Warm-up median(s)',
            'Peak RSS median/max(MiB)',
        ],
        [
            [
                NAMES.get(r['label'], r['label']),
                r['clips'],
                _fmt(r['median_encode_seconds']),
                _fmt(r['median_decode_seconds']),
                _fmt(r['median_warmup_seconds']),
                _fmt(r['median_peak_rss_mib'], 1) + ' / ' + _fmt(r['max_peak_rss_mib'], 1),
            ]
            for r in s['runtime']
        ],
    )
    wins = {
        label: sum(z['selected_label'] == label for z in s['selected'])
        for label in s['candidate_labels']
    }
    body += (
        '<p><b>What the new models added.</b> Temporal coding wins '
        + str(wins.get('temporal', 0))
        + ' evaluated settings and mesh graph wins '
        + str(wins.get('mesh-graph', 0))
        + '. The control lattice wins '
        + str(wins.get('control', 0))
        + '. The lattice remains an explicit candidate; these measurements do not justify adding it to the generic default profiles. Graph gains also reflect its whole-field context, whereas point policies use 128-track batches.</p>'
    )
    body += '<h2 id="normals">Geometry quality beyond the position certificate</h2>'
    body += _figure(
        output / 'figures/05-normal-quality.png',
        'Supplementary normal-angle and normal-flip measurements. They are measured outcomes, not constraints used by the position-only selector.',
    )
    body += '<p>Normal angles compare corresponding fixed faces. P95 is pooled over jointly nondegenerate face-time samples within each clip; the plot summarizes these clip-level percentiles. Mean normal angle is reference-area-weighted. Exact zero-area faces are counted separately. No collision or self-intersection certificate is produced.</p>'
    body += '<h2 id="failures">Calibration exclusions and attempted failures</h2>'
    ex = s['excluded_after_calibration']
    body += (
        _table(
            ['Excluded evaluation policy', 'Reason', 'Calibration trials'],
            [[NAMES.get(k, k), v['reason'], ', '.join(v['trials'])] for k, v in ex.items()],
        )
        if ex
        else '<p>No policy was excluded by the calibration budget rule.</p>'
    )
    body += (
        _table(
            ['Split', 'Clip', 'Relative ε', 'Policy', 'Status', 'Recorded reason'],
            [
                [
                    r['split'],
                    r['sample_id'],
                    f"{r['epsilon_ratio']:g}",
                    r['label'],
                    r['status'],
                    r['error'] or r['error_type'] or 'No additional reason',
                ]
                for r in s['failures']
            ],
        )
        if s['failures']
        else '<p>All attempted calibration and evaluation trials passed.</p>'
    )
    body += '<p>Failed/partial bytes are never zero-byte successes. Policies with any calibration budget failure are removed before evaluation. A3,600-second cumulative experiment wall budget and 768 MiB archive budget include calibration debits. Any remaining unrun trials stay visible through expected-versus-recorded counts.</p>'
    body += '<h2 id="provenance">Frozen evidence and reproducibility</h2>'
    repo = html.escape(s['dataset_repository'])
    rev = html.escape(s['dataset_revision'])
    body += f'<p>Dataset: <a href="https://huggingface.co/datasets/{repo}">{repo}</a>, immutable revision <code>{rev}</code>. The split was fixed by hashing identifiers before codec scoring, with author showcases excluded. Positions are world-unit, Y-up simulation values. No raw source arrays are embedded in this report.</p>'
    if s.get('measured_source'):
        body += '<p>The exact measured core is saved in <a href="measured-source.zip">measured-source.zip</a>, verified against every source filename and SHA-256 in the evidence. This snapshot identifies the measured version separately from any later released input guards or resource-argument plumbing; the current checkout can have different source hashes.</p>'
    else:
        body += '<p>The recorded source filenames and SHA-256 identities identify the measured core. No measured-source archive is included in this report; these hashes do not assert that the current checkout matches the measured version.</p>'
    body += '<p><a href="evidence/calibration.json">Exact calibration input</a> · <a href="evidence/evaluation.json">Exact evaluation input</a> · <a href="report-summary.json">Derived summary</a> · <a href="report-provenance.json">Fingerprints</a> · <a href="../../../cookbook/report.md#evidence">LaTeX source</a></p>'
    body += f'<p>Prepared-data manifest SHA-256: <code>{html.escape(s["data_manifest_sha256"])}</code>. All saved before/after source identities agree. Report rendering uses saved measurements and any verified source snapshot; it runs no encoders or experiments.</p>'
    body += (
        '<details><summary>Exact codec source fingerprints</summary>'
        + _table(['Source file', 'SHA-256'], sorted(s['code_source_sha256'].items()))
        + '</details>'
    )
    css = '''body{margin:0;background:#f5f8fa;color:#173349;font:17px/1.65 system-ui,sans-serif}main{max-width:1120px;margin:auto;padding:44px 30px 80px;background:white}h1{font-size:40px;line-height:1.18;letter-spacing:-.025em}h2{margin-top:44px;border-top:1px solid #dfe8ed;padding-top:22px}a{color:#087f81}nav{padding:14px 0}.lead{font-size:21px}.tag{font-size:12px;color:#087f81;font-weight:750;letter-spacing:.12em;text-transform:uppercase}.note{background:#edf6f5;border-left:4px solid #087f81;padding:16px 22px}.table-wrap{overflow:auto;margin:22px 0}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:10px 12px;border-bottom:1px solid #dfe8ed;text-align:left;vertical-align:top}th{background:#edf3f5}figure{margin:28px 0}img{max-width:100%;height:auto}figcaption{color:#5d7180;font-size:14px;margin:10px 12px}code{overflow-wrap:anywhere;font-size:.87em}summary{cursor:pointer;font-weight:650}@media(max-width:700px){main{padding:22px 16px}h1{font-size:30px}body{font-size:16px}}@media print{body{background:white}main{max-width:none;padding:0}}'''
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'
        + title
        + '</title><style>'
        + css
        + '</style><body><main>'
        + body
        + '</main></body></html>\n'
    )


def _tex(value):
    mapping = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return (
        ''.join(mapping.get(c, c) for c in str(value))
        .replace('—', '--')
        .replace('×', r'$\times$')
        .replace('°', r'$^\circ$')
    )


def tex_report(s, cal, eva, method_figure):
    p = eva['protocol']
    ratios = s['epsilon_ratios']
    a = {(r['label'], r['epsilon_ratio']): r for r in s['aggregates']}
    status = (
        'Complete held-out experiment'
        if s['status'] == 'complete'
        else 'Incomplete measurements: no completed held-out claim'
    )
    result = r'''\documentclass[10pt,a4paper]{article}
\usepackage[margin=21mm,headheight=14pt]{geometry}
\usepackage[T1]{fontenc}\usepackage{lmodern,microtype}
\usepackage{amsmath,amssymb,graphicx,booktabs,array,tabularx,longtable,xcolor,fancyhdr}
\definecolor{teal}{HTML}{087F81}\definecolor{ink}{HTML}{173349}
\usepackage{xurl}
\usepackage[colorlinks=true,linkcolor=teal,urlcolor=teal]{hyperref}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}\setlength{\emergencystretch}{2em}
\pagestyle{fancy}\fancyhf{}\fancyhead[L]{\small Trajectory Encoder Agent}\fancyhead[R]{\small Cloth mesh study}\fancyfoot[C]{\thepage}
\newcommand{\norm}[1]{\left\lVert#1\right\rVert}\newcommand{\eps}{\varepsilon}
\newcommand{\code}[1]{\texttt{\detokenize{#1}}}
\newcommand{\plot}[2]{\begin{center}\includegraphics[width=\linewidth]{figures/#1.png}\\[-1pt]\small #2\end{center}}
\title{\color{ink}Bounded Compression of Cloth Mesh Trajectories\\\large Shared control motion, temporal sparsity, and a topology reference}
\author{Trajectory Encoder Agent project}\date{Technical experiment, 2 November 2026}
\begin{document}\maketitle
\begin{abstract}
We evaluate complete position-and-connectivity archives for fixed-topology cloth
simulations. A shared control-lattice predictor is combined with decoder-referenced
temporal corrections. A separate topology-aware integer reference uses a BFS
forest of actual mesh edges. All candidates preserve vertex identities, source
timestamps and face connectivity, and are freshly decoded before maximum
Euclidean error is checked at every original vertex sample. A fixed full-field
codec tournament compares complete archive bytes under isolated CPU, memory and
time limits. This experiment evaluates the configured alternatives on a frozen
simulation split; it makes no claim of state-of-the-art mesh compression.
\end{abstract}
'''
    result += r'\textbf{Status: ' + _tex(status) + '.} '
    result += f"{s['calibration_clips']} calibration and {s['evaluation_clips']} disjoint held-out clips; {s['passing_evaluation_rows']}/{s['expected_evaluation_rows']} planned evaluation trials passed.\n"
    if s['status'] == 'complete':
        h = s['headline']
        result += (
            'At relative epsilon '
            + _tex(f'{MEDIUM:g}')
            + ', the selected complete archives total '
            + _tex(_fmt(h['complete_bytes'] / 1e6))
            + ' MB, '
            + _tex(_fmt(h['raw_to_complete_ratio'], 2))
            + r'$\times$ smaller than raw geometry and '
            + _tex(_fmt(h['fewer_bytes_than_delta_percent'], 2))
            + r'\% fewer bytes than delta.'
            + '\n'
        )
    result += r'''The raw denominator is float32 XYZ plus float64 timestamps and one uint32
triangle array; velocities, colliders, textures and redundant source NPZ fields
are excluded. The same geometry content is counted for every representation.
\plot{01-rate-distortion}{Aggregate held-out ratios. A missing candidate point means not all clips passed; failed bytes are never counted as zero.}
\clearpage
\section{Representation and decoder-referenced corrections}
Let $X_{ik}\in\mathbb R^3$ be vertex $i$ at original time $t_k$. A static
connectivity array is stored exactly. For each bounded native block, decoded
first-visible seeds $s_i$ define a normalized bounding box. Only nonconstant
axes participate. The multilinear corner weights are
\[
 W_{ic}=\prod_{a\in A}u_{ia}^{c_a}(1-u_{ia})^{1-c_a},\qquad
 W_{ic}\ge0,\quad\sum_cW_{ic}=1.
\]
At most eight virtual displacement-control curves are needed in 3D. They are
fitted by visibility-weighted least squares and encoded as quantized
piecewise Bezier polynomials. The actual decoded predictor is
\[
 P_i(t)=s_i+\sum_cW_{ic}[\widetilde C_c(t)-\widetilde C_c(t_0)],\quad
 R_i(t)=X_i(t)-P_i(t),\quad
 \widehat X_i(t)=\operatorname{cast}_{source}[P_i(t)+\widehat R_i(t)].
\]
The encoder serializes and decodes the seed/control model before constructing
corrections. A seed-only witness competes with the lattice; local component
proxies guide model proposals, while outer comparisons count complete archives.
This is a cage-inspired bilinear/trilinear lattice, not a reproduction of
closed-cage mean-value-coordinate mesh compression.

\textbf{A topology-aware reference.} A deterministic BFS forest follows actual
triangle edges. For quantized coordinates $z_{ik}=\operatorname{round}[(X_{ik}-o)/q]$,
store parent differences $d_{ik}=z_{ik}-z_{p(i),k}$, retaining root values.
First/second temporal differences of $d$ are entropy-coded. Integer integration
and tree traversal invert these transforms exactly; loss comes only from the
audited coordinate quantization. With $q=1.9\eps/\sqrt3$, ideal grid rounding
has a 0.95$\eps$ Euclidean bound before source casting. Actual decoded positions
are checked, and a complete raw witness remains available.
'''
    if method_figure:
        result += (
            r'\plot{mesh-methods}{Conceptual representation diagram, distinct from all measured performance plots.}'
            + '\n'
        )
    result += r'''\clearpage
\section{Frozen data, budgets and comparison scope}
The official ClothTransformer simulation data include garments, robotic
grasping and cloth/object collisions. Each prepared clip retains every vertex
and all 240 original frames at 60 Hz. Coordinates are world units, Y-up; no
millimetre/metre calibration is assumed. Source identifiers were ranked by a
fixed hash before scoring, with author showcase clips excluded. Calibration
and evaluation source hashes are disjoint.

For each clip, $L=\norm{\max_iX_i(t_0)-\min_iX_i(t_0)}_2$ is the initial-frame
bounding-box diagonal and $\eps=rL$. The animated full-sequence extent is not
used to choose epsilon. Every final archive must satisfy
\[
 \max_{i,k}\norm{X_{ik}-\widehat X_{ik}}_2\le\eps
\]
after source-dtype decoding, with exact times and connectivity and full coverage.
'''
    result += (
        'Calibration ratios: '
        + _tex(', '.join(f'{r:g}' for r in cal['protocol']['epsilon_ratios']))
        + '. Evaluation ratios: '
        + _tex(', '.join(f'{r:g}' for r in ratios))
        + '.\n'
    )
    result += r'''\begin{center}\small\begin{tabularx}{\linewidth}{@{}l X@{}}\toprule Policy&Frozen method/options\\\midrule
'''
    for c in p['all_candidates']:
        result += (
            _tex(NAMES.get(c['label'], c['label']))
            + '&'
            + _tex(c['method'] + ' ' + json.dumps(c['options'], sort_keys=True))
            + r'\\'
            + '\n'
        )
    result += (
        r'''\bottomrule\end{tabularx}\end{center}
Native point policies use independent 128-track packets, then lossless topology
wrapping. The mesh-graph reference instead uses one whole-field graph. This
different model context is explicit and can itself explain a storage gain.
No published specialist mesh codec is reproduced in this comparison.

Each candidate runs in a fresh one-CPU subprocess: 2 GiB address space, 256 MiB
packet-work setting, 90 CPU seconds and 120 wall seconds. A tiny warm-up is recorded
separately but remains inside process budgets. Policies with any calibration
budget failure are excluded before evaluation. The cumulative 3,600-second
experiment and 768 MiB archive caps include calibration debits.
\clearpage
\section{Aggregate storage at matched maximum position budgets}
\plot{01-rate-distortion}{Raw geometry divided by complete archive bytes; all held-out cases must pass for an aggregate value.}
\begin{center}\small\begin{tabular}{@{}l'''
        + ''.join('r' for _ in ratios)
        + r'''@{}}\toprule Policy&'''
        + '&'.join(_tex(f'r={r:g}') for r in ratios)
        + r'''\\\midrule
'''
    )
    for label in s['candidate_labels'] + ['prior-native-best', 'full-field-tournament']:
        result += (
            _tex(NAMES.get(label, label))
            + '&'
            + '&'.join(_tex(_fmt(a[(label, r)]['raw_to_complete_ratio'], 2)) for r in ratios)
            + r'\\'
            + '\n'
        )
    wins = {
        label: sum(z['selected_label'] == label for z in s['selected'])
        for label in s['candidate_labels']
    }
    result += r'\bottomrule\end{tabular}\end{center}' + '\n'
    result += (
        'Temporal coding wins '
        + str(wins.get('temporal', 0))
        + ' evaluated settings and mesh graph wins '
        + str(wins.get('mesh-graph', 0))
        + '. The control lattice wins '
        + str(wins.get('control', 0))
        + '. It remains an explicit candidate; this study does not justify adding it to generic default profiles.\n'
    )
    result += r'''
``Prior point-codec best'' is a per-case finite minimum over passing evaluated
point codecs, excluding the new control-lattice and mesh-graph methods. The
full-field tournament includes both new methods. It chooses
\[
 c^*=\arg\min_{c\in\mathcal C_{pass}}|\operatorname{archive}(c,X,F,t,\eps)|.
\]
Exact complete packets are witnesses. This is a measured full-field choice,
not the generic trajectory agent's sampled pilot recommendation, and not an
optimum over all possible encoders or mesh representations.
\clearpage
\section{Per-case storage and selections}
\plot{02-per-clip-bytes}{At the middle epsilon, compare delta, the best prior evaluated point policy, the control lattice and the whole-field graph reference.}
\plot{04-selection-matrix}{Winning complete archive by case and relative position budget. Equal-byte ties follow the recorded candidate order.}
\clearpage
\section{Costs and surface quality beyond the position bound}
\plot{03-runtime-memory}{Single measured passes at the middle epsilon. Whole-child peak RSS includes warm-up, decoding and audits.}
\plot{05-normal-quality}{Normal p95 and orientation-change measurements are supplementary outcomes, not selection constraints.}
Tiny warm-up does not guarantee all real-input readonly/writable Numba signatures
or allocation paths are already compiled. Times can include remaining
specialization, filesystem and cache effects. No steady-state speedup is claimed.
Normal percentiles exclude faces degenerate in either sequence. Whole-child RSS
is an isolated process peak, not a separately measured intrinsic codec allocation.
\clearpage
\section{Matched-quality held-out outcomes}
\begin{center}\small\begin{tabular}{@{}l r l r r r r@{}}\toprule
Clip&$r$&Winner&kB&$E_{max}/\eps$&Normal p95&Flips\\\midrule
'''
    for z in s['selected']:
        result += (
            _tex(z['case'])
            + '&'
            + _tex(f"{z['epsilon_ratio']:g}")
            + '&'
            + _tex(NAMES.get(z['selected_label'], z['selected_label'] or '--'))
            + '&'
            + _tex(_fmt(z['complete_bytes'] / 1000 if z['complete_bytes'] else None, 1))
            + '&'
            + _tex(_fmt(z['max_error'] / z['epsilon'] if z['max_error'] is not None else None, 3))
            + '&'
            + _tex(_fmt(z['normal_p95_degrees'], 2))
            + '&'
            + _tex(z['normal_flip_count'] if z['normal_flip_count'] is not None else '--')
            + r'\\'
            + '\n'
        )
    result += r'''\bottomrule\end{tabular}\end{center}
Each successful row retains all original vertices, source frame times and face
indices. Error is in source world units at original samples. Mesh-normal angles
compare corresponding faces; zero-area faces are counted separately. A low
position error does not automatically establish low normal error on small or
thin triangles.

\textbf{Vertex-to-surface position implication.} On a fixed triangle, source
and decoded positions with the same barycentric coordinates satisfy
\[
 \left\|\sum_{j=0}^{2}\lambda_jv_j-\sum_{j=0}^{2}\lambda_j\widehat v_j\right\|_2
 \le\sum_{j=0}^{2}\lambda_j\norm{v_j-\widehat v_j}_2\le\eps,
 \qquad\lambda_j\ge0,\quad\sum_j\lambda_j=1.
\]
Thus retaining connectivity and vertex identities transports the sampled
vertex-position certificate to corresponding piecewise-linear triangle
positions. It does not certify derivatives, normals, intermediate continuous
times, nonintersection or preservation of collision-free contact.
\clearpage
\section{Failures, identities and reproducibility}
'''
    excluded = ', '.join(NAMES.get(k, k) for k in s['excluded_after_calibration']) or 'None'
    result += (
        'Evaluation exclusions from calibration budgets: '
        + _tex(excluded)
        + '. '
        + str(len(s['failures']))
        + ' attempted trial failures are retained in the HTML and raw evidence.\n'
    )
    if s['failures']:
        result += (
            r'\begin{center}\footnotesize\begin{tabularx}{\linewidth}{@{}l l X@{}}\toprule Split/policy&Status&Recorded reason\\\midrule'
            + '\n'
        )
        for r in s['failures'][:8]:
            reason = r['error'] or r['error_type'] or 'No additional reason'
            result += (
                _tex(r['split'] + '/' + r['label'])
                + '&'
                + _tex(r['status'])
                + '&'
                + _tex(reason[:170])
                + r'\\'
                + '\n'
            )
        result += r'\bottomrule\end{tabularx}\end{center}' + '\n'
        if len(s['failures']) > 8:
            result += (
                'The full failure list, including remaining '
                + str(len(s['failures']) - 8)
                + ' rows, is preserved in report.html and the exact evidence JSON.\n'
            )
    result += (
        r'''Failed/partial bytes are not zero-byte successes, and an incomplete run
receives no completed held-out headline. Matching before/after code hashes,
fixed input hashes and exact protocol identities are checked by the report
builder; it opens no source vertex arrays and runs no codec.

\textbf{Dataset.} \url{https://huggingface.co/datasets/'''
        + _tex(s['dataset_repository'])
        + r'''}.
Revision: \path{'''
        + s['dataset_revision']
        + r'''}.
Prepared-data manifest SHA-256: \path{'''
        + s['data_manifest_sha256']
        + r'''}.
Source data are attributed to the official ClothTransformer dataset; its card
specifies CC BY 4.0 with underlying asset terms retained. No raw third-party
geometry arrays are redistributed in this report or repository.

\textbf{Saved evidence.} The output evidence/calibration.json and
evidence/evaluation.json are byte-for-byte copies of the input measurements.
report-summary.json contains derived tables; report-provenance.json records
all input/output/source fingerprints. The recorded source identities identify
the actual configured methods, not an unspecified future version.
'''
    )
    if s.get('measured_source'):
        result += r'''The accompanying \path{measured-source.zip} preserves the exact recorded
core, verified against every recorded source filename and SHA-256. This snapshot
distinguishes the measured version from any later released input guards or
resource-argument plumbing; the current checkout can have different hashes.
'''
    else:
        result += r'''No measured-source archive is included. The recorded filenames and SHA-256
identities identify the measured core without asserting that the current
checkout matches it.
'''
    result += (
        r'''
\textbf{Rebuild from the project root.}
\begin{verbatim}
python scripts/build_cloth_report.py \
  --calibration CAL/report.json --evaluation EVAL/report.json \
  --output-dir outputs/cloth-report'''
        + (
            ' \\\n  --measured-source /path/to/measured-source.zip'
            if s.get('measured_source')
            else ''
        )
        + r'''
cd outputs/cloth-report
latexmk -pdf -interaction=nonstopmode -halt-on-error \
  cloth-mesh-report.tex
\end{verbatim}
The figure builder writes PNG and reusable SVG assets. PDF compilation is a
separate document step. This experiment compares the listed finite alternatives
on one frozen simulation split; published dynamic-mesh methods such as cage
compression, V-DMC and neural 4D codecs require separate matched-quality studies.
\end{document}
'''
    )
    return result


def build(calibration, evaluation, output, method_figure=None, measured_source=None):
    started = time.monotonic()
    cal_raw, cal = _read(calibration)
    eva_raw, eva = _read(evaluation)
    complete = validate(cal, eva, cal_raw)
    summary = summarize(cal, eva, complete)
    snapshot_raw = None
    summary['measured_source'] = None
    if measured_source is not None:
        snapshot_raw, summary['measured_source'] = _read_measured_source(
            measured_source, summary['code_source_sha256']
        )
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for source in (Path(calibration).resolve(), Path(evaluation).resolve()):
        if output == source or output in source.parents:
            raise ValueError("Report output cannot contain/overwrite its input evidence")
    (output / 'evidence').mkdir(exist_ok=True)
    (output / 'evidence/calibration.json').write_bytes(cal_raw)
    (output / 'evidence/evaluation.json').write_bytes(eva_raw)
    if snapshot_raw is not None:
        (output / 'measured-source.zip').write_bytes(snapshot_raw)
    figures = plots(summary, eva, output / 'figures')
    copied_method = None
    if method_figure is not None:
        source = Path(method_figure).resolve()
        if source.suffix.lower() != '.png':
            raise ValueError("Method figure must be a pre-rendered PNG")
        copied_method = output / 'figures/mesh-methods.png'
        if source != copied_method:
            shutil.copyfile(source, copied_method)
        figures.append(copied_method)
        if source.with_suffix('.svg').exists():
            target = copied_method.with_suffix('.svg')
            if source.with_suffix('.svg') != target:
                shutil.copyfile(source.with_suffix('.svg'), target)
            figures.append(target)
    (output / 'report-summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + '\n'
    )
    (output / 'report.html').write_text(html_report(summary, cal, eva, output, copied_method))
    (output / 'cloth-mesh-report.tex').write_text(tex_report(summary, cal, eva, copied_method))
    files = [
        output / 'report-summary.json',
        output / 'report.html',
        output / 'cloth-mesh-report.tex',
        output / 'evidence/calibration.json',
        output / 'evidence/evaluation.json',
        *figures,
    ]
    if snapshot_raw is not None:
        files.append(output / 'measured-source.zip')
    provenance = dict(
        schema=1,
        status=summary['status'],
        builder_sha256=_sha(Path(__file__)),
        input_reports=dict(
            calibration=dict(
                path=str(Path(calibration).resolve()), sha256=hashlib.sha256(cal_raw).hexdigest()
            ),
            evaluation=dict(
                path=str(Path(evaluation).resolve()), sha256=hashlib.sha256(eva_raw).hexdigest()
            ),
        ),
        calibration_protocol_sha256=cal['protocol_sha256'],
        evaluation_protocol_sha256=eva['protocol_sha256'],
        code_source_sha256=summary['code_source_sha256'],
        prepared_data_manifest_sha256=summary['data_manifest_sha256'],
        measured_source=summary['measured_source'],
        output_sha256={str(p.relative_to(output)): _sha(p) for p in files},
        measurements='Saved full-field tournament records only; no encoder or raw source array opened',
        concept_figure='Optional separately rendered schematic, not a performance measurement',
        source_and_data_protocols_match=True,
        resource_limits=dict(
            one_cpu=True,
            affinity=sorted(os.sched_getaffinity(0)),
            hard_address_space_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
            cpu_seconds=resource.getrlimit(resource.RLIMIT_CPU)[0],
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        ),
        elapsed_seconds=time.monotonic() - started,
    )
    (output / 'report-provenance.json').write_text(
        json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False) + '\n'
    )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--evaluation', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--method-figure', type=Path)
    p.add_argument(
        '--measured-source',
        type=Path,
        help='Optional ZIP matching every measured source filename/SHA-256 (4 MiB compressed, 16 MiB raw maximum)',
    )
    a = p.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    memory = 2 << 30
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    if hard != resource.RLIM_INFINITY:
        memory = min(memory, hard)
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    cpu = 90
    hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
    if hard != resource.RLIM_INFINITY:
        cpu = min(cpu, hard)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    try:
        s = build(a.calibration, a.evaluation, a.output_dir, a.method_figure, a.measured_source)
    except (ValueError, OSError, KeyError, MemoryError) as error:
        p.exit(1, 'build_cloth_report: ' + str(error) + '\n')
    print(
        json.dumps(
            dict(
                status=s['status'],
                output_dir=str(a.output_dir.resolve()),
                passing_rows=s['passing_evaluation_rows'],
                expected_rows=s['expected_evaluation_rows'],
            )
        )
    )


if __name__ == '__main__':
    main()
