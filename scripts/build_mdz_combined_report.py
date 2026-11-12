#!/usr/bin/env python3
"""Report saved Morton+lattice+MDZ trials; never load trajectories or encode."""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
from pathlib import Path
import re
import shutil

try:
    from .build_mdz_hybrid_report import load, passed, sha, table, verify_zip
except ImportError:
    from build_mdz_hybrid_report import load, passed, sha, table, verify_zip

NATIVE = "Native 10-policy workflow"
TEMPORAL = "Native temporal sparsification"
DIRECT = "Direct authored MDZ"
MORTON = "Morton + MDZ"
LATTICE = "Lattice + MDZ"
PREVIOUS = "Previous four-family portfolio"
COMBINED = "Morton + lattice + MDZ"
EXPANDED = "Expanded five-family portfolio"
MIDDLE = 0.0005


def _portfolio(sources, families, ids, ratios):
    result = []
    for sample in ids:
        for ratio in ratios:
            eligible = [
                r
                for family in families
                for r in sources[family]
                if r["sample_id"] == sample and r["epsilon_ratio"] == ratio and passed(r)
            ]
            if eligible:
                # Stable family order is also the existing API's byte-tie rule.
                result.append(min(eligible, key=lambda r: r["complete_bytes"]))
    return result


def _summary(rows, ids, ratio, scales):
    selected = [r for r in rows if r["epsilon_ratio"] == ratio and passed(r)]
    full = len(selected) == len(ids) and {r["sample_id"] for r in selected} == set(ids)
    total = sum(r["complete_bytes"] for r in selected) if full else None
    raw = sum(r["metrics"]["raw_geometry_bytes"] for r in selected) if full else None
    count = sum(r["metrics"]["visible_samples"] for r in selected) if full else None
    normalized = (
        math.sqrt(
            sum(
                r["metrics"]["visible_samples"]
                * (r["metrics"]["rms_error"] / scales[r["sample_id"]]) ** 2
                for r in selected
            )
            / count
        )
        if full
        else None
    )
    return dict(
        complete=full,
        complete_bytes=total,
        raw_geometry_bytes=raw,
        raw_to_complete=raw / total if full else None,
        passing=len(selected),
        expected=len(ids),
        vertex_samples=count,
        normalized_rms_percent=100 * normalized if full else None,
        bits_per_vertex_frame=8 * total / count if full else None,
    )


def _saving(new, old):
    return 1 - new / old if new is not None and old is not None else None


def _percent(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def _comparison(value):
    return (
        "unavailable"
        if value is None
        else f"{100 * abs(value):.2f}% {'fewer' if value >= 0 else 'more'} bytes"
    )


def _validate_rows(rows, samples, ratios):
    by_id = {s["id"]: s for s in samples}
    seen = set()
    for r in rows:
        key = r["sample_id"], r["epsilon_ratio"]
        if key in seen or key[0] not in by_id or key[1] not in ratios:
            raise ValueError("Duplicate or unexpected evaluation row")
        seen.add(key)
        if not passed(r):
            if r.get("complete_bytes") is not None:
                raise ValueError("Failed trial cannot advertise archive bytes")
            continue
        m, s = r["metrics"], by_id[key[0]]
        if (
            type(r.get("complete_bytes")) is not int
            or r["complete_bytes"] <= 0
            or m.get("complete_bytes") != r["complete_bytes"]
            or m.get("source_shape") != s["shape"]
            or m.get("source_dtype") != "<f4"
            or m.get("visible_samples") != s["vertices"] * s["frames"]
            or m.get("raw_geometry_bytes") != s["raw_geometry_bytes"]
            or not math.isclose(r["epsilon"], key[1] * s["initial_bbox_diagonal"], rel_tol=1e-12)
            or not all(
                math.isfinite(m[k]) and m[k] >= 0
                for k in ("max_error", "rms_error", "normal_p95_degrees")
            )
            or m["max_error"] > r["epsilon"]
        ):
            raise ValueError("Passing row differs from complete source/byte/error identity")


def build(args):
    native, reference, hybrids, study = (
        load(p) for p in (args.native, args.reference, args.hybrids, args.study)
    )
    protocol, hp, rp = study["protocol"], hybrids["protocol"], reference["protocol"]
    for key, path in (
        ("reference_study_sha256", args.reference),
        ("reference_native_evaluation_sha256", args.native),
        ("hybrid_study_sha256", args.hybrids),
    ):
        if protocol[key] != sha(path):
            raise ValueError("Combined study references different evidence")
    if (
        hp["reference_study_sha256"] != sha(args.reference)
        or hp["reference_native_evaluation_sha256"] != sha(args.native)
        or rp["native_evaluation_sha256"] != sha(args.native)
        or len({p["data_manifest_sha256"] for p in (protocol, hp, rp)}) != 1
    ):
        raise ValueError("Reference studies use different frozen inputs")
    for evidence in (study, hybrids):
        if not all(
            evidence[k] is True
            for k in ("source_unchanged", "binary_unchanged", "evidence_unchanged")
        ):
            raise ValueError("Study source, binary or evidence identity changed")
    if not reference["source_unchanged"] or not all(reference["binary_unchanged"].values()):
        raise ValueError("Authored reference source/binary changed")
    if (
        protocol["profiles"] != {"combined": ["morton-lattice"]}
        or protocol["modules"]
        != {"combined": "trajectory_codec.author.reference_mdz_ordered_models"}
        or hybrids["selections"]["model"].get("profile") != "lattice"
        or hybrids["selections"]["ordering"].get("profile") != "morton"
    ):
        raise ValueError("Unexpected predeclared profile or historical calibration choice")
    if (
        protocol["binary_sha256"] != hp["binary_sha256"]
        or protocol["binary_sha256"] != rp["methods"]["mdz"]["binary_sha256"]
        or protocol["author_commit"] != hp["author_commit"]
    ):
        raise ValueError("MDZ author engine identity differs across studies")
    for name in (
        "trajectory_codec/author/reference_mdz.py",
        "trajectory_codec/author/reference_mdz_models.py",
        "trajectory_codec/author/reference_mdz_ordered.py",
    ):
        if protocol["source_sha256"][name] != hp["source_sha256"][name]:
            raise ValueError("Earlier numerical adapter changed")
    samples = [s for s in protocol["samples"] if s["split"] == "evaluation"]
    ids = [s["id"] for s in samples]
    ratios = protocol["evaluation_epsilon_ratios"]
    if (
        len(ids) != 6
        or len(set(ids)) != 6
        or ratios != [0.0001, 0.0005, 0.001]
        or any(s["frames"] != 240 or not s["all_vertices_and_frames_retained"] for s in samples)
    ):
        raise ValueError("Unexpected six-clip/240-frame evaluation coverage")
    identity = lambda s: (
        s["id"],
        s["split"],
        s["shape"],
        s["initial_bbox_diagonal"],
        s["raw_geometry_bytes"],
        s["prepared_files"],
    )
    for p in (hp, rp):
        if [identity(s) for s in p["samples"]] != [identity(s) for s in protocol["samples"]]:
            raise ValueError("Prepared mesh identities differ")
    cal_ids = {s["id"] for s in protocol["samples"] if s["split"] == "calibration"}
    cal = [r for r in study["rows"] if r["split"] == "calibration"]
    evaluation = [r for r in study["rows"] if r["split"] == "evaluation"]
    if (
        len(cal_ids) != 3
        or len(cal) != 3
        or {r["sample_id"] for r in cal} != cal_ids
        or protocol["calibration_epsilon_ratio"] != MIDDLE
        or any(r["epsilon_ratio"] != MIDDLE for r in cal)
        or any(r["profile"] != "morton-lattice" or r["method"] != "combined" for r in study["rows"])
    ):
        raise ValueError("Combined fixed-profile calibration differs")
    if evaluation and not all(passed(r) for r in cal):
        raise ValueError("Combined method evaluated despite failed calibration")
    if all(passed(r) for r in cal) and len(evaluation) != 18:
        raise ValueError(
            "Complete eligible combined study must retain all eighteen evaluation attempts"
        )
    for r in hybrids["rows"]:
        if r["split"] == "evaluation" and r["profile"] != hybrids["selections"][r["method"]].get(
            "profile"
        ):
            raise ValueError("Historical evaluation changed its calibrated profile")

    nr = {(r["sample_id"], r["epsilon_ratio"], r["label"]): r for r in native["rows"]}
    sources = {
        NATIVE: [
            dict(
                nr[(r["sample_id"], r["epsilon_ratio"], r["selected_label"])],
                winner="native/" + r["selected_label"],
            )
            for r in native["selected"]
        ],
        TEMPORAL: [
            dict(r, winner="native/temporal") for r in native["rows"] if r["label"] == "temporal"
        ],
        DIRECT: [
            dict(r, winner="direct-MDZ")
            for r in reference["rows"]
            if r["split"] == "evaluation" and r["method"] == "mdz"
        ],
        MORTON: [
            dict(r, winner="ordering/morton")
            for r in hybrids["rows"]
            if r["split"] == "evaluation" and r["method"] == "ordering"
        ],
        LATTICE: [
            dict(r, winner="model/lattice")
            for r in hybrids["rows"]
            if r["split"] == "evaluation" and r["method"] == "model"
        ],
    }
    sources[PREVIOUS] = _portfolio(sources, [NATIVE, DIRECT, LATTICE, MORTON], ids, ratios)
    sources[COMBINED] = [dict(r, winner="combined/morton-lattice") for r in evaluation]
    sources[EXPANDED] = _portfolio(
        sources, [NATIVE, DIRECT, LATTICE, MORTON, COMBINED], ids, ratios
    )
    for rows in sources.values():
        _validate_rows(rows, samples, ratios)
    scales = {s["id"]: s["initial_bbox_diagonal"] for s in samples}
    aggregates = {
        name: {str(q): _summary(rows, ids, q, scales) for q in ratios}
        for name, rows in sources.items()
    }
    rd = {
        name: [
            dict(
                epsilon_ratio=q,
                **{
                    k: aggregates[name][str(q)][k]
                    for k in ("normalized_rms_percent", "bits_per_vertex_frame", "vertex_samples")
                },
            )
            for q in ratios
            if aggregates[name][str(q)]["complete"]
        ]
        for name in sources
    }
    gains = {}
    for q in ratios:
        sizes = {name: aggregates[name][str(q)]["complete_bytes"] for name in sources}
        gains[str(q)] = {
            "combined_vs_direct_mdz": _saving(sizes[COMBINED], sizes[DIRECT]),
            "combined_vs_morton": _saving(sizes[COMBINED], sizes[MORTON]),
            "combined_vs_lattice": _saving(sizes[COMBINED], sizes[LATTICE]),
            "combined_vs_previous_portfolio": _saving(sizes[COMBINED], sizes[PREVIOUS]),
            "expanded_vs_previous_portfolio": _saving(sizes[EXPANDED], sizes[PREVIOUS]),
        }
    aggregate_rows = [
        [
            f"{100*q:g}%",
            name,
            f"{s['complete_bytes']:,}" if s["complete"] else "—",
            f"{s['raw_to_complete']:.2f}×" if s["complete"] else "—",
            f"{s['normalized_rms_percent']:.6f}%" if s["complete"] else "—",
            f"{s['passing']}/{s['expected']}",
        ]
        for q in ratios
        for name in sources
        for s in [aggregates[name][str(q)]]
    ]
    case_rows, winners = [], []
    for sample in ids:
        for q in ratios:
            r = next(
                (
                    r
                    for r in sources[EXPANDED]
                    if r["sample_id"] == sample and r["epsilon_ratio"] == q
                ),
                None,
            )
            if r:
                winners.append(
                    dict(
                        sample_id=sample,
                        epsilon_ratio=q,
                        winner=r["winner"],
                        complete_bytes=r["complete_bytes"],
                        archive_sha256=r["archive_sha256"],
                        max_error=r["metrics"]["max_error"],
                        rms_error=r["metrics"]["rms_error"],
                    )
                )
        for name, rows in sources.items():
            r = next(
                (
                    r
                    for r in rows
                    if r["sample_id"] == sample and r["epsilon_ratio"] == MIDDLE and passed(r)
                ),
                None,
            )
            if r:
                m = r["metrics"]
                case_rows.append(
                    [
                        sample,
                        name + " → " + r["winner"],
                        f"{r['complete_bytes']:,}",
                        f"{m['max_error']:.6g}",
                        f"{m['rms_error']:.6g}",
                        f"{m['normal_p95_degrees']:.3f}°",
                    ]
                )
            else:
                case_rows.append([sample, name, "Unavailable", "—", "—", "—"])
    temporal_context = {}
    for label in ("delta", "delta2"):
        s = _summary([r for r in native["rows"] if r["label"] == label], ids, MIDDLE, scales)
        temporal_context[label + "_bytes"] = s["complete_bytes"]
        temporal_context["temporal_vs_" + label + "_saving"] = _saving(
            aggregates[TEMPORAL][str(MIDDLE)]["complete_bytes"], s["complete_bytes"]
        )
    temporal_context["native_winner_count"] = sum(
        r["winner"] == "native/temporal" for r in sources[NATIVE] if r["epsilon_ratio"] == MIDDLE
    )
    middle_winners = [r["winner"] for r in winners if r["epsilon_ratio"] == MIDDLE]
    counts = {k: middle_winners.count(k) for k in dict.fromkeys(middle_winners)}
    failures = [
        dict(r, evidence=name)
        for name, d in (("combined", study), ("hybrids-v2", hybrids), ("reference", reference))
        for r in d["rows"]
        if not passed(r)
    ]

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    evidence = out / "evidence"
    evidence.mkdir(exist_ok=True)
    inputs = {
        "native-evaluation.json": args.native,
        "mdz-hrtc-reference.json": args.reference,
        "hybrid-study-v2.json": args.hybrids,
        "combined-study.json": args.study,
    }
    if args.measured_source:
        verify_zip(args.measured_source, protocol["source_sha256"])
        inputs["measured-source.zip"] = args.measured_source
    if args.archive_validation:
        validation = json.loads(args.archive_validation.read_bytes())
        if (
            not args.measured_source
            or validation.get("status") != "pass"
            or validation.get("all_bytes_and_hashes_verified") is not True
            or validation.get("source_zip_sha256") != sha(args.measured_source)
            or validation.get("archives") != sum(passed(r) for r in study["rows"])
        ):
            raise ValueError("Archive validation differs from the complete combined study")
        inputs["archive-validation.json"] = args.archive_validation
    temporal_stats = None
    temporal_stat_rows = []
    if args.temporal_stats:
        temporal_stats = json.loads(args.temporal_stats.read_bytes())
        if (
            temporal_stats.get("status") != "complete"
            or temporal_stats.get("evidence_sha256") != sha(args.native)
            or any(
                temporal_stats.get("scope", {}).get(k) is not True
                for k in (
                    "no_source_positions_loaded",
                    "no_payload_decompression",
                    "no_trajectory_decode",
                    "source_archive_hashes_verified",
                )
            )
        ):
            raise ValueError("Temporal header inspection differs from saved native evidence")
        tr = temporal_stats.get("rows", [])
        temporal_index = {(r["sample_id"], r["epsilon_ratio"]): r for r in sources[TEMPORAL]}
        if len(tr) != 18 or {(r["sample_id"], r["epsilon_ratio"]) for r in tr} != set(
            temporal_index
        ):
            raise ValueError("Temporal header statistics must cover all eighteen saved archives")
        for row in tr:
            original = temporal_index[(row["sample_id"], row["epsilon_ratio"])]
            if (
                row.get("archive_sha256") != original["archive_sha256"]
                or row.get("source_shape") != original["metrics"]["source_shape"]
                or row.get("dense_position_vectors") != original["metrics"]["visible_samples"]
                or any(
                    type(row.get(k)) is not int or row[k] < 0
                    for k in (
                        "stored_control_vectors",
                        "segments",
                        "packet_count",
                        "raw_fallback_packets",
                    )
                )
            ):
                raise ValueError("Temporal statistics changed archive identity or control counts")
        for q in ratios:
            selected = [r for r in tr if r["epsilon_ratio"] == q]
            dense = sum(r["dense_position_vectors"] for r in selected)
            controls = sum(r["stored_control_vectors"] for r in selected)
            temporal_stat_rows.append(
                [
                    f"{100*q:g}%",
                    f"{dense:,}",
                    f"{controls:,}",
                    f"{100*controls/dense:.3f}%",
                    f"{sum(r['segments'] for r in selected):,}",
                    f"{sum(r['raw_fallback_packets'] for r in selected)}/{sum(r['packet_count'] for r in selected)}",
                ]
            )
        inputs["temporal-header-stats.json"] = args.temporal_stats
    smoke = None
    if args.pipeline_smoke:
        smoke = json.loads(args.pipeline_smoke.read_bytes())
        candidates = smoke.get("decision", {}).get("candidates", [])
        known_cal = [
            r
            for data in (study, hybrids, reference)
            for r in data["rows"]
            if r["split"] == "calibration" and passed(r)
        ]
        if (
            smoke.get("status") != "pass"
            or smoke.get("sample_id") not in cal_ids
            or smoke.get("fresh_dispatch_audit", {}).get("passed") is not True
            or not any(
                r.get("archive_sha256") == smoke.get("archive_sha256")
                and r["sample_id"] == smoke["sample_id"]
                and r["complete_bytes"] == smoke.get("complete_bytes")
                for r in known_cal
            )
            or not any(
                r.get("label") == "combined" and r.get("profile") == "morton-lattice" and passed(r)
                for r in candidates
            )
        ):
            raise ValueError(
                "Pipeline smoke must be an audited calibration tournament including the fixed composition"
            )
        inputs["pipeline-smoke.json"] = args.pipeline_smoke
    for name, path in inputs.items():
        if Path(path).resolve() != (evidence / name).resolve():
            shutil.copyfile(path, evidence / name)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 10, "svg.fonttype": "none", "svg.hashsalt": "morton-lattice-report"}
    )
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    series = [
        (TEMPORAL, "#65758b", "o", "-"),
        (DIRECT, "#c58a24", "s", "-"),
        (PREVIOUS, "#9257a2", "^", "--"),
        (COMBINED, "#138b79", "D", "-"),
        (EXPANDED, "#214d83", "*", ":"),
    ]
    for name, color, marker, line in series:
        points = rd[name]
        ax.plot(
            [p["normalized_rms_percent"] for p in points],
            [p["bits_per_vertex_frame"] for p in points],
            color=color,
            marker=marker,
            ls=line,
            lw=1.6,
            ms=9 if marker == "*" else 5.5,
            mfc="white" if marker == "*" else color,
            label=name,
        )
    ax.set(
        xlabel="Sample-weighted RMS / initial bounding-box diagonal (%)",
        ylabel="Complete bits per vertex per frame",
        title="Temporal sparsity, MDZ and composed predictors",
    )
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="best")
    fig.text(
        0.5,
        0.015,
        "Three fixed max-error bounds per series: ε/D = 0.01%, 0.05%, 0.1%; lines guide the eye.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "rd-curve.png", dpi=180, bbox_inches="tight")
    fig.savefig(out / "rd-curve.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    svg = out / "rd-curve.svg"
    svg_text = re.sub(r">\s+<", "><", svg.read_text())
    # Matplotlib also leaves spaces before newlines inside path attributes.
    # Keep the separating newline and every coordinate; leave visible text
    # nodes untouched while removing Git's trailing-whitespace diagnostics.
    svg_text = re.sub(
        r'(<path\b[^>]*?\bd=")([^"]*)(")',
        lambda m: m[1] + re.sub(r"[ \t]+(?=\r?\n)", "", m[2]) + m[3],
        svg_text,
    )
    svg.write_text(svg_text)

    g = gains[str(MIDDLE)]
    cm, ex, old, tm, dm = (
        aggregates[n][str(MIDDLE)] for n in (COMBINED, EXPANDED, PREVIOUS, TEMPORAL, DIRECT)
    )
    lead = (
        f"At ε/D = 0.05%, fixed Morton + lattice + MDZ uses {cm['complete_bytes']:,} complete bytes "
        f"({cm['raw_to_complete']:.2f}× raw compression), {_comparison(g['combined_vs_morton'])} than Morton + MDZ "
        f"and {_comparison(g['combined_vs_lattice'])} than lattice + MDZ. "
        f"It uses {_comparison(g['combined_vs_previous_portfolio'])} than the previous portfolio. "
        if cm["complete"]
        else "The fixed Morton + lattice + MDZ method did not complete all six middle-budget clips; no pooled storage gain is assigned. "
    )
    if ex["complete"] and old["complete"]:
        lead += (
            f"Adding this fixed family to the previous four-family portfolio gives {ex['complete_bytes']:,} bytes "
            f"({ex['raw_to_complete']:.2f}×), {_comparison(g['expanded_vs_previous_portfolio'])} than the previous portfolio. "
            f"At this bound the expanded portfolio selects the new composition for {counts.get('combined/morton-lattice', 0)}/6 clips. "
            "The fixed-method result and this additional selection gain are reported separately."
        )
    temporal = (
        f"Temporal sparsification remains a strong native component. At the middle bound it stores {tm['complete_bytes']:,} bytes, "
        f"{_percent(temporal_context['temporal_vs_delta_saving'])} less than delta and "
        f"{_percent(temporal_context['temporal_vs_delta2_saving'])} less than delta2, and supplies "
        f"{temporal_context['native_winner_count']}/6 native-workflow winners. Its actual weighted RMS/D is "
        f"{tm['normalized_rms_percent']:.6f}%, versus {dm['normalized_rms_percent']:.6f}% for direct MDZ. "
        "Direct MDZ's smaller archive at the same maximum-error ceiling does not establish RD dominance over temporal sparsification. "
        "Native point policies use 128-track packets; these MDZ methods use whole-field context and all 240 frames. "
        "Context and packet sizes differ, so these results do not isolate an intrinsic advantage of either temporal sparsity or prediction. "
        + (
            "Saved archive headers additionally quantify stored polynomial controls below; these include interior polynomial controls, "
            "so they must not be labeled original position knots. The shared compressed payload does not isolate per-component compressed costs."
            if temporal_stats
            else "Saved evidence contains no knot counts or measured overhead decomposition that would explain the difference."
        )
    )
    if temporal_stats:
        counts_middle = temporal_stats["aggregates"][str(MIDDLE)]
        accounting = counts_middle["byte_accounting"]
        controls, dense = (
            counts_middle["stored_control_vectors"],
            counts_middle["dense_position_vectors"],
        )
        temporal += (
            f" The saved headers count {controls:,} stored control vectors for {dense:,} dense position vectors "
            f"({100*controls/dense:.2f}%, a {100*(1-controls/dense):.2f}% vector-count reduction). "
            f"Packet headers total {accounting['packet_header_bytes']:,} bytes "
            f"({100*accounting['packet_header_bytes']/counts_middle['complete_bytes']:.2f}% of the complete archive); "
            f"the jointly compressed payload is {accounting['compressed_payload_bytes']:,} bytes. "
            "These measurements support substantial temporal sparsification; header bytes alone do not explain the storage difference from MDZ. "
            "See the exact [header-only inspection](evidence/temporal-header-stats.json), performed without source positions, payload decompression or trajectory decoding."
        )
    scope = (
        "All results reuse the same six already-seen cloth clips, every original float32 XYZ sample, all 240 frames, "
        "original vertex identities, exact float64 timestamps and static triangles. D is each clip's initial-frame bounding-box diagonal. "
        "Complete bytes include seeds, models, permutations, author streams/settings, clock, topology and headers. "
        "This is an incremental cloth development experiment, not unseen-data generalization or a demonstrated million-trajectory deployment."
    )
    selection = (
        "The new combined family has one predeclared profile, morton-lattice: a spatial Morton permutation plus the existing fitted lattice "
        "predictor and authored MDZ residual engine. It was fixed before these new calibration/evaluation trials; no evaluation profile search is performed. "
        "Three calibration clips test eligibility, followed by six clips at three bounds. The earlier lattice and Morton families retain the profiles "
        "chosen on their earlier calibration. A lattice field predictor is distinct from MDZ's scalar coordinate levels; all of MDZ's authored "
        "adaptive prediction, quantization and entropy coding remain credited to MDZ."
    )
    portfolio = (
        "The previous portfolio selects among native, direct MDZ, lattice + MDZ and Morton + MDZ complete archives. "
        "The expanded portfolio adds the new fixed composition. Each choice retains the smallest passing complete archive verbatim; "
        "ties retain that stated family order. Existing archive kind tags identify decoders, so no additional portfolio wrapper or uncounted "
        "per-clip routing stream is needed. These are recombinations of saved audited candidates, not new encoding trials or a free search-time gain. "
        "Candidate encoding costs are additional, and no speedup claim is made."
    )
    distortion = (
        "RD x = 100 × sqrt(Σᵢ nᵢ (RMSᵢ / Dᵢ)² / Σᵢ nᵢ); y = 8 × Σ complete bytes / Σ nᵢ, "
        "where nᵢ is the number of vertex-time samples. The plotted values use actual decoded RMS, not requested tolerances. "
        "Three saved maximum-error bounds do not constitute a matched-RMS sweep; connecting lines only guide the eye. "
        "Errors are in source-world units, without an assumed physical scale. Per-clip normal p95 measures jointly nondegenerate corresponding "
        "face-time samples. No intermediate-time, normal-preservation, collision or self-intersection guarantee is implied."
    )
    limits = protocol["limits"]
    cap = " + ".join(
        f"{limits[k] // (1 << 20)} MiB {name}"
        for k, name in (
            ("parent_soft_address_space_bytes", "controller"),
            ("worker_soft_address_space_bytes", "worker"),
            ("author_child_address_space_bytes", "author child"),
        )
    )
    rss_values = [
        r["max_individual_process_rss_mib"]
        for r in study["rows"]
        if "max_individual_process_rss_mib" in r
    ]
    resources = (
        f"New study: {sum(passed(r) for r in study['rows'])}/{len(study['rows'])} passing attempted trials in "
        f"{study['elapsed_seconds']:.1f} seconds. One CPU, {limits['trial_cpu_upper_bound_seconds']}-second CPU and "
        f"{limits['trial_wall_seconds']}-second wall caps per trial; {limits['study_wall_seconds']:,}-second study deadline, "
        f"{limits['study_disk_cap_bytes'] // (1 << 20)} MiB disk cap, {limits['max_work_bytes'] // (1 << 20)} MiB numerical work setting. "
        f"Concurrent address-space caps total {limits['concurrent_effective_address_space_bytes'] / (1 << 30):g} GiB: {cap}. "
        + (
            f"Largest reported individual-process peak RSS: {max(rss_values):.1f} MiB; concurrent RSS was not summed. "
            if rss_values
            else ""
        )
        + "Frozen source, binary and referenced evidence checks passed. Historical methods ran in separate timing passes; no controlled speed comparison is claimed."
    )
    citation = (
        "Kai Zhao, Sheng Di, Danny Perez, Xin Liang, Zizhong Chen, and Franck Cappello. "
        "MDZ: An Efficient Error-bounded Lossy Compressor for Molecular Dynamics. ICDE 2022, pp. 27–40. "
        "DOI: [10.1109/ICDE53745.2022.00007](https://doi.org/10.1109/ICDE53745.2022.00007). "
        "The MDZ numerical engine is unchanged; the self-contained transport and domain-predictor/permutation compositions are our adaptations, "
        "not the unmodified MDZ CLI, its official archive format, or new MDZ contributions. MT means Multilevel Time-Based compression. "
        "See [attribution.md](attribution.md), [references.bib](references.bib), [pipeline usage](../../../cookbook/report.md#recipes), and the "
        "[previous detailed attribution](../mdz-hybrids/attribution.md)."
    )
    gain_rows = [
        [
            f"{100*q:g}%",
            *[
                _percent(gains[str(q)][key])
                for key in (
                    "combined_vs_direct_mdz",
                    "combined_vs_morton",
                    "combined_vs_lattice",
                    "combined_vs_previous_portfolio",
                    "expanded_vs_previous_portfolio",
                )
            ],
        ]
        for q in ratios
    ]
    sections = [
        (
            "Fixed composition versus adding a portfolio family",
            [
                "ε / D",
                "Fixed vs direct MDZ",
                "Fixed vs Morton",
                "Fixed vs lattice",
                "Fixed vs old portfolio",
                "Expanded vs old portfolio",
            ],
            gain_rows,
        ),
        (
            "All three error budgets",
            [
                "ε / D",
                "Method / portfolio",
                "Complete bytes",
                "Raw / archive",
                "Weighted RMS/D",
                "Passing clips",
            ],
            aggregate_rows,
        ),
        (
            "Every new calibration trial",
            ["Clip", "Profile", "Status", "Complete bytes"],
            [
                [
                    r["sample_id"],
                    r["profile"],
                    r["status"],
                    f"{r['complete_bytes']:,}" if passed(r) else "—",
                ]
                for r in cal
            ],
        ),
        (
            "Per clip at 0.05%",
            ["Clip", "Method → selected archive", "Complete bytes", "Max L2", "RMS", "Normal p95"],
            case_rows,
        ),
        (
            "Expanded portfolio choices",
            ["ε / D", "Clip", "Selected complete archive", "Complete bytes"],
            [
                [
                    f"{100*r['epsilon_ratio']:g}%",
                    r["sample_id"],
                    r["winner"],
                    f"{r['complete_bytes']:,}",
                ]
                for r in winners
            ],
        ),
    ]
    if temporal_stats:
        sections.insert(
            2,
            (
                "Stored temporal polynomial controls from saved headers",
                [
                    "ε / D",
                    "Dense position vectors",
                    "Stored control vectors",
                    "Controls / dense",
                    "Segments",
                    "Raw fallback / packets",
                ],
                temporal_stat_rows,
            ),
        )
    if failures:
        sections.append(
            (
                "Preserved failed trials",
                ["Evidence", "Trial", "Status", "Error"],
                [
                    [
                        r["evidence"],
                        r["trial_id"],
                        r["status"],
                        r.get("error", "No passing full-coverage audit")[:220],
                    ]
                    for r in failures
                ],
            )
        )
    notes = [
        ("Temporal sparsification in context", temporal),
        ("Scope", scope),
        ("Fixed profile and calibration", selection),
        ("Portfolio interpretation", portfolio),
        ("Measured rate–distortion", distortion),
        ("Resource bounds", resources),
        ("MDZ attribution", citation),
    ]
    if smoke:
        notes.insert(
            3,
            (
                "Actual portfolio API integration",
                f"The reusable API compared all five families on calibration clip {smoke['sample_id']}, "
                f"selected {smoke['selected_label']} at {smoke['complete_bytes']:,} bytes, and passed a fresh dispatch/source audit. "
                "This is one integration check, not a new evaluation point or a measured whole-evaluation encoding-time claim.",
            ),
        )
    markdown = (
        "# Morton + lattice + MDZ: measured composition\n\n"
        + lead
        + "\n\n![Actual decoded rate–distortion points](rd-curve.png)\n\n"
    )
    body = (
        "<h1>Morton + lattice + MDZ: measured composition</h1><p>"
        + html.escape(lead)
        + "</p><img alt='Actual decoded rate–distortion points' src='data:image/png;base64,"
        + base64.b64encode((out / "rd-curve.png").read_bytes()).decode()
        + "'>"
    )
    for title, text in notes:
        markdown += "## " + title + "\n\n" + text + "\n\n"
        body += (
            "<h2>"
            + title
            + "</h2><p>"
            + re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', html.escape(text))
            + "</p>"
        )
    for title, headers, rows in sections:
        md, ht = table(headers, rows)
        markdown += "## " + title + "\n\n" + md + "\n"
        body += "<h2>" + title + "</h2>" + ht
    if not failures:
        markdown += "No failures were recorded in the supplied completed reference, V2 hybrid or combined studies.\n\n"
        body += "<p>No failures were recorded in the supplied completed reference, V2 hybrid or combined studies.</p>"
    markdown += " · ".join(f"[{name}](evidence/{name})" for name in inputs)
    for name in inputs:
        body += f"<p><a href='evidence/{name}'>{name}</a></p>"
    markdown += "\n\nRebuild with `python scripts/build_mdz_combined_report.py --help`; copied evidence is accepted directly. Percentage savings below zero mean more bytes.\n"
    (out / "README.md").write_text(markdown)
    (out / "report.html").write_text(
        "<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Morton lattice MDZ results</title><style>body{font:16px/1.5 system-ui;color:#172a3a;max-width:1280px;margin:40px auto;padding:0 20px}img{max-width:100%}.table{overflow:auto}table{border-collapse:collapse;font-size:14px;width:100%}th,td{text-align:left;border-bottom:1px solid #d7dfe7;padding:7px 9px}th{background:#eef3f6}p{max-width:110ch}</style>"
        + body
        + "</html>"
    )
    (out / "attribution.md").write_text(
        "# Attribution\n\n"
        + citation
        + "\n\n"
        + selection
        + "\n\n"
        + "The existing MDZ discussion distinguishes authored VQ/VQT/MT/ADP, our stream transport, fitted predictors, persistent vertex permutations, "
        "and established low-rank framework ingredients. These reports make no first automatic-compressor or first agentic-framework claim.\n\n"
        + 'SZ3 acknowledgment: "This product includes software produced by UChicago Argonne, LLC under Contract No. DE-AC02-06CH11357 with the Department of Energy."\n'
    )
    references = Path(__file__).resolve().parents[1] / "docs/demos/cloth/mdz-hybrids/references.bib"
    if references.resolve() != (out / "references.bib").resolve():
        shutil.copyfile(references, out / "references.bib")
    (out / "summary.json").write_text(
        json.dumps(
            dict(
                schema=1,
                aggregates=aggregates,
                rd_points=rd,
                plotted_series=[r[0] for r in series],
                gains=gains,
                temporal_context=temporal_context,
                winners=winners,
                middle_winner_counts=counts,
                combined_fixed_profile="morton-lattice",
                failure_count=len(failures),
                temporal_header_inspection={
                    k: temporal_stats[k]
                    for k in ("evidence_sha256", "inspector_source_sha256", "scope", "aggregates")
                }
                if temporal_stats
                else None,
                pipeline_smoke_scope=smoke.get("scope") if smoke else None,
                failed_trials=[
                    dict(
                        evidence=r["evidence"],
                        trial_id=r["trial_id"],
                        status=r["status"],
                        error=r.get("error"),
                    )
                    for r in failures
                ],
            ),
            indent=2,
        )
        + "\n"
    )
    outputs = {
        str(p.relative_to(out)): sha(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "build-manifest.json"
    }
    (out / "build-manifest.json").write_text(
        json.dumps(
            dict(
                schema=1,
                builder_sha256=sha(__file__),
                helper_sha256=sha(Path(__file__).with_name("build_mdz_hybrid_report.py")),
                report_build_limits=dict(
                    one_cpu=True, address_space_bytes=512 << 20, cpu_seconds=60, wall_seconds=60
                ),
                inputs={
                    k: dict(source=str(Path(v).resolve()), sha256=sha(v)) for k, v in inputs.items()
                },
                attribution_bibliography_sha256=sha(references),
                usage_sha256=sha(usage),
                outputs=outputs,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(dict(output=str(out.resolve()), middle_gains=g, middle_winners=counts), indent=2)
    )


if __name__ == "__main__":
    import fcntl
    import os
    import resource
    import signal

    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/trajectory-combined-mpl")
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    signal.alarm(60)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "reference", "hybrids", "study", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--measured-source", type=Path)
    parser.add_argument("--archive-validation", type=Path)
    parser.add_argument("--temporal-stats", type=Path)
    parser.add_argument("--pipeline-smoke", type=Path)
    args = parser.parse_args()
    with open("/tmp/trajectory-baseline-one-build.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build(args)
