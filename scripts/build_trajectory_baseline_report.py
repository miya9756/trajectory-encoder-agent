#!/usr/bin/env python3
"""Build the cloth trajectory reference report from completed, saved evidence."""

from __future__ import annotations
import argparse, base64, hashlib, html, json, math, re, shutil, zipfile
from pathlib import PurePosixPath
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    value = json.loads(Path(path).read_bytes())
    if value.get("status") != "complete":
        raise ValueError(f"Study must be complete before reporting: {path}")
    return value


def table(headers, rows):
    markdown = "| " + " | ".join(headers) + " |\n| " + " | ".join("---" for _ in headers) + " |\n"
    markdown += "".join("| " + " | ".join(map(str, row)) + " |\n" for row in rows)
    cells = (
        lambda row, tag: "<tr>"
        + "".join(f"<{tag}>{html.escape(str(c))}</{tag}>" for c in row)
        + "</tr>"
    )
    return markdown, "<div class='table'><table><thead>" + cells(
        headers, "th"
    ) + "</thead><tbody>" + "".join(cells(r, "td") for r in rows) + "</tbody></table></div>"


def summarize(rows, ids):
    passing = [
        r
        for r in rows
        if r.get("status") == "pass"
        and r.get("metrics", {}).get("audit_passed") is True
        and r["metrics"].get("full_coverage") is True
    ]
    complete = len(rows) == len(ids) and {r["sample_id"] for r in passing} == set(ids)
    total = sum(r["complete_bytes"] for r in passing) if complete else None
    raw = sum(r["metrics"]["raw_geometry_bytes"] for r in passing) if complete else None
    return dict(
        complete=complete,
        passing=len(passing),
        expected=len(ids),
        complete_bytes=total,
        raw_geometry_bytes=raw,
        ratio=raw / total if complete else None,
        max_error_over_epsilon=max(
            (r["metrics"]["max_error"] / r["epsilon"] for r in passing), default=None
        ),
    )


def verify_source_zip(path, expected):
    if Path(path).stat().st_size > 4 << 20:
        raise ValueError("Measured source ZIP exceeds 4 MiB")
    with zipfile.ZipFile(path) as z:
        members = z.infolist()
        names = [m.filename for m in members]
        if (
            len(names) != len(set(names))
            or set(names) != set(expected)
            or sum(m.file_size for m in members) > 16 << 20
        ):
            raise ValueError(
                "Measured source ZIP has missing, duplicate, extra or oversized entries"
            )
        for m in members:
            name = PurePosixPath(m.filename)
            if (
                name.is_absolute()
                or ".." in name.parts
                or "\\" in m.filename
                or m.is_dir()
                or m.flag_bits & 1
            ):
                raise ValueError("Unsafe measured source ZIP member")
            with z.open(m) as f:
                raw = f.read((16 << 20) + 1)
            if len(raw) != m.file_size or hashlib.sha256(raw).hexdigest() != expected[m.filename]:
                raise ValueError("Measured source ZIP member hash differs from frozen protocol")


def build(args):
    native, hpez, new = (load(p) for p in (args.native, args.hpez, args.study))
    if not new["source_unchanged"] or not all(new["binary_unchanged"].values()):
        raise ValueError("Measured source or author binary changed")
    if new["protocol"]["native_evaluation_sha256"] != sha(args.native):
        raise ValueError("Native evidence differs from the frozen study reference")
    if hpez["protocol"]["native_evaluation_sha256"] != sha(args.native):
        raise ValueError("HPEZ evidence differs from the native reference")
    samples = [s for s in new["protocol"]["samples"] if s["split"] == "evaluation"]
    ids = [s["id"] for s in samples]
    ratios = new["protocol"]["evaluation_epsilon_ratios"]
    middle = 0.0005
    if len(ids) != 6 or any(
        s["frames"] != 240 or not s["all_vertices_and_frames_retained"] for s in samples
    ):
        raise ValueError("Unexpected cloth evaluation coverage")
    nr = {(r["sample_id"], r["epsilon_ratio"], r["label"]): r for r in native["rows"]}
    workflow = [
        dict(
            nr[(r["sample_id"], r["epsilon_ratio"], r["selected_label"])],
            selected_label=r["selected_label"],
        )
        for r in native["selected"]
    ]
    sources = {
        "Our 10-policy workflow": workflow,
        "HPEZ / QoZ 2.0": [r for r in hpez["rows"] if r["split"] == "evaluation"],
        "MDZ + transport": [
            r for r in new["rows"] if r["split"] == "evaluation" and r["method"] == "mdz"
        ],
        "HRTC + I/O driver": [
            r for r in new["rows"] if r["split"] == "evaluation" and r["method"] == "hrtc"
        ],
    }
    summary = {
        name: {str(q): summarize([r for r in rows if r["epsilon_ratio"] == q], ids) for q in ratios}
        for name, rows in sources.items()
    }
    middle_rows = []
    for candidate in native["protocol"]["all_candidates"]:
        label = candidate["label"]
        rows = [r for r in native["rows"] if r["label"] == label and r["epsilon_ratio"] == middle]
        s = summarize(rows, ids)
        excluded = native["protocol"]["excluded_after_calibration"].get(label)
        status = (
            "Ineligible: calibration budget failure; evaluation not run"
            if excluded
            else f"{s['passing']}/{len(ids)} pass"
        )
        middle_rows.append(
            [
                f"{label} ({candidate['method']})",
                f"{s['complete_bytes']:,}" if s["complete"] else "—",
                f"{s['ratio']:.2f}×" if s["complete"] else "—",
                status,
            ]
        )
    for name in sources:
        s = summary[name][str(middle)]
        middle_rows.append(
            [
                name,
                f"{s['complete_bytes']:,}" if s["complete"] else "—",
                f"{s['ratio']:.2f}×" if s["complete"] else "—",
                f"{s['passing']}/{len(ids)} pass",
            ]
        )
    aggregate_rows, case_rows = [], []
    for q in ratios:
        for name in sources:
            s = summary[name][str(q)]
            aggregate_rows.append(
                [
                    f"{100*q:g}%",
                    name,
                    f"{s['complete_bytes']:,}" if s["complete"] else "—",
                    f"{s['ratio']:.2f}×" if s["complete"] else "—",
                    f"{s['passing']}/{len(ids)} pass",
                ]
            )
    for sample in samples:
        for name, rows in sources.items():
            matches = [
                r for r in rows if r["sample_id"] == sample["id"] and r["epsilon_ratio"] == middle
            ]
            if len(matches) != 1 or matches[0]["status"] != "pass":
                case_rows.append([sample["id"], name, "Unavailable", "—", "—", "—", "—"])
                continue
            r = matches[0]
            m = r["metrics"]
            label = name + (f" ({r['selected_label']})" if "selected_label" in r else "")
            case_rows.append(
                [
                    sample["id"],
                    label,
                    f"{r['complete_bytes']:,}",
                    f"{r['epsilon']:.6g}",
                    f"{m['max_error']:.6g}",
                    f"{m['rms_error']:.6g}",
                    f"{m['normal_p95_degrees']:.3f}°",
                ]
            )
    rd_points = {}
    scales = {s["id"]: s["initial_bbox_diagonal"] for s in samples}
    for name, rows in sources.items():
        rd_points[name] = []
        for q in ratios:
            points = [r for r in rows if r["epsilon_ratio"] == q]
            if not summary[name][str(q)]["complete"]:
                continue
            count = sum(r["metrics"]["visible_samples"] for r in points)
            rms = math.sqrt(
                sum(
                    r["metrics"]["visible_samples"]
                    * (r["metrics"]["rms_error"] / scales[r["sample_id"]]) ** 2
                    for r in points
                )
                / count
            )
            rd_points[name].append(
                dict(
                    epsilon_ratio=q,
                    normalized_rms=rms,
                    normalized_rms_percent=100 * rms,
                    bits_per_vertex_frame=8 * sum(r["complete_bytes"] for r in points) / count,
                    vertex_samples=count,
                )
            )
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    evidence = out / "evidence"
    evidence.mkdir(exist_ok=True)
    inputs = {
        "native-evaluation.json": args.native,
        "hpez-study.json": args.hpez,
        "trajectory-baselines-study.json": args.study,
        "mdz-author.json": args.mdz_author
        or new["protocol"]["methods"]["mdz"]["author_manifest_path"],
        "hrtc-author.json": args.hrtc_author
        or new["protocol"]["methods"]["hrtc"]["author_manifest_path"],
    }
    for codec in ("mdz", "hrtc"):
        if (
            sha(inputs[codec + "-author.json"])
            != new["protocol"]["methods"][codec]["author_manifest_sha256"]
        ):
            raise ValueError("Author manifest differs from frozen protocol")
    if args.measured_source:
        verify_source_zip(args.measured_source, new["protocol"]["source_sha256"])
        inputs["measured-source.zip"] = args.measured_source
    if args.archive_validation:
        validation = json.loads(args.archive_validation.read_bytes())
        if (
            not args.measured_source
            or validation.get("status") != "pass"
            or validation.get("archives") != len(new["rows"])
            or validation.get("all_bytes_and_hashes_verified") is not True
            or validation.get("source_zip_sha256") != sha(args.measured_source)
        ):
            raise ValueError("Archive validation does not match saved study/source ZIP")
        inputs["archive-validation.json"] = args.archive_validation
    for name, path in inputs.items():
        if Path(path).resolve() != (evidence / name).resolve():
            shutil.copyfile(path, evidence / name)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none"})
    colors = ["#52667e", "#e49d28", "#167f74", "#9a60a4"]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2), gridspec_kw={"width_ratios": [1, 1.35]})
    for color, (name, rows) in zip(colors, sources.items()):
        vals = [summary[name][str(q)]["complete_bytes"] for q in ratios]
        axes[0].plot(
            [100 * q for q in ratios],
            [v / 1e6 if v is not None else float("nan") for v in vals],
            "o-",
            color=color,
            label=name,
        )
    axes[0].set(
        xscale="log",
        xticks=[100 * q for q in ratios],
        xticklabels=[f"{100*q:g}" for q in ratios],
        xlabel="Error budget / initial bounding-box diagonal (%)",
        ylabel="Six-clip complete storage (decimal MB)",
        title="Storage across error budgets",
    )
    base = {r["sample_id"]: r["complete_bytes"] for r in workflow if r["epsilon_ratio"] == middle}
    x = np.arange(len(ids))
    width = 0.24
    for at, (color, (name, rows)) in enumerate(list(zip(colors, sources.items()))[1:]):
        index = {
            r["sample_id"]: r
            for r in rows
            if r["epsilon_ratio"] == middle and r["status"] == "pass"
        }
        vals = [
            100 * (index[i]["complete_bytes"] / base[i] - 1) if i in index else float("nan")
            for i in ids
        ]
        axes[1].bar(x + (at - 1) * width, vals, width=width, color=color)
    ticks = [
        s["id"]
        .replace("garment_anim_all__sim_", "Garment ")
        .replace("grasp_all_case1__sim_", "Grasp ")
        .replace("collision_all_static_1k__sim_", "Collision ")
        for s in samples
    ]
    axes[1].axhline(0, color=colors[0], lw=1.3)
    axes[1].set(
        xticks=x,
        xticklabels=ticks,
        ylabel="Complete bytes relative to our workflow (%)",
        title="Per clip at the 0.05% error budget",
    )
    axes[1].tick_params(axis="x", labelrotation=28)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.015),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "comparison.png", dpi=170, bbox_inches="tight")
    fig.savefig(out / "comparison.svg", bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for color, (name, points) in zip(colors, rd_points.items()):
        ax.plot(
            [p["normalized_rms_percent"] for p in points],
            [p["bits_per_vertex_frame"] for p in points],
            "o-",
            color=color,
            label=name,
        )
    ax.set(
        xlabel="Sample-weighted RMS / initial diagonal (%)",
        ylabel="Complete bits per vertex per frame",
        title="Measured rate–distortion points",
    )
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=9)
    fig.text(
        0.5,
        0.015,
        "Three bounds per method: ε/D = 0.01%, 0.05%, 0.1%; lines guide the eye.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "rd-curve.png", dpi=170, bbox_inches="tight")
    fig.savefig(out / "rd-curve.svg", bbox_inches="tight")
    plt.close(fig)
    for name in ("comparison", "rd-curve"):
        svg = re.sub(r">\s+<", "><", (out / (name + ".svg")).read_text())
        # Preserve path coordinates and newline separators, removing only
        # Matplotlib's trailing spaces within multiline path attributes.
        svg = re.sub(
            r'(<path\b[^>]*?\bd=")([^"]*)(")',
            lambda m: m[1] + re.sub(r"[ \t]+(?=\r?\n)", "", m[2]) + m[3],
            svg,
        )
        (out / (name + ".svg")).write_text(svg)
    mdz = summary["MDZ + transport"][str(middle)]
    ours = summary["Our 10-policy workflow"][str(middle)]
    wins = sum(
        r["complete_bytes"] < base[r["sample_id"]]
        for r in sources["MDZ + transport"]
        if r["epsilon_ratio"] == middle and r["status"] == "pass"
    )
    lead = f"MDZ is the strongest measured storage baseline here: {mdz['complete_bytes']:,} complete bytes at the middle budget, {100*(1-mdz['complete_bytes']/ours['complete_bytes']):.1f}% less than our workflow, winning {wins}/{len(ids)} clips. This is a narrow cloth result, not a general codec ranking."
    protocol = "Six already-seen ClothTransformer cloth clips, each with 240 frames and every original float32 XYZ retained; float64 timestamps, vertex IDs and static triangle connectivity are exact. The tolerance is a fraction of the initial-frame bounding-box diagonal. Raw storage means XYZ + timestamps + one uint32 triangle array; textures, velocities and other attributes are outside this geometry comparison."
    scope = "Every counted archive includes all predictor seeds, models, permutations (when used), settings, native streams, clock, topology and container headers. MDZ uses the unchanged author core with our self-contained transport; HRTC uses the unchanged author numerical core with our binary I/O driver. These are not unmodified upstream CLIs or the exact papers' archive formats. HPEZ uses the pinned author QoZ 2.0 full -q4 configuration. Each external scalar bound is ε/√3 rounded conservatively toward zero, a cube inside the allowed XYZ Euclidean ball; fresh decoding and a full float32 XYZ audit must satisfy max L2 ≤ ε."
    selection = f"MDZ's two profiles and HRTC's four profiles were frozen before measurement and selected only by summed complete bytes on three calibration clips: MDZ {new['selections']['mdz']['profile']}, HRTC {new['selections']['hrtc']['profile']}; HPEZ chose {hpez['selection']['layout']} from three layouts. Native point-policy codecs use 128-track packets; mesh-graph, MDZ and HPEZ receive whole-field context (HRTC receives each full trajectory). The native workflow evaluates ten eligible policies per clip and retains the smallest passing archive. Search effort differs; the six evaluation cases were already seen in earlier work. Source and binary freeze checks passed."
    limits = f"Observed: {sum(r['status']=='pass' for r in new['rows'])}/{len(new['rows'])} trials passed in {new['elapsed_seconds']:.1f} seconds study wall time; maximum individual-process peak RSS was {max(r['max_individual_process_rss_mib'] for r in new['rows']):.1f} MiB, not an aggregate concurrent peak. New trials used one CPU, 90 seconds CPU/wall per trial, a 3,600-second study wall cap and 768 MiB study disk cap. Concurrent address-space caps total 2 GiB: 512 MiB parent + 512 MiB worker + one 1 GiB author child. These are address-space caps, not a claim about summed peak RSS. Builds and heavy trials shared a serialization lock. Earlier native/HPEZ timing passes differ; no comparative speedup is claimed."
    rd_text = "The x coordinate is 100 × sqrt(Σᵢ nᵢ (RMSᵢ / Dᵢ)² / Σᵢ nᵢ), where nᵢ counts vertex-time samples and Dᵢ is the initial-frame bounding-box diagonal. The y coordinate is 8 × total complete bytes / total vertex-time samples, including exact faces, timestamps and wrappers. These are the same three saved fixed-bound points per method, with no new encoding, RD optimization sweep or RMS-matched search; connecting lines guide the eye."
    sections = [
        (
            "Middle budget: 0.05%",
            ["Policy / method", "Complete bytes", "Raw / archive", "Coverage / eligibility"],
            middle_rows,
        ),
        (
            "Three error budgets",
            ["Budget / initial diagonal", "Method", "Complete bytes", "Raw / archive", "Coverage"],
            aggregate_rows,
        ),
        (
            "Per clip at 0.05%",
            ["Clip", "Method", "Complete bytes", "ε", "Max L2", "RMS", "Normal p95"],
            case_rows,
        ),
    ]
    notes = "Position errors and ε are in the source world units; no physical millimetre scale is assumed. Normals are corresponding face-normal angles at sampled times; the listed p95 is per clip over jointly nondegenerate face-time samples. Position bounds do not guarantee preserved normals, collision freedom, or unsampled-time error. These points share max-error ceilings rather than matched RMS distortion; HRTC has lower middle-budget RMS and normal p95 than MDZ on all six clips. Missing or failed methods have no invented byte values. Rigid groups was excluded after a calibration budget failure."
    refs = f"Sources: [ClothTransformer data](https://huggingface.co/datasets/YuCrazing/ClothTransformer-dataset/tree/{new['protocol']['dataset_revision']}), [MDZ official source](https://github.com/szcompressor/SZ3/tree/{new['protocol']['methods']['mdz']['author_commit']}/tools/mdz), [HRTC official source](https://github.com/biosystemanalysis/hrtc/tree/{new['protocol']['methods']['hrtc']['author_commit']}), [HPEZ official source](https://github.com/szcompressor/QoZ/tree/{hpez['protocol']['author_commit']}). Exact pins and build/driver hashes are preserved in evidence JSON."
    markdown = (
        "# Cloth trajectory compression: MDZ and HRTC references\n\n"
        + lead
        + "\n\n![Storage comparison](comparison.png)\n\n"
        + protocol
        + "\n\n"
    )
    body = (
        "<h1>Cloth trajectory compression: MDZ and HRTC references</h1><p>"
        + html.escape(lead)
        + "</p><img alt='Storage comparison' src='data:image/png;base64,"
        + base64.b64encode((out / "comparison.png").read_bytes()).decode()
        + "'><p>"
        + html.escape(protocol)
        + "</p>"
    )
    markdown += (
        "## Measured rate–distortion points\n\n![Rate–distortion curve](rd-curve.png)\n\n"
        + rd_text
        + "\n\n"
    )
    body += (
        "<h2>Measured rate–distortion points</h2><img alt='Measured RD points' src='data:image/png;base64,"
        + base64.b64encode((out / "rd-curve.png").read_bytes()).decode()
        + "'><p>"
        + html.escape(rd_text)
        + "</p>"
    )
    for title, headers, rows in sections:
        mt, ht = table(headers, rows)
        markdown += "## " + title + "\n\n" + mt + "\n"
        body += "<h2>" + html.escape(title) + "</h2>" + ht
    for title, text in [
        ("Interpretation", notes),
        ("Fairness and method identity", scope + " " + selection),
        ("Resource bounds", limits),
        ("Provenance", refs),
    ]:
        markdown += "## " + title + "\n\n" + text + "\n\n"
        body += (
            "<h2>"
            + html.escape(title)
            + "</h2><p>"
            + re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', html.escape(text))
            + "</p>"
        )
    markdown += "Evidence: [native](evidence/native-evaluation.json), [HPEZ](evidence/hpez-study.json), [MDZ/HRTC study](evidence/trajectory-baselines-study.json), [MDZ author/build](evidence/mdz-author.json), [HRTC author/build](evidence/hrtc-author.json). Reproduce with `scripts/build_trajectory_baseline_report.py --help`.\n"
    if args.measured_source:
        markdown += "\nFrozen measured code: [verified source ZIP](evidence/measured-source.zip). "
    if args.archive_validation:
        markdown += "[Independent 54-archive validation](evidence/archive-validation.json).\n"
    for name in inputs:
        body += "<p><a href='evidence/" + name + "'>" + name + "</a></p>"
    markdown += "\nPortable rebuild: pass --mdz-author and --hrtc-author with the copied evidence JSON paths; optional --measured-source and --archive-validation verify and retain the source/audit bundle.\n"
    (out / "README.md").write_text(markdown)
    (out / "report.html").write_text(
        "<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Cloth trajectory codec comparison</title><style>body{font:16px/1.55 system-ui;color:#172a3a;max-width:1220px;margin:40px auto;padding:0 22px}h1,h2{line-height:1.2}img{width:100%;height:auto}.table{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:8px 10px;text-align:left;border-bottom:1px solid #d7dfe7}th{background:#eef3f6}p{max-width:100ch}</style>"
        + body
        + "</html>"
    )
    (out / "summary.json").write_text(
        json.dumps(
            dict(
                schema=1,
                aggregates=summary,
                rd_points=rd_points,
                rd_definition=rd_text,
                middle_budget=middle,
                mdz_middle_clip_wins=wins,
                selected_profiles=new["selections"],
                source_unchanged=new["source_unchanged"],
                binary_unchanged=new["binary_unchanged"],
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
                inputs={
                    k: dict(source=str(Path(v).resolve()), sha256=sha(v)) for k, v in inputs.items()
                },
                outputs=outputs,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            dict(
                output=str(out.resolve()),
                mdz_middle_bytes=mdz["complete_bytes"],
                mdz_middle_clip_wins=wins,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    import os, resource, signal

    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/trajectory-report-matplotlib")
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 1 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    signal.alarm(90)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--hpez", type=Path, required=True)
    p.add_argument("--mdz-author", type=Path)
    p.add_argument("--hrtc-author", type=Path)
    p.add_argument("--measured-source", type=Path)
    p.add_argument("--archive-validation", type=Path)
    p.add_argument("--output", type=Path, default=Path("outputs/trajectory-baseline-results"))
    build(p.parse_args())
