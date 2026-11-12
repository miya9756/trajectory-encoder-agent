#!/usr/bin/env python3
"""Report measured MDZ hybrid/portfolio storage and RD points; never encode data."""

from __future__ import annotations
import argparse, base64, hashlib, html, json, math, re, shutil, zipfile
from pathlib import Path, PurePosixPath


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    value = json.loads(Path(path).read_bytes())
    if value.get("status") != "complete":
        raise ValueError(f"Wait for completed evidence: {path}")
    return value


def passed(row):
    m = row.get("metrics", {})
    return (
        row.get("status") == "pass"
        and m.get("audit_passed") is True
        and m.get("full_coverage") is True
    )


def table(headers, rows):
    md = "| " + " | ".join(headers) + " |\n| " + " | ".join("---" for _ in headers) + " |\n"
    md += "".join("| " + " | ".join(map(str, r)) + " |\n" for r in rows)
    cell = (
        lambda r, tag: "<tr>"
        + "".join(f"<{tag}>{html.escape(str(c))}</{tag}>" for c in r)
        + "</tr>"
    )
    return md, "<div class='table'><table><thead>" + cell(
        headers, "th"
    ) + "</thead><tbody>" + "".join(cell(r, "td") for r in rows) + "</tbody></table></div>"


def verify_zip(path, expected):
    if Path(path).stat().st_size > 4 << 20:
        raise ValueError("Source ZIP exceeds 4 MiB")
    with zipfile.ZipFile(path) as z:
        members = z.infolist()
        names = [m.filename for m in members]
        if (
            len(names) != len(set(names))
            or set(names) != set(expected)
            or sum(m.file_size for m in members) > 16 << 20
        ):
            raise ValueError("Source ZIP entries/size differ from frozen source map")
        for m in members:
            p = PurePosixPath(m.filename)
            if (
                p.is_absolute()
                or ".." in p.parts
                or "\\" in m.filename
                or m.is_dir()
                or m.flag_bits & 1
            ):
                raise ValueError("Unsafe ZIP member")
            with z.open(m) as f:
                raw = f.read((16 << 20) + 1)
            if len(raw) != m.file_size or hashlib.sha256(raw).hexdigest() != expected[m.filename]:
                raise ValueError("Frozen source ZIP hash mismatch")


def build(args):
    native, reference, study = (load(p) for p in (args.native, args.reference, args.study))
    protocol = study["protocol"]
    if protocol["reference_study_sha256"] != sha(args.reference) or protocol[
        "reference_native_evaluation_sha256"
    ] != sha(args.native):
        raise ValueError("Reference evidence changed")
    if (
        not study["source_unchanged"]
        or not study["binary_unchanged"]
        or not study["evidence_unchanged"]
    ):
        raise ValueError("Hybrid study identity changed")
    samples = [s for s in protocol["samples"] if s["split"] == "evaluation"]
    ids = [s["id"] for s in samples]
    ratios = protocol["evaluation_epsilon_ratios"]
    middle = 0.0005
    if len(ids) != 6 or any(s["frames"] != 240 for s in samples):
        raise ValueError("Unexpected evaluation coverage")
    for r in study["rows"]:
        if r["split"] == "evaluation" and r["profile"] != study["selections"][r["method"]].get(
            "profile"
        ):
            raise ValueError("Evaluation profile differs from calibration selection")
    index = {(r["sample_id"], r["epsilon_ratio"], r["label"]): r for r in native["rows"]}
    native_rows = [
        dict(
            index[(r["sample_id"], r["epsilon_ratio"], r["selected_label"])],
            winner="native/" + r["selected_label"],
        )
        for r in native["selected"]
    ]
    sources = {
        "Native 10-policy": native_rows,
        "Direct authored MDZ": [
            dict(r, winner="direct-MDZ")
            for r in reference["rows"]
            if r["split"] == "evaluation" and r["method"] == "mdz"
        ],
        "Ordered MDZ": [
            dict(r, winner="ordering/" + r["profile"])
            for r in study["rows"]
            if r["split"] == "evaluation" and r["method"] == "ordering"
        ],
        "Model + MDZ": [
            dict(r, winner="model/" + r["profile"])
            for r in study["rows"]
            if r["split"] == "evaluation" and r["method"] == "model"
        ],
    }
    for name, families in [
        ("Native + MDZ", list(sources)[:2]),
        (
            "All four families",
            ["Native 10-policy", "Direct authored MDZ", "Model + MDZ", "Ordered MDZ"],
        ),
    ]:
        sources[name] = []
        for sample in ids:
            for ratio in ratios:
                eligible = [
                    r
                    for family in families
                    for r in sources[family]
                    if r["sample_id"] == sample and r["epsilon_ratio"] == ratio and passed(r)
                ]
                if eligible:
                    sources[name].append(min(eligible, key=lambda r: r["complete_bytes"]))
    aggregates = {}
    rd = {}
    aggregate_rows = []
    winners = []
    case_rows = []
    scales = {s["id"]: s["initial_bbox_diagonal"] for s in samples}
    for name, rows in sources.items():
        aggregates[name] = {}
        rd[name] = []
        for ratio in ratios:
            selected = [r for r in rows if r["epsilon_ratio"] == ratio and passed(r)]
            full = len(selected) == len(ids) and {r["sample_id"] for r in selected} == set(ids)
            total = sum(r["complete_bytes"] for r in selected) if full else None
            raw = sum(r["metrics"]["raw_geometry_bytes"] for r in selected) if full else None
            aggregates[name][str(ratio)] = dict(
                complete_bytes=total,
                passing=len(selected),
                expected=len(ids),
                raw_geometry_bytes=raw,
                raw_to_complete=raw / total if full else None,
            )
            aggregate_rows.append(
                [
                    f"{100*ratio:g}%",
                    name,
                    f"{total:,}" if full else "—",
                    f"{raw/total:.2f}×" if full else "—",
                    f"{len(selected)}/{len(ids)}",
                ]
            )
            if full:
                count = sum(r["metrics"]["visible_samples"] for r in selected)
                normalized = math.sqrt(
                    sum(
                        r["metrics"]["visible_samples"]
                        * (r["metrics"]["rms_error"] / scales[r["sample_id"]]) ** 2
                        for r in selected
                    )
                    / count
                )
                rd[name].append(
                    dict(
                        epsilon_ratio=ratio,
                        normalized_rms_percent=100 * normalized,
                        bits_per_vertex_frame=8 * total / count,
                        vertex_samples=count,
                    )
                )
    for sample in ids:
        for ratio in ratios:
            r = next(
                r
                for r in sources["All four families"]
                if r["sample_id"] == sample and r["epsilon_ratio"] == ratio
            )
            winners.append(
                dict(
                    sample_id=sample,
                    epsilon_ratio=ratio,
                    winner=r["winner"],
                    complete_bytes=r["complete_bytes"],
                    archive_sha256=r["archive_sha256"],
                    max_error=r["metrics"]["max_error"],
                    rms_error=r["metrics"]["rms_error"],
                )
            )
        for name, rows in sources.items():
            matches = [
                r
                for r in rows
                if r["sample_id"] == sample and r["epsilon_ratio"] == middle and passed(r)
            ]
            if not matches:
                case_rows.append([sample, name, "Unavailable", "—", "—", "—"])
                continue
            r = matches[0]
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
    cal = [r for r in study["rows"] if r["split"] == "calibration"]
    profile_rows = []
    cal_ids = {s["id"] for s in protocol["samples"] if s["split"] == "calibration"}
    for family, profiles in protocol["profiles"].items():
        for profile in profiles:
            rows = [r for r in cal if r["method"] == family and r["profile"] == profile]
            good = [r for r in rows if passed(r)]
            full = len(rows) == 3 and len(good) == 3 and {r["sample_id"] for r in good} == cal_ids
            choice = study["selections"].get(family, {})
            profile_rows.append(
                [
                    family,
                    profile,
                    f"{len(good)}/3",
                    f"{sum(r['complete_bytes'] for r in good):,}" if full else "—",
                    "selected"
                    if choice.get("status") == "selected" and choice.get("profile") == profile
                    else "eligible"
                    if full
                    else "ineligible",
                ]
            )
    cal_rows = [
        [
            r["sample_id"],
            r["method"],
            r["profile"],
            r["status"],
            f"{r['complete_bytes']:,}" if passed(r) else "—",
        ]
        for r in cal
    ]
    failures = [r for r in study["rows"] if not passed(r)]
    failure_rows = [
        [
            r["trial_id"],
            r["status"],
            r.get("error_type", "—"),
            r.get("error", "No passing full-coverage audit")[:180],
        ]
        for r in failures
    ]
    gains = {}
    for ratio in ratios:
        b = {name: aggregates[name][str(ratio)]["complete_bytes"] for name in sources}
        gains[str(ratio)] = dict(
            integration_saving_fraction=1 - b["Native + MDZ"] / b["Native 10-policy"],
            complementarity_saving_fraction=1 - b["All four families"] / b["Native + MDZ"],
            combined_vs_direct_mdz_saving_fraction=1
            - b["All four families"] / b["Direct authored MDZ"],
        )
    gain_rows = [
        [
            f"{100*q:g}%",
            f"{100*gains[str(q)]['integration_saving_fraction']:.2f}%",
            f"{100*gains[str(q)]['complementarity_saving_fraction']:.2f}%",
            f"{100*gains[str(q)]['combined_vs_direct_mdz_saving_fraction']:.2f}%",
        ]
        for q in ratios
    ]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    evidence = out / "evidence"
    evidence.mkdir(exist_ok=True)
    inputs = {
        "native-evaluation.json": args.native,
        "mdz-hrtc-reference.json": args.reference,
        "hybrid-study.json": args.study,
    }
    prior = json.loads(args.prior_study.read_bytes()) if args.prior_study else None
    if prior:
        if (
            prior["protocol"]["data_manifest_sha256"] != protocol["data_manifest_sha256"]
            or prior["protocol"]["profiles"] != protocol["profiles"]
        ):
            raise ValueError("Prior resource study uses different data/profile family")
        for name in (
            "trajectory_codec/author/reference_mdz.py",
            "trajectory_codec/author/reference_mdz_ordered.py",
            "trajectory_codec/author/reference_mdz_models.py",
        ):
            if prior["protocol"]["source_sha256"][name] != protocol["source_sha256"][name]:
                raise ValueError("Prior/current numerical adapter changed")
        if any(r["split"] == "evaluation" and r["method"] == "model" for r in prior["rows"]):
            raise ValueError("Prior study already evaluated fitted models")
        inputs["prior-study-v1.json"] = args.prior_study
    if args.prior_measured_source:
        if not prior:
            raise ValueError("Prior source ZIP requires prior study")
        verify_zip(args.prior_measured_source, prior["protocol"]["source_sha256"])
        inputs["prior-measured-source.zip"] = args.prior_measured_source
    if args.measured_source:
        verify_zip(args.measured_source, protocol["source_sha256"])
        inputs["measured-source.zip"] = args.measured_source
    if args.archive_validation:
        audit = json.loads(args.archive_validation.read_bytes())
        if (
            not args.measured_source
            or audit.get("status") != "pass"
            or audit.get("source_zip_sha256") != sha(args.measured_source)
            or audit.get("all_bytes_and_hashes_verified") is not True
            or audit.get("archives") != sum(passed(r) for r in study["rows"])
        ):
            raise ValueError("Archive validation differs from study/source ZIP")
        inputs["archive-validation.json"] = args.archive_validation
    smoke = json.loads(args.pipeline_smoke.read_bytes()) if args.pipeline_smoke else None
    if smoke:
        if (
            smoke.get("status") != "pass"
            or smoke.get("sample_id") not in cal_ids
            or smoke.get("fresh_dispatch_audit", {}).get("passed") is not True
            or not any(
                r.get("archive_sha256") == smoke.get("archive_sha256") for r in cal if passed(r)
            )
        ):
            raise ValueError("Pipeline integration check is not the audited calibration archive")
        inputs["pipeline-smoke.json"] = args.pipeline_smoke
    for name, path in inputs.items():
        if Path(path).resolve() != (evidence / name).resolve():
            shutil.copyfile(path, evidence / name)
    docs = Path(__file__).resolve().parents[1] / "docs/demos/cloth/mdz-hybrids"
    for name in ("attribution.md", "references.bib"):
        if (docs / name).resolve() != (out / name).resolve():
            shutil.copyfile(docs / name, out / name)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#63738a", "#167f74", "#d99a29", "#9452a4", "#244d83"]
    names = [
        "Native 10-policy",
        "Direct authored MDZ",
        "Ordered MDZ",
        "Model + MDZ",
        "All four families",
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for name, color, marker in zip(names, colors, ["o", "s", "^", "D", "*"]):
        points = rd[name]
        ax.plot(
            [p["normalized_rms_percent"] for p in points],
            [p["bits_per_vertex_frame"] for p in points],
            marker=marker,
            color=color,
            label=name,
            ls="--" if name == names[-1] else "-",
            ms=8 if marker == "*" else 5,
        )
    ax.set(
        xlabel="Sample-weighted RMS / initial diagonal (%)",
        ylabel="Complete bits per vertex per frame",
        title="Measured MDZ hybrid rate–distortion points",
    )
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=9)
    fig.text(
        0.5,
        0.015,
        "Three fixed bounds: ε/D = 0.01%, 0.05%, 0.1%; connecting lines guide the eye.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "rd-curve.png", dpi=170, bbox_inches="tight")
    fig.savefig(out / "rd-curve.svg", bbox_inches="tight")
    plt.close(fig)
    p = out / "rd-curve.svg"
    svg = re.sub(r">\s+<", "><", p.read_text())
    # Keep every coordinate/newline separator and leave visible text intact.
    svg = re.sub(
        r'(<path\b[^>]*?\bd=")([^"]*)(")',
        lambda m: m[1] + re.sub(r"[ \t]+(?=\r?\n)", "", m[2]) + m[3],
        svg,
    )
    p.write_text(svg)
    middle_labels = [r["winner"] for r in winners if r["epsilon_ratio"] == middle]
    middle_counts = {k: middle_labels.count(k) for k in dict.fromkeys(middle_labels)}
    winner_text = " and ".join(f"{k} for {v}/{len(ids)} clips" for k, v in middle_counts.items())
    g = gains[str(middle)]
    combined = aggregates["All four families"][str(middle)]
    native_middle = aggregates["Native 10-policy"][str(middle)]
    lead = f"At ε/D = 0.05%, the calibrated portfolio stores {combined['complete_bytes']:,} complete bytes ({combined['raw_to_complete']:.2f}× raw compression), {100*(1-combined['complete_bytes']/native_middle['complete_bytes']):.2f}% less than the native workflow. Adding direct MDZ to that native workflow saves {100*g['integration_saving_fraction']:.2f}% storage. Adding the two calibrated wrapper families beyond that portfolio saves {100*g['complementarity_saving_fraction']:.2f}% more. These measured gains separate MDZ integration from complementarity between our wrappers. At this budget the portfolio chooses {winner_text}."
    scope = "The same six already-seen cloth clips retain all 240 frames, every original float32 XYZ, vertex ID, float64 time and static triangle. ε is measured against the initial-frame bounding-box diagonal D. Complete archive bytes include all predictor models, seeds, permutations, MDZ streams/settings, clock, topology and headers. Native point policies use 128-track packets; mesh-graph and MDZ see whole fields. This remains an experimental bounded mesh pipeline, not a demonstrated million-trajectory deployment."
    portfolio = "Each portfolio takes the smallest passing complete archive per clip from its declared fixed families. Exact byte ties follow the reusable API priority: native witness, direct MDZ, fitted model, then ordering. Files already identify their decoder kind, so this selection adds no decoder side information and no new wrapper bytes. Portfolios recombine saved archives; candidate encoding time is not free, and these tables make no speedup claim. Compare native + direct MDZ with the expanded portfolio to isolate new complementarity; a gain from adding MDZ alone is not a new MDZ improvement."
    selection = "The two ordering profiles and four fitted-model profiles were fixed before calibration. One profile per family is chosen only by summed passing complete bytes on exactly three calibration clips, then frozen for all evaluation tolerances. All calibration rows and trial failures remain below; no evaluation-selected profiles or unseen-data generalization are claimed."
    distortion = "RD x = 100 × sqrt(Σᵢ nᵢ (RMSᵢ/Dᵢ)² / Σᵢ nᵢ); y = 8 × Σ complete bytes / Σ nᵢ, where nᵢ counts vertex-time samples. The three points per method reuse saved fixed-max-error trials, not a new RD optimization sweep or matched-RMS search. Connecting lines guide the eye. Errors are source-world units; normal p95 is per clip over jointly nondegenerate face-time samples. No unsampled-time, collision or normal-preservation guarantee is implied."
    observed_rss = [
        r["max_individual_process_rss_mib"]
        for r in study["rows"]
        if r.get("max_individual_process_rss_mib") is not None
    ]
    rss = f"{max(observed_rss):.1f} MiB" if observed_rss else "not reported"
    limits = protocol["limits"]
    cap_text = " + ".join(
        f"{limits[k]//(1<<20)} MiB {label}"
        for k, label in [
            ("parent_soft_address_space_bytes", "parent"),
            ("worker_soft_address_space_bytes", "worker"),
            ("author_child_address_space_bytes", "author child"),
        ]
    )
    resources = f"Observed {sum(passed(r) for r in study['rows'])}/{len(study['rows'])} passing trials in {study['elapsed_seconds']:.1f} seconds study wall time; maximum reported individual-process peak RSS {rss}, not summed concurrent RSS. Trials use one CPU, {limits['trial_cpu_upper_bound_seconds']}-second CPU and {limits['trial_wall_seconds']}-second wall caps, a {limits['study_wall_seconds']:,}-second study cap and {limits['study_disk_cap_bytes']//(1<<20)} MiB study disk cap. Concurrent address-space caps total {limits['concurrent_effective_address_space_bytes']/(1<<30):g} GiB: {cap_text}. Frozen source, binary and evidence checks passed."
    citation = f"MDZ: Kai Zhao, Sheng Di, Danny Perez, Xin Liang, Zizhong Chen, and Franck Cappello. MDZ: An Efficient Error-bounded Lossy Compressor for Molecular Dynamics. ICDE 2022, pp. 27–40. DOI: [10.1109/ICDE53745.2022.00007](https://doi.org/10.1109/ICDE53745.2022.00007). Our wrappers compose fitted predictors or a vertex permutation with the unchanged authored MDZ core and our transport; they are not original MDZ contributions or its official archive format. MT means Multilevel Time-Based compression. Source pin: [{protocol['author_commit']}](https://github.com/szcompressor/SZ3/tree/{protocol['author_commit']}/tools/mdz). See [attribution.md](attribution.md), [references.bib](references.bib), and [pipeline usage](../../../cookbook/report.md#recipes)."
    sections = [
        (
            "Where storage gains arise",
            [
                "ε / D",
                "Add direct MDZ to native",
                "Add wrappers beyond native + MDZ",
                "Combined vs direct MDZ",
            ],
            gain_rows,
        ),
        (
            "Three error budgets",
            ["ε / D", "Method / portfolio", "Complete bytes", "Raw / archive", "Passing clips"],
            aggregate_rows,
        ),
        (
            "Calibration profile selection",
            ["Family", "Profile", "Passes", "Three-clip complete bytes", "Eligibility"],
            profile_rows,
        ),
        (
            "Every calibration trial",
            ["Clip", "Family", "Profile", "Status", "Complete bytes"],
            cal_rows,
        ),
        (
            "Per clip at 0.05%",
            ["Clip", "Method → selected archive", "Complete bytes", "Max L2", "RMS", "Normal p95"],
            case_rows,
        ),
    ]
    prior_text = ""
    if prior:
        prior_fail = [r for r in prior["rows"] if not passed(r)]
        old = prior["protocol"]["limits"]
        prior_text = f"The preserved V1 study has status {prior['status']}: {sum(passed(r) for r in prior['rows'])}/{len(prior['rows'])} passing trials and {len(prior_fail)} failures. Its {old['worker_soft_address_space_bytes']//(1<<20)} MiB worker cap made the fitted-model family ineligible on calibration. V2 rebalances the same {limits['concurrent_effective_address_space_bytes']/(1<<30):g} GiB combined address-space ceiling to {cap_text}; the finite profiles and algorithms stay fixed, with calibration repeated before any fitted-model evaluation. The prior ordering results also reuse these already-seen six cases. V1 is retained as a resource failure record, not replaced with invented model results."
        sections.append(
            (
                "Prior resource-study failures",
                ["Trial", "Status", "Error type", "Reason"],
                [
                    [r["trial_id"], r["status"], r.get("error_type", "—"), r.get("error", "")[:180]]
                    for r in prior_fail
                ],
            )
        )
    if failures:
        sections.append(
            ("Trial failures", ["Trial", "Status", "Error type", "Reason"], failure_rows)
        )
    integration = (
        f"The reusable portfolio API also passed a fresh dispatch/source audit on one calibration clip ({smoke['sample_id']}, {smoke['complete_bytes']:,} bytes, selected {smoke['selected_label']}). This is an integration check only; it adds no evaluation or RD point. See the copied pipeline-smoke.json evidence and [usage.md](../../../cookbook/report.md#recipes)."
        if smoke
        else ""
    )
    markdown = (
        "# MDZ compositions: measured gains and complementarity\n\n"
        + lead
        + "\n\n![Measured rate–distortion points](rd-curve.png)\n\n"
    )
    body = (
        "<h1>MDZ compositions: measured gains and complementarity</h1><p>"
        + html.escape(lead)
        + "</p><img alt='Measured RD points' src='data:image/png;base64,"
        + base64.b64encode((out / "rd-curve.png").read_bytes()).decode()
        + "'>"
    )
    for title, text in [
        ("Prior resource study", prior_text),
        ("Reusable API integration", integration),
        ("Scope", scope),
        ("Portfolio interpretation", portfolio),
        ("Calibration", selection),
        ("Rate–distortion definition", distortion),
        ("Resource bounds", resources),
        ("MDZ attribution", citation),
    ]:
        if not text:
            continue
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
        markdown += "No V2 trial failures were recorded.\n\n"
        body += "<p>No V2 trial failures were recorded.</p>"
    markdown += " · ".join(f"[{name}](evidence/{name})" for name in inputs)
    for name in inputs:
        body += f"<p><a href='evidence/{name}'>{name}</a></p>"
    markdown += "\n\nRegenerate with scripts/build_mdz_hybrid_report.py --help; copied evidence paths are accepted directly.\n"
    (out / "README.md").write_text(markdown)
    (out / "report.html").write_text(
        "<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>MDZ hybrid results</title><style>body{font:16px/1.5 system-ui;color:#172a3a;max-width:1240px;margin:40px auto;padding:0 20px}img{max-width:100%}.table{overflow:auto}table{border-collapse:collapse;font-size:14px;width:100%}th,td{text-align:left;border-bottom:1px solid #d7dfe7;padding:7px 9px}th{background:#eef3f6}p{max-width:105ch}</style>"
        + body
        + "</html>"
    )
    (out / "summary.json").write_text(
        json.dumps(
            dict(
                schema=1,
                aggregates=aggregates,
                rd_points=rd,
                gains=gains,
                winners=winners,
                selections=study["selections"],
                failure_count=len(failures),
                middle_winner_counts=middle_counts,
                prior_study_status=prior.get("status") if prior else None,
                prior_failure_count=len(prior_fail) if prior else None,
                pipeline_smoke_scope=smoke.get("scope") if smoke else None,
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
    print(json.dumps(dict(output=str(out.resolve()), middle_gains=g), indent=2))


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
    for name in ("native", "reference", "study", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--pipeline-smoke", type=Path)
    p.add_argument("--prior-study", type=Path)
    p.add_argument("--prior-measured-source", type=Path)
    p.add_argument("--measured-source", type=Path)
    p.add_argument("--archive-validation", type=Path)
    build(p.parse_args())
