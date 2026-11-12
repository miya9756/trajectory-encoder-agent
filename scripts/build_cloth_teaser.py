#!/usr/bin/env python3
"""Render an audited cloth README teaser without encoding trajectories.

Install the reports extra first. Example (external decoder/data remain external):
  python scripts/build_cloth_teaser.py --root /path/to/trajectory-encoder-agent \
    --binary /path/to/mdz_transport --output-dir outputs/cloth-teaser --frame 180

An optional --cache-dir OUTSIDE either checkout retains one audited frame. Add
--render-cached to change --elev/--azim without decoding the full field again.
Only the PNG, SVG and provenance JSON are written to --output-dir.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time

CLIP = "garment_anim_all__sim_00022"
RATIO = 0.0005
PORTFOLIO = "Expanded five-family portfolio"
LOCK = "/tmp/trajectory-baseline-one-build.lock"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def limits(worker=False):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    resource.setrlimit(
        resource.RLIMIT_AS, (768 << 20, 768 << 20) if worker else (512 << 20, 2 << 30)
    )
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30) if worker else (60, 60))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
    signal.signal(
        signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("Teaser wall deadline"))
    )
    signal.alarm(40 if worker else 60)


def evidence(root, binary, frame):
    folder = root / "docs/demos/cloth/morton-lattice"
    names = dict(
        summary=folder / "summary.json",
        combined=folder / "evidence/combined-study.json",
        hybrids=folder / "evidence/hybrid-study-v2.json",
        reference=folder / "evidence/mdz-hrtc-reference.json",
        native=folder / "evidence/native-evaluation.json",
    )
    records = {k: json.loads(p.read_bytes()) for k, p in names.items()}
    summary, combined = records["summary"], records["combined"]
    if any(
        records[k].get("status") != "complete"
        for k in ("combined", "hybrids", "reference", "native")
    ):
        raise ValueError("Need the complete saved cloth studies")
    protocol = combined["protocol"]
    for key, name in (
        ("hybrid_study_sha256", "hybrids"),
        ("reference_study_sha256", "reference"),
        ("reference_native_evaluation_sha256", "native"),
    ):
        if protocol[key] != sha(names[name]):
            raise ValueError("Saved evidence identity differs")
    if not all(
        combined.get(k) is True
        for k in ("source_unchanged", "binary_unchanged", "evidence_unchanged")
    ):
        raise ValueError("Measured source/binary checks must pass")
    binary = Path(binary or protocol["binary"]).resolve(strict=True)
    if sha(binary) != protocol["binary_sha256"]:
        raise ValueError("Decoder binary SHA differs from the measured encoder")
    samples = {s["id"]: s for s in protocol["samples"] if s["split"] == "evaluation"}
    selected = [r for r in summary["winners"] if r["epsilon_ratio"] == RATIO]
    if len(selected) != 6 or {r["sample_id"] for r in selected} != set(samples):
        raise ValueError("Expected exactly six middle-budget winners")
    all_rows = [
        r for key in ("combined", "hybrids", "reference", "native") for r in records[key]["rows"]
    ]
    rows = []
    for winner in selected:
        matches = [
            r
            for r in all_rows
            if r.get("archive_sha256") == winner["archive_sha256"]
            and r.get("sample_id") == winner["sample_id"]
            and r.get("epsilon_ratio") == RATIO
        ]
        if not matches:
            raise ValueError("Portfolio witness missing from saved study")
        row = matches[0]
        m, s = row["metrics"], samples[row["sample_id"]]
        path = Path(row["archive_path"])
        if (
            row["status"] != "pass"
            or m.get("audit_passed") is not True
            or m.get("full_coverage") is not True
            or row["complete_bytes"] != winner["complete_bytes"]
            or m["max_error"] > row["epsilon"]
            or m["source_shape"] != s["shape"]
            or s["frames"] != 240
            or not 0 < path.stat().st_size == row["complete_bytes"] <= 42 << 20
            or sha(path) != row["archive_sha256"]
        ):
            raise ValueError("Saved complete archive bytes, SHA or source audit differs")
        rows.append(
            dict(
                sample_id=s["id"],
                winner=winner["winner"],
                complete_bytes=row["complete_bytes"],
                raw_geometry_bytes=s["raw_geometry_bytes"],
                archive_path=str(path),
                archive_sha256=sha(path),
                epsilon=row["epsilon"],
                saved_max_error=m["max_error"],
                saved_rms_error=m["rms_error"],
            )
        )
    totals = summary["aggregates"][PORTFOLIO][str(RATIO)]
    raw, size = sum(r["raw_geometry_bytes"] for r in rows), sum(r["complete_bytes"] for r in rows)
    if (raw, size) != (63673848, 3377687) or (raw, size) != (
        totals["raw_geometry_bytes"],
        totals["complete_bytes"],
    ):
        raise ValueError("Six-clip storage changed; review the teaser before updating it")
    sample = samples[CLIP]
    row = next(r for r in rows if r["sample_id"] == CLIP)
    if row["winner"] != "combined/morton-lattice" or row["complete_bytes"] != 425187:
        raise ValueError("Pictured clip is no longer the expected audited combined witness")
    if type(frame) is not int or not 0 <= frame < sample["frames"]:
        raise ValueError("Pictured frame is outside the source clip")
    return dict(
        root=str(root),
        binary=str(binary),
        binary_sha256=sha(binary),
        author_commit=protocol["author_commit"],
        source_reports={k: dict(path=str(p), sha256=sha(p)) for k, p in names.items()},
        sample=sample,
        winner=row,
        frame_index=frame,
        storage_rows=rows,
        aggregate=dict(
            clips=6,
            frames_per_clip=240,
            raw_geometry_bytes=raw,
            complete_bytes=size,
            raw_to_complete_ratio=raw / size,
            epsilon_ratio=RATIO,
            scope="XYZ + exact float64 times + one static triangle array, all complete archive headers/models/permutations/seeds",
        ),
    )


def worker(request_path):
    limits(True)
    q = json.loads(Path(request_path).read_bytes())
    os.environ["NUMBA_CACHE_DIR"] = str(Path(q["cache"]) / "numba-cache")
    sys.path.insert(0, q["root"])
    import numpy as np
    from trajectory_codec.author import reference_mdz_pipeline as mdz_pipeline
    from trajectory_codec import api
    from trajectory_codec.mesh import mesh_metrics

    sample, selected = q["sample"], q["winner"]
    started = time.monotonic()
    checks = {}
    for key, name in (
        ("positions_path", "X.npy"),
        ("times_path", "times.npy"),
        ("triangles_path", "triangles.npy"),
    ):
        p, expected = Path(sample[key]), sample["prepared_files"][name]
        if p.stat().st_size != expected["bytes"] or sha(p) != expected["sha256"]:
            raise ValueError("Prepared source SHA/bytes differ")
        checks[name] = dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p))
    if (
        sha(q["binary"]) != q["binary_sha256"]
        or sha(selected["archive_path"]) != selected["archive_sha256"]
    ):
        raise ValueError("Decoder/archive changed before fresh decode")
    source = np.load(sample["positions_path"], mmap_mode="r", allow_pickle=False)
    clock = np.load(sample["times_path"], allow_pickle=False)
    faces = np.load(sample["triangles_path"], allow_pickle=False)
    if (
        source.dtype != np.float32
        or list(source.shape) != sample["shape"]
        or source.shape[1] != 240
    ):
        raise ValueError("Expected all original float32 vertices and 240 frames")
    decoded = mdz_pipeline.decode_archive(
        Path(selected["archive_path"]).read_bytes(),
        binary=q["binary"],
        max_work_bytes=256 << 20,
        wall_seconds=30,
    )
    if (
        decoded.positions.shape != source.shape
        or decoded.positions.dtype != source.dtype
        or not np.array_equal(decoded.times, clock)
        or not np.array_equal(decoded.triangles, faces)
    ):
        raise ValueError("Fresh decoder changed source shape/dtype/clock/faces")
    audit = api.audit(
        source, decoded.positions, np.ones(source.shape[:2], bool), selected["epsilon"]
    )
    if not audit["passed"]:
        raise ValueError("Fresh full-field source-float32 XYZ audit failed")
    for key, value in (
        ("max_error", selected["saved_max_error"]),
        ("rms_error", selected["saved_rms_error"]),
    ):
        if not math.isclose(audit[key], value, rel_tol=1e-10, abs_tol=1e-13):
            raise ValueError("Fresh XYZ audit differs from saved passing witness")
    normals = mesh_metrics.compare_mesh(
        source, decoded.positions, faces, times=clock, max_work_bytes=256 << 20
    )
    if normals["max_error"] > selected["epsilon"]:
        raise ValueError("Independent fresh mesh audit failed")
    i, cache = q["frame_index"], Path(q["cache"])
    # This small pictured frame is external scratch, never a repository asset.
    np.savez(
        cache / "frame.npz",
        original=np.asarray(source[:, i], dtype="<f4"),
        decoded=np.asarray(decoded.positions[:, i], dtype="<f4"),
        faces=np.asarray(faces, dtype="<u4"),
    )
    module_paths = [
        "trajectory_codec/author/reference_mdz_pipeline.py",
        "trajectory_codec/author/reference_mdz_ordered_models.py",
        "trajectory_codec/author/reference_mdz_models.py",
        "trajectory_codec/author/reference_mdz.py",
        "benchmarks/hpez_reference.py",
        "trajectory_codec/api.py",
    ]
    result = dict(
        status="pass",
        sample_id=CLIP,
        source_shape=list(source.shape),
        source_dtype=source.dtype.str,
        vertices=source.shape[0],
        frames=source.shape[1],
        faces=len(faces),
        frame_index_zero_based=i,
        frame_number_one_based=i + 1,
        time=float(clock[i]),
        prepared_sources=checks,
        archive_sha256=selected["archive_sha256"],
        archive_bytes=selected["complete_bytes"],
        binary_sha256=q["binary_sha256"],
        full_float32_xyz_audit=audit,
        exact_timestamps=True,
        exact_triangle_connectivity=True,
        original_vertex_ids=True,
        normal_metrics={k: v for k, v in normals.items() if k.startswith("normal_")},
        source_modules_sha256={p: sha(Path(q["root"]) / p) for p in module_paths},
        frame_bundle_sha256=sha(cache / "frame.npz"),
        worker_wall_seconds=time.monotonic() - started,
        worker_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    if sha(q["binary"]) != q["binary_sha256"]:
        raise ValueError("Decoder binary changed during the audit")
    write_json(cache / "audit.json", result)


def plot(q, audit, cache, output, elev, azim, cached):
    # The decoder worker has exited before any plotting runtime is imported.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgb
    from matplotlib.patches import FancyBboxPatch
    import numpy as np

    if (
        audit["status"] != "pass"
        or sha(cache / "frame.npz") != audit["frame_bundle_sha256"]
        or audit["frame_index_zero_based"] != q["frame_index"]
        or audit["archive_sha256"] != q["winner"]["archive_sha256"]
        or audit["binary_sha256"] != q["binary_sha256"]
    ):
        raise ValueError("Audited pictured frame changed")
    for item in audit["prepared_sources"].values():
        if (
            Path(item["path"]).stat().st_size != item["bytes"]
            or sha(item["path"]) != item["sha256"]
        ):
            raise ValueError("Audited source fingerprint changed before rendering")
    if any(
        sha(Path(q["root"]) / name) != digest
        for name, digest in audit["source_modules_sha256"].items()
    ):
        raise ValueError("Audited decoder source changed before rendering")
    with np.load(cache / "frame.npz", allow_pickle=False) as f:
        original, decoded, faces = f["original"], f["decoded"], f["faces"]
    if (
        original.shape != (audit["vertices"], 3)
        or decoded.shape != original.shape
        or faces.shape != (audit["faces"], 3)
    ):
        raise ValueError("Pictured frame shape differs from full audit")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "svg.fonttype": "none",
            "svg.hashsalt": "trajectory-cloth-teaser-v1",
            "axes.unicode_minus": False,
        }
    )
    ink, muted, teal, pale = "#152c41", "#53697a", "#087f81", "#e7f3f2"
    fig = plt.figure(figsize=(16, 7.5), facecolor="white")

    def text(x, y, value, size=11, color=ink, weight="normal", **kw):
        return fig.text(
            x, y, value, va="center", fontsize=size, color=color, fontweight=weight, **kw
        )

    def box(x, y, w, h, color):
        fig.patches.append(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=.012",
                transform=fig.transFigure,
                fc=color,
                ec="none",
                zorder=-1,
            )
        )

    text(0.03, 0.956, "TRAJECTORY ENCODER AGENT", 11, teal, "bold")
    text(0.97, 0.956, "MEASURED CLOTH EXAMPLE", 10, muted, ha="right")
    text(0.03, 0.892, "Dense cloth trajectories, compact storage", 26, ink, "bold")
    text(
        0.03,
        0.839,
        "Source and decoded geometry share one camera. Storage totals cover six already-seen evaluation clips.",
        12,
        muted,
    )
    box(0.025, 0.201, 0.592, 0.578, "#f4f7fa")
    box(0.638, 0.201, 0.337, 0.578, "#f4f7fa")
    text(0.173, 0.744, "Source", 14, ink, "bold", ha="center")
    text(0.47, 0.744, "Decoded archive", 14, ink, "bold", ha="center")
    text(0.173, 0.708, "Garment 22", 10.5, muted, ha="center")
    text(0.47, 0.708, "Full 240-frame audit passed", 10.5, teal, ha="center")
    # Fixed orthographic camera; remap world Y to vertical for display only.
    e, a = np.deg2rad([elev, azim])
    view = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    up = np.cross(view, right)
    source3d, restored3d = original[:, [0, 2, 1]].astype(float), decoded[:, [0, 2, 1]].astype(float)
    project = lambda p: np.column_stack((p @ right, p @ up))
    bounds = np.vstack((project(source3d), project(restored3d)))
    low, high = bounds.min(axis=0), bounds.max(axis=0)
    center, span = (low + high) / 2, max(float((high - low).max()), 1e-6) * 1.12
    light = np.array([-0.3, -0.5, 1.0])
    light /= np.linalg.norm(light)
    for points, x in ((source3d, 0.043), (restored3d, 0.34)):
        ax = fig.add_axes([x, 0.275, 0.258, 0.400])
        ax.set_facecolor("#f4f7fa")
        triangles = points[faces]
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        length = np.linalg.norm(normal, axis=1)
        np.divide(normal, length[:, None], out=normal, where=length[:, None] > 0)
        shade = 0.55 + 0.45 * np.abs(normal @ light)
        colors = 1 - (1 - np.array(to_rgb(teal)))[None, :] * shade[:, None]
        order = np.argsort(triangles.mean(axis=1) @ view, kind="stable")
        artist = PolyCollection(
            project(points)[faces][order],
            facecolors=colors[order],
            edgecolors="none",
            antialiaseds=False,
            rasterized=True,
        )
        ax.add_collection(artist)
        ax.set(
            xlim=(center[0] - span / 2, center[0] + span / 2),
            ylim=(center[1] - span / 2, center[1] + span / 2),
        )
        ax.set_aspect("equal")
        ax.axis("off")
    text(
        0.321,
        0.235,
        f"Pictured: frame {audit['frame_number_one_based']}/240 (t = {audit['time']:.2f} s) · {audit['vertices']:,} vertices · {audit['faces']:,} faces",
        10,
        muted,
        ha="center",
    )
    text(0.658, 0.744, "Six-clip complete geometry", 14, ink, "bold")
    text(0.658, 0.708, "XYZ + exact times + static triangles", 10, muted)
    rows = q["storage_rows"]
    labels = [
        r["sample_id"]
        .replace("garment_anim_all__sim_000", "Garment ")
        .replace("grasp_all_case1__sim_00", "Grasp ")
        .replace("collision_all_static_1k__sim_00", "Collision ")
        for r in rows
    ]
    ax = fig.add_axes([0.77, 0.326, 0.147, 0.327])
    y = np.arange(6)
    raw = np.array([r["raw_geometry_bytes"] for r in rows]) / 1e6
    sizes = np.array([r["complete_bytes"] for r in rows]) / 1e6
    ax.barh(y, raw, height=0.45, color="#c4cfd7")
    ax.barh(y, sizes, height=0.45, color=teal)
    maximum = math.ceil(float(raw.max()) / 5) * 5
    ax.set(xlim=(0, maximum), ylim=(5.65, -0.65), xticks=np.arange(0, maximum + 0.1, 5))
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=9, colors=muted, length=0, pad=5)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#d6dfe5")
    ax.grid(axis="x", color="white", lw=0.8)
    ax.set_axisbelow(True)
    text(0.959, 0.674, "Encoded MB", 9, muted, ha="right")
    for i, label in enumerate(labels):
        yp = fig.transFigure.inverted().transform(ax.transData.transform((0, i)))[1]
        text(0.658, yp, label, 10, ink)
        text(0.959, yp, f"{sizes[i]:.3f}", 10, teal, "bold", ha="right")
    text(0.843, 0.277, "Raw (gray) / selected archive (teal) · MB", 9.4, muted, ha="center")
    box(0.025, 0.060, 0.95, 0.110, pale)
    total = q["aggregate"]
    text(0.05, 0.126, f"{total['raw_to_complete_ratio']:.2f}×", 29, teal, "bold")
    text(0.05, 0.086, "complete-geometry compression", 10, muted)
    text(
        0.315,
        0.126,
        f"{total['raw_geometry_bytes']/1e6:.2f} MB → {total['complete_bytes']/1e6:.3f} MB",
        19,
        ink,
        "bold",
    )
    text(
        0.315,
        0.086,
        "Aggregate over six clips · all models, permutations and headers counted",
        10,
        muted,
    )
    text(0.946, 0.126, "ε / D = 0.05%", 19, ink, "bold", ha="right")
    text(0.946, 0.086, "All 240 frames; full coverage", 10, muted, ha="right")
    text(
        0.03,
        0.024,
        "MDZ author core: Zhao et al., ICDE 2022 · Sample-time position bounds; no intermediate-time or collision guarantee.",
        9,
        muted,
    )
    output.mkdir(parents=True, exist_ok=True)
    png, svg = output / "cloth-teaser.png", output / "cloth-teaser.svg"
    fig.savefig(png, dpi=180, facecolor="white", metadata={"Software": "Trajectory Encoder Agent"})
    fig.savefig(svg, dpi=180, facecolor="white", metadata={"Date": None})
    plt.close(fig)
    import re

    s = re.sub(r">\s+<", "><", svg.read_text())
    s = re.sub(
        r'(<path\b[^>]*?\bd=")([^"]*)(")',
        lambda m: m[1] + re.sub(r"[ \t]+(?=\r?\n)", "", m[2]) + m[3],
        s,
    )
    svg.write_text(s)
    write_json(
        output / "cloth-teaser.json",
        dict(
            schema=1,
            generator_sha256=sha(__file__),
            source_reports=q["source_reports"],
            author_commit=q["author_commit"],
            pictured_clip_audit=dict(
                audit,
                epsilon=q["winner"]["epsilon"],
                epsilon_ratio=RATIO,
                initial_frame_bbox_diagonal=q["sample"]["initial_bbox_diagonal"],
            ),
            six_clip_storage=q["aggregate"],
            six_saved_archives_byte_and_sha_verified=q["storage_rows"],
            cached_render=cached,
            camera=dict(
                projection="orthographic",
                elevation_degrees=elev,
                azimuth_degrees=azim,
                display_axes="world X,Z,Y; identical camera, scale, topology and lighting algorithm for source/decoded",
            ),
            coverage="One pictured clip freshly decoded and audited over every original float32 XYZ sample; six-clip bars reuse saved full-coverage passing results with newly verified archive bytes/SHA",
            credit=dict(
                authors=[
                    "Kai Zhao",
                    "Sheng Di",
                    "Danny Perez",
                    "Xin Liang",
                    "Zizhong Chen",
                    "Franck Cappello",
                ],
                paper="MDZ: An Efficient Error-bounded Lossy Compressor for Molecular Dynamics",
                year=2022,
                doi="10.1109/ICDE53745.2022.00007",
                implementation="Unchanged author MDZ core with our self-contained transport and finite predictor/permutation portfolio",
            ),
            limits=dict(
                one_cpu=True,
                controller_soft_as_bytes=512 << 20,
                worker_hard_as_bytes=768 << 20,
                author_child_as_bytes=768 << 20,
                concurrent_effective_as_bytes=2 << 30,
                controller_cpu_seconds=60,
                worker_cpu_seconds=30,
                whole_job_wall_seconds=60,
                numerical_work_bytes=256 << 20,
                shared_lock=LOCK,
            ),
            no_source_3d_arrays_saved_in_assets=True,
            figures={png.name: sha(png), svg.name: sha(svg)},
        ),
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cloth-teaser"))
    parser.add_argument("--frame", type=int, default=180, help="Zero-based source frame index")
    parser.add_argument("--elev", type=float, default=20.0)
    parser.add_argument("--azim", type=float, default=-65.0)
    parser.add_argument(
        "--cache-dir", type=Path, help="Optional external cache; never place it in either checkout"
    )
    parser.add_argument("--render-cached", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if args.root is None:
        parser.error("--root must identify the checkout containing the saved measured report")
    limits()
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/trajectory-cloth-teaser-mpl")
    root, output = args.root.resolve(strict=True), args.output_dir.resolve()
    started = time.monotonic()
    with open(LOCK, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        q = evidence(root, args.binary, args.frame)
        with tempfile.TemporaryDirectory(prefix="cloth-teaser-", dir="/tmp") as temp:
            cache = args.cache_dir.resolve() if args.cache_dir else Path(temp)
            if any(
                cache.is_relative_to(p) for p in (root, Path(__file__).resolve().parents[1], output)
            ):
                raise ValueError(
                    "Frame cache must remain outside the checkouts and generated assets"
                )
            cache.mkdir(parents=True, exist_ok=True)
            request = dict(q, cache=str(cache))
            request_path = cache / "request.json"
            if args.render_cached:
                if not args.cache_dir or json.loads(request_path.read_bytes()) != request:
                    raise ValueError(
                        "Cached frame request differs; a new bounded audit is required"
                    )
            else:
                if any(cache.iterdir()):
                    raise ValueError("Use a fresh external cache directory or --render-cached")
                write_json(request_path, request)
                with (cache / "worker.log").open("wb") as log:
                    process = subprocess.Popen(
                        [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "--worker",
                            str(request_path),
                        ],
                        cwd=root,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    try:
                        process.wait(timeout=max(1, 60 - (time.monotonic() - started)))
                    finally:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
                if process.returncode:
                    raise RuntimeError(
                        "Fresh decoder/audit worker failed: "
                        + (cache / "worker.log").read_text()[-3000:]
                    )
            audit = json.loads((cache / "audit.json").read_bytes())
            plot(q, audit, cache, output, args.elev, args.azim, args.render_cached)
    print(
        json.dumps(
            dict(
                output=str(output),
                pictured_clip=CLIP,
                source_frames=audit["frames"],
                fresh_full_xyz_audit=audit["full_float32_xyz_audit"],
                aggregate=q["aggregate"],
                wall_seconds=time.monotonic() - started,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
