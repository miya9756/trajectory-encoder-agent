#!/usr/bin/env python3
"""Render the README teaser from frozen, audited GrowFields browser bundles.

Requires the ``reports`` extra and Node.js with DecompressionStream support.
No training, encoding, external data or network access is needed. For example:

    python scripts/build_readme_teaser.py --output-dir docs/assets

Both plant views use the packaged JavaScript decoder and the same projection.
The builder checks the complete decoded sample-time error against saved evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

# Keep numerical libraries on one thread, including when invoked outside the CLI.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NODE_DECODE = r"""
import {readFile} from 'node:fs/promises';
import assert from 'node:assert/strict';
const [directory]=process.argv.slice(1);
const decoder=await readFile(directory+'/codec.js','utf8');
const {decodeBrowser}=await import('data:text/javascript;base64,'+Buffer.from(decoder).toString('base64'));
async function load(name){
  const b=await readFile(directory+'/'+name);
  return decodeBrowser(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength));
}
const original=await load('reference.btrj'),decoded=await load('growth.btrj');
assert.deepEqual(decoded.shape,original.shape);
for(const key of ['valid','times','organIds','originalIds'])
  assert.deepEqual(decoded[key],original[key],key+' must be preserved');
const arrays=[original.positions,decoded.positions,decoded.valid,decoded.organIds,decoded.times];
for(const a of arrays) process.stdout.write(Buffer.from(a.buffer,a.byteOffset,a.byteLength));
"""


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(assets, report):
    shape = tuple(report["data_shape"])
    if len(shape) != 3 or shape[2] != 3 or np.prod(shape) > 1_000_000:
        raise ValueError("Teaser only supports a small audited 3D bake")
    for name in ("growth.btrj", "reference.btrj"):
        if fingerprint(assets / name) != report["output_sha256"][name]:
            raise ValueError(f"Saved evidence fingerprint differs: {name}")
    # Fixed-size saved demo, bounded decoder (32 MiB payload / 64 MiB positions),
    # 128 MiB JS heap and 45 s wall deadline. Never decode a user-supplied field.
    run = subprocess.run(
        ["node", "--max-old-space-size=128", "--input-type=module", "-e", NODE_DECODE, str(assets)],
        check=True,
        capture_output=True,
        timeout=45,
    )
    m, t, _ = shape
    count = int(np.prod(shape))
    expected = count * 8 + m * t + m * 4 + t * 8
    if len(run.stdout) != expected:
        raise ValueError("Unexpected decoded evidence byte count")
    offset = 0

    def take(dtype, size):
        nonlocal offset
        a = np.frombuffer(run.stdout, dtype=dtype, count=size, offset=offset)
        offset += a.nbytes
        return a

    original = take("<f4", count).reshape(shape)
    decoded = take("<f4", count).reshape(shape)
    valid = take("u1", m * t).reshape(m, t).astype(bool)
    organs, times = take("<i4", m), take("<f8", t)
    error = np.linalg.norm(decoded[valid].astype(float) - original[valid], axis=1)
    measured = {
        "max_error": float(error.max()),
        "rms_error": float(np.sqrt(np.mean(error**2))),
        "visible_samples": int(valid.sum()),
    }
    for key in ("max_error", "rms_error"):
        if not np.isclose(measured[key], report["metrics"][key], rtol=0, atol=1e-10):
            raise ValueError(f"Decoded {key} differs from saved audit")
    if measured["max_error"] > report["metrics"]["epsilon"]:
        raise ValueError("Decoded field exceeds the error budget")
    if measured["visible_samples"] != report["visible_positions"]:
        raise ValueError("Decoded visibility differs from saved audit")
    return original, decoded, valid, organs, times, measured


def build(root, output):
    assets = root / "trajectory_agent/web/growfields"
    report_path = assets / "report.json"
    report = json.loads(report_path.read_text())
    if report["status"] != "complete" or not report["metrics"]["audit_passed"]:
        raise ValueError("A complete, audited bake is required")
    original, decoded, valid, organs, times, audit = load_data(assets, report)
    metrics = report["metrics"]
    rows = {c["label"]: c for c in report["candidates"]}
    raw, compressed = metrics["raw_bytes"], metrics["browser_bytes"]
    ratio = raw / compressed
    delta_saving = 100 * (1 - compressed / rows["delta"]["browser_bytes"])
    browser_rows = [
        c for c in report["candidates"] if c["browser_bytes"] is not None and c["passed"]
    ]
    if compressed != min(c["browser_bytes"] for c in browser_rows):
        raise ValueError("Selected browser bundle is no longer the measured winner")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
            "svg.hashsalt": "trajectory-encoder-agent-readme-teaser-v1",
        }
    )
    bg, ink, muted = "#f4f7fa", "#152c41", "#53697a"
    teal, pale = "#087f81", "#e7f3f2"
    fig = plt.figure(figsize=(16, 9.6), facecolor=bg)

    def text(x, y, value, size=12, color=ink, weight="normal", **kw):
        return fig.text(
            x, y, value, fontsize=size, color=color, fontweight=weight, va="center", **kw
        )

    def box(x, y, w, h, color="white", edge="none", radius=0.012):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=color,
            edgecolor=edge,
            linewidth=0.8,
            transform=fig.transFigure,
            zorder=-1,
        )
        fig.patches.append(patch)

    text(0.035, 0.953, "TRAJECTORY ENCODER AGENT", 11, teal, "bold")
    text(0.965, 0.953, "MEASURED GROWFIELDS BAKE", 10, muted, ha="right")
    text(0.035, 0.900, "Dense motion. Small storage. Smooth playback.", 26, ink, "bold")
    text(
        0.035,
        0.855,
        "Choose an encoder by measured bytes, preserve identities, and audit the decoded positions.",
        12.5,
        muted,
    )

    for x in (0.035, 0.351, 0.667):
        box(x, 0.699, 0.298, 0.119)
    text(0.052, 0.776, f"{ratio:.2f}× smaller", 26, teal, "bold")
    text(0.052, 0.728, f"{raw / 1e6:.2f} MB dense → {compressed / 1e3:.0f} kB bundle", 11.5, muted)
    text(0.368, 0.776, f"≤ {metrics['epsilon']:g} max error", 26, ink, "bold")
    text(0.368, 0.728, f"RMS {audit['rms_error']:.3f} source units (~mm)", 11.5, muted)
    text(0.684, 0.776, "100% coverage", 26, ink, "bold")
    text(0.684, 0.728, "All tracks, visible samples and source times", 11.5, muted)

    box(0.035, 0.196, 0.490, 0.479)
    box(0.543, 0.196, 0.422, 0.479)
    text(0.052, 0.642, "Same plant, same camera", 14, ink, "bold")
    text(0.052, 0.610, "Day 8 · colour = organ · faint lines = selected trajectories", 10.2, muted)

    # Fixed orthographic camera; vertical is z with a slight view from above.
    angle = np.deg2rad(16)
    horiz = np.array([np.sin(angle), np.cos(angle), 0])
    depth = np.array([-np.cos(angle), np.sin(angle), 0])
    vertical = np.array([0.0, 0.0, 0.987]) - depth * 0.16

    def project(x):
        return np.stack((x @ horiz, x @ vertical), axis=-1)

    bounds = project(original[valid])
    low, high = bounds.min(axis=0), bounds.max(axis=0)
    center = (low + high) / 2
    span = (high - low) * 1.12
    colors = np.array(["#257c6e", "#d89430", "#2b93b8", "#b271b4", "#638c42", "#ce6657"])
    for data, x, title in ((original, 0.054, "Original bake"), (decoded, 0.292, "Decoded bundle")):
        ax = fig.add_axes([x, 0.272, 0.214, 0.298])
        ax.set_facecolor("white")
        for organ in np.unique(organs):
            ids = np.flatnonzero(organs == organ)
            # Only the trail display is subsampled, never the sample-time audit.
            for row in ids[np.linspace(0, len(ids) - 1, 5, dtype=int)]:
                trail = project(data[row])
                ax.plot(
                    trail[:, 0], trail[:, 1], color=colors[organ % 6], lw=0.6, alpha=0.14, zorder=1
                )
        ids = np.flatnonzero(valid[:, -1])
        points = data[ids, -1]
        order = np.argsort(points @ depth)
        points2 = project(points)[order]
        ax.scatter(
            points2[:, 0],
            points2[:, 1],
            s=2.0,
            c=colors[organs[ids][order] % 6],
            edgecolors="none",
            alpha=0.78,
            rasterized=True,
            zorder=2,
        )
        ax.set_xlim(center[0] - span[0] / 2, center[0] + span[0] / 2)
        ax.set_ylim(center[1] - span[1] / 2, center[1] + span[1] / 2)
        ax.set_aspect("equal")
        ax.axis("off")
        text(x + 0.107, 0.585, title, 11.5, ink, "bold", ha="center")
    text(
        0.280,
        0.235,
        "Stored splines → continuous playback, no extra frames",
        10.8,
        teal,
        ha="center",
    )

    text(0.561, 0.642, "Storage for the same field", 14, ink, "bold")
    text(0.561, 0.610, "Complete browser bundles · linear scale · kB = 1,000 B", 10.0, muted)
    labels = ["Dense records", "Lossless", "Dense delta", "Temporal sparse", "Grouped + motion"]
    sizes = [
        raw,
        rows["lossless"]["browser_bytes"],
        rows["delta"]["browser_bytes"],
        rows["temporal"]["browser_bytes"],
        compressed,
    ]
    ax = fig.add_axes([0.704, 0.320, 0.185, 0.258])
    y = np.arange(len(labels))
    ax.barh(
        y,
        np.array(sizes) / 1000,
        height=0.47,
        color=["#a8b7c2", "#8399a8", "#69889e", "#46a4ab", teal],
    )
    ax.set_xlim(0, raw / 1000 * 1.015)
    ax.set_ylim(4.6, -0.6)
    ax.set_xticks([0, 2000, 4000], ["0", "2,000", "4,000"])
    ax.tick_params(axis="x", labelsize=9, colors=muted, length=0, pad=5)
    ax.set_yticks([])
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#dce5eb")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e9eef2", lw=0.7)
    for i, (label, value) in enumerate(zip(labels, sizes)):
        yp = fig.transFigure.inverted().transform(ax.transData.transform((0, i)))[1]
        text(0.561, yp, label, 10.4, teal if i == 4 else ink, "bold" if i == 4 else "normal")
        text(
            0.948,
            yp,
            f"{value / 1000:,.1f}",
            10.4,
            teal if i == 4 else ink,
            "bold" if i == 4 else "normal",
            ha="right",
        )
    box(0.560, 0.219, 0.388, 0.058, pale, radius=0.008)
    text(
        0.754,
        0.248,
        f"{delta_saving:.1f}% fewer bytes than dense delta",
        12,
        teal,
        "bold",
        ha="center",
    )

    text(
        0.035,
        0.150,
        f"{original.shape[0]:,} particles × {original.shape[1]} times · {audit['visible_samples']:,} visible samples · IDs, visibility and organ labels retained",
        11.3,
        ink,
        "bold",
    )
    text(
        0.035,
        0.113,
        "One small, locally trained GrowFields model on released plant scans; compression error is relative to its bake.",
        10.6,
        muted,
    )
    text(
        0.035,
        0.081,
        "Bundles include headers, IDs, times, masks and labels; exclude HTML/JS and the optional reference. Dense bytes include hidden slots.",
        10.2,
        muted,
    )
    text(
        0.035,
        0.049,
        f"Position bound applies at original sample times. Selected by complete bundle size from {len(browser_rows)} browser-exportable candidates.",
        10.2,
        muted,
    )

    output.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        extra = {"metadata": {"Date": None}} if suffix == "svg" else {}
        fig.savefig(
            output / f"readme-teaser.{suffix}", dpi=160, facecolor=fig.get_facecolor(), **extra
        )
    plt.close(fig)
    # Matplotlib emits spaces at path-line ends; keep the checked-in SVG clean.
    svg = output / "readme-teaser.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    evidence = {
        "schema": 1,
        "generator_sha256": fingerprint(Path(__file__)),
        "source_report": "trajectory_agent/web/growfields/report.json",
        "report_sha256": fingerprint(report_path),
        "decoder_sha256": fingerprint(assets / "codec.js"),
        "browser_bundle_sha256": fingerprint(assets / "growth.btrj"),
        "reference_sha256": fingerprint(assets / "reference.btrj"),
        "decoded_audit": audit,
        "raw_dense_record_bytes": raw,
        "browser_bundle_bytes": compressed,
        "raw_to_browser_ratio": ratio,
        "delta_browser_bytes": rows["delta"]["browser_bytes"],
        "fewer_bytes_than_delta_percent": delta_saving,
        "browser_exportable_candidates": len(browser_rows),
        "plot_time": float(times[-1]),
        "scope": "One reduced locally trained GrowFields bake; no retraining or re-encoding.",
        "accounting": "Bundles include headers, identities, times, masks and organ labels; exclude app code/base64/reference. Dense raw records include invisible slots.",
        "error_scope": "Euclidean position error at all original visible sample times after float32 decoding; no intermediate-time guarantee.",
        "figures": {
            f"readme-teaser.{s}": fingerprint(output / f"readme-teaser.{s}") for s in ("png", "svg")
        },
    }
    (output / "readme-teaser.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs/assets")
    args = parser.parse_args()
    evidence = build(args.source_root.resolve(), args.output_dir.resolve())
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
