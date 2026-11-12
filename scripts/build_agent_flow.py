#!/usr/bin/env python3
"""Draw the implemented bounded encoder-selection and archive-publication flow.

Requires Matplotlib. No encoder trials, external data or network are used.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon


def build(output_dir: Path):
    """Write reusable PDF/SVG and a PNG preview to ``output_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "svg.fonttype": "none",
            "svg.hashsalt": "trajectory-agent-selection-flow-v1",
            "pdf.fonttype": 42,
        }
    )
    ink, teal, muted = "#163247", "#087f81", "#567080"
    orange, pale_orange = "#aa581b", "#fff3e7"
    pale_teal, border = "#eef7f6", "#b9d6d4"
    fig, ax = plt.subplots(figsize=(7.1, 8.3))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def label(x, y, content, size=9, color=ink, weight="normal", ha="center"):
        return ax.text(
            x,
            y,
            content,
            ha=ha,
            va="center",
            fontsize=size,
            color=color,
            fontweight=weight,
            linespacing=1.30,
            transform=ax.transAxes,
            zorder=3,
        )

    def box(x, y, w, h, heading, body, *, size=8.8, kind="main"):
        fill, edge = (pale_orange, "#e9c7a8") if kind == "failure" else (pale_teal, border)
        if kind == "plain":
            fill, edge = "#f4f7f9", "#d5e0e7"
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.003,rounding_size=0.010",
                facecolor=fill,
                edgecolor=edge,
                linewidth=0.8,
                transform=ax.transAxes,
                zorder=1,
            )
        )
        title_color = orange if kind == "failure" else (teal if kind == "main" else ink)
        label(x + w / 2, y + h * 0.77, heading, size=size, color=title_color, weight="bold")
        label(x + w / 2, y + h * 0.36, body, size=size, color=ink)

    def arrow(points, color=muted, width=0.95):
        for a, b in zip(points[:-2], points[1:-1]):
            ax.plot(
                [a[0], b[0]], [a[1], b[1]], color=color, lw=width, transform=ax.transAxes, zorder=0
            )
        ax.add_patch(
            FancyArrowPatch(
                points[-2],
                points[-1],
                arrowstyle="-|>",
                mutation_scale=8.5,
                linewidth=width,
                color=color,
                shrinkA=1.8,
                shrinkB=2.0,
                transform=ax.transAxes,
                zorder=0,
            )
        )

    def diamond(cx, cy, w, h, content):
        ax.add_patch(
            Polygon(
                [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)],
                closed=True,
                facecolor="white",
                edgecolor=teal,
                linewidth=1.0,
                transform=ax.transAxes,
                zorder=1,
            )
        )
        label(cx, cy, content, size=8.8, color=teal, weight="bold")

    label(0.5, 0.979, "How the agent chooses an encoder", 13.1, ink, "bold")
    label(
        0.5,
        0.948,
        "Finite profiles; geometry descriptors change trial order, not eligibility.",
        8.6,
        muted,
    )

    box(
        0.12,
        0.848,
        0.76,
        0.075,
        "VALIDATE DATA + SET LIMITS",
        "Shape, tolerance, visibility, coverage and output paths\nHard CPU/RAM/time limits; stream input hashes",
        size=9.0,
    )
    arrow([(0.5, 0.844), (0.5, 0.810)])
    box(
        0.12,
        0.733,
        0.76,
        0.073,
        "FREEZE FIXED PILOT TILES",
        "Same whole tracks, timestamps and visibility for every candidate",
        size=9.0,
    )
    arrow([(0.5, 0.729), (0.5, 0.693)])

    box(
        0.245,
        0.577,
        0.510,
        0.112,
        "MEASURE EVERY ALLOWED CANDIDATE",
        "Encode each tile → fresh decode → audit\nSource dtype, times, visibility and position tolerance\nCount complete packets; record timing and coverage",
        size=8.2,
    )
    box(
        0.015,
        0.595,
        0.190,
        0.074,
        "Candidate fails",
        "Record failure;\ntry next candidate",
        size=8.1,
        kind="failure",
    )
    arrow([(0.241, 0.632), (0.209, 0.632)], orange)
    arrow([(0.11, 0.673), (0.11, 0.710), (0.30, 0.710), (0.30, 0.693)], orange, 0.8)
    box(
        0.795,
        0.595,
        0.190,
        0.074,
        "Wall deadline",
        "Stop search;\nno winner selected",
        size=8.1,
        kind="failure",
    )
    arrow([(0.759, 0.632), (0.791, 0.632)], orange)
    arrow([(0.5, 0.573), (0.5, 0.535)])
    label(0.517, 0.554, "all trials complete", 7.7, muted, ha="left")

    box(
        0.245,
        0.436,
        0.510,
        0.095,
        "CHOOSE A PASSING POLICY",
        "Smallest sum of complete pilot packet bytes\nTies: earlier candidate; verify code hashes",
        size=8.4,
    )
    box(
        0.015,
        0.447,
        0.190,
        0.075,
        "No eligible winner",
        "Stop + preserve\nfailure evidence",
        size=8.1,
        kind="failure",
    )
    arrow([(0.241, 0.484), (0.209, 0.484)], orange)
    arrow([(0.5, 0.432), (0.5, 0.406)])
    diamond(0.5, 0.365, 0.210, 0.074, "select or\ncompress?")

    box(
        0.015,
        0.309,
        0.255,
        0.080,
        "SELECT",
        "Save decision + evidence\nPilot recommendation",
        size=8.6,
        kind="plain",
    )
    arrow([(0.391, 0.365), (0.320, 0.365), (0.320, 0.350), (0.274, 0.350)])
    label(0.342, 0.380, "select", 8.1, muted)

    label(
        0.143,
        0.259,
        "Policy versus packet codec\nAn Auto policy may choose\nits packet codec per batch.",
        8.0,
        muted,
    )
    arrow([(0.5, 0.324), (0.680, 0.324), (0.680, 0.301)])
    label(0.677, 0.343, "compress", 8.1, muted)
    box(
        0.390,
        0.210,
        0.580,
        0.087,
        "STREAM FULL-FIELD BATCHES",
        "Apply the selected method/options policy\nEncode → fresh decode → audit every final packet",
        size=8.4,
    )
    arrow([(0.680, 0.206), (0.680, 0.183)])
    diamond(0.680, 0.154, 0.200, 0.050, "All batches\npass?")

    box(
        0.015,
        0.125,
        0.255,
        0.077,
        "AUDIT / BUDGET FAILURE",
        "Stop; remove temporary archive\nKeep available failure evidence",
        size=7.7,
        kind="failure",
    )
    arrow([(0.576, 0.154), (0.400, 0.154), (0.400, 0.164), (0.274, 0.164)], orange)
    label(0.470, 0.170, "no", 8.1, orange)

    arrow([(0.680, 0.125), (0.680, 0.105)], teal)
    label(0.710, 0.115, "yes", 8.0, teal, ha="left")
    box(
        0.390,
        0.026,
        0.580,
        0.075,
        "PUBLISH VERIFIED ARCHIVE",
        "Recheck identities; fsync + atomic publication\nSave full-field bytes, coverage and audit summary",
        size=8.2,
    )

    paths = {}
    for suffix in ("pdf", "svg", "png"):
        path = output_dir / f"agent-selection-flow.{suffix}"
        metadata = (
            {"Date": None}
            if suffix == "svg"
            else ({"CreationDate": None, "ModDate": None} if suffix == "pdf" else {})
        )
        fig.savefig(path, dpi=180, facecolor="white", metadata=metadata)
        if suffix == "svg":
            path.write_text("\n".join(s.rstrip() for s in path.read_text().splitlines()) + "\n")
        paths[suffix] = path
    plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for path in build(args.output_dir).values():
        print(path)


if __name__ == "__main__":
    main()
