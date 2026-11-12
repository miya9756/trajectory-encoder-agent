#!/usr/bin/env python3
"""Render the two mesh-method schematics as PNG/SVG, without running a codec.

Requires the reports extra. The examples are explanatory and do not show a
measured fit, error or compression ratio. No PDF is authored by this builder.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
INK, MUTED, TEAL, ORANGE, RED = "#173349", "#5d7180", "#087f81", "#d9902f", "#bc5c69"
BLUE, LINE, PALE = "#3485b8", "#dfe8ed", "#eaf4f3"


def build(output_dir: Path):
    """Write ``mesh-methods.png`` and ``mesh-methods.svg`` to the supplied path."""
    from trajectory_codec.mesh.mesh_graph import tree

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "svg.fonttype": "none",
            "svg.hashsalt": "mesh-methods-v1",
        }
    )
    fig = plt.figure(figsize=(14.8, 6.8), facecolor="#f4f7fa")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def text(x, y, label, size=11, color=INK, weight="normal", ha="left", va="center"):
        ax.text(
            x,
            y,
            label,
            fontsize=size,
            color=color,
            fontweight=weight,
            ha=ha,
            va=va,
            linespacing=1.30,
            transform=ax.transAxes,
        )

    def box(x, y, w, h, color="white", edge="none"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=.012",
                facecolor=color,
                edgecolor=edge,
                linewidth=0.8,
                transform=ax.transAxes,
            )
        )

    def arrow(start, stop, color=TEAL, **kwargs):
        ax.add_patch(
            FancyArrowPatch(
                start,
                stop,
                arrowstyle="-|>",
                color=color,
                mutation_scale=12,
                linewidth=1.4,
                transform=ax.transAxes,
                **kwargs,
            )
        )

    text(0.030, 0.946, "Two additional choices for a fixed-topology mesh", 21, weight="bold")
    text(
        0.030,
        0.895,
        "Share coarse control motion, or predict integer coordinates along the mesh's actual edges.",
        12.5,
        MUTED,
    )
    for x, w in ((0.025, 0.315), (0.355, 0.315), (0.685, 0.290)):
        box(x, 0.115, w, 0.715)
    text(0.043, 0.788, "A   Shared control motion", 14, weight="bold")
    text(0.373, 0.788, "B   Topology-aware integers", 14, weight="bold")
    text(0.703, 0.788, "C   Position guarantee", 14, weight="bold")

    # A planar XYZ tile has only two active axes, hence four virtual controls.
    p = fig.add_axes([0.065, 0.438, 0.235, 0.282])
    p.set(xlim=(-0.18, 1.25), ylim=(-0.18, 1.28))
    p.set_aspect("equal")
    p.axis("off")
    grid = np.linspace(0, 1, 6)
    for v in grid:
        p.plot(grid, np.full(6, v), color=LINE, lw=0.9, zorder=0)
        p.plot(np.full(6, v), grid, color=LINE, lw=0.9, zorder=0)
    xx, zz = np.meshgrid(grid, grid)
    p.scatter(xx, zz, s=15, color=BLUE, zorder=2)
    corners = [(0, 0), (1, 0), (0, 1), (1, 1)]
    displacements = [(-0.07, 0.08), (0.12, 0.10), (-0.07, 0.14), (0.17, 0.19)]
    labels = [r"$C_{00}$", r"$C_{10}$", r"$C_{01}$", r"$C_{11}$"]
    for (x, z), (dx, dz), label in zip(corners, displacements, labels):
        p.scatter(x, z, s=95, facecolor="white", edgecolor=ORANGE, lw=2, zorder=4)
        p.add_patch(
            FancyArrowPatch(
                (x, z),
                (x + dx, z + dz),
                arrowstyle="-|>",
                mutation_scale=11,
                color=TEAL,
                lw=1.5,
                zorder=3,
            )
        )
        p.text(
            x + (-0.06 if x == 0 else 0.04),
            z + (-0.12 if z == 0 else 0.21),
            label,
            fontsize=11,
            color=ORANGE,
            ha="right" if x == 0 else "left",
        )
    p.text(
        0.50,
        0.48,
        r"$W_{ic}$",
        fontsize=15,
        color=INK,
        ha="center",
        va="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.2),
    )
    text(0.183, 0.418, "Planar tile: 4 virtual controls", 10.5, MUTED, ha="center")
    text(0.043, 0.358, r"$P_i(t)=s_i+\sum_c W_{ic}[\widehat C_c(t)-\widehat C_c(\tau_i)]$", 12)
    text(0.043, 0.305, "Decode the saved model first.", 11, TEAL, weight="bold")
    text(0.043, 0.260, r"$R=X-P,\qquad\widehat X=\mathrm{cast}_{\rm source}(P+\widehat R)$", 12)
    text(
        0.043,
        0.196,
        "Weights come from decoded seeds;\ncontrol curves and corrections are stored.",
        10.5,
        MUTED,
    )

    # B uses the exact BFS routine on a small triangulated grid.
    p = fig.add_axes([0.414, 0.446, 0.20, 0.268])
    p.set(xlim=(-0.15, 1.15), ylim=(-0.15, 1.15))
    p.set_aspect("equal")
    p.axis("off")
    n = 5
    xx, zz = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    vertices = np.c_[xx.ravel(), zz.ravel()]
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            faces.extend([(a, a + 1, a + n), (a + 1, a + n + 1, a + n)])
    faces = np.asarray(faces, np.int32)
    for triangle in faces:
        p.add_patch(
            Polygon(vertices[triangle], closed=True, facecolor="none", edgecolor=LINE, lw=0.8)
        )
    parents, order = tree(faces, len(vertices))
    for i, parent in enumerate(parents):
        if parent >= 0:
            p.plot(*vertices[[parent, i]].T, color=TEAL, lw=1.7, zorder=2)
    p.scatter(*vertices.T, s=18, color=TEAL, zorder=3)
    p.scatter(*vertices[0], s=65, color=ORANGE, zorder=4)
    for i in (0, 1, 5, 6, 12, 24):
        p.text(vertices[i, 0] + 0.04, vertices[i, 1] - 0.055, str(i), fontsize=9.5, color=INK)
    text(0.513, 0.418, "Stable BFS forest over triangle edges", 10.5, MUTED, ha="center")
    text(0.373, 0.358, r"$Q_i=\mathrm{round}((X_i-o)/q)$", 12)
    text(0.373, 0.310, r"$G_i=Q_i-Q_{\mathrm{parent}(i)}$", 12)
    for x, w, label in [
        (0.373, 0.090, "Spatial\nintegers"),
        (0.476, 0.084, "Time\nΔ / Δ²"),
        (0.575, 0.077, "Zstd"),
    ]:
        box(x, 0.205, w, 0.075, PALE)
        text(x + w / 2, 0.242, label, 10.3, TEAL, weight="bold", ha="center")
    arrow((0.465, 0.242), (0.474, 0.242))
    arrow((0.562, 0.242), (0.573, 0.242))
    text(0.373, 0.158, "Differences are reversible; quantization is audited.", 9.6, MUTED)

    # C shows the same barycentric point in triangles with perturbed vertices.
    p = fig.add_axes([0.727, 0.495, 0.21, 0.205])
    p.set(xlim=(-0.1, 1.15), ylim=(-0.1, 1.0))
    p.set_aspect("equal")
    p.axis("off")
    source = np.array([[0.0, 0.0], [1.0, 0.1], [0.35, 0.85]])
    decoded = source + np.array([[0.03, 0.05], [0.04, -0.02], [-0.025, 0.03]])
    p.add_patch(Polygon(source, closed=True, facecolor=BLUE, alpha=0.10, edgecolor=BLUE, lw=1.6))
    p.add_patch(
        Polygon(decoded, closed=True, facecolor=ORANGE, alpha=0.08, edgecolor=ORANGE, lw=1.6)
    )
    p.scatter(*source.T, s=22, color=BLUE)
    p.scatter(*decoded.T, s=22, color=ORANGE)
    weights = np.array([0.2, 0.4, 0.4])
    a = weights @ source
    b = weights @ decoded
    p.plot(*np.stack((a, b)).T, color=RED, lw=2)
    p.scatter(*a, color=BLUE, s=25)
    p.scatter(*b, color=ORANGE, s=25)
    text(0.830, 0.463, "Same triangle + same barycentric weights", 10, MUTED, ha="center")
    text(0.703, 0.410, r"$\|\sum_j\lambda_j(v_j-\widehat v_j)\|_2\leq\epsilon$", 13)
    text(0.703, 0.365, r"$\lambda_j\geq0,\quad\sum_j\lambda_j=1$", 12)
    text(0.703, 0.310, "Identical faces; every vertex retained.", 10.5, TEAL, weight="bold")
    text(
        0.703,
        0.260,
        "Trajectory policies: 128-track packets.\nGraph reference: one bounded whole mesh.",
        10.2,
        MUTED,
    )
    text(
        0.703,
        0.193,
        "Both count faces, times and metadata.\nThe mesh agent compares complete archives.",
        10.2,
        MUTED,
    )

    text(
        0.030,
        0.075,
        "The position bound covers original frame times; it does not certify normals, triangle orientation or collision-free cloth.",
        10.5,
        MUTED,
    )
    text(
        0.030,
        0.031,
        "Schematic examples, not benchmark measurements. The control lattice is a prototype, not the 2026 mean-value-coordinate cage method.",
        10.1,
        MUTED,
    )
    paths = {}
    for ext in ("png", "svg"):
        path = output_dir / f"mesh-methods.{ext}"
        metadata = {"Date": None} if ext == "svg" else None
        fig.savefig(path, dpi=160, facecolor=fig.get_facecolor(), metadata=metadata)
        if ext == "svg":
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
            )
        paths[ext] = path
    plt.close(fig)
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=ROOT / "docs/demos/cloth/figures")
    a = p.parse_args()
    for path in build(a.output_dir).values():
        print(path)


if __name__ == "__main__":
    main()
