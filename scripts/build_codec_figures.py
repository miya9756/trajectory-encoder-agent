#!/usr/bin/env python3
"""Build explanatory codec diagrams (schematics, not benchmark results).

Requires the project's reports extra. All inputs are tiny deterministic examples.
Run with one CPU / explicit limits as described in the illustrated guide.
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle
import numpy as np

INK, MUTED, TEAL, BLUE, ORANGE, RED = (
    "#173349",
    "#5d7180",
    "#087f81",
    "#3485b8",
    "#d9902f",
    "#bf5262",
)
PALE, GRID = "#eaf4f3", "#e2e9ee"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "svg.fonttype": "none",
        "svg.hashsalt": "trajectory-codec-guide-v1",
    }
)


def canvas(title, subtitle, size=(11.8, 4.8)):
    fig = plt.figure(figsize=size, facecolor="white")
    fig.text(0.035, 0.94, title, fontsize=17, fontweight="bold", color=INK)
    fig.text(0.035, 0.885, subtitle, fontsize=10.5, color=MUTED)
    return fig


def save(fig, output, name):
    output.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        p = output / f"{name}.{ext}"
        meta = (
            {"CreationDate": None, "ModDate": None}
            if ext == "pdf"
            else {"Date": None}
            if ext == "svg"
            else None
        )
        fig.savefig(p, dpi=150, facecolor="white", metadata=meta)
        if ext == "svg":
            p.write_text("\n".join(s.rstrip() for s in p.read_text().splitlines()) + "\n")
    plt.close(fig)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def node(ax, x, y, w, h, text, color=PALE, size=10):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.008,rounding_size=.018",
            facecolor=color,
            edgecolor=GRID,
            lw=0.8,
        )
    )
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK)


def arrow(ax, a, b, label=None, color=TEAL):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=color, lw=1.4))
    if label:
        ax.text(
            (a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.04, label, fontsize=9, ha="center", color=color
        )


def contract(output):
    fig = canvas(
        "What is compressed, and what must survive?",
        "One field = persistent track rows + actual timestamps + visibility + 2D/3D coordinates.",
    )
    ax = fig.add_axes([0.04, 0.19, 0.28, 0.58])
    mask = np.ones((6, 10))
    mask[1, 3:5] = 0
    mask[4, :4] = 0
    mask[5, 7:] = 0
    ax.imshow(
        mask,
        cmap=matplotlib.colors.ListedColormap(["#f1f3f5", TEAL]),
        vmin=0,
        vmax=1,
        aspect="auto",
    )
    ax.set_xticks([0, 3, 6, 9], ["0", "0.3", "1.2", "2.8"])
    ax.set_yticks(range(6), [f"ID {i}" for i in range(6)])
    ax.set_xlabel("Stored source time (nonuniform)")
    ax.set_title("Visibility is part of the data", fontsize=12, pad=12)
    ax.set_xticks(np.arange(-0.5, 10, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 6, 1), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    ax = fig.add_axes([0.39, 0.2, 0.24, 0.55])
    ax.set_aspect("equal")
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.25, 1.3)
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1, facecolor=PALE, edgecolor=TEAL, linestyle="--"))
    ax.scatter([0, 0.55], [0, 0.35], s=[50, 60], color=[BLUE, ORANGE], zorder=3)
    arrow(ax, (0, 0), (0.55, 0.35))
    ax.text(-0.02, -0.18, "source", color=BLUE, ha="center")
    ax.text(0.57, 0.52, "decoded", color=ORANGE, ha="center")
    ax.text(0, 1.12, r"$\|X-\widehat X\|_2\leq\epsilon$", ha="center", fontsize=15)
    ax.text(0, -1.16, "One error ball per visible sample", ha="center", fontsize=10)
    ax = fig.add_axes([0.70, 0.18, 0.27, 0.59])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for y, label, c in [
        (0.84, "Coordinate representation", PALE),
        (0.65, "Timestamps + visibility", "#eef2f7"),
        (0.46, "IDs / ordering + model metadata", "#eef2f7"),
        (0.27, "Headers, descriptors, checksum", "#eef2f7"),
    ]:
        node(ax, 0.5, y, 0.95, 0.14, label, c, 9.5)
    ax.text(
        0.5,
        0.03,
        "Compare COMPLETE packet bytes",
        ha="center",
        fontweight="bold",
        color=TEAL,
        fontsize=10,
    )
    fig.text(
        0.035,
        0.045,
        "Strict mode preserves all observations. A tolerance at input sample times does not certify every intermediate time.",
        fontsize=10,
        color=MUTED,
    )
    save(fig, output, "01-contract")


def predictive(output):
    fig = canvas(
        "Dense coding: change the numbers, then compress the bytes",
        "Loss comes from quantization; integer differences, permutations and byte shuffles are reversible.",
        size=(11.8, 6.6),
    )
    ax = fig.add_axes([0.045, 0.52, 0.42, 0.29])
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(-1, 4.0)
    ax.axis("off")
    vals = [[10, 12, 14, 16], [10, 2, 2, 2], [10, -8, 0, 0]]
    for r, (label, v) in enumerate(
        zip(["quantized", "first difference", "second difference"], vals)
    ):
        y = 3 - r * 1.25
        ax.text(-0.45, y, label, fontsize=10, ha="left")
        for j, z in enumerate(v):
            node(ax, 0.8 + j * 0.69, y - 0.42, 0.60, 0.52, str(z), PALE if r else "#eef2f7", 11)
    ax.text(-0.45, -0.8, "Reset at each track; keep initial conditions.", color=MUTED, fontsize=9)
    ax = fig.add_axes([0.57, 0.53, 0.36, 0.27])
    ax.set_xlim(-0.3, 5.3)
    ax.set_ylim(-0.8, 2.8)
    ax.axis("off")
    for y, shuffle in [(2, False), (0.45, True)]:
        for i in range(16):
            k = i % 4 if not shuffle else i // 4
            ax.add_patch(
                Rectangle(
                    (i * 0.32, y),
                    0.30,
                    0.45,
                    facecolor=[TEAL, BLUE, ORANGE, RED][k],
                    edgecolor="white",
                )
            )
        ax.text(0, y + 0.62, "sample bytes" if not shuffle else "byte lanes grouped", fontsize=10)
    arrow(ax, (2.5, 1.9), (2.5, 1.1))
    ax.text(2.8, 1.4, "shuffle", fontsize=10, color=TEAL)
    ax = fig.add_axes([0.06, 0.12, 0.38, 0.28])
    x = np.arange(7)
    y = np.array([0.15, 1.11, 1.86, 3.09, 3.82, 5.02, 6.08])
    z = np.rint(y)
    ax.plot(x, y, "o-", color=BLUE, label="source")
    ax.step(x, z, where="mid", color=ORANGE, label="quantized grid")
    ax.set_xlabel("visible observation index")
    ax.set_ylabel("one coordinate")
    ax.legend(fontsize=8, loc="upper left")
    clean(ax)
    ax = fig.add_axes([0.57, 0.12, 0.36, 0.29])
    ax.set_xlim(0, 4.5)
    ax.set_ylim(0, 3.5)
    ax.axis("off")
    for x, y, label in [
        (1, 2.6, "previous track,\nprevious time"),
        (3.5, 2.6, "previous track,\ncurrent time"),
        (1, 0.7, "current track,\nprevious time"),
        (3.5, 0.7, "current\nresidual"),
    ]:
        node(ax, x, y, 1.55, 0.8, label, PALE if x == 3.5 and y == 0.7 else "#eef2f7", 8.5)
    arrow(ax, (1.8, 0.7), (2.65, 0.7))
    arrow(ax, (3.5, 2.15), (3.5, 1.15))
    arrow(ax, (1.6, 2.1), (2.85, 1.1))
    ax.text(
        2.25,
        3.4,
        "field-predict: time × Morton-ordered tracks",
        ha="center",
        fontsize=10,
        fontweight="bold",
    )
    fig.text(
        0.035,
        0.035,
        "Adaptive delta chooses order 0/1/2 per track. Auto-predict compares several predictive payloads. All must pass a decoded audit.",
        fontsize=10,
        color=MUTED,
    )
    save(fig, output, "02-predictive")


def temporal(output):
    fig = canvas(
        "Temporal sparsity: store spans instead of every sampled position",
        "All temporal variants share a quantized piecewise polynomial representation; they differ in how spans are chosen.",
        size=(11.8, 5.0),
    )
    ax = fig.add_axes([0.055, 0.23, 0.43, 0.53])
    t = np.linspace(0, 1, 25)
    y = np.where(t < 0.5, 0.3 + 0.8 * t, 0.7 - 0.9 * (t - 0.5) + 0.7 * (t - 0.5) ** 2)
    ax.fill_between(t, y - 0.06, y + 0.06, color=PALE, label="illustrative tolerance band")
    ax.plot(t, y, color=ORANGE, lw=2, label="decoded spans")
    ax.scatter(t, y + np.sin(t * 37) * 0.018, s=18, color=BLUE, label="source samples", zorder=3)
    ids = [0, 12, 24]
    ax.scatter(t[ids], y[ids], s=75, facecolor="white", edgecolor=ORANGE, lw=2, zorder=4)
    ax.annotate(
        "Tangent can break\nat a shared endpoint",
        (0.5, 0.7),
        (0.57, 0.37),
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": MUTED},
    )
    ax.set_xlabel("actual source time")
    ax.set_ylabel("one coordinate")
    ax.legend(fontsize=8, loc="lower left")
    clean(ax)
    ax = fig.add_axes([0.55, 0.23, 0.41, 0.55])
    ax.set_xlim(-0.4, 5.4)
    ax.set_ylim(-0.9, 2.2)
    ax.axis("off")
    positions = {0: (0, 0), 1: (1, 0), 2: (2, 0), 3: (3, 0), 4: (4, 0), 5: (5, 0)}
    for a, b, radius in [
        (0, 1, 0.26),
        (1, 3, 0.35),
        (3, 5, 0.42),
        (0, 3, 0.50),
        (2, 4, 0.25),
        (4, 5, 0.25),
    ]:
        p = FancyArrowPatch(
            positions[a],
            positions[b],
            connectionstyle=f"arc3,rad=-{radius}",
            arrowstyle="-|>",
            mutation_scale=10,
            color="#b6c5cf",
            lw=1,
        )
        ax.add_patch(p)
    for a, b, deg in [(0, 2, 1), (2, 5, 2)]:
        ax.add_patch(
            FancyArrowPatch(
                positions[a],
                positions[b],
                connectionstyle="arc3,rad=.40",
                arrowstyle="-|>",
                mutation_scale=12,
                color=TEAL,
                lw=2.6,
            )
        )
        ax.text(
            (a + b) / 2,
            -0.54 if a == 0 else -0.78,
            f"p={deg}, cost={5+deg*2*4} B",
            color=TEAL,
            fontsize=9,
            ha="center",
        )
    for i, (x, y0) in positions.items():
        ax.scatter(x, y0, s=210, color="white", edgecolor=INK, zorder=5)
        ax.text(x, y0, str(i), fontsize=9, ha="center", va="center", zorder=6)
    ax.text(
        2.5,
        1.9,
        "An admitted span is a directed graph edge",
        fontsize=10.5,
        ha="center",
        fontweight="bold",
    )
    ax.text(2.5, 1.32, r"$F(j)=\min_{i\to j}\{F(i)+c(i,j)\}$", ha="center", fontsize=16)
    ax.text(
        2.5,
        0.8,
        "DP finds a cheapest path in this finite graph.",
        ha="center",
        fontsize=9,
        color=MUTED,
    )
    fig.text(
        0.035,
        0.075,
        "Edge labels illustrate D=2 and 4-byte control integers. Seeds and common metadata cost extra. Graph topology is schematic.",
        fontsize=10,
        color=MUTED,
    )
    fig.text(
        0.035,
        0.025,
        "The DP objective is additive pre-entropy bytes, not final Zstd size. Greedy and recursive split variants use other partition rules.",
        fontsize=10,
        color=MUTED,
    )
    save(fig, output, "03-temporal")


def layouts(output):
    fig = canvas(
        "Group and reorder sparse records without changing the trajectories",
        "Group by actual stored control-vector count, including each visibility-run seed. Store the permutation so original IDs return.",
        size=(11.8, 5.2),
    )
    ax = fig.add_axes([0.035, 0.24, 0.94, 0.55])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    counts = [3, 5, 3, 4, 5, 4]
    order = [0, 2, 3, 5, 1, 4]
    for k, mode in enumerate([False, True]):
        x = 0.005 + k * 0.31
        ax.text(
            x,
            0.98,
            "Original record order" if not mode else "Bucketed + motion order",
            fontsize=11,
            fontweight="bold",
        )
        for row, i in enumerate(order if mode else range(6)):
            y = 0.79 - row * 0.13
            ax.text(x, y, f"ID {i}", fontsize=9, va="center")
            for j in range(counts[i]):
                ax.add_patch(
                    Rectangle(
                        (x + 0.055 + j * 0.032, y - 0.04),
                        0.028,
                        0.08,
                        facecolor=[TEAL, BLUE, ORANGE][counts[i] - 3],
                    )
                )
    arrow(ax, (0.245, 0.49), (0.294, 0.49))
    for y, title, detail in [
        (0.81, "Control differences", "within each visible run"),
        (0.50, "Seed differences", "across ordered runs; grouped only"),
        (0.19, "Byte lanes + Zstd", "auto measures complete packets"),
    ]:
        node(ax, 0.82, y, 0.32, 0.19, title + "\n" + detail, PALE, 9)
    arrow(ax, (0.54, 0.5), (0.645, 0.5))
    arrow(ax, (0.82, 0.70), (0.82, 0.61))
    arrow(ax, (0.82, 0.39), (0.82, 0.30))
    fig.text(
        0.035,
        0.14,
        "Motion / Morton ordering uses compact descriptors. PLAS-inspired ordering arranges related records on a small bounded grid.",
        fontsize=10,
        color=MUTED,
    )
    fig.text(
        0.035,
        0.085,
        "The same integer controls decode exactly after inverse transforms. A reversible layout adds no geometric error.",
        fontsize=10,
        color=MUTED,
    )
    fig.text(
        0.035,
        0.03,
        "Optional dropping is a separate, explicit policy: keep identities, mark removed tracks NaN, and report track AND sample coverage.",
        fontsize=10,
        color=RED,
    )
    save(fig, output, "04-layouts")


def shared(output):
    fig = canvas(
        "Spatial sharing: one common motion model, many small corrections",
        "Every shared predictor is serialized and decoded before the residual is formed. Final positions, not model fit alone, are audited.",
        size=(11.8, 6.8),
    )
    axes = [
        fig.add_axes(r)
        for r in (
            [0.045, 0.51, 0.42, 0.28],
            [0.55, 0.51, 0.41, 0.28],
            [0.045, 0.12, 0.42, 0.28],
            [0.55, 0.12, 0.41, 0.28],
        )
    ]
    ax = axes[0]
    t = np.linspace(0, 1, 40)
    a = np.c_[t, np.sin(t * 2) * 0.5]
    ax.plot(*a.T, color=TEAL, lw=3)
    for dy in [-0.3, 0.25, 0.55]:
        ax.plot(a[:, 0], a[:, 1] + dy, color=BLUE, lw=1)
        ax.plot([0.5, 0.5], [np.sin(1) * 0.5, np.sin(1) * 0.5 + dy], color=RED, lw=1)
    ax.set_title("Anchors: borrow a nearby motion", loc="left", fontweight="bold", fontsize=11)
    ax.set_xlabel("time")
    ax.set_ylabel("displacement")
    ax.set_yticks([])
    clean(ax)
    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Basis: share a few time patterns", loc="left", fontweight="bold", fontsize=11)
    for k, (x, w, h, label, c) in enumerate(
        [
            (0.05, 0.17, 0.68, "tracks × (time · coords)", BLUE),
            (0.34, 0.12, 0.68, "weights", ORANGE),
            (0.55, 0.23, 0.26, "basis curves", TEAL),
            (0.85, 0.12, 0.68, "residual", RED),
        ]
    ):
        ax.add_patch(Rectangle((x, 0.48 - h / 2), w, h, facecolor=c, alpha=0.22, edgecolor=c))
        ax.text(
            x + w / 2,
            0.48,
            label,
            ha="center",
            va="center",
            fontsize=9,
            rotation=90 if k != 2 else 0,
        )
    ax.text(0.265, 0.46, "≈", fontsize=21)
    ax.text(0.49, 0.46, "×", fontsize=21)
    ax.text(0.80, 0.46, "+", fontsize=21)
    ax = axes[2]
    s = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])
    A = np.array([[1.2, 0.4], [0.2, 0.9]])
    b = np.array([1.5, 0.2])
    z = s @ A.T + b
    ax.plot(*s.T, "o-", color=BLUE, ms=4)
    ax.plot(*z.T, "o-", color=TEAL, ms=4)
    for p, q in zip(s[:4], z[:4]):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=GRID, lw=1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        "Affine: translate, rotate, scale, shear", loc="left", fontweight="bold", fontsize=11
    )
    ax.text(
        0.5,
        -0.05,
        r"$P_i(t)=s_i+F_i[C(t)-C(\tau_i)]$",
        transform=ax.transAxes,
        ha="center",
        fontsize=11.5,
    )
    ax = axes[3]
    ax.set_title(
        "Rigid groups: separate moving objects", loc="left", fontweight="bold", fontsize=11
    )
    s = np.array([[0, 0], [0.8, 0], [0.8, 0.6], [0, 0.6], [0, 0]])
    for j, c in [(0, TEAL), (1, ORANGE)]:
        theta = 0.4 - j * 0.75
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        p = s + np.array([j * 2, 0])
        q = s @ R.T + np.array([j * 2 + 0.15, 1.25])
        ax.plot(*p.T, "o--", color=c, ms=3, alpha=0.6)
        ax.plot(*q.T, "o-", color=c, ms=3)
        arrow(ax, tuple(p.mean(axis=0)), tuple(q.mean(axis=0)), color=c)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(
        0.035,
        0.035,
        r"Decode: $\widehat X=\operatorname{cast}_{source}(P_{decoded}+\widehat R)$. Model parameters, assignments, seeds and residual packets all cost bytes.",
        fontsize=10.5,
        color=MUTED,
    )
    save(fig, output, "05-shared-motion")


def transforms(output):
    fig = canvas(
        "Transform coding: represent the field in a different basis",
        "A compact coefficient set can help, but only the decoded sample audit decides whether the representation is acceptable.",
        size=(11.8, 4.9),
    )
    ax = fig.add_axes([0.055, 0.27, 0.25, 0.48])
    t = np.linspace(0, 1, 50)
    trend = 0.2 + 0.6 * t
    y = trend + 0.25 * np.sin(2 * np.pi * t)
    ax.plot(t, y, color=BLUE, lw=2, label="source")
    ax.plot(t, trend, "--", color=TEAL, label="endpoint trend")
    ax.plot(t, y - trend, color=ORANGE, label="DCT residual")
    ax.set_xlabel("actual time")
    ax.set_title("DCT per visible run", loc="left", fontweight="bold", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    clean(ax)
    ax = fig.add_axes([0.38, 0.26, 0.25, 0.49])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("PCA on flattened track blocks", loc="left", fontweight="bold", fontsize=11)
    for x, w, h, c, label in [
        (0.01, 0.18, 0.62, BLUE, "field"),
        (0.31, 0.10, 0.62, TEAL, "U"),
        (0.51, 0.20, 0.18, TEAL, "V"),
        (0.84, 0.14, 0.62, RED, "residual"),
    ]:
        ax.add_patch(Rectangle((x, 0.50 - h / 2), w, h, facecolor=c, alpha=0.25, edgecolor=c))
        ax.text(
            x + w / 2,
            0.50,
            label,
            fontsize=9.5,
            ha="center",
            va="center",
            rotation=90 if label == "residual" else 0,
        )
    ax.text(0.22, 0.47, "≈", fontsize=17)
    ax.text(0.435, 0.47, "×", fontsize=17)
    ax.text(0.75, 0.47, "+", fontsize=17)
    ax.text(
        0.5, 0.04, "Stored factors + quantized correction", ha="center", fontsize=8.7, color=MUTED
    )
    ax = fig.add_axes([0.70, 0.24, 0.26, 0.52])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Optional ZFP backend", loc="left", fontweight="bold", fontsize=11)
    node(
        ax,
        0.5,
        0.78,
        0.90,
        0.20,
        "Dense coordinate tensor\n+ exact visibility mask",
        "#eef2f7",
        9.5,
    )
    node(ax, 0.5, 0.43, 0.90, 0.20, "Native ZFP tolerance trial", PALE, 9.5)
    node(ax, 0.5, 0.12, 0.90, 0.20, "Decode → audit → keep / reject", "#eef2f7", 9.5)
    arrow(ax, (0.5, 0.66), (0.5, 0.55))
    arrow(ax, (0.5, 0.31), (0.5, 0.24))
    fig.text(
        0.035,
        0.13,
        "DCT keeps a quantized frequency prefix (and exact endpoints). PCA stores quantized residuals against the saved low-rank factors.",
        fontsize=10,
        color=MUTED,
    )
    fig.text(
        0.035,
        0.075,
        "zfp-delta subtracts a first-visible anchor, not temporal differences. Tuned ZFP variants compare a finite tolerance list.",
        fontsize=10,
        color=MUTED,
    )
    fig.text(
        0.035,
        0.025,
        "All panels are explanatory examples; their shapes and sizes are not compression measurements.",
        fontsize=10,
        color=MUTED,
    )
    save(fig, output, "06-transforms")


def audit_flow(output):
    fig = canvas(
        "The crucial order: save the predictor before computing the correction",
        "Residuals must match the predictor the decoder will actually reconstruct, including parameter quantization.",
        size=(11.8, 4.4),
    )
    ax = fig.add_axes([0.035, 0.18, 0.93, 0.60])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for x, y, w, label in [
        (0.12, 0.78, 0.22, "Fit a shared model"),
        (0.42, 0.78, 0.27, "Serialize → decode model"),
        (0.79, 0.78, 0.32, "R = X − decoded predictor"),
        (0.79, 0.25, 0.32, "Encode → decode residual"),
        (0.42, 0.25, 0.27, "Add predictor + residual"),
        (0.12, 0.25, 0.22, "Cast + audit vs source"),
    ]:
        node(ax, x, y, w, 0.22, label, PALE, 9.5)
    for a, b in [
        ((0.24, 0.78), (0.275, 0.78)),
        ((0.565, 0.78), (0.62, 0.78)),
        ((0.79, 0.65), (0.79, 0.38)),
        ((0.62, 0.25), (0.565, 0.25)),
        ((0.275, 0.25), (0.24, 0.25)),
    ]:
        arrow(ax, a, b)
    fig.text(
        0.035,
        0.11,
        "A small model-fit error is not enough: separately rounded model and residual terms can otherwise add up beyond epsilon.",
        fontsize=10,
        color=MUTED,
    )
    fig.text(
        0.035,
        0.045,
        "Publish only after the final decoded packet passes maximum Euclidean error, identity, timestamp, dtype, visibility and coverage checks.",
        fontsize=10,
        color=MUTED,
    )
    save(fig, output, "08-decoder-audit")


def build(output):
    for fn in (contract, predictive, temporal, layouts, shared, transforms, audit_flow):
        fn(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("docs/codec-guide/figures"))
    a = p.parse_args()
    build(a.output_dir)
