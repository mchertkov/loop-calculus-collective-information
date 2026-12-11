"""Render the public reference and approximation comparisons. Use a fresh output path."""

from pathlib import Path
import argparse, json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def make(inputs, dest):
    if dest.exists():
        raise FileExistsError(dest)
    data = json.loads((inputs / "islands.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.65), layout="constrained")
    colors = ["#226b83", "#b34e2c"]
    for geom, color in zip(("regular", "irregular"), colors):
        rows = [x for x in data if x["geometry"] == geom]
        width = [x["width"] for x in rows]
        axes[0].plot(
            width, [x["exact"]["I"] for x in rows], "-o", color=color, label=geom
        )
        axes[0].plot(width, [x["exact"]["upper_path"] for x in rows], "--", color=color)
        axes[0].plot(width, [x["exact"]["upper_cov"] for x in rows], ":", color=color)
        row = rows[-1]
        s = row["strengths"]
        axes[1].plot([x["t"] for x in s], [x["I"] for x in s], "-o", color=color)
        axes[1].plot([x["t"] for x in s], [x["weak"] for x in s], "--", color=color)
        methods = ["window1", "window2", "MPS1", "MPS2", "MPS4", "MPS8", "MPS1+window2"]
        points = [next(x for x in row["methods"] if x["method"] == m) for m in methods]
        err = [x["I_error"] for x in points]
        axes[2].plot(np.arange(len(points)), err, "o", color=color)
    axes[0].plot(width, np.array(width) * np.log(2), "-.", color="#555555")
    axes[0].set(
        xlabel="Active physical bridges",
        ylabel="Information (nats)",
        title="A   Boundary information and bounds",
        xticks=width,
    )
    axes[0].legend(
        handles=[
            Line2D([], [], color="#555555", linestyle=l, label=t)
            for l, t in zip(
                ("-", "--", ":", "-."),
                ("Exact", "Path bound", "Covariance bound", "Area bound"),
            )
        ],
        frameon=False,
        fontsize=9,
    )
    axes[1].set(
        xlabel="Cut-coupling multiplier",
        ylabel="Information (nats)",
        title="B   Weak-interface approximation",
    )
    axes[1].legend(
        handles=[
            Line2D([], [], color="#555555", linestyle=l, label=t)
            for l, t in [("-", "Exact"), ("--", "Quadratic response")]
        ],
        frameon=False,
        fontsize=9,
    )
    axes[2].set(
        yscale="log",
        ylabel="Absolute MI error (nats)",
        title="C   Two 64 × 64 physical cuts",
        xticks=np.arange(len(points)),
        xticklabels=["W1", "W2", "M1", "M2", "M4", "M8", "M1+W2"],
    )
    axes[2].tick_params(axis="x", labelrotation=35)
    axes[2].axhline(1e-4, linewidth=0.8, color="#777", linestyle=":")
    axes[2].set_xlabel("W = window order, M = MPS rank")
    axes[2].legend(
        handles=[
            Line2D([], [], color=c, marker="o", ls="", label=g)
            for c, g in zip(colors, ("Regular", "Irregular"))
        ],
        frameon=False,
    )
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    make(args.inputs, args.output)
