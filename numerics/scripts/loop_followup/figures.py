"""Paper figures from the archived public sweep and independently scored predictions."""

from lab import ROOT, OUT
import os, json

os.environ.setdefault("MPLCONFIGDIR", "/tmp/acadi-compare-refs/mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    figdir = ROOT / "figures/loop_followup"
    figdir.mkdir(parents=True, exist_ok=True)
    rd = lambda n: json.loads((OUT / n).read_text())
    dense = rd("dense-errors.json")
    scores = rd("evaluation/scores.json")["rows"]
    fig, ax = plt.subplots(
        2, 2, figsize=(8.3, 5.7), layout="constrained", sharex=True, sharey="row"
    )
    colors = ["#006863", "#d6671f", "#534994"]
    for col, geo in enumerate(("regular", "irregular")):
        for row, key in enumerate(("field", "omitted")):
            a = ax[row, col]
            zs = [
                r
                for r in dense
                if r["p"] == 2 and r["geometry"] == geo and r["strength"] > 0
            ]
            ts = sorted({r["strength"] for r in zs})
            for i, label in enumerate(("taylor", "regional", "total")):
                ys = np.array(
                    [[r[label][key] for r in zs if r["strength"] == t] for t in ts]
                )
                a.loglog(
                    ts,
                    np.median(ys, axis=1),
                    color=colors[i],
                    marker=["o", "s", "^"][i],
                    ms=3,
                    label=["Taylor truncation", "Regional coefficients", "Combined"][i],
                )
                a.fill_between(
                    ts, ys.min(axis=1), ys.max(axis=1), color=colors[i], alpha=0.07
                )
            a.grid(alpha=0.18)
            if row == 0:
                a.set_title(
                    geo.capitalize() + " islands", loc="left", fontweight="bold"
                )
            if row == 1:
                a.set_xlabel("Joint omitted-coupling scale")
            if col == 0:
                a.set_ylabel(
                    ("Field" if row == 0 else "Omitted-bond") + " derivative MAE"
                )
    ax[0, 0].legend(fontsize=8)
    fig.savefig(figdir / "error-sources.png", dpi=210)
    plt.close(fig)
    fig, axs = plt.subplots(
        1, 2, figsize=(8.5, 3.65), layout="constrained", sharey=True
    )
    methods = ["free3", "batch3", "free7", "batch7", "coarse_mps8", "exact_joint"]
    labs = ["Free 3", "Dressed 3", "Free 7", "Dressed 7", "Coarse MPS8", "Exact joint"]
    for a, geo in zip(axs, ("regular", "irregular")):
        for i, m in enumerate(methods):
            z = [
                r
                for r in scores
                if r["L"] == 64 and r["geometry"] == geo and r["method"] == m
            ]
            x = np.array([r["kernel_s"] for r in z])
            y = np.array([r["q"] for r in z])
            color = plt.cm.tab10(i)
            a.scatter(x, y, color=color, s=15, alpha=0.35)
            a.scatter(
                np.median(x),
                np.median(y),
                edgecolors=color,
                facecolors="none",
                s=53,
                lw=1.5,
                label=labs[i],
            )
        a.axhline(1e-6, ls="--", color=".4", lw=0.9)
        a.set(xscale="log", yscale="log", xlabel="Single-core kernel time (s)")
        a.set_title(geo.capitalize() + " islands", loc="left", fontweight="bold")
        a.grid(alpha=0.16)
    axs[0].set_ylabel("Mean absolute bond error")
    axs[1].legend(fontsize=7, ncol=2, loc="lower left", bbox_to_anchor=(0, 0.13))
    fig.savefig(figdir / "frozen-comparison.png", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    main()
