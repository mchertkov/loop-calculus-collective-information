"""Plot the publication controls and the public functional comparisons from saved rows."""

import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import json, sys, time
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(src, out):
    def read(file):
        return json.loads((src / file).read_text())

    data = read("classical.json")
    marks = read("figure-points.json")
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.4), layout="constrained")
    blue, orange, green = "#176399", "#ba542a", "#24785b"
    ax = axes[0, 0]
    for p in [v for v in data["square"] if abs(v["beta"] - np.log(2) / 2) < 1e-12]:
        ks = [0] + [r["k"] for r in p["rows"]]
        for key in ["finite_f", "cluster_f"] if p["L"] == 20 else ["finite_f"]:
            err = p["beta"] * np.abs(
                np.array([p["bp_f"]] + [r[key] for r in p["rows"]]) - p["exact_bulk_f"]
            )
            connected = key == "cluster_f"
            ax.semilogy(
                ks,
                err,
                "o-" if connected else ".--",
                color=blue if connected else orange,
                alpha=1 if connected else {10: 0.50, 20: 0.76, 30: 1}[p["L"]],
                label="Connected, L=20" if connected else f"Finite, L={p['L']}",
            )
    ax.plot(
        ks,
        marks["square"]["connected"],
        "s",
        mfc="none",
        color="black",
        label="Published connected¹",
    )
    ax.set(
        title="A   Square ferromagnet at the BP transition",
        xlabel="Maximum edge weight",
        ylabel="Absolute pressure error vs bulk",
    )
    ax.set_xticks(ks)
    ax.legend(fontsize=8, ncol=2)
    ax = axes[0, 1]
    for name, mk in [("villain", "o"), ("triangular", "s")]:
        a = [r for r in data["frustrated"] if r["model"] == name]
        for key, c in [("R1", orange), ("R2", blue), ("exact", green)]:
            ax.plot(
                [b["beta"] for b in a],
                [b[key]["entropy"] for b in a],
                marker=mk,
                ms=3.6,
                color=c,
                ls="-" if name == "villain" else "--",
                label=f"{name.capitalize()} {key}",
            )
    ax.plot(
        [4, 4, 3, 3],
        [0.238, 0.280, 0.310, 0.321],
        "o",
        mfc="none",
        ms=9,
        color="black",
        label="Published endpoints",
    )
    ax.set(
        title="B   Frustrated lattices", xlabel="Inverse temperature β", ylabel="Entropy per site"
    )
    ax.legend(ncol=2, fontsize=8)
    ax = axes[1, 0]
    for z, r, c in zip(data["cdl"], marks["cdl"], [orange, blue]):
        ax.plot(
            [i["leading_cost"] for i in z["rows"]],
            [i["error"] for i in z["rows"]],
            ".-",
            color=c,
            label=f'MPS, α={z["alpha"]}',
        )
        ax.scatter(
            [z["single_cost"], z["double_cost"]],
            [z["one_face_error"], z["two_face_error"]],
            marker="D",
            color=c,
            s=29,
        )
        ax.scatter(
            [z["single_cost"]], [r["single"]], marker="s", facecolors="none", edgecolors=c, s=70
        )
    ax.scatter([], [], color="gray", marker="D", label="One / two plaquettes")
    ax.scatter(
        [], [], facecolors="none", edgecolors="gray", marker="s", label="Published one plaquette¹"
    )
    ax.set_xscale("log")
    ax.set(
        title="C   Opened CDL bond, D=36",
        xlabel="Leading contraction cost (operation scaling)",
        ylabel="Normalized transfer-matrix error",
    )
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    rows = read("extensions.json")["rows"]
    for geo, mk in [("regular", "o"), ("irregular", "s")]:
        rs = {
            r["method"]: r
            for r in rows
            if r.get("family") == "II" and r.get("geometry") == geo and r.get("L") == 32
        }
        for method, color in [("free rectangle", orange), ("BP dressed", blue)]:
            vals = [rs[method + " " + str(k)] for k in (3, 7)]
            off = (
                rs["calibrate sparse block BP for matched comparisons"]["cpu_s"]
                if method == "BP dressed"
                else 0.0
            )
            x = [r["cpu_s"] + off for r in vals]
            y = [r["bond_mae"] for r in vals]
            ax.loglog(
                x,
                y,
                marker=mk,
                linestyle="-" if geo == "regular" else "--",
                color=color,
                label=geo + " " + method,
            )
            for u, v, k in zip(x, y, ["3", "7"]):
                ax.annotate(k, (u, v), xytext=(3, 3), textcoords="offset points", fontsize=7)
        for method, color in [("coarse MPS8", green), ("exact joint", "#555555")]:
            z = rs[method]
            ax.loglog(
                z["cpu_s"],
                z["bond_mae"],
                marker=mk,
                color=color,
                linestyle="none",
                label=geo + " " + method,
            )
    ax.set(
        title="D   All fields and bonds, 32 × 32 islands",
        xlabel="Single-core kernel seconds, including calibration",
        ylabel="Mean absolute bond error",
    )
    ax.legend(ncol=2, fontsize=7)
    for ax in axes.flat:
        ax.tick_params(labelsize=9)
        ax.grid(True, alpha=0.18)
        ax.spines[["right", "top"]].set_visible(False)
    fig.supxlabel(
        "¹ Marker positions read from published raster figures. Numerical records give the digitization uncertainty.",
        fontsize=9,
    )
    fig.savefig(out / "comparisons.png", dpi=170)
    fig.savefig(out / "comparisons.pdf")
    plt.close(fig)


if __name__ == "__main__":
    t = time.process_time()
    draw(Path(sys.argv[1]), Path(sys.argv[2]))
    print("Figure CPU seconds", time.process_time() - t)
