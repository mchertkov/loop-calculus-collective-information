"""Render the eight paper exhibits from the numeric tables as editable vector graphics."""

import json
import os
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from compare import OUT, ROOT

plt.rcParams.update(
    {
        "svg.fonttype": "none",
        "svg.hashsalt": "acadi-consolidation-1",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.labelcolor": "#263648",
        "text.color": "#263648",
        "axes.prop_cycle": plt.cycler(
            color=["#226d82", "#b4522f", "#685393", "#427a48", "#a77110"]
        ),
    }
)
dest = Path(os.environ.get("ACADI_FIGURES", ROOT / "figures/scientific_consolidation"))
dest.mkdir(parents=True, exist_ok=True)
d = json.loads(
    (Path(os.environ.get("ACADI_FIGURE_TABLES", OUT)) / "paper-data.json").read_text()
)["evidence"]


def finish(fig, name):
    path = dest / (name + ".svg")
    fig.savefig(path, bbox_inches="tight", metadata={"Date": None})
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    if os.environ.get("ACADI_PREVIEW"):
        fig.savefig(
            Path(os.environ["ACADI_PREVIEW"]) / (name + ".png"),
            bbox_inches="tight",
            dpi=100,
        )
    plt.close(fig)


def layout(n=1):
    return plt.subplots(
        1, n, figsize=(7.6, 3.25) if n == 2 else (6.8, 3.25), layout="constrained"
    )


def gbp():
    fig, ax = layout()
    x = np.arange(3)
    for j, r in enumerate(d["gbp"]["verification"]["finite_field"]):
        ax.bar(
            x + (j - 0.5) * 0.34,
            [r[k] for k in ("F_per_site", "m_mae", "q_mae")],
            0.34,
            label=["Three-layer GBP", "All-face BP + order-two CCE"][j],
        )
    ax.set(
        xticks=x,
        xticklabels=["log Z / site", "Field moments", "Bond moments"],
        yscale="log",
        ylabel="Absolute error (mean for moments)",
        title="Different truncations of the same finite-field Villain model",
    )
    ax.legend(fontsize=9)
    finish(fig, "01-gbp")


def cdl():
    fig, ax = layout()
    for r in d["cdl"]:
        (line,) = ax.plot(
            [v["leading_cost"] / r["double_cost"] for v in r["rows"]],
            [v["error"] for v in r["rows"]],
            "o-",
            label=f"MPS, α = {r['alpha']}",
        )
        ax.scatter(
            r["single_cost"] / r["double_cost"],
            r["one_face_error"],
            marker="^",
            s=60,
            color=line.get_color(),
        )
    ax.scatter([1], [0], marker="*", s=160, color="#172637", label="Both faces (exact)")
    ax.scatter([], [], marker="^", color="#596777", label="One face (unit weight)")
    ax.set(
        xscale="log",
        xlabel="Leading contraction work / D⁴",
        ylabel="Normalized transfer-matrix error",
        title="Two neighboring faces recover the opened CDL bond",
    )
    ax.legend(fontsize=8, ncol=2)
    finish(fig, "02-cdl")


def islands():
    fig, axes = layout(2)
    names = {
        "shared-exact": "Exact, shared",
        "separate-t16": "T16 + exact MI",
        "separate-rect7": "Free rect7 + exact MI",
        "separate-MPS8": "Separate MPS8",
        "shared-MPS8": "Column MPS8, shared",
    }
    for (name, label), marker in zip(names.items(), ["o", "s", "^", "d", "v"]):
        rows = [r for r in d["joint"] if r["method"] == name]
        x = np.arange(len(rows))
        for ax, key in zip(axes, ["median_cpu", "pair_half_L1"]):
            ax.plot(x, [r[key] for r in rows], marker=marker, ms=4, label=label)
            ax.set(
                yscale="log",
                xticks=x,
                xticklabels=["32 R", "32 I", "64 R", "64 I"],
                xlabel="Physical size / geometry",
            )
    axes[0].set_ylabel("Process CPU seconds")
    axes[1].set_ylabel("Largest pair half-L1 error")
    axes[0].legend(fontsize=7)
    fig.suptitle("All singletons, every nearest-neighbor pair and regional MI")
    finish(fig, "03-joint-islands")


def bridges():
    fig, ax = layout()
    x = np.arange(len(d["bridge"]))
    for j, (lab, key) in enumerate(
        [("Exact regional MI", "I"), ("Sum of exact bridge MIs", "sum_bridge_I")]
    ):
        bars = ax.bar(
            x + (j - 0.5) * 0.32, [r[key] for r in d["bridge"]], 0.32, label=lab
        )
        ax.bar_label(bars, fmt="%.3f", fontsize=9)
    ax.set(
        xticks=x,
        xticklabels=[v["shape"].capitalize() for v in d["bridge"]],
        ylabel="Mutual information (nats)",
        title="Independent exact bridge tables overestimate regional MI",
    )
    ax.margins(y=0.2)
    ax.legend(fontsize=8)
    finish(fig, "04-bridge-information")


def entropy():
    fig, axes = layout(2)
    for ax, shape in zip(axes, ["regular", "irregular"]):
        rows = [r for r in d["entropy"] if r["shape"] == shape]
        ks = [r["k"] for r in rows]
        for j, name in enumerate(["A", "B", "Joined X"]):
            ax.plot(ks, [r["excess"][j] for r in rows], "o-", ms=3, label=name)
        ax.plot(ks, [r["difference"] for r in rows], "k--", label="Net MI excess")
        ax.set(
            yscale="log",
            xlabel="Maximum window length",
            title=shape.capitalize(),
            xticks=ks,
        )
    axes[0].set_ylabel("Excess above full entropy or MI (nats)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Connected entropy converges at different rates across geometries")
    finish(fig, "05-connected-entropy")


def adaptive():
    fig, (ax, mem) = layout(2)
    names = {
        "simple": "Simple",
        "variable": "Variable",
        "portfolio": "Response",
        "MPS8-4": "k=4",
        "MPS8-6": "k=6",
        "MPS8-8": "k=8",
        "MPS8-full": "Full",
    }
    rows = sorted(d["fresh"]["methods"], key=lambda r: r["strong_cpu"])
    y = np.arange(len(rows))
    ax.barh(
        y,
        [r["strong_cpu"] for r in rows],
        color=["#226d82" if r["passed_strong"] == 4 else "#b4522f" for r in rows],
    )
    for i, r in enumerate(rows):
        ax.text(
            r["strong_cpu"] + 0.05,
            i,
            f"{r['passed_strong']}/4",
            va="center",
            fontsize=8,
        )
    ax.set(
        xlim=(0, max(r["strong_cpu"] for r in rows) * 1.18),
        yticks=y,
        yticklabels=[names[r["method"]] for r in rows],
        xlabel="Strong-cut total CPU (s)",
    )
    mem.barh(y, [r["peak_MiB"] for r in rows], color="#685393")
    mem.set(yticks=y, yticklabels=[], xlabel="Largest case RSS (MiB)")
    fig.suptitle("Fresh predictions · strong-cut passes at 0.001 nat")
    finish(fig, "06-policy")


def susceptibility():
    fig, ax = layout()
    rows = [r for r in d["response"] if r["shape"] == "irregular"]
    labels = [
        f"{r['width']} bridges\n{r['update'].replace('to',' → ')}" for r in rows
    ] + ["Parity\ntilt"]
    x = np.arange(len(labels))
    p = d["parity"]
    ax.bar(
        x - 0.18,
        [r["initial"] for r in rows] + [p["response"]],
        0.36,
        label="Initial derivative",
    )
    ax.bar(
        x + 0.18,
        [r["finite"] for r in rows] + [p["finite_delta"]],
        0.36,
        label="Finite change for unit step",
    )
    ax.axhline(0, color="#78808a", lw=0.8)
    ax.set(
        xticks=x,
        xticklabels=labels,
        ylabel="Response or finite change (nats)",
        title="A correct derivative can miss the sign or vanish",
    )
    ax.legend(fontsize=8)
    finish(fig, "07-information-response")


def positive():
    fig, (a, b) = layout(2)
    for name, label in [("MPS8-Markov3", "Markov memory 3"), ("dimer", "Dimer cap")]:
        rows = [r for r in d["intervals"] if r["law"] == name]
        x = [r["k"] for r in rows]
        w = [r["hi"] - r["lo"] for r in rows]
        a.semilogy(x, w, "o-", label=label)
        b.plot(x, [r["represented"] for r in rows], "o-", ms=3, label=label)
        b.fill_between(x, [r["lo"] for r in rows], [r["hi"] for r in rows], alpha=0.17)
    b.axhline(rows[0]["physical"], color="black", ls="--", label="Physical MI")
    a.set(ylabel="Represented interval width (nats)", xlabel="Window length")
    b.set(ylabel="Mutual information (nats)", xlabel="Window length")
    b.legend(fontsize=7)
    fig.suptitle("Tight entropy intervals describe the chosen boundary law")
    finish(fig, "08-positive-intervals")


if __name__ == "__main__":
    for draw in (
        gbp,
        cdl,
        islands,
        bridges,
        entropy,
        adaptive,
        susceptibility,
        positive,
    ):
        draw()
