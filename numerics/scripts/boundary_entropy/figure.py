"""Plot only released numeric receipts. Takes a data and optional output directory."""

import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(data, out):
    rows = json.loads((data / "exact.json").read_text())
    chosen = {
        r["key"][2]: r
        for r in rows
        if r["key"][0:2] == [16, 13073] and r["key"][-1] == 1.75
    }
    reg, irr = chosen["regular"], chosen["irregular"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    d = (
        np.array(irr["orders"][0]["sites"]) - np.array(irr["orders"][1]["sites"])
    ) @ np.array([1, 1, -1])
    x = np.arange(1, 16)
    ax[0].bar(x, d[1:], color=np.where(d[1:] >= 0, "#167365", "#b64b28"))
    ax[0].axhline(0, c="#292f36", lw=0.8)
    ax[0].set(
        title="Where adjacent pairs remove redundancy",
        xlabel="Neighboring bridge pair, starting index",
        ylabel="Signed reduction in MI (nats)",
        xticks=[1, 3, 5, 7, 9, 11, 13, 15],
    )
    for label, r, style, color in [
        ("Regular", reg, "s-", "#256192"),
        ("Irregular", irr, "o-", "#167365"),
    ]:
        e = [abs(v["I"] - r["physical_I"]) for v in r["orders"]]
        ax[1].semilogy(np.arange(1, len(e) + 1), e, style, c=color, label=label)
    ax[1].axhline(1e-3, color="#b64b28", ls="--", lw=1.4, label="0.001 nat")
    ax[1].set(
        title="Window size needed on the same seed",
        xlabel="Number of bridges in the window",
        ylabel="Absolute physical MI error (nats)",
        xticks=np.arange(1, 7),
    )
    ax[1].legend(frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=0.18)
    fig.savefig(out / "collective-redundancy.png", dpi=175)
    plt.close(fig)
    samp = json.loads((data / "sampling.json").read_text())
    fig, ax = plt.subplots(figsize=(7.9, 4), layout="constrained")
    ticks = []
    for i, r in enumerate(samp["cases"]):
        v = r["methods"]["MPS8"]["4"]["draws"]
        means = [np.mean([s[k] for s in v]) for k in ["se", "corrected_se"]]
        ax.plot([i, i], means, c="#a1a7ab", lw=2)
        for val, m, c, lab in zip(
            means, ["s", "o"], ["#92663c", "#167365"], ["Full score", "Window residual"]
        ):
            ax.plot(i, val, m, c=c, label=lab if i == 0 else None, ms=7)
        w, seed, shape, _, _ = r["key"]
        ticks.append(f"{w} bridges\n{shape}\n{seed}")
    ax.set(
        xticks=np.arange(len(ticks)),
        xticklabels=ticks,
        yscale="log",
        ylabel="Mean estimated standard error (nats)",
        title="Sampling the residual after four-bridge conditioning",
    )
    ax.legend(frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(out / "residual-sampling.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    main(args.data, args.out or args.data)
