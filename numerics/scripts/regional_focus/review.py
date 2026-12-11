"""Generate numerical tables and a compact research figure from fixed public receipts."""

from base import ROOT, np
from portfolio import risk
from measure import run
from pathlib import Path
from statistics import median
from collections import Counter
import json
import sys


def med(rows, fn):
    return median(fn(x) for x in rows)


def fmt(x):
    return f"{x:.3g}" if isinstance(x, (float, np.floating)) else str(x)


def table(names, rows):
    return "\n".join(
        ["| " + " | ".join(names) + " |", "|" + "|".join(["---"] * len(names)) + "|"]
        + ["| " + " | ".join(map(fmt, x)) + " |" for x in rows]
    )


def results(j):
    p = j.path.parent
    read = lambda name: json.loads((p / (name + ".json")).read_text())["rows"]
    sparse, selection, stress, dense, deploy = [
        read(name) for name in ("sparse", "selection", "bridge-stress", "dense", "deployment")
    ]
    core = [r for r in sparse if r.get("task") == "full"]
    text = [
        "# Public development tables",
        "Single-core CPU seconds are measured on the development Mac. Sparse medians use six seeds per width and geometry. The policy fits used only the three named calibration seeds. T3 requires all applicable errors to meet their own threshold. Single predictions and failures are kept in the linked JSON receipts.",
        "## Bounded rectangles and compression",
    ]
    rows = []
    for L in (32, 64):
        for geo in ("regular", "irregular"):
            for n in (
                "rect3",
                "rect5",
                "rect7",
                "window7",
                "joint",
                "rank2",
                "rank4",
                "rank8",
                "physical8",
            ):
                x = [r for r in core if (r["L"], r["geometry"], r["label"]) == (L, geo, n)]
                rows.append(
                    [
                        L,
                        geo,
                        n,
                        med(x, lambda r: r["cpu_s"]),
                        med(x, lambda r: r["metrics"]["F_per_site"]),
                        med(x, lambda r: r["metrics"]["m"]["mean"]),
                        med(x, lambda r: r["metrics"]["q"]["mean"]),
                        med(x, lambda r: r["metrics"]["connected_neighbor"]["mean"]),
                        max(r["metrics"]["q"]["maximum"] for r in x),
                        sum(risk(r["metrics"]) <= 1 for r in x),
                    ]
                )
    text.append(
        table(
            [
                "Width",
                "Geometry",
                "Method",
                "Kernel s",
                "Abs ΔF / site",
                "Site MAE",
                "Bond MAE",
                "Connected MAE",
                "Worst bond",
                "Pass / 6",
            ],
            rows,
        )
    )
    rows = []
    for r in sparse:
        if r.get("seed") != 130111 or "task" not in r:
            continue
        m = r["metrics"]
        rows.append(
            [
                r["L"],
                r["geometry"],
                r["label"],
                r["task"],
                r["cpu_s"],
                m["F_per_site"],
                m["m"]["mean"] if "m" in m else m.get("site_MAE", "—"),
                m["q"]["mean"] if "q" in m else "—",
            ]
        )
    text.extend(
        [
            "## Matched output contracts on one comparison draw",
            "Each row is a separately timed request. The field-only original uses its registered regular geometry. The physical MPS comparison was measured on full output.",
            table(
                [
                    "Width",
                    "Geometry",
                    "Method",
                    "Output",
                    "CPU s",
                    "Abs ΔF / site",
                    "Site MAE",
                    "Bond MAE",
                ],
                rows,
            ),
        ]
    )
    comparison = [r for r in core if r["split"] == "comparison"]
    cases = sorted({r["case"] for r in comparison})
    frontier = []
    for case in cases:
        basis = [r for r in comparison if r["case"] == case]
        feasible = [r for r in basis if risk(r["metrics"]) <= 1]
        winner = min(feasible, key=lambda r: r["cpu_s"])
        nondom = [
            r["label"]
            for r in basis
            if not any(
                s["cpu_s"] <= r["cpu_s"]
                and risk(s["metrics"]) <= risk(r["metrics"])
                and (s["cpu_s"] < r["cpu_s"] or risk(s["metrics"]) < risk(r["metrics"]))
                for s in basis
            )
        ]
        frontier.append(
            dict(
                case=case,
                T3_fastest=winner["label"],
                seconds=winner["cpu_s"],
                normalized_error_frontier=nondom,
            )
        )
    (p / "frontiers.json").write_text(json.dumps(frontier, indent=2) + "\n")
    rows = []
    for n in sorted({r["label"] for r in comparison}):
        x = [r for r in comparison if r["label"] == n]
        rows.append(
            [n, len(x), sum(risk(r["metrics"]) <= 1 for r in x), sum(r["cpu_s"] for r in x)]
        )
    for n in ("feasible", "responsive"):
        x = [r for r in selection if r["label"] == n]
        rows.append(
            [n, len(x), sum(risk(r["metrics"]) <= 1 for r in x), sum(r["cpu_s"] for r in x)]
        )
    geo = [r for r in deploy if r["label"] == "geometry-only primary ablation"]
    # Source, coefficients and actual chosen method are identical to the static run.
    verified = {
        r["case"]: r
        for r in comparison
        if any(t["case"] == r["case"] and t["choice"] == r["label"] for t in geo)
    }
    rows.append(
        [
            "geometry only",
            len(geo),
            sum(risk(r["metrics"]) <= 1 for r in verified.values()),
            sum(r["cpu_s"] for r in geo),
        ]
    )
    rows.append(
        [
            "retrospective fastest at T3",
            len(frontier),
            len(frontier),
            sum(r["seconds"] for r in frontier),
        ]
    )
    text += [
        "## Fixed and adaptive policies on the twelve comparison cases",
        table(["Policy", "Returned", "T3 passes", "Total kernel s"], rows),
        "The realized oracle times come from the static-method timing panel. The live policy timings are independent repeats and can occasionally be lower on the same method. The geometry ablation obtains accuracy from the identical method, coefficients and choice in the original panel. [Per-case frontiers](frontiers.json)",
    ]
    rows = []
    for e in (0.25, 0.95):
        for n in ("responsive", "geometry only", "progressive", "rect7", "rank4", "rank8", "joint"):
            x = [r for r in stress if r.get("label") == n and r["bridge"] == e]
            rows.append(
                [
                    e,
                    n,
                    len(x),
                    sum(risk(r["metrics"]) <= 1 for r in x),
                    sum(r["cpu_s"] for r in x),
                    str(dict(Counter(r["choice"] for r in x))),
                ]
            )
    text += [
        "## Fixed-rule bridge perturbations at width 32",
        table(["Bridge", "Policy", "Cases", "T3 passes", "Total s", "Choices"], rows),
    ]
    rows = []
    for L in (8, 12):
        for eps in (0.03, 0.18):
            group = [r for r in dense if r["L"] == L and r["eps"] == eps]
            for n in dict.fromkeys(r["label"] for r in group):
                attempts = [r for r in group if r["label"] == n]
                x = [r for r in attempts if "metrics" in r]
                if not x and "reference" not in n and n != "original physical transfer":
                    rows.append(
                        [
                            L,
                            eps,
                            n,
                            0,
                            len(attempts),
                            sum(r["cpu_s"] for r in attempts),
                            "—",
                            "—",
                            "—",
                        ]
                    )
                if not x:
                    continue
                m = lambda r: r["metrics"]
                rows.append(
                    [
                        L,
                        eps,
                        n,
                        len(x),
                        len(attempts),
                        med(attempts, lambda r: r["cpu_s"]),
                        med(x, lambda r: m(r)["F_per_site"]),
                        med(x, lambda r: m(r)["m"]["mean"] if "m" in m(r) else m(r)["m_mean"]),
                        med(x, lambda r: m(r)["q"]["mean"]) if "q" in m(x[0]) else "—",
                    ]
                )
    text += [
        "## Dense seams",
        table(
            [
                "Width",
                "Extra seam scale",
                "Method",
                "Scored",
                "Tried",
                "CPU s per attempt¹",
                "F error / site",
                "Site MAE",
                "Bond MAE",
            ],
            rows,
        ),
        "¹ For the all-refusal rows the CPU cell gives total rejected work. The two-level hybrid returns only F and site means. Direct two-edge restoration reports moments of the partially restored physical model. Taylor methods report derivatives of their named scalar approximation.",
    ]
    rows = []
    for L, g in ((32, "regular"), (64, "regular"), (64, "irregular")):
        for n in ("rectangle", "joint", "rank4", "responsive"):
            for task in ("F", "Fm", "full"):
                x = [
                    r
                    for r in deploy
                    if r["label"] == "fresh CLI"
                    and (r["L"], r["geometry"], r["method"], r["task"]) == (L, g, n, task)
                ]
                cold = [r for r in x if r["count"] == 1]
                bat = [r for r in x if r["count"] == 9]
                times = [r["complete_cpu_s"] for r in cold]
                rows.append(
                    [
                        L,
                        g,
                        n,
                        task,
                        len(cold),
                        med(cold, lambda r: r["receipt"]["queries"][0]["kernel_s"]),
                        median(times),
                        min(times),
                        max(times),
                        bat[0]["amortized_cpu_s"] if bat else "—",
                    ]
                )
    text += [
        "## Single-process cold and nine changed-field queries",
        table(
            [
                "Width",
                "Geometry",
                "Solver",
                "Output",
                "Cold repetitions",
                "Kernel",
                "Cold median",
                "Cold min",
                "Cold max",
                "Amortized full",
            ],
            rows,
        ),
    ]
    (p / "tables.md").write_text("\n\n".join(text) + "\n")
    return sparse, frontier


def figure(sparse, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9), layout="constrained")
    colors = {
        "rect3": "#91b7ab",
        "rect5": "#528d78",
        "rect7": "#126951",
        "window7": "#d29742",
        "joint": "#533582",
        "rank4": "#277da5",
        "rank8": "#475a66",
    }
    labels = {
        "rect3": "Rect. 3",
        "rect5": "Rect. 5",
        "rect7": "Rect. 7",
        "window7": "Strip 7",
        "joint": "Exact joint",
        "rank4": "MPS4",
        "rank8": "MPS8",
    }
    for ax, geo, title in zip(
        axes, ("regular", "irregular"), ("A   Regular islands, 64²", "B   Irregular islands, 64²")
    ):
        group = [
            r for r in sparse if r.get("task") == "full" and r["L"] == 64 and r["geometry"] == geo
        ]
        for n, col in colors.items():
            rs = [r for r in group if r["label"] == n]
            y = [risk(r["metrics"]) for r in rs]
            x = [r["cpu_s"] for r in rs]
            ax.scatter(x, y, s=11, c=col, alpha=0.42)
            ax.scatter(
                median(x), median(y), s=45, c=col, marker="D", edgecolors="white", linewidths=0.45
            )
        ax.set(xscale="log", yscale="log", xlabel="Full-output kernel CPU seconds", title=title)
        ax.axhline(1, color="#777", ls=":", lw=1)
        ax.grid(axis="y", alpha=0.18)
        ax.set_ylim(1e-8, 1e6)
    axes[0].set_ylabel("Joint error divided by T3 target")
    ax = axes[2]
    cases = {r["case"]: r for r in sparse if r["label"] == "whole-model port probe"}
    for geo, col, marker in (("regular", "#277da5", "o"), ("irregular", "#a64c32", "s")):
        pts = [
            r
            for r in sparse
            if r.get("task") == "full" and r["label"] == "rect7" and r["geometry"] == geo
        ]
        ax.scatter(
            [median(abs(v) for v in cases[r["case"]]["signed_by_distance"]["5"]) for r in pts],
            [r["metrics"]["q"]["mean"] for r in pts],
            s=31,
            c=col,
            marker=marker,
            alpha=0.75,
            label=geo.capitalize(),
        )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Median absolute port covariance\nat coarse distance five",
        ylabel="Rect. 7 mean bond error",
        title="C   Measured physical range",
    )
    ax.legend(frameon=False, fontsize=8)
    handles = [
        Line2D([], [], ls="", marker="D", color=v, label=labels[k]) for k, v in colors.items()
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=7, frameon=False)
    dest.mkdir(parents=True, exist_ok=True)
    for fmt_ in ("pdf", "png"):
        fig.savefig(dest / ("public_frontiers." + fmt_), dpi=180, bbox_inches="tight")
    plt.close(fig)


def main(j):
    sparse, frontier = j.call("summarize public evidence", lambda: results(j))
    dest = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "figures/regional_focus"
    j.call("render public scientific figure", lambda: figure(sparse, dest))


if __name__ == "__main__":
    run(main)
