"""Build paper tables from archived receipts, with a single numeric source for each figure."""

import hashlib
import json
import os
from pathlib import Path
from statistics import median
from compare import ROOT, OUT

used = {}


def data(path):
    relative = Path("results") / (path + ".json")
    p = (
        OUT / relative.name
        if path.startswith("scientific_consolidation/")
        else ROOT / relative
    )
    used[str(relative)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_bytes())


def policy_summary(fresh):
    prefix = "scientific_consolidation" if fresh else "information_refinement"
    scores = data(prefix + "/scores")["cases"]
    predictions = {tuple(r["key"]): r for r in data(prefix + "/predictions")}
    records = []
    for row in scores:
        key = row["key"]
        pred = predictions[tuple(key)]["methods"]
        for policy in [
            "simple",
            "MPS8-full",
            "MPS8-4",
            "MPS8-6",
            "MPS8-8",
            "variable",
            "portfolio",
        ]:
            if fresh:
                err = row["errors"][policy]
                cpu = pred[policy]["kernel_cpu_s"]
                rss = pred[policy]["peak_MiB"]
                wall = pred[policy]["cold_wall_s"]
                source = pred[policy].get("route", "refused")
            else:
                code = "variable8" if policy == "variable" else policy
                if policy == "simple":
                    code = "MPS8-full" if key[-1] > 1 and key[0] <= 16 else "variable8"
                s = row["methods"][code]
                err, cpu = s["error"], s["cpu"]
                rss = wall = None
                source = pred[code]["kind"]
            records.append(
                dict(
                    key=key,
                    policy=policy,
                    route=source,
                    error=err,
                    cpu=cpu,
                    cold_wall=wall,
                    peak_MiB=rss,
                )
            )
    summary = []
    for name in dict.fromkeys(r["policy"] for r in records):
        rr = [r for r in records if r["policy"] == name]
        strong = [r for r in rr if r["key"][-1] > 1]
        passed = lambda rows: sum(
            r["error"] is not None and abs(r["error"]) <= 0.001 for r in rows
        )
        summary.append(
            dict(
                method=name,
                passed_all=passed(rr),
                passed_strong=passed(strong),
                refused=sum(r["error"] is None for r in rr),
                max_strong_error=max(
                    abs(r["error"]) for r in strong if r["error"] is not None
                ),
                strong_cpu=sum(r["cpu"] for r in strong),
                all_cpu=sum(r["cpu"] for r in rr),
                strong_cold_wall=sum(r["cold_wall"] for r in strong) if fresh else None,
                peak_MiB=max(r["peak_MiB"] for r in rr) if fresh else None,
            )
        )
    return dict(methods=summary, cases=records)


def joint_summary():
    raw = data("scientific_consolidation/joint-public") + data(
        "scientific_consolidation/joint-comparators"
    )
    rows = []
    for cid, method in dict.fromkeys((r["case"], r["method"]) for r in raw):
        group = [r for r in raw if (r["case"], r["method"]) == (cid, method)]
        r = group[0]
        rows.append(
            dict(
                case=cid,
                method=method,
                mi_error=r["I_error"],
                site_half_L1=r["singleton"]["max_TV"],
                pair_half_L1=max(r[k]["max_TV"] for k in ("horizontal", "vertical")),
                crossing_half_L1=r["seam_disagreement_TV"],
                negative=r["negative_cells"],
                median_cpu=median(g["cpu_s"] for g in group),
                peak_MiB=max(g["peak_MiB"] for g in group),
                median_worker_wall=median(g["job_wall_s"] for g in group),
            )
        )
    return rows


def collect():
    imp = data("collective_information/public/imported")
    cdl = data("comparative_loops/classical")["cdl"]
    markers = data("comparative_loops/figure-points")["cdl"]
    points = [
        dict(
            **r,
            published_single=marker["single"],
            published_single_pixel=marker["ordinate_uncertainty"],
        )
        for r, marker in zip(cdl, markers)
    ]
    exact = [
        r
        for r in data("boundary_entropy/exact")
        if r["key"][1] == 13073 and r["key"][-1] == 1.75
    ]
    orders = [
        dict(
            shape=r["key"][2],
            k=a["k"],
            physical=r["physical_I"],
            window_I=a["I"],
            difference=a["I"] - r["physical_I"],
            excess=a["excess"],
        )
        for r in exact
        for a in r["orders"]
    ]
    coupled = [
        dict(
            shape=r["key"][2],
            I=r["physical_I"],
            sum_bridge_I=r["orders"][0]["I"],
            TC=r["TC"],
        )
        for r in exact
    ]
    tangent = []
    for i in [0, 1, 6]:
        d = data("information_refinement/curvature-" + str(i))
        for r in d["rows"]:
            tangent.append(
                dict(
                    width=d["key"][0],
                    shape=d["key"][2],
                    update=r["update"],
                    initial=r["tangent"][0],
                    mid=r["tangent"][1],
                    end=r["tangent"][-1],
                    finite=r["finite"],
                    integrated=r["simpson"],
                )
            )
    small = data("information_refinement/small-controls")
    env = next(
        r
        for r in data("boundary_entropy/environments")
        if r["key"] == [16, 13073, "irregular", 1.1, 1.75]
    )
    intervals = []
    for name in ["dimer", "MPS8-Markov3"]:
        m = env["methods"][name]
        for e in m["estimate"]:
            intervals.append(
                dict(
                    law=name,
                    k=e["k"],
                    lo=e["I_interval"][0],
                    hi=e["I_interval"][1],
                    represented=m["represented_I"],
                    physical=env["truth"],
                )
            )
    return dict(
        gbp=imp,
        cdl=points,
        joint=joint_summary(),
        bridge=coupled,
        entropy=orders,
        fresh=policy_summary(True),
        retrospective=policy_summary(False),
        response=tangent,
        parity=small["stationary_parity"],
        response_fd=small["max_response_or_fd_gap"],
        intervals=intervals,
    )


def fmt(x):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.6g}"
    if isinstance(x, list):
        return ", ".join(fmt(v) for v in x)
    return str(x)


def markdown(d):
    out = [
        "# Numerical tables",
        "",
        "All logarithms are natural. Timing and memory definitions accompany the [report](../../docs/scientific_consolidation/report.md).",
        "",
    ]

    def table(title, rows, cols):
        out.extend(
            [
                "## " + title,
                "",
                "| " + " | ".join(cols) + " |",
                "|" + "---|" * len(cols),
            ]
        )
        out.extend("| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows)
        out.append("")

    table(
        "1 · Villain finite fields, 5 × 5",
        d["gbp"]["verification"]["finite_field"],
        ["method", "F_per_site", "m_mae", "q_mae"],
    )
    table(
        "1 · Full two-layer reconstruction, 3 × 3",
        d["gbp"]["verification"]["full"],
        ["model", "F_gap", "gradient_gap"],
    )
    table(
        "1 · Entropy at compatible beliefs",
        [d["gbp"]["compatible_entropy"]],
        ["H3", "H2", "shared_edge_MI", "shared_edges"],
    )
    table(
        "2 · Frobenius-normalized opened CDL transfer",
        [
            dict(
                alpha=r["alpha"],
                method=f"MPS {x['rank']}",
                error=x["error"],
                cost=x["leading_cost"],
            )
            for r in d["cdl"]
            for x in r["rows"]
        ]
        + [
            dict(alpha=r["alpha"], method=lab, error=r[err], cost=r[cost])
            for r in d["cdl"]
            for lab, err, cost in [
                ("one face (unit weight)", "one_face_error", "single_cost"),
                ("both faces", "two_face_error", "double_cost"),
            ]
        ],
        ["alpha", "method", "error", "cost"],
    )
    table("3 · Public joint physical outputs", d["joint"], list(d["joint"][0]))
    table(
        "4 · Physical and independent-bridge information",
        d["bridge"],
        list(d["bridge"][0]),
    )
    table(
        "5 · Connected conditional entropy at fixed exact exterior",
        d["entropy"],
        list(d["entropy"][0]),
    )
    for k in ["retrospective", "fresh"]:
        table(
            "6 · " + k + " policy comparison", d[k]["methods"], list(d[k]["methods"][0])
        )
    table("7 · Response along memory tilts", d["response"], list(d["response"][0]))
    table("7 · Enumerated parity example", [d["parity"]], list(d["parity"]))
    table("8 · Positive-law bounds", d["intervals"], list(d["intervals"][0]))
    return "\n".join(out)


if __name__ == "__main__":
    d = collect()
    out = Path(os.environ.get("ACADI_FIGURE_TABLES", OUT))
    out.mkdir(parents=True, exist_ok=True)
    (out / "paper-data.json").write_text(
        json.dumps(dict(evidence=d, input_sha256=used), indent=1, allow_nan=False)
        + "\n"
    )
    (out / "paper-tables.md").write_text(markdown(d))
