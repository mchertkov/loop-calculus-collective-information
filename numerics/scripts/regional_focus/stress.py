"""Post-calibration bridge-strength intervention. The stored decision thresholds stay fixed."""

import json
from base import ROOT, np, generate, solve_sparse, assess
from panel import candidate, DESIGN
from regions import partition
from portfolio import deploy, risk
from measure import run


def progressive(a):
    # A strict difference of successive approximations is only an indicator.
    # Shared target across the three observables. All intermediate work is charged.
    trace = []
    for family, schemes in [
        ("rectangle", ["rect3", "rect5", "rect7"]),
        ("rank", ["rank2", "rank4", "rank8"]),
    ]:
        last = None
        for method in schemes:
            y = candidate(method, a)
            if last is not None:
                gap = risk(assess(y, last))
                trace.append([method, gap])
                if gap <= 1:
                    return y, method, trace
            last = y
    return candidate("joint", a), "joint", trace


def main(j):
    rules = json.loads((ROOT / "results/regional_focus/policy.json").read_text())
    for seed in DESIGN["seeds_comparison"]:
        for geo in ("regular", "irregular"):
            for bridge in (0.25, 0.95):
                L = 32
                a = generate("II", L, seed, bridge, geo)
                g = a[3]
                meta = dict(seed=seed, L=L, geometry=geo, bridge=bridge)
                ref = j.call(
                    "independent joint reference",
                    lambda: solve_sparse(a, g["row_cuts"], g["col_cuts"])[0],
                    **meta,
                )
                for mode in (
                    "responsive",
                    "geometry only",
                    "progressive",
                    "rect7",
                    "rank4",
                    "rank8",
                    "joint",
                ):
                    if mode == "progressive" and seed != DESIGN["seeds_comparison"][0]:
                        continue

                    def calc():
                        if mode == "responsive":
                            return deploy(a, rules, mode)
                        if mode == "progressive":
                            return progressive(a)
                        name = mode
                        if mode == "geometry only":
                            rr, cc = partition(*a)
                            name = (
                                "rect7"
                                if np.all(np.diff(rr) == 4) and np.all(np.diff(cc) == 4)
                                else "joint"
                            )
                        return candidate(name, a), name, []

                    y, name, trace = j.call(mode, calc, **meta)
                    j.rows[-1].update(choice=name, trace=trace, metrics=assess(y, ref))


if __name__ == "__main__":
    run(main)
