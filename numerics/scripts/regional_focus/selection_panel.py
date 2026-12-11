from base import ROOT, np, generate, exact, solve_sparse, assess
from panel import DESIGN
from measure import run
from portfolio import fit, deploy, residual_trial
import json


def main(j):
    inputs = json.loads((ROOT / "results/regional_focus/sparse.json").read_text())["rows"]
    rules = j.call("calibration-only fit", lambda: fit(inputs))
    j.rows[-1]["rules"] = rules
    dest = j.path.with_name("policy.json")
    with dest.open("x") as f:
        json.dump(rules, f, indent=2)
    for seed in DESIGN["seeds_comparison"]:
        for L in (32, 64):
            for geo in ("regular", "irregular"):
                a = generate("II", L, seed, 0.65, geo)
                g = a[3]
                # Original cuts are hidden from the selector on the final draw.
                visible = (*a[:3], {} if seed == DESIGN["seeds_comparison"][-1] else g)
                meta = dict(
                    L=L,
                    seed=seed,
                    geometry=geo,
                    supplied=bool(visible[3]),
                    case=f"{seed}-{L}-{geo}",
                )
                z = j.call(
                    "independent evaluation reference",
                    lambda: solve_sparse(a, g["row_cuts"], g["col_cuts"])[0],
                    **meta,
                )
                for mode in ("feasible", "responsive"):
                    y, name, trace = j.call(mode, lambda: deploy(visible, rules, mode), **meta)
                    j.rows[-1].update(choice=name, trace=trace, metrics=assess(y, z))
    for family, L, strength in [
        ("I", 12, 1.5),
        ("III", 12, 0.03),
        ("I", 16, 3.5),
        ("III", 16, 0.18),
        ("I", 20, 1.5),
        ("III", 20, 0.18),
    ]:
        a = generate(family, L, 130113, strength)
        meta = dict(L=L, seed=130113, family=family, setting=strength)
        y, name, trace = j.call("fallback domain", lambda: deploy(a, rules), **meta)
        j.rows[-1].update(
            choice=name, trace=trace, finite=all(np.isfinite(x).all() for x in y.values())
        )
        if L <= 16:
            z = j.call("original positive transfer fallback check", lambda: exact(a), **meta)
            j.rows[-1]["metrics"] = assess(y, z)
        else:
            j.rows[-1]["reference"] = "feasibility only"
    for L, eps in [(8, 0.00005), (8, 0.003), (12, 0.03), (12, 0.18)]:
        a = generate("III", L, 130113, eps)
        z = j.call("residual selection reference", lambda: exact(a), L=L, eps=eps)
        y, name, gap = j.call("residual order refinement", lambda: residual_trial(a), L=L, eps=eps)
        j.rows[-1].update(choice=name, normalized_gap=gap, metrics=assess(y, z))


if __name__ == "__main__":
    run(main)
