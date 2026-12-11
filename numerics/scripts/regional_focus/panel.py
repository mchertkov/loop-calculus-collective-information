"""Public sparse comparison and measured short- and long-range response diagnostics."""

from base import ROOT, np, generate, solve_sparse, joint, baseline, source, assess
from rectangle import solve
from regions import partition
from measure import run
import json

DESIGN = json.loads((ROOT / "configs/regional_focus/public.json").read_bytes())


def diagnostic(a):
    H, V, h, g = a
    rr, cc = partition(H, V, h, g)
    i = (len(rr) - 4) // 2
    j = (len(cc) - 4) // 2
    r, s = rr[i], rr[i + 3]
    c, d = cc[j], cc[j + 3]
    gr = dict(row_cuts=[t - r for t in rr[i : i + 4]], col_cuts=[t - c for t in cc[j : j + 4]])
    direction = np.zeros((s - r, d - c))
    origin = ((rr[i] + rr[i + 1]) // 2 - r, cc[j + 1] - 1 - c)
    direction[origin] = 1
    x = solve(
        H[r:s, c : d - 1], V[r : s - 1, c:d], h[r:s, c:d], "Cv", {**gr, "v": direction, "k": 3}
    )
    endpoints = [
        ((rr[i + di] + rr[i + di + 1]) // 2 - r, cc[j + dj + 1] - 1 - c)
        for di, dj in [(2, 0), (1, 1), (0, 2)]
    ]
    return float(np.median([abs(x["Cv"][p]) for p in endpoints]))


def far_response(a, target):
    H, V, h, g = a
    rr, cc = partition(H, V, h, g)
    centers = {
        (i, j): ((r + s) // 2, d - 1)
        for i, (r, s) in enumerate(zip(rr, rr[1:]))
        for j, (c, d) in enumerate(zip(cc, cc[1:]))
    }
    vals = {k: [] for k in (1, 3, 5)}
    nr, nc = len(rr) - 1, len(cc) - 1
    for key in [(nr // 3, nc // 3), (2 * nr // 3, 2 * nc // 3)]:
        ij = centers[key]
        h2 = h.copy()
        h2[ij] += 0.35
        m = joint(H, V, h2, dict(row_cuts=rr, col_cuts=cc), "Fm")["m"]
        t = np.tanh(0.35)
        cov = (m - target["m"]) * (1 + t * target["m"][ij]) / t
        for (i, j), p in centers.items():
            k = abs(i - key[0]) + abs(j - key[1])
            if k in vals:
                vals[k].append(float(cov[p]))
    return vals


def candidate(name, a, task="full"):
    H, V, h, g = a
    if name.startswith("rect"):
        return solve(H, V, h, task, {**g, "k": int(name[4:])})
    if name.startswith("rank"):
        return baseline(a, "coarse_mps", task, rank=int(name[4:]))
    if name == "joint":
        rr, cc = partition(H, V, h, g)
        return joint(H, V, h, dict(row_cuts=rr, col_cuts=cc), task)
    if name == "window7":
        source("public_t16_syntax")
        return source("t36").solve(H, V, h, task, dict(**g, width=7, max_states=524288))
    if name == "original7":
        return baseline(a, "coarse_rect", task, k=7)
    if name == "physical8":
        return baseline(a, "mps", task, rank=8)
    raise KeyError(name)


def panel(j):
    seeds = DESIGN["seeds_calibration"] + DESIGN["seeds_comparison"]
    for seed in seeds:
        for L in DESIGN["sparse_primary"]["widths"]:
            for geo in ("regular", "irregular"):
                case = f"{seed}-{L}-{geo}"
                a = generate("II", L, seed, 0.65, geo)
                meta = dict(
                    case=case,
                    seed=seed,
                    L=L,
                    geometry=geo,
                    split="calibration" if seed in seeds[:3] else "comparison",
                )
                z = j.call(
                    "independent positive joint reference",
                    lambda: solve_sparse(a, a[3]["row_cuts"], a[3]["col_cuts"])[0],
                    **meta,
                )
                j.rows[-1]["F"] = z["F"]
                d = j.call("patch response", lambda: diagnostic(a), **meta)
                j.rows[-1]["indicator"] = d
                vals = j.call("whole-model port probe", lambda: far_response(a, z), **meta)
                j.rows[-1]["signed_by_distance"] = vals
                for name in (
                    "rect3",
                    "rect5",
                    "rect7",
                    "window7",
                    "joint",
                    "rank2",
                    "rank4",
                    "rank8",
                    "original7",
                    "physical8",
                ):
                    if name == "original7" and geo != "regular":
                        continue
                    tasks = ["Fm"] if name == "original7" else ["full"]
                    if seed == seeds[3] and name not in ("original7", "physical8"):
                        tasks += ["F", "Fm"]
                    for task in tasks:
                        out = j.call(name, lambda: candidate(name, a, task), task=task, **meta)
                        if task == "full":
                            metrics = assess(out, z)
                        else:
                            metrics = dict(F_per_site=abs(out["F"] - z["F"]) / L**2)
                            if task == "Fm":
                                metrics["site_MAE"] = np.mean(abs(out["m"] - z["m"]))
                        j.rows[-1]["metrics"] = metrics
                print(case, flush=True)


if __name__ == "__main__":
    run(panel)
