"""Static public comparator recipes returning physical outputs at matched geometry."""

import numpy as np
from boundary import original_cut, physical_mps_cut, sparse_cut
from base import source
from clamped_bp import clamped_bp
from marginals import physical_marginals, marginals, probability_tables
from windows import windows


def solve(H, V, h, task, policy):
    col = policy["cut_column"]
    g = {k: policy[k] for k in ("row_cuts", "col_cuts") if k in policy}
    # Validate support by data rather than trusting an island label.
    sparse = False
    if g:
        from regions import sparse_reference

        a, b = sparse_reference(H, V, g["row_cuts"], g["col_cuts"])
        sparse = np.array_equal(a, H) and np.array_equal(b, V)
    name = policy["method"]
    rank = policy.get("rank", 8)
    pairs = policy["pairs"]
    out = {}
    if task in ("MI", "joint"):
        if name == "clamped-BP":
            cut = clamped_bp(H, V, h, col)
        elif name == "exact":
            cut = sparse_cut(H, V, h, g, col) if sparse else original_cut(H, V, h, col)
        elif name in ("window", "corrected-window"):
            cut = windows(
                H,
                V,
                h,
                g,
                col,
                2,
                tiles=sparse,
                rank=1 if name == "corrected-window" else None,
            )
        elif name == "MPS":
            cut = (
                sparse_cut(H, V, h, g, col, rank=rank)
                if sparse
                else physical_mps_cut(H, V, h, col, rank)
            )
        else:
            raise ValueError("no calibrated physical cut law for this baseline")
        val = cut.solve()
        out.update(I=val["I"], F=val["F"])
        if task == "MI":
            return {"I": out["I"]}
    if task == "scalar" and name == "exact":
        # Historical exact contraction on original or eliminated grid.
        mark = source("conventional").solve(
            H, V, h, "F", {**g, "method": "exact_coarse" if sparse else "transfer"}
        )
        return {"F": mark["F"]}
    if name == "exact":
        m = (marginals if sparse else physical_marginals)((H, V, h, g), pairs)
    elif name in ("MPS", "GBP", "BP"):
        method = {"GBP": "gbp", "BP": "bp"}.get(name) or (
            "coarse_mps" if sparse else "mps"
        )
        params = {**g, "method": method, "rank": rank}
        runner = source("conventional").solve
        mark = runner(H, V, h, "F" if task == "scalar" else "full", params)
        if task == "scalar":
            return {"F": mark["F"]}
        shifted = {}
        long = {}
        for ia, ja in pairs:
            i, j = tuple(ia), tuple(ja)
            if j not in shifted:
                hs = h.copy()
                hs[j] += 0.5
                shifted[j] = runner(H, V, hs, "Fm", params)["m"]
            mi = shifted[j][i]
            long[i, j] = mi * mark["m"][j] + (mi - mark["m"][i]) / np.tanh(0.5)
        m = probability_tables(mark, long)
    else:
        raise ValueError("baseline provides MI only")
    m["longer"] = [dict(i=i, j=j, probabilities=p) for (i, j), p in m["longer"].items()]
    if task == "joint":
        out.update({k: m[k] for k in ("singleton", "horizontal", "vertical", "longer")})
    else:
        out = {k: m[k] for k in ("singleton", "horizontal", "vertical", "longer")}
    return out
