"""JSON stdin/stdout entry point for a physical cut or the full local marginal contract."""

import json
import sys
from time import perf_counter
from boundary import np, original_cut, sparse_cut, physical_mps_cut
from marginals import physical_marginals, marginals
from windows import windows


def infer(packet):
    H, V, h = (np.asarray(packet[k], dtype=float) for k in ("H", "V", "h"))
    g = packet.get("geometry", {})
    method = packet["method"]
    if packet["task"] == "marginals":
        pairs = packet.get("pairs", [])
        if method == "physical":
            out = physical_marginals((H, V, h, g), pairs)
        elif method == "regional":
            out = marginals((H, V, h, g), pairs, packet.get("order"))
        else:
            raise ValueError("unknown marginal method")
        out["longer"] = [
            dict(i=i, j=j, probabilities=v) for (i, j), v in out["longer"].items()
        ]
        return out
    if packet["task"] != "MI":
        raise ValueError("unknown inference task")
    col = packet["cut_column"]
    start = perf_counter()
    if method == "physical":
        cut = original_cut(H, V, h, col)
    elif method == "regional":
        cut = sparse_cut(H, V, h, g, col)
    elif method == "physical-MPS":
        cut = physical_mps_cut(H, V, h, col, packet["rank"])
    elif method == "coarse-MPS":
        cut = sparse_cut(H, V, h, g, col, rank=packet["rank"])
    elif method in ("windows", "tile-windows"):
        cut = windows(
            H,
            V,
            h,
            g,
            col,
            packet["order"],
            tiles=method == "tile-windows",
            rank=packet.get("rank"),
        )
    else:
        raise ValueError("unknown cut method")
    build = perf_counter() - start
    rows = []
    for strength in packet.get("strengths", [1.0]):
        start = perf_counter()
        v = cut.solve(strength)
        rows.append(dict(t=strength, **v, kernel_seconds=perf_counter() - start))
    return dict(build_seconds=build, cut_width=len(cut.J), rows=rows)


if __name__ == "__main__":
    json.dump(
        infer(json.load(sys.stdin)),
        sys.stdout,
        allow_nan=False,
        default=lambda x: x.tolist(),
    )
