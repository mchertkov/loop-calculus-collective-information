"""Cost threshold chosen on released 16- and 20-bridge comparisons. Sparse midpoint cuts."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/information_refinement"))
import common_refine as core
from refine import TOL, adaptive_halves, baseline, portfolio, signed_window, weak


def solve(inp):
    H, V, h, geometry, col = inp
    stopped = weak(H[:, col - 1])
    if stopped:
        return stopped["I"], "physical coupling bound"
    width = len(geometry["row_cuts"]) - 1
    if width > 20:
        raise ValueError("outside the evaluated strong-cut width range")
    grid = core.Grid(H, V, h, geometry)
    left, right = grid.mps(8)
    if width <= 16:
        value = core.Cut(core.expand(left), core.expand(right), grid.J, 0).solve()["I"]
        return value, "full rank-eight entropy"
    _, _, record = adaptive_halves(grid.J, left, right, False)
    return record["I"], "variable windows on rank eight"


def compare(inp, method):
    if method == "simple":
        return solve(inp)
    if method == "variable":
        out = signed_window(inp)
    elif method == "portfolio":
        out = portfolio(inp)
    else:
        out = baseline(inp, method)
    return out["I"], out["kind"]
