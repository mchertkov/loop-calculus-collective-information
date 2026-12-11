"""Independent explicit path enumeration and original physical-spin tests."""

from itertools import product
from laws import *
from exteriors import Grid, Blocks
from boundary import original_cut
from time import process_time
import json


def checks():
    rng = np.random.default_rng(141)
    seq = [rng.uniform(0.01, 1, (l, 4, r)) for l, r in [(1, 2), (2, 3), (3, 2), (2, 1)]]
    weights = np.zeros((4, 4, 4, 4, 2, 3, 2))
    for ix in np.ndindex(weights.shape):
        path = (0, *ix[4:], 0)
        weights[ix] = np.prod(
            [seq[i][path[i], v, path[i + 1]] for i, v in enumerate(ix[:4])]
        )
    weights /= weights.sum()
    gap = 0.0
    for k in range(1, 5):
        q = bounds(seq, k, True)
        for mode, n in enumerate([2, 2, 4]):
            totals = np.zeros(2)
            full = np.zeros((n,) * 4)
            for ix in np.ndindex(weights.shape):
                sy = tuple(
                    (v // 2 if mode == 0 else v % 2 if mode == 1 else v) for v in ix[:4]
                )
                full[sy] += weights[ix]
            for i in range(4):
                j = max(0, i - k + 1)
                table = np.zeros(
                    (1 if j == 0 else weights.shape[j + 3], n ** (i - j), n)
                )
                for ix in np.ndindex(weights.shape):
                    sy = [
                        (v // 2 if mode == 0 else v % 2 if mode == 1 else v)
                        for v in ix[j : i + 1]
                    ]
                    past = 0
                    for v in sy[:-1]:
                        past = past * n + v
                    table[ix[j + 3] if j else 0, past, sy[-1]] += weights[ix]
                totals += [
                    cond_entropy(table.reshape(-1, n)),
                    cond_entropy(table.sum(0)),
                ]
            gap = max(gap, max(abs(totals - q["entropy"][mode])))
            assert totals[0] - 1e-12 <= entropy(full) <= totals[1] + 1e-12
    assert gap < 1e-11
    # Independent original column recursion vs coarse cores, every assignment and all intervals.
    H, V, h, g = generate("II", 8, 13001, 0.65, "irregular")
    cut = original_cut(H, V, h, g["col_cuts"][1])
    grid = Grid(H, V, h, g)
    a, b = grid.mps(8)
    eq = max(np.max(abs(expand(x) - y)) for x, y in [(a, cut.U), (b, cut.V)])
    p = interval(cut, [0, 1])
    tables = []
    for size in [1, 2]:
        block = Blocks(grid, size)
        block.calibrate()
        tables.append(np.max(abs(block.band(0, 2, cut.J) - p)))
    H, V, h, g = generate("II", 16, 13073, 1.1, "irregular")
    cut = original_cut(H, V, h, g["col_cuts"][2])
    grid = Grid(H, V, h, g)
    block = Blocks(grid, 2)
    block.calibrate()
    tables.append(np.max(abs(block.band(0, 4, cut.J) - interval(cut, list(range(4))))))
    aa, bb = grid.mps(8)
    joint = join(aa, bb, cut.J)
    order_gap = max(
        abs(bounds(joint, k)["I_k"] - ex["I"])
        for k, ex in enumerate(exact_orders(cut, 4)[1], 1)
    )
    assert max(eq, order_gap, *tables) < 1e-10
    return dict(
        hidden_paths=weights.size,
        max_entropy_endpoint_error=gap,
        max_open_mass_gap=eq,
        full_band_assignment_errors=tables,
        max_signed_window_error=order_gap,
    )


if __name__ == "__main__":
    start = process_time()
    r = checks()
    r["cpu_s"] = process_time() - start
    print(json.dumps(r, indent=2))
