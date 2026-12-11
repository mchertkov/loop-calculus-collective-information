"""Exact 20-bridge control. Use a single live binary frontier with one vertical bond."""

from study import *
from exteriors import gate


def exact_halves(grid):
    if grid.w > 20:
        raise ValueError("exact audit has a 20-bridge memory cap")

    def side(order, reverse):
        frontier = np.ones((1 << grid.w, 1))
        for j in order:
            for i in range(grid.w):
                t = grid.nodes[i, j].transpose(
                    (3, 2, 0, 1) if reverse else (2, 3, 0, 1)
                )
                if j != order[-1]:
                    t = np.moveaxis(
                        np.moveaxis(t, 1, -1) @ gate(grid.hj[i, j - int(reverse)]),
                        -1,
                        1,
                    )
                if i == 0:
                    t = t.sum(2, keepdims=True)
                if i + 1 < grid.w:
                    t = t @ gate(grid.vj[i, j])
                else:
                    t = t.sum(3, keepdims=True)
                high, low = 1 << (grid.w - i - 1), 1 << i
                f = frontier.reshape(high, 2, low, t.shape[2]).transpose(0, 2, 1, 3)
                contracted = f.reshape(-1, 2 * t.shape[2]) @ t.transpose(
                    0, 2, 1, 3
                ).reshape(2 * t.shape[2], -1)
                frontier = (
                    contracted.reshape(high, low, 2, t.shape[3])
                    .transpose(0, 2, 1, 3)
                    .reshape(-1, t.shape[3])
                )
            frontier /= frontier.max()
        return normalized(frontier[:, 0])

    return side(list(range(grid.cut)), False), side(
        list(range(grid.n - 1, grid.cut - 1, -1)), True
    )


def run():
    checks = []
    for w in [4, 8, 16]:
        inp = fixture(w, 13073, "irregular", 1.1, 1.75)
        grid = Grid(*inp[:4])
        u, v = exact_halves(grid)
        base = sparse_cut(*inp)
        er = max(np.max(abs(u - base.U)), np.max(abs(v - base.V)))
        assert er < 1e-12
        checks.append(dict(w=w, max_assignment_error=er))
    rows = []
    for shape in ["regular", "irregular"]:
        key = (20, 13073, shape, 1.1, 1.75)
        inp = fixture(*key)
        grid, tilecpu = timed(Grid, *inp[:4])
        halves, hcpu = timed(exact_halves, grid)
        exact, cpu = timed(lambda: Cut(*halves, grid.J, 0).solve()["I"])

        # Same label order. Positivity verification here is a dense independent audit.
        def mps_audit():
            a, b = grid.mps(8)
            return Cut(expand(a), expand(b), grid.J, 0).solve()["I"]

        represented, mcpu = timed(mps_audit)
        rows.append(
            dict(
                key=key,
                I=exact,
                exact_half_cpu=hcpu,
                tile_cpu=tilecpu,
                exact_join_cpu=cpu,
                MPS8_I=represented,
                MPS8_audit_cpu=mcpu,
            )
        )
        save("wide-reference", dict(small_assignment_checks=checks, rows=rows))
        print(shape, exact, represented, hcpu, cpu, flush=True)


if __name__ == "__main__":
    run()
