"""Share exact marked tiles and column MPS messages for full physical NN tables and cut MI."""

from policy import core
from base import source
from boundary import BITS
from coarse_mps import advance, einsum
from regions import Bank
from rectangle import solve_bank
from marginals import probability_tables

np = core.np
spin = np.array([1.0, -1.0])


class MarkedGrid(core.Grid):
    """Reconstruct the ungated four-port mass from the normalized legs in the accepted Bank."""

    def __init__(self, H, V, h, geometry):
        bank = self.bank = Bank(H, V, h, geometry, bonds=True)
        self.w, self.n = bank.nr, bank.nc
        self.cut = self.n // 2
        self.rr = np.array([(a + b) // 2 for a, b in zip(bank.rows, bank.rows[1:])])
        cc = [(a + b) // 2 for a, b in zip(bank.cols, bank.cols[1:])]
        self.hj = H[np.ix_(self.rr, np.array(bank.cols[1:-1]) - 1)]
        self.vj = V[np.ix_(np.array(bank.rows[1:-1]) - 1, cc)]
        self.J = self.hj[:, self.cut - 1]
        self.nodes = np.empty((self.w, self.n, 2, 2, 2, 2))
        index = tuple((BITS[:, k] < 0).astype(int) for k in range(4))
        for ij, tile in bank.tiles.items():
            mass = tile.raw.reshape(16, -1).sum(1)
            self.nodes[ij][index] = mass / mass.max()

    def column(self, j):
        """Physical left/right ports remain open. Each downward gate is owned once."""
        raw = []
        for i in range(self.w):
            z = self.bank.tiles[i, j].raw.reshape(16, -1).sum(1)
            legs = [
                BITS[:, 2, None] == spin,
                BITS[:, 3, None] == spin,
                BITS[:, 0, None] == spin,
                (
                    np.exp(self.vj[i, j] * BITS[:, 1, None] * spin)
                    if i + 1 < self.w
                    else None
                ),
            ]
            for k, keep in enumerate([j > 0, j + 1 < self.n, i > 0, i + 1 < self.w]):
                if not keep:
                    legs[k] = np.ones((16, 1))
            raw.append(np.einsum("p,pa,pb,pu,pd->pabud", z, *legs))
        return raw


def environments(left, right, line):
    before = [np.ones((1, 1, 1))]
    after = [None] * (len(line) + 1)
    after[-1] = np.ones((1, 1, 1))
    for a, b, c in zip(left, right, line):
        before.append(einsum("abl,aui,bdj,udlr->ijr", before[-1], a, b, c))
    for k in reversed(range(len(line))):
        after[k] = einsum(
            "ijr,aui,bdj,udlr->abl", after[k + 1], left[k], right[k], line[k]
        )
    norm = before[-1].item()
    if norm <= 0:
        raise ArithmeticError("nonpositive physical column")
    return before, after, norm


def shared_mps(grid, rank=8, local_only=False):
    """Two directed sweeps. Query-column insertion formulas follow conventional.sides."""
    bank = grid.bank
    raw = [grid.column(j) for j in range(grid.n)]
    lines = [[a.sum(0) for a in col] for col in raw]

    def sweep(reverse):
        open_half = None
        states = {}
        start = grid.n if reverse else 0
        current = [np.ones((1, 1, 1)) for _ in range(grid.w)]
        states[start] = current
        order = range(grid.n - 1, -1, -1) if reverse else range(grid.n)
        target = grid.cut if reverse else grid.cut - 1
        for j in order:
            line = [t.transpose(1, 0, 2, 3) for t in lines[j]] if reverse else lines[j]
            if j == target and not local_only:
                open_half, _ = advance(current, line, rank)
            if j == order[-1]:
                break
            seam = j - 1 if reverse else j
            gated = [
                np.moveaxis(
                    np.moveaxis(t, 1, -1) @ np.exp(c * np.outer(spin, spin)), -1, 1
                )
                for t, c in zip(line, grid.hj[:, seam])
            ]
            current, _ = advance(current, gated, rank)
            states[j if reverse else j + 1] = current
        return states, open_half

    f, a = sweep(False)
    b, d = sweep(True)
    h, w = bank.shape
    m = np.empty((h, w))
    qh = np.empty((h, w - 1))
    qv = np.empty((h - 1, w))
    for j, line in enumerate(lines):
        left, right = f[j], b[j + 1]
        l, r, z = environments(left, right, line)
        c, e = bank.cols[j : j + 2]
        successor = None
        for i in reversed(range(grid.w)):
            t = bank.tiles[i, j]
            y, s = bank.rows[i : i + 2]
            ext = raw[j][i]
            rr = einsum("ijr,aui,bdj,kudlr->kabl", r[i + 1], left[i], right[i], ext)
            p = rr.reshape(16, -1) @ l[i].ravel() / z
            m[y:s, c:e] = np.einsum("p,pij->ij", p, t.m)
            qh[y:s, c : e - 1] = np.einsum("p,pij->ij", p, t.hbond)
            qv[y : s - 1, c:e] = np.einsum("p,pij->ij", p, t.vbond)
            if successor is not None:
                ll = einsum("abl,aui,bdj,kudlr->kijr", l[i], left[i], right[i], ext)
                p2 = ll.reshape(16, -1) @ successor.reshape(16, -1).T / z
                qv[s - 1, c:e] = np.einsum(
                    "op,oj,pj->j", p2, t.m[:, -1, :], bank.tiles[i + 1, j].m[:, 0, :]
                )
            successor = rr
    for j in range(grid.n - 1):
        left, right = f[j], b[j + 2]
        gates = [np.exp(c * np.outer(spin, spin)) for c in grid.hj[:, j]]
        fused = []
        for l, r, g in zip(lines[j], lines[j + 1], gates):
            y = einsum("umlr,mn,ndpq->udlprq", l, g, r)
            fused.append(
                y.reshape(
                    l.shape[0],
                    r.shape[1],
                    l.shape[2] * r.shape[2],
                    l.shape[3] * r.shape[3],
                )
            )
        pre, post, z = environments(left, right, fused)
        for i in range(grid.w):
            one, two = raw[j][i], raw[j + 1][i]
            u, v = one.shape, two.shape
            env = einsum(
                "abl,aui,bdj,ijr->udlr", pre[i], left[i], right[i], post[i + 1]
            ).reshape(u[1], v[2], u[3], v[3], u[4], v[4])
            p2 = einsum("udlprq,kumlr,mn,tndpq->kt", env, one, gates[i], two) / z
            y, s = bank.rows[i : i + 2]
            qh[y:s, bank.cols[j + 1] - 1] = np.einsum(
                "op,oi,pi->i",
                p2,
                bank.tiles[i, j].m[:, :, -1],
                bank.tiles[i, j + 1].m[:, :, 0],
            )
    local = probability_tables(dict(F=None, m=m, qH=qh, qV=qv), {})
    if local_only:
        return local
    cut = core.Cut(core.expand(a), core.expand(d), grid.J, 0).solve()
    from boundary import pair_table

    mid = bank.cols[grid.cut]
    cut_tables = np.stack(
        [pair_table(x, y, z) for x, y, z in zip(cut["m"], cut["n"], cut["q"])]
    )
    diff = local["horizontal"][grid.rr, mid - 1] - cut_tables
    return cut["I"], local, float(np.abs(diff).sum(axis=(-1, -2)).max() / 2)


def execute(inp, method):
    H, V, h, g, col = inp
    if len(g["row_cuts"]) - 1 > 20:
        raise ValueError("complete cut entropy exceeds the 20-bridge study cap")
    if col != g["col_cuts"][(len(g["col_cuts"]) - 1) // 2]:
        raise ValueError("joint solver requires the central tile-aligned vertical cut")
    if method not in (
        "separate-MPS8",
        "separate-production",
        "shared-MPS8",
        "matched-separate",
        "shared-exact",
        "separate-exact",
        "separate-t16",
        "separate-rect7",
    ):
        raise ValueError("unknown joint method")
    if method == "shared-MPS8":
        return shared_mps(MarkedGrid(H, V, h, g))
    if method in ("shared-exact", "separate-exact", "matched-separate"):
        marked = MarkedGrid(H, V, h, g)
        if method == "matched-separate":
            local = shared_mps(marked, local_only=True)
        else:
            local = probability_tables(
                solve_bank(marked.bank, max(marked.n, marked.w), "full"), {}
            )
        grid = marked if method == "shared-exact" else core.Grid(H, V, h, g)
    elif method in ("separate-t16", "separate-rect7"):
        from base import joint as t16

        mark = (
            t16(H, V, h, g)
            if method == "separate-t16"
            else solve_bank(Bank(H, V, h, g, bonds=True), 7, "full")
        )
        local = probability_tables(mark, {})
        grid = core.Grid(H, V, h, g)
    else:
        mark = source("conventional").solve(
            H, V, h, "full", dict(**g, method="coarse_mps", rank=8)
        )
        local = probability_tables(mark, {})
        grid = core.Grid(H, V, h, g)
    if method in ("separate-MPS8", "matched-separate"):
        a, b = map(core.expand, grid.mps(8))
    else:
        a, b = core.exact_halves(grid)
    cut = core.Cut(a, b, grid.J, 0).solve()
    from boundary import pair_table

    tables = np.stack(
        [pair_table(x, y, z) for x, y, z in zip(cut["m"], cut["n"], cut["q"])]
    )
    return (
        cut["I"],
        local,
        float(
            abs(tables - local["horizontal"][grid.rr, col - 1]).sum((-1, -2)).max() / 2
        ),
    )
