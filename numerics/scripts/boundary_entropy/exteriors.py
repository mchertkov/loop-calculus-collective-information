"""Physical four-port regional contraction and disjoint-block/separator message environments."""

from laws import BITS, SPIN, np, tile_tables, normalized, join, ROOT
from coarse_mps import advance
from regions import partition, sparse_reference
import importlib.util


def gate(j):
    return np.exp(j * np.outer(SPIN, SPIN))


class Grid:
    def __init__(self, H, V, h, g):
        rows, cols = partition(H, V, h, g)
        sparse_h, sparse_v = sparse_reference(H, V, rows, cols)
        if not np.array_equal(H, sparse_h) or not np.array_equal(V, sparse_v):
            raise ValueError("unrepresented physical seam in four-port geometry")
        self.w, self.n = len(rows) - 1, len(cols) - 1
        self.cut = self.n // 2
        self.rr = np.array([(a + b) // 2 for a, b in zip(rows, rows[1:])])
        cc = [(a + b) // 2 for a, b in zip(cols, cols[1:])]
        self.hj = H[np.ix_(self.rr, np.array(cols[1:-1]) - 1)]
        self.vj = V[np.ix_(np.array(rows[1:-1]) - 1, cc)]
        raw, _ = tile_tables(H, V, h, rows, cols)
        self.nodes = np.zeros((self.w, self.n, 2, 2, 2, 2))
        ix = tuple((BITS[:, p] < 0).astype(int) for p in range(4))
        for ij, v in raw.items():
            self.nodes[ij][ix] = v / v.max()
        self.J = self.hj[:, self.cut - 1]

    def mps(self, rank):
        def half(order, rev):
            chain = [np.ones((1, 1, 1)) for _ in range(self.w)]
            for step, c in enumerate(order):
                mpo = []
                for i in range(self.w):
                    f = self.nodes[i, c].transpose(
                        (3, 2, 0, 1) if rev else (2, 3, 0, 1)
                    )
                    if not step:
                        f = f.sum(0, keepdims=True)
                    if step + 1 < len(order):
                        f = np.moveaxis(
                            np.moveaxis(f, 1, -1) @ gate(self.hj[i, c - int(rev)]),
                            -1,
                            1,
                        )
                    if i == 0:
                        f = f.sum(2, keepdims=True)
                    f = (
                        f @ gate(self.vj[i, c])
                        if i + 1 < self.w
                        else f.sum(3, keepdims=True)
                    )
                    mpo.append(f)
                chain, _ = advance(chain, mpo, rank)
            return chain

        return half(range(self.cut), False), half(
            range(self.n - 1, self.cut - 1, -1), True
        )


class Blocks:
    """Group columns without crossing the cut. Each vertical separator has 1 or 2 spins."""

    def __init__(self, grid, size):
        w = grid.w
        cols = [
            (j, min(j + size, end))
            for start, end in [(0, grid.cut), (grid.cut, grid.n)]
            for j in range(start, end, size)
        ]
        self.cut = sum(d <= grid.cut for _, d in cols)
        self.w, self.n = w, len(cols)
        self.f, self.edges = {}, {}
        for i in range(w):
            for x, (c, d) in enumerate(cols):
                key = i, x
                a = grid.nodes[i, c]
                if d == c + 2:
                    b = grid.nodes[i, c + 1]
                    a = np.einsum(
                        "udlx,xy,vwyr->uvdwlr", a, gate(grid.hj[i, c]), b, optimize=True
                    ).reshape(4, 4, 2, 2)
                self.f[key] = a / a.max()
                if i + 1 < w:
                    g = gate(grid.vj[i, c])
                    if d == c + 2:
                        g = np.kron(g, gate(grid.vj[i, c + 1]))
                    self.edges[key, 1] = ((i + 1, x), 0, g)
                    self.edges[(i + 1, x), 0] = (key, 1, g.T)
                if d < grid.n:
                    g = gate(grid.hj[i, d - 1])
                    self.edges[key, 3] = ((i, x + 1), 2, g)
                    self.edges[(i, x + 1), 2] = (key, 3, g.T)
        self.inbox = {
            (ij, d): np.ones(a.shape[d]) / a.shape[d]
            for ij, a in self.f.items()
            for d in range(4)
        }

    def calibrate(self, maxiter=200, tol=1e-9):
        # Vectorize all nodes with the same dimension. A receiving port carries a probability vector.
        coords = list(self.f)
        groups = {}
        for n, ij in enumerate(coords):
            groups.setdefault(self.f[ij].shape, []).append(n)
        index = {ij: i for i, ij in enumerate(coords)}
        batches = []
        for ids in groups.values():
            gids = np.array(ids)
            f = np.stack([self.f[coords[n]] for n in ids])
            batches.append((gids, f))
        dim = max(max(f.shape) for f in self.f.values())
        msg = np.ones((len(coords), 4, dim))
        for n, ij in enumerate(coords):
            for d, k in enumerate(self.f[ij].shape):
                msg[n, d, :k] = 1 / k
        routes = []
        for ids, f in batches:
            for d in range(4):
                src = []
                dst = []
                mats = []
                for n in ids:
                    item = self.edges.get((coords[n], d))
                    if item:
                        target, leg, g = item
                        src.append(n)
                        dst.append(index[target])
                        mats.append(g)
                if src:
                    routes.append((src, d, dst, leg, np.stack(mats)))
        for it in range(1, maxiter + 1):
            cavity = np.zeros_like(msg)
            for ids, f in batches:
                prod = f.copy()
                for d, l in enumerate(f.shape[1:]):
                    shape = [len(ids), 1, 1, 1, 1]
                    shape[d + 1] = l
                    prod *= msg[ids, d, :l].reshape(shape)
                for d, l in enumerate(f.shape[1:]):
                    ax = tuple(a + 1 for a in range(4) if a != d)
                    cavity[ids, d, :l] = prod.sum(ax) / msg[ids, d, :l]
            new = msg.copy()
            for src, d, dst, leg, gs in routes:
                incoming = np.einsum("ni,nij->nj", cavity[src, d, : gs.shape[1]], gs)
                new[dst, leg, : gs.shape[2]] = incoming / incoming.sum(1, keepdims=True)
            gap = float(np.max(abs(new - msg)))
            msg = 0.5 * (new + msg)
            if gap < tol:
                break
        for n, ij in enumerate(coords):
            for d, l in enumerate(self.f[ij].shape):
                self.inbox[ij, d] = msg[n, d, :l]
        return dict(iterations=it, max_cavity_residual=gap, converged=gap < tol)

    def band(self, start, k, j):
        """Both halves use incoming normalized messages on severed vertical edges only."""

        def side(order, rev):
            front = np.ones((2,) * k)
            for x in order:
                mpo = []
                for i in range(start, start + k):
                    f = self.f[i, x].transpose((3, 2, 0, 1) if rev else (2, 3, 0, 1))
                    if x != order[-1]:
                        f = np.moveaxis(
                            np.moveaxis(f, 1, -1)
                            @ self.edges[(i, x), 2 if rev else 3][2],
                            -1,
                            1,
                        )
                    if i == start:
                        f = np.einsum("abud,u->abd", f, self.inbox[(i, x), 0])[
                            :, :, None, :
                        ]
                    if i == start + k - 1:
                        f = (f @ self.inbox[(i, x), 1])[..., None]
                    else:
                        f = f @ self.edges[(i, x), 1][2]
                    mpo.append(f)
                # Labels for incoming, outgoing and vertical links, with open vertical legs summed.
                terms = [front, list(range(k))]
                for p, f in enumerate(mpo):
                    terms.extend([f, [p, k + p, 2 * k + p, 2 * k + p + 1]])
                front = np.einsum(*terms, list(range(k, 2 * k)), optimize="greedy")
                front /= front.max()
            return normalized(front.ravel(order="F"))

        a = side(list(range(self.cut)), False)
        b = side(list(range(self.n - 1, self.cut - 1, -1)), True)
        spins = 1 - 2 * ((np.arange(1 << k)[:, None] >> np.arange(k)) & 1)
        return normalized(
            a[:, None] * np.exp((spins * j[start : start + k]) @ spins.T) * b
        )


def capped_chain(H, V, h, col, rows, pair):
    spec = importlib.util.spec_from_file_location(
        "released_t30", ROOT / "results/collective_campaign/evaluation/sources/t30.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    (s, p, T), c = mod.strip(H, V, h, col - 1, 2, 0, pair)
    symbol = 2 * (s[:, c] < 0).astype(int) + (s[:, c + 1] < 0)
    carry = p[None, :]
    out = []
    keep = set(rows)
    for i in range(len(h)):
        if i in keep:
            core = np.stack([carry * (symbol == v) for v in range(4)], axis=1)
            out.append(core)
            carry = np.eye(len(p))
        if i < len(T):
            carry = carry @ T[i]
    out[-1] = (out[-1] @ carry.sum(1))[:, :, None]
    return out


def cluster_half(grid, rev, depth, size):
    """Exact last 1--2 coarse columns of a half with a calibrated exterior on row pairs."""
    from types import SimpleNamespace

    cols = list(range(grid.n - 1, grid.cut - 1, -1) if rev else range(grid.cut))
    if not 1 <= depth <= min(2, len(cols)):
        raise ValueError("positive band supports depths 1 or 2")
    # Transpose the half so Blocks groups original rows. Orientation increases from outer edge to cut.
    nodes = grid.nodes[:, cols]
    if rev:
        nodes = nodes.transpose(0, 1, 2, 3, 5, 4)
    hj = grid.hj[:, [min(x, y) for x, y in zip(cols, cols[1:])]]
    vj = grid.vj[:, cols]
    trans = SimpleNamespace(
        w=len(cols),
        n=grid.w,
        cut=grid.w // 2,
        nodes=nodes.transpose(1, 0, 4, 5, 2, 3),
        hj=vj.T,
        vj=hj.T,
    )
    block = Blocks(trans, size)
    calibration = block.calibrate()
    first = len(cols) - depth
    sites = []
    for i in range(grid.w):
        # Rows have two physical labels, outer port and cut port, and top/bottom latent bonds.
        a = nodes[i, first]
        if depth == 2:
            a = np.einsum(
                "udlx,xy,vwyr->uvdwlr",
                a,
                gate(hj[i, first]),
                nodes[i, first + 1],
                optimize=True,
            ).reshape(4, 4, 2, 2)
        if i == 0:
            a = a.sum(0, keepdims=True)
        if i == grid.w - 1:
            a = a.sum(1, keepdims=True)
        else:
            vert = gate(vj[i, first])
            if depth == 2:
                vert = np.kron(vert, gate(vj[i, first + 1]))
            a = np.moveaxis(np.moveaxis(a, 1, -1) @ vert, -1, 1)
        sites.append(a.transpose(0, 2, 3, 1))
    out = []
    offset = 0
    for x in range(block.n):
        message = block.inbox[(first, x), 0]
        count = 2 if len(message) == 4 else 1
        if count == 1:
            a = np.einsum("lexr,e->lxr", sites[offset], message)
            out.append(a / a.max())
        else:
            a = np.einsum(
                "lexm,mfyr,ef->lxyr",
                sites[offset],
                sites[offset + 1],
                message.reshape(2, 2),
                optimize=True,
            )
            a /= a.max()
            l, _, _, r = a.shape
            out.extend([np.eye(l * 2).reshape(l, 2, l * 2), a.reshape(l * 2, 2, r)])
        offset += count
    return out, calibration
