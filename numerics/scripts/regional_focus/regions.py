"""Batched positive tile elimination, conditional marks and analytic field tangents."""

from collections import defaultdict
from dataclasses import dataclass
from base import np, states

BITS = states(4)[0]
SPIN = np.array([1.0, -1.0])


def partition(H, V, h, geometry):
    """Use supplied cuts, or discover weak rows and columns on the registered island law."""

    def axis(n, explicit, seams, reduce):
        cuts = (
            list(explicit)
            if explicit is not None
            else [0, *(np.flatnonzero(np.max(abs(seams), axis=reduce) < 1.3) + 1), n]
        )
        if (
            cuts[0] != 0
            or cuts[-1] != n
            or any(b - a not in (3, 4, 5) for a, b in zip(cuts, cuts[1:]))
        ):
            raise ValueError("requires ordered tile widths 3 through 5")
        return list(map(int, cuts))

    if (
        h.ndim != 2
        or H.shape != (h.shape[0], h.shape[1] - 1)
        or V.shape != (h.shape[0] - 1, h.shape[1])
    ):
        raise ValueError("inconsistent physical grid")
    if not all(np.isfinite(x).all() for x in (h, H, V)):
        raise ValueError("nonfinite physical coefficients")
    return axis(h.shape[0], geometry.get("row_cuts"), V, 1), axis(
        h.shape[1], geometry.get("col_cuts"), H, 0
    )


def sparse_reference(H, V, rows, cols):
    x, y = H.copy(), V.copy()
    for l in cols[1:-1]:
        x[:, l - 1] = 0
        for i, k in zip(rows, rows[1:]):
            m = (i + k) // 2
            x[m, l - 1] = H[m, l - 1]
    for k in rows[1:-1]:
        y[k - 1] = 0
        for j, l in zip(cols, cols[1:]):
            m = (j + l) // 2
            y[k - 1, m] = V[k - 1, m]
    return x, y


def conditional(H, V, h, v=None, bonds=True):
    """Column transfer for a batch of same-shaped tiles and all 16 physical port states."""
    batch, n, w = h.shape
    spins, vertical = states(n)
    e = spins @ h + vertical @ V
    shift = e.max(axis=1)
    weights = np.tile(np.exp(e - shift[:, None, :])[:, None, :, :], (1, 16, 1, 1))
    for p, (i, j) in enumerate([(0, w // 2), (n - 1, w // 2), (n // 2, 0), (n // 2, w - 1)]):
        weights[:, :, :, j] *= spins[:, i] == BITS[:, p, None]
    gate_energy = np.einsum("xi,bij,yi->bjxy", spins, H, spins, optimize=True)
    gate_shift = np.abs(H).sum(axis=1)
    gate = np.exp(gate_energy - gate_shift[:, :, None, None])
    score = spins @ v if v is not None else None
    f = [weights[..., 0]]
    df = [f[0] * score[:, None, :, 0]] if v is not None else []
    for j in range(1, w):
        f.append((f[-1] @ gate[:, j - 1]) * weights[..., j])
        if v is not None:
            df.append((df[-1] @ gate[:, j - 1]) * weights[..., j] + f[-1] * score[:, None, :, j])
    z = f[-1].sum(-1)
    if np.min(z) <= 0:
        raise ArithmeticError("conditional port mass underflow")
    logz = np.log(z) + shift.sum(1)[:, None] + gate_shift.sum(1)[:, None]
    base = logz.max(1)
    mass = np.exp(logz - base[:, None])
    b = np.ones_like(f[-1])
    m = np.empty((batch, 16, n, w))
    qh = np.empty((batch, 16, n, w - 1)) if bonds else None
    qv = np.empty((batch, 16, n - 1, w)) if bonds else None
    dm = np.empty_like(m) if v is not None else None
    db = np.zeros_like(b) if v is not None else None
    dz = df[-1].sum(-1) / z if v is not None else None
    for j in reversed(range(w)):
        prob = f[j] * b / z[..., None]
        m[..., j] = prob @ spins
        if v is not None:
            dp = (df[j] * b + f[j] * db) / z[..., None] - prob * dz[..., None]
            dm[..., j] = dp @ spins
        if bonds:
            qv[..., j] = prob @ vertical
        if j:
            right = b * weights[..., j]
            if bonds:
                pair = f[j - 1][:, :, :, None] * gate[:, None, j - 1] * right[:, :, None, :]
                qh[..., j - 1] = (
                    np.einsum("bpxy,xi,yi->bpi", pair, spins, spins, optimize=True) / z[..., None]
                )
            gt = gate[:, j - 1].swapaxes(-1, -2)
            if v is not None:
                db = ((db + b * score[:, None, :, j]) * weights[..., j]) @ gt
            b = right @ gt
    return mass, base, m, qh, qv, dz, dm


@dataclass
class Tile:
    raw: np.ndarray  # physical port state, virtual (left,right,up,down)
    m: np.ndarray
    hbond: np.ndarray | None
    vbond: np.ndarray | None
    score: np.ndarray | None
    dm: np.ndarray | None


class Bank:
    def __init__(self, H, V, h, geometry, v=None, bonds=True):
        self.rows, self.cols = partition(H, V, h, geometry)
        A, B = sparse_reference(H, V, self.rows, self.cols)
        if np.any(A != H) or np.any(B != V):
            raise ValueError("additional live seam beyond midpoint")
        if v is not None and (v.shape != h.shape or not np.isfinite(v).all()):
            raise ValueError("invalid field direction")
        self.shape = h.shape
        self.nr, self.nc = len(self.rows) - 1, len(self.cols) - 1
        self.tiles = {}
        self.T = np.empty((self.nr, self.nc, 2, 2, 2, 2))
        self.dT = np.zeros_like(self.T) if v is not None else None
        self.base = 0.0
        self.logH = np.zeros((self.nr, self.nc - 1))
        self.logV = np.zeros((self.nr - 1, self.nc))
        grouped = defaultdict(list)
        for i, (r, s) in enumerate(zip(self.rows, self.rows[1:])):
            for j, (c, d) in enumerate(zip(self.cols, self.cols[1:])):
                grouped[s - r, d - c].append((i, j, r, s, c, d))
        for entries in grouped.values():
            for start in range(0, len(entries), 16):
                chunk = entries[start : start + 16]
                blocks = [
                    (H[r:s, c : d - 1], V[r : s - 1, c:d], h[r:s, c:d])
                    for _, _, r, s, c, d in chunk
                ]
                inputs = [np.stack(z) for z in zip(*blocks)]
                directions = (
                    np.stack([v[r:s, c:d] for _, _, r, s, c, d in chunk]) if v is not None else None
                )
                z, offset, m, qh, qv, score, dm = conditional(*inputs, directions, bonds)
                self.base += float(offset.sum())
                for u, (i, j, r, s, c, d) in enumerate(chunk):
                    JH = H[(r + s) // 2, d - 1] if j + 1 < self.nc else 0.0
                    JV = V[s - 1, (c + d) // 2] if i + 1 < self.nr else 0.0
                    lh, lv = np.logaddexp(JH, -JH), np.logaddexp(JV, -JV)
                    if j + 1 < self.nc:
                        self.logH[i, j] = lh
                    if i + 1 < self.nr:
                        self.logV[i, j] = lv
                    # Incoming legs constrain the port. Outgoing stochastic gates sum to one on a cut.
                    legs = [
                        BITS[:, 2, None] == SPIN,
                        np.exp(JH * BITS[:, 3, None] * SPIN - lh),
                        BITS[:, 0, None] == SPIN,
                        np.exp(JV * BITS[:, 1, None] * SPIN - lv),
                    ]
                    raw = np.einsum("p,pl,pr,pu,pd->plrud", z[u], *legs)
                    self.tiles[i, j] = Tile(
                        raw,
                        m[u],
                        qh[u] if bonds else None,
                        qv[u] if bonds else None,
                        score[u] if v is not None else None,
                        dm[u] if v is not None else None,
                    )
                    self.T[i, j] = raw.sum(0)
                    if v is not None:
                        self.dT[i, j] = (raw * score[u, :, None, None, None, None]).sum(0)
