"""Positive open-cut inference. Boundary bits are little-endian, 0 denotes physical +1."""

from pathlib import Path
import os
import sys

for key in (
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/regional_focus"))
from base import np, states
from regions import partition, sparse_reference, conditional, BITS
from coarse_reference import contract
from scipy.special import xlogy
from dataclasses import dataclass


def distribution(weights):
    w = np.asarray(weights, dtype=float)
    if (
        w.ndim != 1
        or not np.isfinite(w).all()
        or (w < 0).any()
        or not np.isfinite(w.sum())
        or w.sum() <= 0
    ):
        raise ValueError("invalid boundary masses")
    return w / w.sum()


def mutual(joint):
    joint = np.asarray(joint, dtype=float)
    if (
        joint.ndim != 2
        or np.min(joint) < 0
        or not np.isclose(joint.sum(), 1.0, atol=1e-11, rtol=0)
    ):
        raise ValueError("invalid joint probability table")
    entropy = lambda p: -xlogy(p, p).sum()
    return float(entropy(joint.sum(0)) + entropy(joint.sum(1)) - entropy(joint))


def pair_table(m, n, q):
    s = np.array([1.0, -1.0])
    p = (1 + m * s[:, None] + n * s[None, :] + q * s[:, None] * s[None, :]) / 4
    if p.min() < 0:
        raise ValueError(f"negative physical probability: {p.min()}")
    return p


def gate(vec, i, j, signed=False):
    # Each gate includes the common scalar exp(-abs(j)).
    v = vec.reshape(-1, 2, 1 << i)
    same, flip = np.exp(j - abs(j)), np.exp(-j - abs(j))
    if signed:
        flip = -flip
    a, b = v[:, 0], v[:, 1]
    return np.stack((same * a + flip * b, flip * a + same * b), axis=1).ravel()


def apply(vec, couplings):
    for i, j in enumerate(couplings):
        vec = gate(vec, i, j)
    return vec


@dataclass
class Cut:
    U: np.ndarray
    V: np.ndarray
    J: np.ndarray
    logZ0: float

    def __post_init__(self):
        self.J = np.asarray(self.J, dtype=float)
        self.U = distribution(self.U)
        self.V = distribution(self.V)
        if (
            not np.isfinite(self.logZ0)
            or self.J.ndim != 1
            or len(self.U) != 1 << len(self.J)
            or self.U.shape != self.V.shape
            or not np.isfinite(self.J).all()
        ):
            raise ValueError("inconsistent matching cut")

    def solve(self, t=1.0):
        if not np.isfinite(t):
            raise ValueError("nonfinite bridge multiplier")
        j = self.J * t
        prefix = [self.V]
        for k, x in enumerate(j):
            prefix.append(gate(prefix[-1], k, x))
        mb = prefix[-1]
        z = self.U @ mb
        if z <= 0 or not np.isfinite(z) or np.any(mb <= 0):
            raise ArithmeticError("lost crossing normalization")
        pa = self.U * mb / z
        back = self.U
        q = np.empty(len(j))
        for k in reversed(range(len(j))):
            q[k] = back @ gate(prefix[k], k, j[k], signed=True) / z
            back = gate(back, k, j[k])
        pb = self.V * back / z
        m = []
        n = []
        for i in range(len(j)):
            m.append(np.diff(pa.reshape(-1, 2, 1 << i).sum((0, 2)))[0] * -1)
            n.append(np.diff(pb.reshape(-1, 2, 1 << i).sum((0, 2)))[0] * -1)
        m = np.asarray(m)
        n = np.asarray(n)
        # Active-support logs only. Use the same global gate scale in both marginals.
        index_a = pa > 0
        index_b = pb > 0
        lr = np.log(z) + sum(abs(j))
        I = (
            lr
            + j @ q
            - pa[index_a] @ np.log(mb[index_a])
            - pb[index_b] @ np.log(back[index_b])
            - 2 * sum(abs(j))
        )
        return dict(
            I=float(I),
            F=float(self.logZ0 + lr),
            log_ratio=float(lr),
            m=m,
            n=n,
            q=q,
            upper_area=float(np.count_nonzero(j) * np.log(2)),
            upper_cov=float(j @ (q - m * n)),
            upper_path=float(j @ q - lr),
        )

    def feature_mi(self, a_labels, b_labels, t=1.0):
        a = np.asarray(a_labels)
        b = np.asarray(b_labels)
        if a.shape != self.U.shape or b.shape != self.V.shape:
            raise ValueError("feature shape")
        _, a = np.unique(a, return_inverse=True)
        _, b = np.unique(b, return_inverse=True)
        if a.max() + 1 == len(a) and b.max() + 1 == len(b):
            return self.solve(t)["I"]
        if (int(a.max()) + 1) * (int(b.max()) + 1) > 1_000_000:
            raise ValueError("feature joint exceeds one million entries")
        joint = np.stack(
            [
                np.bincount(a, weights=self.U * apply(self.V * (b == k), t * self.J))
                for k in range(b.max() + 1)
            ],
            axis=1,
        )
        return mutual(joint / joint.sum())

    def weak_coefficient(self):
        w = len(self.J)
        s = 1.0 - 2 * ((np.arange(len(self.U))[:, None] >> np.arange(w)) & 1)

        def cov(p):
            x = s - p @ s
            return (x.T * p) @ x

        return float(0.5 * np.sum(cov(self.U) * cov(self.V) * np.outer(self.J, self.J)))


def original_cut(H, V, h, col, max_width=16):
    """Original-spin column recursion, exact for dense or sparse open grids."""
    w, n = h.shape
    if not 0 < col < n or w > max_width:
        raise ValueError("infeasible physical column cut")
    s, vertical = states(w)

    def side(cols):
        v = np.ones(len(s))
        offset = 0.0
        last = None
        for c in cols:
            if last is not None:
                js = H[:, min(c, last)]
                v = apply(v, js)
                offset += sum(abs(js))
            e = s @ h[:, c] + vertical @ V[:, c]
            v *= np.exp(e - e.max())
            scale = v.sum()
            v /= scale
            offset += e.max() + np.log(scale)
            last = c
        return v, offset

    a, za = side(range(col))
    b, zb = side(range(n - 1, col - 1, -1))
    j = H[:, col - 1]
    ids = np.flatnonzero(j)
    codes = (s[:, ids] < 0).astype(int) @ (1 << np.arange(len(ids)))
    return Cut(
        np.bincount(codes, weights=a), np.bincount(codes, weights=b), j[ids], za + zb
    )


def tile_tables(H, V, h, rows, cols):
    groups = {}
    for i, (r, s) in enumerate(zip(rows, rows[1:])):
        for j, (c, d) in enumerate(zip(cols, cols[1:])):
            groups.setdefault((s - r, d - c), []).append((i, j, r, s, c, d))
    tiles = {}
    offset = 0.0
    for group in groups.values():
        for start in range(0, len(group), 16):
            work = group[start : start + 16]
            arrays = [
                (H[r:s, c : d - 1], V[r : s - 1, c:d], h[r:s, c:d])
                for _, _, r, s, c, d in work
            ]
            mass, log_scale, *_ = conditional(
                *(np.stack(v) for v in zip(*arrays)), bonds=False
            )
            offset += sum(log_scale)
            for (i, j, *_), v in zip(work, mass):
                tiles[i, j] = v
    return tiles, offset


def sparse_cut(H, V, h, geometry, col, axis=1, rank=None):
    if axis == 0:
        swapped = {
            key: geometry[other]
            for key, other in [("col_cuts", "row_cuts"), ("row_cuts", "col_cuts")]
            if other in geometry
        }
        return sparse_cut(V.T, H.T, h.T, swapped, col, rank=rank)
    if axis != 1:
        raise ValueError("axis must be 0 or 1")
    rows, cols = partition(H, V, h, geometry)
    if col not in cols[1:-1] or len(rows) - 1 > 16:
        raise ValueError("requires a tile-aligned cut with at most 16 ports")
    if any(np.any(a != b) for a, b in zip(sparse_reference(H, V, rows, cols), (H, V))):
        raise ValueError("unrepresented physical seam")
    tiles, offset = tile_tables(H, V, h, rows, cols)
    split = cols.index(col)
    width = len(rows) - 1
    mids = [(a + b) // 2 for a, b in zip(rows, rows[1:])]

    def side(order, direction):
        frontier = (np.array(1.0), [])
        log_scale = 0.0
        if rank is not None:
            from coarse_mps import advance

            if rank < 1:
                raise ValueError("positive MPS rank required")
            chain = [np.ones((1, 1, 1)) for _ in range(width)]
        inward, outward = (2, 3) if direction == 1 else (3, 2)
        for k, j in enumerate(order):
            mpo = []
            for i, row in enumerate(mids):
                labels = []
                node = tiles[i, j]
                center = (cols[j] + cols[j + 1]) // 2

                def leg(port, label, coupling=None):
                    nonlocal node
                    sp = np.array([1.0, -1.0])
                    gate_rows = (
                        (BITS[:, port, None] == sp)
                        if coupling is None
                        else np.exp(coupling * BITS[:, port, None] * sp)
                    )
                    node = node[..., None] * gate_rows.reshape(
                        (16,) + (1,) * (node.ndim - 1) + (2,)
                    )
                    labels.append(label)

                if k:
                    leg(inward, ("h", k - 1, i))
                if k + 1 == len(order):
                    leg(outward, ("cut", i))
                else:
                    leg(outward, ("h", k, i), H[row, cols[j + int(direction == 1)] - 1])
                if i:
                    leg(0, ("v", k, i - 1))
                if i + 1 < width:
                    leg(1, ("v", k, i), V[rows[i + 1] - 1, center])
                if rank is None:
                    x, ids = contract(*frontier, node.sum(axis=0), labels)
                    scale = x.max()
                    frontier = (x / scale, ids)
                    log_scale += np.log(scale)
                else:
                    shape = (2 if k else 1, 2, 2 if i else 1, 2 if i + 1 < width else 1)
                    mpo.append(node.sum(axis=0).reshape(shape))
            if rank is not None:
                chain, scale = advance(chain, mpo, rank)
                log_scale += scale
        if rank is not None:
            x = np.ones(1)
            for site in chain:
                x = np.tensordot(x, site, axes=(-1, 0))
            v = x[..., 0].ravel(order="F")
            if np.any(v < 0):
                raise ArithmeticError(
                    f"signed MPS boundary, {np.sum(v<0)} negative entries, minimum {v.min()}"
                )
            return distribution(v), log_scale + np.log(v.sum())
        x, ids = frontier
        v = x.transpose([ids.index(("cut", i)) for i in range(width)]).ravel(order="F")
        return v / v.sum(), log_scale + np.log(v.sum())

    a, za = side(range(split), 1)
    b, zb = side(range(len(cols) - 2, split - 1, -1), -1)
    return Cut(a, b, H[mids, col - 1], offset + za + zb)


def adaptive_cut(couplings, build, tol):
    """Deterministic zero-to-exact policy for the MI-only contract, when build is feasible."""
    j = np.asarray(couplings, dtype=float)
    if j.ndim != 1 or not np.isfinite(j).all() or not np.isfinite(tol):
        raise ValueError("invalid coupling or tolerance")
    upper = min(np.count_nonzero(j) * np.log(2), 0.5 * abs(j).sum() ** 2)
    if tol <= 0:
        raise ValueError("positive tolerance required")
    trace = [dict(action="coupling_bound", lower=0.0, upper=float(upper))]
    if upper <= 2 * tol:
        return float(upper / 2), trace
    cut = build()
    if not np.array_equal(cut.J, j):
        raise ValueError("cut signature differs from policy input")
    value = cut.solve()["I"]
    trace.append(dict(action="exact_boundary", value=value))
    return value, trace


def physical_mps_cut(H, V, h, col, rank, max_width=16):
    """Compress the half-grid column environments, retaining physical boundary legs."""
    from coarse_mps import advance

    w, n = h.shape
    if not (0 < col < n and 0 < w <= max_width and rank >= 1):
        raise ValueError("infeasible explicit-boundary MPS request")
    spin = np.array([1.0, -1.0])
    ids = np.flatnonzero(H[:, col - 1])
    code = ((np.arange(1 << w)[:, None] >> ids) & 1) @ (1 << np.arange(len(ids)))

    def side(order):
        chain = [np.ones((1, 1, 1)) for _ in range(w)]
        offset = 0.0
        last = None
        for c in order:
            mpo = []
            for i in range(w):
                inward = (
                    np.ones((1, 2))
                    if last is None
                    else np.exp(H[i, min(c, last)] * np.outer(spin, spin))
                )
                above = (
                    np.ones((2, 1))
                    if i == 0
                    else np.exp(V[i - 1, c] * np.outer(spin, spin))
                )
                below = np.ones((2, 1)) if i == w - 1 else np.eye(2)
                mpo.append(
                    np.einsum(
                        "ut,tp,tq,t->utpq", inward, above, below, np.exp(h[i, c] * spin)
                    )
                )
            chain, lognorm = advance(chain, mpo, rank)
            offset += lognorm
            last = c
        v = np.ones(1)
        for site in chain:
            v = np.tensordot(v, site, axes=(-1, 0))
        v = v[..., 0].ravel(order="F")
        if v.min() < 0:
            raise ArithmeticError(
                f"signed boundary, min={v.min()}, negative cells={np.sum(v<0)}"
            )
        return np.bincount(code, weights=distribution(v)), offset + np.log(v.sum())

    a, za = side(range(col))
    b, zb = side(range(n - 1, col - 1, -1))
    return Cut(a, b, H[ids, col - 1], za + zb)
