"""Independent large-cut audit using original regional transfer, a transverse MPO,
ordinary unscaled bridge matrices and separate Shannon entropies."""

from boundary import np
from base import generate
from coarse_reference import region, BITS
from scipy.special import xlogy


def side(H, V, h, g, col, from_left):
    rows, cols = g["row_cuts"], g["col_cuts"]
    split = cols.index(col)
    order = (
        list(range(split)) if from_left else list(range(len(cols) - 2, split - 1, -1))
    )
    v = np.ones(1)
    offset = 0.0
    spin = np.array([1.0, -1.0])
    width = len(rows) - 1
    for layer, c in enumerate(order):
        din = 2 if layer else 1
        for i, (a, b) in enumerate(zip(rows, rows[1:])):
            l, r = cols[c : c + 2]
            m = (a + b) // 2
            mid = (l + r) // 2
            mass, scale, *_ = region(H[a:b, l : r - 1], V[a : b - 1, l:r], h[a:b, l:r])
            offset += scale
            incoming, outgoing = (2, 3) if from_left else (3, 2)
            hgate = (
                np.exp(
                    np.outer(BITS[:, incoming], spin)
                    * H[m, l - 1 if from_left else r - 1]
                )
                if layer
                else np.ones((16, 1))
            )
            up = (
                np.exp(np.outer(BITS[:, 0], spin) * V[a - 1, mid])
                if i
                else np.ones((16, 1))
            )
            down = (BITS[:, 1, None] == spin) if i + 1 < width else np.ones((16, 1))
            out = BITS[:, outgoing, None] == spin
            gate = np.einsum(
                "s,su,sv,sp,sq->uvpq", mass, hgate, out, up, down, optimize=True
            )
            # Output index order runs from physical top to bottom, big endian.
            v = np.einsum(
                "xpuy,uvpq->xvqy",
                v.reshape(1 << i, up.shape[1], din, -1),
                gate,
                optimize=True,
            )
        norm = v.sum()
        offset += np.log(norm)
        v = v / norm
    return v.reshape((2,) * width).ravel(order="F"), offset


def shannon(U, V, j):
    def transform(x, t):
        y = x.reshape((2,) * len(j), order="F")
        for axis, J in enumerate(j):
            K = np.exp(t * J * np.array([[1.0, -1.0], [-1.0, 1.0]]))
            y = np.moveaxis(np.tensordot(K, y, axes=(1, axis)), 0, axis)
        return y.ravel(order="F")

    mb = transform(V, 1)
    ma = transform(U, 1)
    z = U @ mb
    pa = U * mb / z
    pb = V * ma / z
    step = 2e-5
    energy = (
        np.log(U @ transform(V, 1 + step)) - np.log(U @ transform(V, 1 - step))
    ) / (2 * step)
    entropy = lambda x: -xlogy(x, x).sum()
    return (
        entropy(pa) + entropy(pb) - np.log(z) + pa @ np.log(U) + pb @ np.log(V) + energy
    )


def run():
    from boundary import sparse_cut

    rows = []
    for kind in ("regular", "irregular"):
        a = generate("II", 64, 13001, 0.65, kind)
        col = a[3]["col_cuts"][8]
        U, zu = side(*a, col, True)
        V, zv = side(*a, col, False)
        primary = sparse_cut(*a, col)
        ind = shannon(U, V, primary.J)
        gaps = dict(
            U=float(abs(U - primary.U).max()),
            V=float(abs(V - primary.V).max()),
            F0=abs(zu + zv - primary.logZ0),
            I=abs(ind - primary.solve()["I"]),
        )
        assert max(gaps["U"], gaps["V"]) < 1e-12 and max(gaps["F0"], gaps["I"]) < 3e-8
        rows.append(
            dict(geometry=kind, n=64, cells=len(U), independent_MI=ind, gaps=gaps)
        )
    return rows
