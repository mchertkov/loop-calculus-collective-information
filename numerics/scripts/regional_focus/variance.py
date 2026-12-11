"""Exact total variance of simultaneous omitted-seam perturbations on four islands."""

from base import np, generate
from regions import BITS, conditional
from dense import reference


def port_variance(a):
    H, V, h, _ = a
    (A, B), masks, g = reference(a)
    rr, cc = g["row_cuts"], g["col_cuts"]
    if len(rr) != 3 or len(cc) != 3:
        raise ValueError("four-tile conditional-law control")
    addr = np.indices((16,) * 4).reshape(4, -1)
    logp = np.zeros(addr.shape[1])
    sites = {}
    tiles = []
    pairmaps = {}
    for i in range(2):
        for j in range(2):
            r, s = rr[i : i + 2]
            c, d = cc[j : j + 2]
            t = 2 * i + j
            tile = (A[r:s, c : d - 1][None], B[r : s - 1, c:d][None], h[r:s, c:d][None])
            z, offset, m, *_ = conditional(*tile, bonds=False)
            logp += np.log(z[0, addr[t]]) + offset[0]
            if j:
                logp += A[(r + s) // 2, c - 1] * BITS[addr[t - 1], 3] * BITS[addr[t], 2]
            if i:
                logp += B[r - 1, (c + d) // 2] * BITS[addr[t - 2], 1] * BITS[addr[t], 0]
            tiles.append((tile, m[0]))
            for x, y in np.ndindex(s - r, d - c):
                sites[r + x, c + y] = (t, x, y)
    p = np.exp(logp - logp.max())
    p /= p.sum()
    edges = []
    for ax, mask in enumerate(masks):
        for i, j in np.argwhere(mask):
            e = [sites[i, j], sites[i + ax, j + 1 - ax]]
            edges.append(((H, V)[ax][i, j], e))

    def conditional_product(marks):
        by_tile = {}
        for t, i, j in marks:
            by_tile.setdefault(t, []).append((i, j))
        value = np.ones_like(p)
        for t, coords in by_tile.items():
            tile, m = tiles[t]
            if len(coords) == 1:
                i, j = coords[0]
                v = m[:, i, j]
            else:
                (i, j), (k, l) = coords
                if (i, j) == (k, l):
                    continue
                if (t, i, j) not in pairmaps:
                    direction = np.zeros_like(tile[2])
                    direction[0, i, j] = 1.0
                    cov = conditional(*tile, direction, bonds=False)[-1][0]
                    pairmaps[t, i, j] = cov + m[:, i, j, None, None] * m
                v = pairmaps[t, i, j][:, k, l]
            value *= v[addr[t]]
        return value

    means = [conditional_product(x) for _, x in edges]
    conditional_score = sum(w * m for (w, _), m in zip(edges, means))
    collective = p @ (conditional_score - p @ conditional_score) ** 2
    within = 0.0
    for i, (w, x) in enumerate(edges):
        for j, (v, y) in enumerate(edges[: i + 1]):
            if x[0][0] not in (y[0][0], y[1][0]) and x[1][0] not in (y[0][0], y[1][0]):
                continue
            within += (
                (1 if i == j else 2)
                * w
                * v
                * (p @ (conditional_product(x + y) - means[i] * means[j]))
            )
    return dict(
        mean=float(p @ conditional_score),
        within=float(within),
        collective=float(collective),
        variance=float(within + collective),
        addresses=len(p),
        edges=len(edges),
    )
