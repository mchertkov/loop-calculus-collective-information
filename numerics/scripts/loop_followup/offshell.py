"""Independent pointwise off-shell cancellation with arbitrary non-BP fields."""

from lab import OUT, dump
from itertools import product
import numpy as np
from scipy.special import logsumexp


def check():
    rng = np.random.default_rng(150119)
    n = 3
    edges = [
        (i, j)
        for i in range(n * n)
        for j in range(i + 1, n * n)
        if abs(i % n - j % n) + abs(i // n - j // n) == 1
    ]
    h = rng.normal(size=n * n) * 0.2
    J = rng.normal(size=len(edges)) * 0.5
    x = {(i, j): rng.normal() * 0.4 for a, b in edges for i, j in ((a, b), (b, a))}
    incoming = np.array(
        [sum(v for (_, j), v in x.items() if i == j) for i in range(n * n)]
    )
    zn = np.logaddexp(h + incoming, -h - incoming)

    def link(i, j, w, s, t):
        return w * s * t - x[j, i] * s - x[i, j] * t

    ze = [
        logsumexp([link(i, j, w, s, t) for s, t in product((-1, 1), repeat=2)])
        for (i, j), w in zip(edges, J)
    ]
    ints = [(0, 2, 1), (1, 3, 1), (1, 2, -1)]
    g = np.zeros((n * n, n * n))
    pointwise = 0.0
    direct = 0.0
    normalized = zn.sum() + sum(ze)
    assignments = 0
    for r, s, c1 in ints:
        for c, d, c2 in ints:
            ids = [a * n + b for a in range(r, s) for b in range(c, d)]
            coef = c1 * c2
            spins = np.array(list(product((-1, 1), repeat=len(ids))))
            cols = dict(zip(ids, spins.T))
            assignments += len(spins)
            phys = spins @ h[ids]
            alt = spins @ (h + incoming)[ids] - sum(zn[ids])
            offset = sum(zn[ids])
            for (i, j), w, z in zip(edges, J, ze):
                if i in cols and j in cols:
                    phys += w * cols[i] * cols[j]
                    alt += link(i, j, w, cols[i], cols[j]) - z
                    offset += z
                elif i in cols or j in cols:
                    u, v = (i, j) if i in cols else (j, i)
                    phys += x[v, u] * cols[u]
            pointwise = max(pointwise, np.max(abs(phys - alt - offset)))
            direct += coef * logsumexp(phys)
            normalized += coef * logsumexp(alt)
            prob = np.exp(phys - logsumexp(phys))
            for u, v in x:
                if v in cols and u not in cols:
                    g[u, v] += coef * (prob @ cols[v])
    assert pointwise < 1e-12 and abs(direct - normalized) < 1e-12
    return dict(
        seed=150119,
        geometry="3x3 spins, all nine order-two counted rectangles",
        assignments=assignments,
        pointwise_max_gap=pointwise,
        reconstructed_scalar_gap=abs(direct - normalized),
        off_shell_gradient_max=abs(g).max(),
    )


if __name__ == "__main__":
    dump(OUT / "offshell-normalization.json", check())
