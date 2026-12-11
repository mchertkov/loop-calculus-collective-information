"""Finite honeycomb Sz Born law and separate infinite-tree BP pair check."""

from itertools import product
from boundary import mutual, np


def graph():
    def site(x, y, b):
        return 2 * (2 * (x % 2) + y % 2) + b

    incidences = [[] for _ in range(8)]
    for x, y in product(range(2), repeat=2):
        for k, (dx, dy) in enumerate(((0, 0), (-1, 0), (0, -1))):
            edge = 3 * (2 * x + y) + k
            incidences[site(x, y, 0)].append(edge)
            incidences[site(x + dx, y + dy, 1)].append(edge)
    return incidences


def outcomes(k, b, extreme_swap):
    if not b:
        return k
    mapping = [3, 2, 1, 0] if extreme_swap else [0, 2, 1, 3]
    return np.take(mapping, k)


def finite(a, swap):
    nodes = graph()
    z = (np.arange(4096)[:, None] >> np.arange(12)) & 1
    amp = np.ones(len(z))
    code = np.zeros(len(z), dtype=int)
    for i, ix in enumerate(nodes):
        k = z[:, ix].sum(1)
        amp *= np.take([a, 1.0, -1.0, -a] if i % 2 else [a, 1.0, 1.0, a], k)
        code += 4**i * outcomes(k, i % 2, swap)
    weight = np.bincount(code, weights=amp, minlength=4**8) ** 2
    norm = weight.sum()
    p = weight / norm
    pair = np.bincount(np.arange(len(p)) % 16, weights=p).reshape(4, 4).T
    # Direct Eq. (43) contraction with two physical legs retained.
    doubles = []
    xx = np.indices((4, 4, 4))
    k = (xx // 2).sum(0)
    l = (xx % 2).sum(0)
    for i, ix in enumerate(nodes):
        t = (k == l) * np.take([a * a, 1.0, 1.0, a * a], k)
        if i < 2:
            t = t[..., None] * (outcomes(k, i % 2, swap)[..., None] == np.arange(4))
            ix = [*ix, 12 + i]
        doubles.extend([t, ix])
    marked = np.einsum(*doubles, [12, 13], optimize="greedy")
    gap = abs(marked / marked.sum() - pair).max()
    assert gap < 2e-13 and abs(np.log(norm / marked.sum())) < 1e-12 and p.min() >= 0
    sz = np.array([1.5, 0.5, -0.5, -1.5])
    return dict(
        norm=norm,
        marked_norm=marked.sum(),
        pair=pair,
        pair_gap=gap,
        szsz=sz @ pair @ sz,
        MI=mutual(p.reshape(256, 256)),
        pair_MI=mutual(pair),
        minimum=p.min(),
        support=np.count_nonzero(p),
    )


def tree(a, swap):
    x = a * a
    mu = np.sqrt((x - 5) / (x - 1)) if x > 5 else 0.0
    msg = np.array([1 + mu, 1 - mu]) / 2
    pair = np.zeros((4, 4))
    weights = np.array([x, 1.0, 1.0, x])
    for e, b, c, d, f in product(range(2), repeat=5):
        i = e + b + c
        j = e + d + f
        pair[i, outcomes(j, 1, swap)] += (
            weights[i] * weights[j] * np.prod(msg[[b, c, d, f]])
        )
    pair /= pair.sum()
    s = np.array([1.5, 0.5, -0.5, -1.5])
    formula = (
        -(((1 + 3 * x) / (2 * (3 + x))) ** 2)
        if x < 5
        else -(9 * x**3 - 45 * x * x + 31 * x - 27) / (4 * (x - 3) * (x - 1) ** 2)
    )
    return dict(szsz=s @ pair @ s, equation46c=formula, mu=mu)


def run():
    rows = []
    for a in (np.sqrt(3), 2.5, 2.6):
        data = [finite(a, s) for s in (False, True)]
        bp = [tree(a, s) for s in (False, True)]
        assert (
            abs(bp[1]["szsz"] - bp[1]["equation46c"]) < 1e-12
            and abs(data[0]["MI"] - data[1]["MI"]) < 1e-12
        )
        rows.append(
            dict(
                a=a,
                literal=data[0],
                B_extremes_exchanged=data[1],
                tree_literal=bp[0],
                tree_exchanged=bp[1],
            )
        )
    return rows
