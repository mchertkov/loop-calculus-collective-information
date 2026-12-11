"""Embedded generalized loops through ten edges, on the square Ising BP branch."""

from collections import Counter
from functools import lru_cache
from itertools import product
import numpy as np
from scipy.integrate import quad


def edge(a, b):
    return tuple(sorted((a, b)))


def near(u):
    x, y = u
    return ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))


def vertices(s):
    return {u for e in s for u in e}


def shift(s, dx, dy):
    return frozenset(tuple((i + dx, j + dy) for i, j in e) for e in s)


def canon(s):
    v = vertices(s)
    return shift(s, -min(i for i, j in v), -min(j for i, j in v))


@lru_cache(None)
def shapes(cap=10):
    """Generate each translation class by ears; bridge-separated cycles need a separate path."""
    if not 4 <= cap <= 10:
        raise ValueError("the connected-shape catalog supports edge cutoffs four through ten")
    found = set()

    def walk(path, visit):
        for v in near(path[-1]):
            if v == path[0] and len(path) >= 4:
                visit(frozenset(edge(u, w) for u, w in zip(path, path[1:] + [v])))
            elif v not in path and len(path) < cap:
                walk(path + [v], visit)

    walk([(0, 0)], lambda s: found.add(canon(s)))
    queue = list(found)
    while queue:
        base = queue.pop()
        sites = vertices(base)

        def ear(u, path, extra):
            if len(base) + len(extra) >= cap:
                return
            for v in near(u):
                e = edge(u, v)
                if e in base or e in extra:
                    continue
                step = extra | {e}
                if v in sites:
                    new = canon(base | step)
                    if new not in found:
                        found.add(new)
                        queue.append(new)
                elif v not in path:
                    ear(v, path | {v}, step)

        if cap - len(base) >= 1:
            for u in sites:
                ear(u, {u}, set())
    square = next(s for s in found if len(s) == 4)
    for i, j in product(range(-4, 5), repeat=2):
        other = shift(square, i, j)
        if vertices(square) & vertices(other):
            continue
        for u in vertices(square):
            for v in near(u):
                if v in vertices(other):
                    found.add(canon(square | other | {edge(u, v)}))
                elif v not in vertices(square):
                    for w in near(v):
                        if w in vertices(other):
                            found.add(canon(square | other | {edge(u, v), edge(v, w)}))
    return tuple(sorted((s for s in found if len(s) <= cap), key=lambda s: (len(s), sorted(s))))


def coeffs(beta):
    t = np.tanh(beta)
    cavity = np.sqrt(max(0.0, (3 * t - 1) / (t * t * (3 - t))))
    m = np.tanh(4 * np.arctanh(t * cavity))
    q = (t + cavity * cavity) / (1 + t * cavity * cavity)
    rho = (q - m * m) / (1 - m * m)
    bp = (
        2 * np.log(np.cosh(beta))
        + np.log((1 + t * cavity) ** 4 + (1 - t * cavity) ** 4)
        - 2 * np.log1p(t * cavity * cavity)
    )
    mom = {
        k: sum((1 + s * m) / 2 * ((s - m) / np.sqrt(1 - m * m)) ** k for s in (-1, 1))
        for k in (2, 3, 4)
    }
    allsh = shapes()
    a = []
    c = np.zeros(11)
    for s in allsh:
        counts = Counter(v for e in s for v in e)
        weight = rho ** len(s) * np.prod([mom[k] for k in counts.values()])
        c[len(s)] += weight
        a.append(weight)
    for i, s in enumerate(allsh):
        for j, u in enumerate(allsh):
            k = len(s) + len(u)
            if k > 10:
                break
            offsets = {(x - v, y - w) for x, y in vertices(s) for v, w in vertices(u)}
            c[k] -= 0.5 * len(offsets) * a[i] * a[j]
    return bp, c, rho


def onsager(beta):
    sh = np.sinh(2 * beta)
    fun = lambda a: np.arccosh(max(1.0, sh + 1 / sh - np.cos(a)))
    return np.log(2 * sh) / 2 + quad(fun, 0, np.pi, epsabs=1e-13)[0] / (2 * np.pi)


def estimates(beta, L):
    if L < 10 or beta <= 0:
        raise ValueError(
            "the periodic expansion assumes a positive temperature parameter and L >= 10"
        )
    bp, c, rho = coeffs(beta)
    # At L=10 the torus also has 2L noncontractible straight loops at this cutoff.
    c = c.copy()
    if L == 10:
        c[10] += 2 * rho**10 / L
    out = []
    for k in (4, 6, 8, 10):
        poly = (L**2) * c[: k + 1]
        mass = 1 + poly.sum() + 0.5 * np.convolve(poly, poly)[: k + 1].sum()
        out.append(
            dict(
                k=k,
                cluster_f=-(bp + c[: k + 1].sum()) / beta,
                finite_f=-(bp + np.log(mass) / L**2) / beta,
            )
        )
    return dict(
        beta=beta,
        L=L,
        exact_bulk_f=-onsager(beta) / beta,
        bp_f=-bp / beta,
        cluster_coefficients=c.tolist(),
        rows=out,
    )
