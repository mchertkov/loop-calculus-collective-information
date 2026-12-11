"""Audit the connected coefficient and the explicitly normalized open CDL matrix."""

from lab import OUT, ROOT, dump
from square import estimates, onsager
from collections import Counter
from scipy.special import lambertw
import json, math
import numpy as np


def euler_catalog():
    # A connected even graph has a closed traversal using each edge exactly once.
    shapes = set()

    def walk(u, used):
        if len(used) == 10:
            return
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            v = u[0] + dx, u[1] + dy
            e = tuple(sorted((u, v)))
            if e in used:
                continue
            new = used | {e}
            if v == (0, 0):
                x0 = min(x for bond in new for x, y in bond)
                y0 = min(y for bond in new for x, y in bond)
                shapes.add(
                    frozenset(tuple((x - x0, y - y0) for x, y in bond) for bond in new)
                )
            if abs(v[0]) + abs(v[1]) <= 10 - len(new):
                walk(v, new)

    walk((0, 0), set())
    return shapes


def coefficients():
    shapes = euler_catalog()
    single = Counter(map(len, shapes))
    pairs = Counter()
    identical = Counter()
    for s in shapes:
        A = {v for e in s for v in e}
        for z in shapes:
            k = len(s) + len(z)
            if k <= 10:
                pairs[k] += len({(x - u, y - v) for x, y in A for e in z for u, v in e})
                identical[k] += int(z == s)
    co = {k: single[k] - pairs[k] / 2 for k in sorted(single)}
    assert list(co.values()) == [1, 2, 4.5, 12]
    beta = 0.5 * math.log(2)
    t = math.tanh(beta)
    p = math.log(2) + 2 * math.log(math.cosh(beta))
    ref = onsager(beta)
    markers = json.loads(
        (ROOT / "results/comparative_loops/figure-points.json").read_text()
    )["square"]["connected"]
    curves = []
    for j, k in enumerate((0, 4, 6, 8, 10)):
        gap = ref - p - sum(w * t**d for d, w in co.items() if d <= k)
        curves.append(
            dict(
                order=k,
                bulk_gap=gap,
                marker=markers[j],
                effective_increment=(markers[j - 1] - markers[j]) / t**k if j else None,
            )
        )
    return dict(
        even_single=dict(single),
        ordered_intersections=dict(pairs),
        ordered_identical=dict(identical),
        linked=co,
        L10_extra_straight=20,
        curves=curves,
    )


def cdl(alpha, observed):
    d = 6
    q = np.exp(-4 * alpha * np.arange(d))
    a = sum(q[1:] ** 2)
    r = sum(q)
    e = np.eye(d)[0]
    v = np.outer(e, e)
    s = np.outer(q - e, e) + np.outer(e, q - e)
    T = np.outer(q, q)

    def unit(z):
        return z / np.linalg.norm(z)

    def row(name, w):
        test = unit(v + w * s)
        error = np.linalg.norm(unit(T) - test)
        formula = (
            2 - 2 * (1 + 2 * a * w) / ((1 + a) * np.sqrt(1 + 2 * a * w * w))
        ) ** 0.5
        assert abs(formula - error) < 3e-13
        return dict(
            prescription=name, weight=w, error=error, marker_difference=error - observed
        )

    rows = [row("Fig11c undressed opened sectors", 1.0)]
    for S in (5, 9):
        # Intersection conventions: shared edge or shared vertex on the square lattice.
        f = -lambertw(S * (r - 1)).real / S
        rows.extend(
            [
                row(f"Eq11 one species S={S}, L=1", np.exp(S * f)),
                row(f"exact intensive CDL f, S={S}", r**-S),
            ]
        )
    # Exact normalized projection is optimal in this support; invert its error as a diagnostic.
    from scipy.optimize import brentq

    inferred = brentq(
        lambda w: np.linalg.norm(unit(T) - unit(v + w * s)) - observed, 0, 1
    )
    return dict(
        alpha=alpha,
        trace_strand=r,
        tail_norm_squared=a,
        marker=observed,
        suppressed_weight_implied=inferred,
        closure_error=abs(T.sum() - r * r),
        double_error=np.linalg.norm(T - (v + s + np.outer(q - e, q - e))),
        trials=rows,
    )


if __name__ == "__main__":
    points = json.loads(
        (ROOT / "results/comparative_loops/figure-points.json").read_text()
    )["cdl"]
    dump(
        OUT / "replication.json",
        dict(square=coefficients(), cdl=[cdl(p["alpha"], p["single"]) for p in points]),
    )
