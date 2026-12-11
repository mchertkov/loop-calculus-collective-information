"""Anchored WGI restricted region products on finite heterogeneous spin grids."""

import itertools
import numpy as np
from scipy.special import logsumexp
from acadi.hybrid.regions import parents_for, solve as gbp
from acadi.hybrid.factors import Graph
from acadi.hybrid.design import BUDGET
from acadi.workflow_factors import Meter
from acadi.model import Ising


def fixture(family, n=4, seed=140122):
    rng = np.random.default_rng(seed)
    edges = []
    parents = []
    for i, j in itertools.product(range(n), repeat=2):
        u = n * i + j
        if j + 1 < n:
            edges.append(
                (
                    u,
                    u + 1,
                    -0.45 if family == "triangular" or (family == "villain" and i % 2) else 0.45,
                )
            )
        if i + 1 < n:
            edges.append((u, u + n, -0.45 if family == "triangular" else 0.45))
        if i + 1 < n and j + 1 < n:
            if family == "triangular":
                edges.append((u + 1, u + n, -0.45))
                parents.extend([(u, u + 1, u + n), (u + 1, u + n, u + n + 1)])
            else:
                parents.append((u, u + 1, u + n, u + n + 1))
    edges = [(u, v, j + rng.normal(0, 0.025)) for u, v, j in edges]
    return Ising(n * n, edges, rng.normal(0, 0.24, n * n)), parents


def calibrate(model, parents):
    graph = Graph.from_model(model)
    s = gbp(graph, parents_for(graph, list(parents)), 420, 1e-10, 0.77, Meter(BUDGET))
    if not s.metrics["converged"]:
        raise ArithmeticError("spin region calibration failed")
    return s


def marked(model, cal, k, delta=None):
    n = int(np.sqrt(model.n))
    N = model.n
    pairs = [(i, j) for i, j, w in model.edges]
    delta = np.zeros(N + len(pairs)) if delta is None else delta
    from dressed import interval_coeff

    F = cal.logz
    mom = np.zeros(len(delta))
    identity = None
    for i, j, cr in interval_coeff(range(n + 1), k):
        for a, b, cc in interval_coeff(range(n + 1), k):
            region = [r * n + c for r in range(i, j) for c in range(a, b)]
            bits = (np.arange(1 << len(region))[:, None] >> np.arange(len(region))) & 1
            inds = {s: p for p, s in enumerate(region)}
            sub = sorted((r for r in cal.beliefs if set(r) <= set(region)), key=lambda r: -len(r))
            counts = {}
            u = np.zeros(len(bits))
            for r in sub:
                count = 1 - sum(v for s, v in counts.items() if set(r) < set(s))
                counts[r] = count
                if count:
                    u += count * cal.beliefs[r][tuple(bits[:, inds[s]] for s in r)]
            spins = 2 * bits - 1
            ids = region.copy()
            cols = [spins[:, j] for j in range(len(region))]
            for t, (x, y) in enumerate(pairs):
                if x in inds and y in inds:
                    ids.append(N + t)
                    cols.append(spins[:, inds[x]] * spins[:, inds[y]])
            obs = np.stack(cols, axis=1)
            exponent = u + obs @ delta[ids]
            z = logsumexp(exponent)
            F += cr * cc * z
            mom[ids] += cr * cc * (np.exp(exponent - z) @ obs)
            if len(region) == N:
                identity = float(np.max(abs(model.energy_logweight(spins) - cal.logz - u)))
    return F, mom, identity


def experiment():
    rows = []
    for family in ("ferromagnet", "villain", "triangular"):
        m, parents = fixture(family)
        s = calibrate(m, parents)
        n = m.n
        spin = 2 * ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) - 1
        e = m.energy_logweight(spin)
        z = logsumexp(e)
        p = np.exp(e - z)
        ref = np.r_[p @ spin, [p @ (spin[:, i] * spin[:, j]) for i, j, _ in m.edges]]
        for k in (2, 3, 4):
            f, o, gap = marked(m, s, k)
            rows.append(
                dict(
                    family=family,
                    k=k,
                    F_gap=float(f - z),
                    site_mae=float(np.mean(abs(o[:n] - ref[:n]))),
                    bond_mae=float(np.mean(abs(o[n:] - ref[n:]))),
                    pointwise_log_gap=gap,
                    gbp_logZ=s.logz,
                    exact_logZ=z,
                    overlap=s.metrics["overlap"],
                )
            )
            if gap is not None:
                assert gap < 2e-8 and np.max(abs(o - ref)) < 2e-8
            if k == 3:
                v = np.random.default_rng(140123).normal(size=len(o))
                eps = 2e-5
                frozen = []
                recal = []
                for t in [-eps, eps]:
                    frozen.append(marked(m, s, k, t * v)[0])
                    m2 = Ising(
                        n,
                        [(x, y, j + t * v[n + a]) for a, (x, y, j) in enumerate(m.edges)],
                        m.fields + t * v[:n],
                    )
                    recal.append(marked(m2, calibrate(m2, parents), k)[0])
                rows[-1].update(
                    frozen_direction=float(o @ v),
                    frozen_difference=(frozen[1] - frozen[0]) / (2 * eps),
                    recalibrated_difference=(recal[1] - recal[0]) / (2 * eps),
                )
                assert abs(rows[-1]["frozen_difference"] - o @ v) < 1e-7
    return rows
