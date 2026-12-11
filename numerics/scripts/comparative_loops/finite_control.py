"""Direct expansion of all 4096 edge subsets on a heterogeneous open 3x3."""

import json, sys, time, os

for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.special import logsumexp


def check():
    n = 9
    rng = np.random.default_rng(140125)
    h = rng.normal(0, 0.28, n)
    edges = [
        (i, i + d) for i in range(n) for d in (1, 3) if (d == 1 and i % 3 < 2) or (d == 3 and i < 6)
    ]
    J = rng.uniform(-0.64, 0.72, len(edges))
    J[0] = 0.0
    arcs = edges + [(v, u) for u, v in edges]
    dest = np.array([v for u, v in arcs])
    x = np.zeros(len(arcs))
    reverse = (np.arange(len(arcs)) + len(edges)) % len(arcs)
    t = np.tanh(np.tile(J, 2))
    for it in range(200):
        b = h + np.bincount(dest, weights=x, minlength=n)
        cavity = np.array([b[u] for u, v in arcs]) - x[reverse]
        target = np.arctanh(t * np.tanh(cavity))
        gap = max(abs(target - x))
        if gap < 2e-15:
            break
        x = (x + target) / 2
    spin = np.array([-1.0, 1.0])
    vertex = np.exp(spin[None, :] * b[:, None])
    vertex /= vertex.sum(1, keepdims=True)
    m = vertex @ spin
    var = 1 - m * m
    pair = []
    rho = []
    for j, (u, v) in enumerate(edges):
        logp = (
            J[j] * np.outer(spin, spin)
            + cavity[j] * spin[:, None]
            + cavity[j + len(edges)] * spin[None, :]
        )
        p = np.exp(logp - logsumexp(logp))
        pair.append(p)
        rho.append((spin @ p @ spin - m[u] * m[v]) / np.sqrt(var[u] * var[v]))
    cfg = np.arange(2**n)[:, None] >> np.arange(n) & 1
    ss = 2 * cfg - 1
    exponent = ss @ h + sum(j * ss[:, u] * ss[:, v] for j, (u, v) in zip(J, edges))
    deg = np.bincount(np.array(edges).ravel(), minlength=n)
    logbase = sum(np.log(p[cfg[:, u], cfg[:, v]]) for p, (u, v) in zip(pair, edges)) + sum(
        (1 - d) * np.log(v[cfg[:, u]]) for u, (d, v) in enumerate(zip(deg, vertex))
    )
    shifts = exponent - logbase
    total = 0.0
    dangling = 0.0
    for mask in range(2 ** len(edges)):
        counts = np.zeros(n, int)
        val = 1.0
        for j, (u, v) in enumerate(edges):
            if mask >> j & 1:
                counts[u] += 1
                counts[v] += 1
                val *= rho[j]
        moments = np.sum(
            vertex * ((spin[None, :] - m[:, None]) / np.sqrt(var[:, None])) ** counts[:, None],
            axis=1,
        )
        val *= np.prod(moments)
        if 1 in counts:
            dangling += abs(val)
        total += val
    err = abs(float(shifts.mean() + np.log(total) - logsumexp(exponent)))
    assert np.ptp(shifts) < 1e-12 and err < 1e-12 and dangling < 1e-12
    return dict(
        seed=140125,
        assignments=len(cfg),
        sectors=2 ** len(edges),
        bp_iterations=it + 1,
        bp_residual=gap,
        reparameterization_offset_range=np.ptp(shifts),
        sum_abs_dangling=dangling,
        logZ_error=err,
    )


if __name__ == "__main__":
    start = time.process_time()
    data = check()
    data["cpu_s"] = time.process_time() - start
    with open(sys.argv[1], "x") as f:
        json.dump(data, f, indent=2)
