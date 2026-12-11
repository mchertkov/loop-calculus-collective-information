"""Reproduce selected homogeneous curves and retain computational controls."""

import json, sys, time, os
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
from square import np, shapes, coeffs, estimates
from cdl import opened, interacting
from frustrated import Regions
from collections import Counter


def exact_frustrated(beta, model):
    # Periodic midpoint quadrature of the thermodynamic free-energy integrals.
    def pressure(b, n):
        angle = (np.arange(n) + 0.5) * (2 * np.pi / n)
        a, y = angle[:, None], angle[None, :]
        if model == "villain":
            z = np.tanh(b)
            return (
                np.log(2 * np.cosh(b))
                + np.log((1 + z * z) ** 2 - 2 * z * z * (np.cos(a) + np.cos(y))).mean() / 4
            )
        s = np.sinh(-2 * b)
        # c^3+s^3=(c+s)(c^2-cs+s^2) avoids cancellation.
        c = np.cosh(2 * b)
        return (
            np.log(2)
            + np.log(
                np.exp(-2 * b) * (c * c - c * s + s * s)
                - s * (np.cos(a) + np.cos(y) + np.cos(a + y))
            ).mean()
            / 2
        )

    val = pressure(beta, 768)
    dv = np.imag(pressure(beta + 1e-12j, 768)) / 1e-12
    return dict(
        logZ_density=val, entropy=val - beta * dv, quadrature_gap=abs(val - pressure(beta, 384))
    )


def bp_loop(beta, model):
    d, n, l = (2, 1, 4) if model == "villain" else (3, 2, 3)
    t = np.tanh(beta)
    p = np.log(2) + d * np.log(np.cosh(beta))
    dp = d * t
    # First connected term per elementary frustrated face; exact on the BP branch to that order.
    delta = -n * t**l
    dd = -n * l * t ** (l - 1) * (1 - t * t)
    return dict(
        bp_logZ=p,
        bp_entropy=p - beta * dp,
        elementary_connected_logZ=p + delta,
        elementary_connected_entropy=p + delta - beta * (dp + dd),
    )


def check_ising():
    # Independent determinant symbol of the infinite square Ising model.
    a = 2 * np.pi * np.arange(32) / 32
    b = np.cos(a[:, None]) + np.cos(a[None, :])
    h = [np.ones_like(b), -2 * b, 2 + 0 * b, 2 * b, 1 + 0 * b]
    L = [0 * b]
    for n in range(1, 11):
        rhs = n * (h[n] if n < len(h) else 0) - sum(
            k * L[k] * h[n - k] for k in range(max(1, n - 4), n)
        )
        L.append(rhs / n)
    target = np.array([x.mean() / 2 for x in L])
    _, c, r = coeffs(0.2)
    observed = c / r ** np.arange(11)
    gap = max(abs(target - observed))
    assert gap < 1e-9
    return dict(determinant=target.tolist(), loop_catalog=observed.tolist(), max_gap=gap)


def main():
    start = time.process_time()
    out = {}
    out["square"] = [
        estimates(b, L) for b in (0.2, 0.3, np.log(2) / 2, 0.4, 0.5) for L in (10, 20, 30)
    ]
    out["connected_shapes"] = dict(Counter(map(len, shapes())))
    out["coefficient_check"] = check_ising()
    out["cdl"] = [opened(a) for a in (0.1, 0.4)]
    out["interpolation"] = [interacting(a, g) for a in (0.1, 0.4) for g in (0.0, 0.15, 0.5, 1.0)]
    out["frustrated"] = []
    for model in ("villain", "triangular"):
        solvers = {l: Regions(model, l) for l in (1, 2)}
        prior = {1: None, 2: None}
        for beta in (0.125, 0.4, 1.0, 2.0, 3.0) + ((4.0,) if model == "villain" else ()):
            row = dict(
                model=model,
                beta=beta,
                exact=exact_frustrated(beta, model),
                controls=bp_loop(beta, model),
            )
            for l, g in solvers.items():
                t = time.process_time()
                r, prior[l] = g.solve(
                    beta, cap=3500, start=prior[l], damping=0.14 if l == 1 else 0.05
                )
                r["cpu_s"] = time.process_time() - t
                row["R" + str(l)] = r
            out["frustrated"].append(row)
            print(model, beta, flush=True)
    out["cpu_s"] = time.process_time() - start
    with open(sys.argv[1], "x") as stream:
        json.dump(out, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
