"""Finite torus Pfaffian spin structures, checked against a periodic spin transfer."""

import os

for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import json, sys, time
import numpy as np
from scipy.special import logsumexp


def pressure(beta, L):
    t = np.tanh(beta)
    logs = []
    for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
        x = np.pi * (2 * np.arange(L) + a) / L
        y = np.pi * (2 * np.arange(L) + b) / L
        # The periodic zero mode is (1-2t-t^2)^2.
        symbol = (1 - 2 * t - t * t) ** 2 + 4 * t * (1 - t * t) * (
            np.sin(x[:, None] / 2) ** 2 + np.sin(y / 2) ** 2
        )
        logs.append(0.5 * np.log(symbol).sum())
    sign = np.sign(2 * t + t * t - 1)
    correction = logsumexp(logs, b=[sign, 1, 1, 1]) - np.log(2.0)
    return np.log(2) + 2 * np.log(np.cosh(beta)) + correction / L**2


def spin_transfer(beta, L):
    bits = 2 * ((np.arange(2**L)[:, None] >> np.arange(L)) & 1) - 1
    row = (bits * np.roll(bits, 1, axis=1)).sum(1)
    T = np.exp(beta * (bits @ bits.T + (row[:, None] + row) / 2))
    return np.log(np.linalg.matrix_power(T, L).trace()) / L**2


if __name__ == "__main__":
    t = time.process_time()
    temps = [0.2, 0.3, np.log(2) / 2, 0.4, 0.5]
    controls = [
        dict(beta=b, L=L, error=abs(pressure(b, L) - spin_transfer(b, L)))
        for L in (3, 4, 6, 10)
        for b in temps
    ]
    assert max(r["error"] for r in controls) < 1e-12
    rows = [dict(L=L, beta=b, pressure=pressure(b, L)) for L in (10, 20, 30) for b in temps]
    with open(sys.argv[1], "x") as f:
        json.dump(dict(controls=controls, rows=rows, cpu_s=time.process_time() - t), f, indent=2)
