"""Independent physical-weight check and the KL-majorized triangular continuation."""

import os

for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import json, sys, time
from itertools import product
import numpy as np
from frustrated import Regions, DIR


def tensor_identity(family):
    n = 2
    degree = 3 if family == "triangular" else 2
    spins = np.array(list(product((1, -1), repeat=4)))
    aux = np.array(list(product((1, -1), repeat=degree * 4)), dtype=np.int8)
    weights = np.ones((16, len(aux)))
    beta = 0.47
    fields = np.array([0.13, -0.27, 0.31, -0.18])
    expected = spins @ fields
    ev = np.sqrt([2 * np.cosh(beta), 2 * np.sinh(beta)])
    for y, x in product(range(n), repeat=2):
        u = y * n + x
        for k, (dx, dy) in enumerate(DIR[:degree]):
            v = ((y + dy) % n) * n + (x + dx) % n
            s, t = spins[:, u, None], spins[:, v, None]
            a = aux[:, degree * u + k]
            j = -1 if family == "triangular" or (k == 0 and y % 2) else 1
            expected += j * beta * spins[:, u] * spins[:, v]
            if family == "triangular":
                weights *= np.exp(-beta * s * a) * (t == a)
            elif j < 0:
                weights *= (s == a) * np.exp(-beta * t * a)
            else:
                weights *= (ev[0] + s * a * ev[1]) * (ev[0] + t * a * ev[1]) / 4
    gap = max(abs(spins @ fields + np.log(weights.sum(1)) - expected))
    assert gap < 1e-12
    return dict(
        model=family, physical_states=len(spins), auxiliary_states=len(aux), max_logweight_gap=gap
    )


def triangular(level, inner_damping=0.30):
    region = Regions("triangular", level)
    damp = 0.14 if level == 1 else 0.05
    # Feasible initial beliefs at a distinct temperature before majorization.
    old = {}
    base, msg = region.solve(2.9, cap=6000, damping=damp, beliefs_out=old)
    assert base["converged"]
    history = []
    for k in range(120):
        cur = {}
        r, msg = region.solve(
            3.0, cap=3000, start=msg, damping=inner_damping, anchor=old, beliefs_out=cur, tol=2e-9
        )
        gap = max(abs(cur[i] - old[i]).sum() for i in cur)
        history.append(
            dict(
                pressure=r["logZ_density"],
                inner_overlap=r["overlap"],
                belief_change=gap,
                inner_sweeps=r["iterations"],
            )
        )
        if not r["converged"] or gap < 2e-8:
            break
        old = cur
    stationary, _ = region.solve(3.0, cap=0, start=msg)
    return dict(
        level=level,
        inner_damping=inner_damping,
        history=history,
        entropy=r["entropy"],
        exact_equation_overlap=stationary["overlap"],
        pressure_decreases=max(
            [0] + [a["pressure"] - b["pressure"] for a, b in zip(history, history[1:])]
        ),
    )


if __name__ == "__main__":
    t = time.process_time()
    result = dict(
        pointwise=[tensor_identity(x) for x in ("villain", "triangular")],
        majorization=(
            [triangular(2, 0.055)] if "--slower" in sys.argv else [triangular(i) for i in (1, 2)]
        ),
    )
    result["cpu_s"] = time.process_time() - t
    with open(sys.argv[1], "x") as f:
        json.dump(result, f, indent=2)
