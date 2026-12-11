"""Compare derivative contracts, diagnostics and full physical outputs on public grids."""

import os

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
from dressed import solve, PortBP, np
from base import generate, exact, assess, baseline, joint, solve_sparse, source
from rectangle import solve as free
from dense import cumulant, physical_jet
from interface import second
from gbp_marks import experiment
import json, time, sys


def main():
    t0 = time.process_time()
    rows = []

    def call(name, fn, **meta):
        t = time.process_time()
        r = dict(method=name, **meta)
        rows.append(r)
        try:
            y = fn()
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            r.update(error=str(exc), cpu_s=time.process_time() - t)
            return None
        r["cpu_s"] = time.process_time() - t
        if isinstance(y, dict) and "diagnostics" in y:
            r.update(y["diagnostics"])
        return y

    gbp = call("spin GBP marked contractions", experiment)
    if gbp is None:
        raise ArithmeticError(rows[-1])
    rows[-1]["cases"] = gbp
    for family, L, geo, eps in [
        ("II", 12, "regular", 0.65),
        ("II", 32, "regular", 0.65),
        ("II", 32, "irregular", 0.65),
        ("III", 12, "regular", 0.03),
        ("III", 16, "regular", 0.18),
        ("III", 32, "regular", 0.03),
    ]:
        a = generate(family, L, 140124, eps, geo)
        H, V, h, g = a
        meta = dict(family=family, L=L, geometry=geo, strength=eps)
        if L <= 16:
            ref = call("exact physical reference", lambda: exact(a), **meta)
        elif family == "II":
            ref = call(
                "positive port reference",
                lambda: solve_sparse(a, g["row_cuts"], g["col_cuts"])[0],
                **meta,
            )
        else:
            ref = call(
                "physical MPS16 comparison only", lambda: baseline(a, "mps", rank=16), **meta
            )
        env = call("calibrate sparse block BP for matched comparisons", lambda: PortBP(a), **meta)
        plans = []
        if family == "II":
            for k in [2, 3] if L == 12 else [3, 7]:
                plans.extend(
                    [
                        (
                            "free rectangle " + str(k),
                            lambda k=k: free(H, V, h, "full", {**g, "k": k}),
                        ),
                        ("BP dressed " + str(k), lambda k=k: solve(a, k, env=env)),
                    ]
                )
            plans.extend(
                [
                    ("exact joint", lambda: joint(H, V, h, g)),
                    ("coarse MPS4", lambda: baseline(a, "coarse_mps", rank=4)),
                    ("coarse MPS8", lambda: baseline(a, "coarse_mps", rank=8)),
                ]
            )
        else:
            for k in [2, 3] if L <= 16 else [2]:
                for d in (1, 2):
                    plans.append(
                        (
                            f"dressed rectangle {k} seam order {d}",
                            lambda k=k, d=d: solve(a, k, jet=d, env=env),
                        )
                    )
            plans.append(("physical MPS8", lambda: baseline(a, "mps", rank=8)))
            if L <= 16:
                plans.append(("all-pair physical jet", lambda: physical_jet(a, 2)))
        if L == 12:
            plans.extend(
                [
                    ("conventional plaquette GBP", lambda: baseline(a, "gbp")),
                    (
                        "block BP plus plaquette correction",
                        lambda: source("t10").solve(H, V, h, "full", dict(b=4, correction=True)),
                    ),
                ]
            )
        for name, fn in plans:
            out = call(name, fn, **meta)
            if out is not None:
                metrics = assess(out, ref)
                rows[-1].update(
                    F_site=metrics["F_per_site"],
                    site_mae=metrics["m"]["mean"],
                    bond_mae=metrics["q"]["mean"],
                    worst_bond=metrics["q"]["maximum"],
                )
        if L == 12:
            jet = 0 if family == "II" else 2
            frozen = call(
                "fixed-message gradient", lambda: solve(a, 2, jet=jet, env=env, adapt=False), **meta
            )
            adaptive = call(
                "adaptive-message gradient", lambda: solve(a, 2, jet=jet, env=env), **meta
            )
            probes = [(2, (4, 4), "m"), (0, (1, 3), "qH"), (0, (2, 3), "qH"), (1, (5, 6), "qV")]
            for axis, idx, key in probes:
                for redo in (False, True):

                    def diff():
                        vals = []
                        for sign in (-1, 1):
                            coeff = [v.copy() for v in a[:3]]
                            coeff[axis][idx] += sign * 2e-5
                            vals.append(
                                solve((*coeff, g), 2, jet, env=None if redo else env, adapt=False)[
                                    "F"
                                ]
                            )
                        return (vals[1] - vals[0]) / 4e-5

                    d = call("physical source", diff, **meta, adapt=redo, coordinate=[key, *idx])
                    expected = (adaptive if redo else frozen)[key][idx]
                    rows[-1].update(predicted=expected, difference=d, gap=abs(expected - d))
                    assert abs(expected - d) < 4e-7
    with open(sys.argv[1], "x") as stream:
        json.dump(
            dict(rows=rows, cpu_s=time.process_time() - t0),
            stream,
            indent=2,
            default=lambda x: x.item(),
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
