"""Measure the archived physical plaquette solver through convergence or a sweep cap."""

from dressed import np
from base import generate, exact, assess, baseline
import json, sys, time

if __name__ == "__main__":
    rows = []
    t0 = time.process_time()
    for fam, eps in (("II", 0.65), ("III", 0.03)):
        a = generate(fam, 12, 140124, eps, "regular")
        ref = exact(a)
        for cap in (48, 2400):
            t = time.process_time()
            q = baseline(a, "gbp", sweeps=cap)
            err = assess(q, ref)
            rows.append(
                dict(
                    family=fam,
                    seed=140124,
                    L=12,
                    sweep_cap=cap,
                    sweeps=q["gbp_sweeps"],
                    convergence_residual=q["gbp_residual"],
                    cpu_s=time.process_time() - t,
                    F_site=err["F_per_site"],
                    site_mae=err["m"]["mean"],
                    bond_mae=err["q"]["mean"],
                )
            )
        from plaquette import solve_plaquettes

        t = time.process_time()
        stabilized = solve_plaquettes(a)
        err = assess(stabilized, ref)
        rows.append(
            dict(
                family=fam,
                L=12,
                seed=140124,
                step=0.08,
                **{
                    k: stabilized[k]
                    for k in ("sweeps", "overlap", "log_message_residual", "converged")
                },
                F_site=err["F_per_site"],
                site_mae=err["m"]["mean"],
                bond_mae=err["q"]["mean"],
                cpu_s=time.process_time() - t,
            )
        )
    with open(sys.argv[1], "x") as f:
        json.dump(dict(rows=rows, cpu_s=time.process_time() - t0), f, indent=2)
