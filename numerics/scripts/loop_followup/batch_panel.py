from lab import OUT, dump
from batched import solve
from dressed import PortBP, solve as direct, np
from rectangle import solve as free
from base import generate, exact, solve_sparse, baseline, assess
import time


def main():
    rows = []
    for L in (12, 32, 64):
        for seed in (150101, 150102, 150103) if L == 32 else (150101,):
            for geo in ("regular", "irregular"):
                a = generate("II", L, seed, 0.65, geo)
                H, V, h, g = a
                ref = (
                    exact(a)
                    if L == 12
                    else solve_sparse(a, g["row_cuts"], g["col_cuts"])[0]
                )
                for k in (2, 3) if L == 12 else (3, 7):
                    previous = None
                    for name, fn in [
                        ("batch", lambda: solve(a, k)),
                        ("free", lambda: free(H, V, h, "full", {**g, "k": k})),
                        ("slow", lambda: direct(a, k)),
                    ]:
                        if name == "slow" and (L == 64 or seed != 150101):
                            continue
                        ts = time.process_time()
                        y = fn()
                        dt = time.process_time() - ts
                        m = assess(y, ref)
                        row = dict(
                            L=L,
                            seed=seed,
                            geometry=geo,
                            k=k,
                            method=name,
                            cpu_s=dt,
                            F_site=m["F_per_site"],
                            field=m["m"]["mean"],
                            bond=m["q"]["mean"],
                            times=y.get("times"),
                        )
                        if name == "batch":
                            previous = y
                        if name == "slow":
                            diff = {
                                z: float(np.max(abs(previous[z] - y[z])))
                                for z in ("F", "m", "qH", "qV")
                            }
                            row["batch_difference"] = diff
                            assert max(diff.values()) < 1e-8, (L, geo, k, diff)
                        rows.append(row)
    dump(OUT / "batch-public.json", rows)


if __name__ == "__main__":
    main()
