"""Separate signed error vectors at fixed physical coordinates along one omitted-edge ray."""

from lab import OUT, dump
from dressed import PortBP, solve, np
from dense import physical_jet, reference
from base import exact, generate


def groups(q, masks):
    u, v = q["qH"], q["qV"]
    return dict(
        F=np.array(q["F"] / q["m"].size),
        field=q["m"].ravel(),
        retained=np.r_[u[~masks[0]], v[~masks[1]]],
        omitted=np.r_[u[masks[0]], v[masks[1]]],
    )


def errs(a, b):
    return {k: float(np.mean(abs(a[k] - b[k]))) for k in a}


def main():
    rows = []
    for seed in (150101, 150102, 150103):
        for geo in ("regular", "irregular"):
            base = generate("III", 12, seed, 1.0, geo)
            ref, masks, g = reference(base)
            env = PortBP(base)
            for t in (0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32):
                a = (*(b + t * (x - b) for b, x in zip(ref, base[:2])), base[2], g)
                truth = groups(exact(a), masks)
                for p in (1, 2):
                    jet = groups(physical_jet(a, p), masks)
                    local = groups(solve(a, 2, jet=p, env=env), masks)
                    rows.append(
                        dict(
                            seed=seed,
                            geometry=geo,
                            strength=t,
                            p=p,
                            taylor=errs(jet, truth),
                            regional=errs(local, jet),
                            total=errs(local, truth),
                        )
                    )
    dump(OUT / "dense-errors.json", rows)


if __name__ == "__main__":
    main()
