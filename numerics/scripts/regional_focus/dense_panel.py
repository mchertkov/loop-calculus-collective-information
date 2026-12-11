from base import np, generate, exact, assess, source, baseline, joint
from dense import reference, cumulant, physical_jet
from measure import run


def main(j):
    for L in (8, 12):
        for seed in (130111, 130112):
            for eps in (0.03, 0.18):
                a = generate("III", L, seed, eps)
                H, V, h, g = a
                meta = dict(L=L, seed=seed, eps=eps)
                ref = j.call("original physical transfer", lambda: exact(a), **meta)
                first = j.call("joint first order", lambda: cumulant(a), **meta)
                j.rows[-1].update(
                    metrics=assess(first, ref),
                    linear=first["linear"],
                    half_variance=first["full_half_variance"],
                    regional_calls=first["regional_calls"],
                )
                for name, fn in [
                    ("physical Taylor 1", lambda: physical_jet(a, 1)),
                    ("physical Taylor 2", lambda: physical_jet(a, 2)),
                    ("diagonal second", lambda: cumulant(a, 2)),
                    ("promote two plus first", lambda: cumulant(a, 1, 2)),
                    (
                        "direct two-edge restoration",
                        lambda: cumulant(a, 0, 2, restored_moments=True),
                    ),
                    ("rank8", lambda: baseline(a, "mps", rank=8)),
                    ("plaquette GBP", lambda: baseline(a, "gbp")),
                    (
                        "block BP",
                        lambda: source("t10").solve(H, V, h, "full", dict(b=4, correction=False)),
                    ),
                    (
                        "corrected block BP",
                        lambda: source("t10").solve(H, V, h, "full", dict(b=4, correction=True)),
                    ),
                    ("two-level Fm", lambda: baseline(a, "two_level", "Fm", k=4)),
                ]:
                    # Block comparisons on one full set of small/large, weak/strong analogues.
                    if seed == 130112 and "BP" in name:
                        continue
                    try:
                        y = j.call(name, fn, **meta)
                    except (ValueError, ArithmeticError, RuntimeError):
                        continue
                    if name == "two-level Fm":
                        metric = dict(
                            F_per_site=abs(y["F"] - ref["F"]) / L**2,
                            m_mean=np.mean(abs(y["m"] - ref["m"])),
                        )
                    else:
                        metric = assess(y, ref)
                    j.rows[-1].update(
                        metrics=metric,
                        detail={
                            k: y[k]
                            for k in (
                                "linear",
                                "diagonal_half_variance",
                                "full_half_variance",
                                "regional_calls",
                                "promoted",
                                "selection_s",
                            )
                            if k in y
                        },
                    )
                    if name == "physical Taylor 1":
                        gap = max(
                            float(np.max(abs(y[k] - first[k]))) for k in ("F", "m", "qH", "qV")
                        )
                        j.rows[-1]["independent_first_max"] = gap
                        assert gap < 5e-9, gap
                    if name == "physical Taylor 2":
                        gap = abs(y["full_half_variance"] - first["full_half_variance"])
                        j.rows[-1]["independent_variance_half_error"] = gap
                        assert gap < 1e-9, gap
                print("dense", L, seed, eps, flush=True)


if __name__ == "__main__":
    run(main)
