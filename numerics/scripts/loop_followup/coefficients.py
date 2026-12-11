"""Coefficient-by-coefficient validation in physical coordinates at the original sparse base."""

from lab import OUT, dump
from dense_errors import (
    groups,
    exact,
    generate,
    reference,
    PortBP,
    solve,
    physical_jet,
    np,
)


def main():
    rows = []
    checks = []
    saved = {}
    for seed in (150101, 150102, 150103):
        for geo in ("regular", "irregular"):
            a = generate("III", 12, seed, 1.0, geo)
            base, mask, g = reference(a)
            env = PortBP(a)

            def along(t):
                return (*(s + t * (x - s) for x, s in zip(a[:2], base)), a[2], g)

            def delta(t):
                q = along(t)
                v = groups(solve(q, 2, jet=2, env=env), mask)
                w = groups(physical_jet(q, 2), mask)
                return {k: v[k] - w[k] for k in w}

            d0, dp, dm, actual = map(delta, (0.0, 1.0, -1.0, 0.04))
            for k, z in d0.items():
                l = (dp[k] - dm[k]) / 2
                q = (dp[k] + dm[k]) / 2 - z
                gap = np.max(abs(actual[k] - z - 0.04 * l - 0.04**2 * q))
                assert gap < 1e-10
                label = f"{geo}_{seed}_{k}"
                saved[label] = np.stack((z, l, q))
                rows.append(
                    dict(
                        seed=seed,
                        geometry=geo,
                        group=k,
                        constant=np.mean(abs(z)),
                        linear=np.mean(abs(l)),
                        quadratic=np.mean(abs(q)),
                        zero_max=np.max(abs(z)),
                        reconstruction=gap,
                    )
                )
                if k == "omitted":
                    assert np.max(abs(q)) < 1e-10
            if seed == 150101:
                for t in (0.02, 0.16):
                    model = along(t)
                    rng = np.random.default_rng(129)
                    for axis in ("field", "retained", "omitted"):
                        vec = [rng.normal(size=np.shape(x)) for x in model[:3]]
                        for j in range(2):
                            vec[j] *= (
                                (mask[j] if axis == "omitted" else ~mask[j])
                                if axis != "field"
                                else 0
                            )
                        if axis != "field":
                            vec[2] *= 0
                        scale = np.sqrt(sum(np.sum(x * x) for x in vec))
                        vec = [x / scale for x in vec]
                        for p in (1, 2):
                            q = physical_jet(model, p)
                            d = sum(
                                np.sum(q[key] * x)
                                for key, x in zip(("qH", "qV", "m"), vec)
                            )
                            e = 1e-4
                            fv = [
                                physical_jet(
                                    (
                                        *(
                                            v + s * e * w
                                            for v, w in zip(model[:3], vec)
                                        ),
                                        g,
                                    ),
                                    p,
                                )["F"]
                                for s in (-1, 1)
                            ]
                            gap = abs((fv[1] - fv[0]) / (2 * e) - d)
                            checks.append(
                                dict(geometry=geo, t=t, order=p, axis=axis, error=gap)
                            )
                            assert gap < 1e-7
    with (OUT / "coefficient-vectors.npz").open("xb") as f:
        np.savez_compressed(f, **saved)
    dump(OUT / "coefficients.json", dict(rows=rows, finite_differences=checks))


if __name__ == "__main__":
    main()
