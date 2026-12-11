"""Independent finite-strength binary source probes and original port-rect equivalence."""

from base import np, generate, exact, joint, baseline
from rectangle import solve
from measure import run


def main(j):
    for L, geo in ((12, "irregular"), (32, "regular"), (64, "regular")):
        a = generate("II", L, 130113, 0.65, geo)
        H, V, h, g = a
        if geo == "regular":
            orig = j.call(
                "original batched port-rect7", lambda: baseline(a, "coarse_rect", "Fm", k=7), L=L
            )
            now = j.call(
                "marked rectangle at the same coefficients",
                lambda: solve(H, V, h, "full", dict(**g, k=7)),
                L=L,
            )
            ef = abs(now["F"] - orig["F"])
            em = abs(now["m"] - orig["m"]).max()
            j.rows[-1].update(F_gap=ef, maximum_site_gap=em)
            assert ef < 1e-8 and em < 1e-10
        rng = np.random.default_rng(5101)
        vec = rng.choice([-1.0, 1.0], h.shape) if L == 12 else np.zeros_like(h)
        if L > 12:
            vec[L // 2, L // 2 + 1] = 1
        x = j.call(
            "analytic exact field tangent",
            lambda: solve(H, V, h, "Cv", dict(**g, k=len(g["row_cuts"]) - 1, v=vec)),
            L=L,
        )

        def tilt_sum():
            if L == 12:

                def means(field):
                    return exact((H, V, field, g))["m"]

            else:

                def means(field):
                    return joint(H, V, field, g, "Fm")["m"]

            m = means(h)
            cv = np.zeros_like(m)
            t = np.tanh(0.5)
            for ii, jj in zip(*np.nonzero(vec)):
                field = h.copy()
                field[ii, jj] += 0.5
                cv += vec[ii, jj] * (means(field) - m) * (1 + t * m[ii, jj]) / t
            return cv

        y = j.call(
            "exact identity finite-strength physical tilt",
            tilt_sum,
            L=L,
            nonzero_sites=int(np.count_nonzero(vec)),
        )
        gap = abs(y - x["Cv"]).max()
        j.rows[-1]["max_gap"] = gap
        assert gap < 1e-9
    # Truncated analytic derivative uses a signed sum; check its own site gradient.
    a = generate("II", 16, 130113, 0.65, "irregular")
    H, V, h, g = a
    v = rng.normal(size=h.shape)
    y = j.call("truncated rectangle tangent", lambda: solve(H, V, h, "Cv", dict(**g, k=2, v=v)))
    for step in (1e-4, 5e-5, 2.5e-5):

        def perturb():
            return (
                solve(H, V, h + step * v, "Fm", dict(**g, k=2))["m"]
                - solve(H, V, h - step * v, "Fm", dict(**g, k=2))["m"]
            ) / (2 * step)

        check = j.call("truncated site-map perturbation", perturb, step=step)
        gap = abs(check - y["Cv"]).max()
        j.rows[-1]["max_gap"] = gap
        assert gap < 1e-4


if __name__ == "__main__":
    run(main)
