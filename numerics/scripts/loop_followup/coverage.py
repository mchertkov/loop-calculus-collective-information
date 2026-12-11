"""Separate changes from the sparse base and verify coverage of each physical source."""

from lab import OUT, dump
from dense_errors import groups, generate, reference, PortBP, solve, exact, np
from dressed import embedded_rectangles


def main():
    rows = []
    for seed in (150101, 150102, 150103):
        for geo in ("regular", "irregular"):
            a = generate("III", 12, seed, 1.0, geo)
            ref, masks, geom = reference(a)
            env = PortBP(a)
            cover = [np.zeros_like(x) for x in a[:3]]
            hit = [v.copy() for v in cover]
            for coef, r, s, c, d, _, _ in embedded_rectangles(a, 2, env):
                for i, sl in enumerate(
                    (np.s_[r:s, c : d - 1], np.s_[r : s - 1, c:d], np.s_[r:s, c:d])
                ):
                    cover[i][sl] += coef
                    hit[i][sl] += 1
            assert all((v == 1).all() for v in cover)
            biases = {}
            for t in (0.0, 0.01, 0.04, 0.16, 0.32):
                model = (*(b + t * (x - b) for x, b in zip(a[:2], ref)), a[2], geom)
                local = groups(solve(model, 2, jet=2, env=env), masks)
                truth = groups(exact(model), masks)
                for k in truth:
                    raw = local[k] - truth[k]
                    if t == 0:
                        biases[k] = raw
                    b = biases[k]
                    change = raw - b
                    rows.append(
                        dict(
                            geometry=geo,
                            seed=seed,
                            t=t,
                            group=k,
                            bias=np.mean(abs(b)),
                            change=np.mean(abs(change)),
                            total=np.mean(abs(raw)),
                            cancellation=np.mean(abs(b) + abs(change) - abs(raw)),
                            physical_min_coverage=min(x.min() for x in hit),
                        )
                    )
    dump(OUT / "coverage.json", rows)


if __name__ == "__main__":
    main()
