"""Common-law control variate for non-expanding MI sampling; independent path-sum check."""

from study import *


def check_residual():
    rng = np.random.default_rng(810)
    seq = [rng.uniform(0.01, 1, (l, 4, r)) for l, r in [(1, 2), (2, 2), (2, 1)]]
    p = np.zeros((4,) * 3)
    for ix in np.ndindex(p.shape):
        m = np.ones(1)
        for c, s in zip(seq, ix):
            m = m @ c[:, s, :]
        p[ix] = m.item()
    p = normalized(p)
    a = np.zeros((2,) * 3)
    b = a.copy()
    for ix in np.ndindex(p.shape):
        a[tuple(i // 2 for i in ix)] += p[ix]
        b[tuple(i % 2 for i in ix)] += p[ix]
    full = entropy(a) + entropy(b) - entropy(p)
    errs = []
    for k in [1, 2, 3]:
        lc = local_scores(seq, k)
        mean = 0.0
        residual = 0.0
        worst = 0.0
        for ix in np.ndindex(p.shape):
            vals = []
            for t, sy in enumerate(
                [tuple(v // 2 for v in ix), tuple(v % 2 for v in ix), ix]
            ):
                q = [2, 2, 4][t]
                v = 0
                for i in range(len(sy)):
                    label = 0
                    for s in sy[max(0, i - k + 1) : i + 1]:
                        label = q * label + s
                    v += np.log(lc["tables"][t][i].ravel()[label])
                vals.append(v)
            score = vals[2] - vals[0] - vals[1]
            ratio = np.log(
                p[ix] / (a[tuple(i // 2 for i in ix)] * b[tuple(i % 2 for i in ix)])
            )
            mean += p[ix] * score
            residual += p[ix] * (ratio - score)
            if k == 3:
                worst = max(worst, abs(ratio - score))
        errs.extend([abs(lc["I"] - mean), abs(lc["I"] + residual - full), worst])
    assert max(errs) < 1e-12
    return dict(max_gap=max(errs), observed_paths=p.size)


def panel():
    checks, c = timed(check_residual)
    out = dict(check=checks, check_cpu=c, cases=[])
    for key in [
        (16, 13001, "irregular", 0.65, 1),
        (16, 13073, "irregular", 1.1, 1.75),
        (16, 13073, "regular", 1.1, 1.75),
        (16, 311, "irregular", 1.1, 1.75),
        (20, 13073, "irregular", 1.1, 1.75),
        (32, 311, "irregular", 1.1, 1.75),
    ]:
        start = CLOCK()
        inp = fixture(*key)
        grid = Grid(*inp[:4])
        halves = grid.mps(8)
        build = CLOCK() - start
        row = dict(key=key, build_cpu=build, methods={})
        for name in ["MPS8", "positive-order3"]:
            a, b = halves
            start = CLOCK()
            if name != "MPS8":
                a, b = project(a, 3), project(b, 3)
            seq = join(a, b, grid.J)
            method = dict(extra_build_cpu=CLOCK() - start)
            if key[0] <= 16:
                method["audit_I"], method["dense_audit_cpu"] = timed(
                    lambda: Cut(expand(a), expand(b), grid.J, 0).solve()["I"]
                )
            for k in [2, 4]:
                loc, pcpu = timed(local_scores, seq, k)
                draws = []
                for seed in [710, 711, 712, 713]:
                    mc, scpu = timed(sample_mi, seq, 512, seed, loc)
                    draws.append(dict(**mc, cpu=scpu))
                method[k] = dict(k=k, I_k=loc["I"], table_cpu=pcpu, draws=draws)
            row["methods"][name] = method
        out["cases"].append(row)
        save("sampling", out)


if __name__ == "__main__":
    panel()
