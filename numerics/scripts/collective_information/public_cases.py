"""Public pre-authorization experiments; no access to campaign holdouts or providers."""

from time import perf_counter
from boundary import Cut, adaptive_cut, original_cut, physical_mps_cut, sparse_cut, np
from windows import windows
from base import generate, exact
from marginals import marginals
from rectangle import solve as rectangle
from scipy.special import xlogy


def clock(fn):
    start = perf_counter()
    value = fn()
    return value, perf_counter() - start


def tables(v):
    s = np.array([1.0, -1.0])
    return (
        1
        + v["m"][:, None, None] * s[None, :, None]
        + v["n"][:, None, None] * s
        + v["q"][:, None, None] * np.outer(s, s)
    ) / 4


def comparison(name, build, truth):
    start = perf_counter()
    try:
        cut = build()
        v = cut.solve()
    except ArithmeticError as ex:
        return dict(method=name, failure=str(ex), seconds=perf_counter() - start)
    elapsed = perf_counter() - start
    tv = abs(tables(v) - tables(truth)).sum((1, 2)) / 2
    return dict(
        method=name,
        I=v["I"],
        F=v["F"],
        I_error=abs(v["I"] - truth["I"]),
        F_error=abs(v["F"] - truth["F"]),
        pair_TV=tv,
        mean_TV=tv.mean(),
        max_TV=tv.max(),
        minimum=tables(v).min(),
        seconds=elapsed,
    )


def public_islands():
    rows = []
    for kind in ("regular", "irregular"):
        for n in (8, 16, 32, 64):
            seed = 13001
            H, V, h, g = generate("II", n, seed, 0.65, kind)
            col = g["col_cuts"][len(g["col_cuts"]) // 2]
            ref, build = clock(lambda: sparse_cut(H, V, h, g, col))
            truth, kernel = clock(ref.solve)
            width = len(ref.J)
            row = dict(
                geometry=kind,
                seed=seed,
                n=n,
                col=col,
                width=width,
                entries=len(ref.U),
                build=build,
                kernel=kernel,
                I_per_bridge=truth["I"] / width,
                exact=truth,
            )
            code = np.arange(len(ref.U))
            ranking = np.argsort(-abs(ref.J))

            def features():
                records = []
                for policy, order in [
                    ("first", np.arange(width)),
                    ("strongest", ranking),
                ]:
                    label = np.zeros_like(code)
                    for k, i in enumerate(order[:3]):
                        label += ((code >> i) & 1) << k
                        info, sec = clock(lambda: ref.feature_mi(label, label))
                        records.append(
                            dict(
                                rule=policy,
                                k=k + 1,
                                I=info,
                                seconds=sec,
                                loss=truth["I"] - info,
                            )
                        )
                    sequence = [v["I"] for v in records if v["rule"] == policy]
                    assert (
                        min(np.diff(sequence), default=0) > -2e-12
                        and max(sequence) <= truth["I"] + 2e-12
                    )
                return records

            row["features"], row["feature_seconds"] = clock(features)
            coef, row["coefficient_seconds"] = clock(ref.weak_coefficient)
            row["strengths"] = []
            for t in (0.001, 0.1, 0.5, 1.0, 1.5):
                result, sec = clock(lambda: ref.solve(t))
                assert (
                    -1e-11
                    <= result["I"]
                    <= min(result[k] for k in ("upper_cov", "upper_path", "upper_area"))
                    + 1e-11
                )
                row["strengths"].append(
                    dict(
                        t=t,
                        I=result["I"],
                        weak=coef * t * t,
                        seconds=sec,
                        **{
                            k: result[k]
                            for k in ("upper_cov", "upper_path", "upper_area")
                        },
                    )
                )
            methods = [("exact", lambda: sparse_cut(H, V, h, g, col))]
            for rank in (1, 2, 4, 8):
                methods.append(
                    (
                        f"MPS{rank}",
                        lambda rank=rank: sparse_cut(H, V, h, g, col, rank=rank),
                    )
                )
            for k in (1, 2):
                methods.append(
                    (f"window{k}", lambda k=k: windows(H, V, h, g, col, k, tiles=True))
                )
            if width >= 4:
                methods.append(
                    (
                        "MPS1+window2",
                        lambda: windows(H, V, h, g, col, 2, tiles=True, rank=1),
                    )
                )
            row["methods"] = [comparison(name, fn, truth) for name, fn in methods]
            if n == 8:
                physical = original_cut(H, V, h, col)
                row["original_max_mass_gap"] = max(
                    np.max(abs(ref.U - physical.U)), np.max(abs(ref.V - physical.V))
                )
                assert (
                    row["original_max_mass_gap"] < 1e-11
                    and abs(physical.solve()["I"] - truth["I"]) < 1e-11
                )
            if n == 64:
                perpendicular = sparse_cut(
                    H, V, h, g, g["row_cuts"][len(g["row_cuts"]) // 2], axis=0
                ).solve()
                row["other_partition"] = perpendicular
                assert abs(perpendicular["F"] - truth["F"]) < 2e-8
                row["policy"] = []
                for strength in (0.001, 1.0):
                    new = H.copy()
                    new[:, col - 1] *= strength
                    j = ref.J * strength
                    (v, trace), sec = clock(
                        lambda: adaptive_cut(
                            j, lambda: sparse_cut(new, V, h, g, col), 0.001
                        )
                    )
                    err = abs(v - ref.solve(strength)["I"])
                    assert err <= 0.001 + 1e-12
                    row["policy"].append(
                        dict(
                            t=strength, estimate=v, error=err, trace=trace, seconds=sec
                        )
                    )
            rows.append(row)
    return rows


def public_local():
    rows = []
    for kind in ("regular", "irregular"):
        a = generate("II", 12, 13002, 0.65, kind)
        H, V, h, g = a
        col = g["col_cuts"][1]
        locs = [((0, 1), (7, 6)), ((11, 2), (7, 6))]
        oracle = exact(a)
        eps = 2e-5
        plus = h.copy()
        minus = h.copy()
        plus[7, 6] += eps
        minus[7, 6] -= eps
        diff = (exact((H, V, plus, g))["m"] - exact((H, V, minus, g))["m"]) / (2 * eps)
        for k in (1, 2, 3):
            marks, sec = clock(lambda: marginals(a, locs, k))
            s = np.array([1.0, -1.0])
            u = marks["horizontal"] @ s
            v = marks["vertical"] @ s
            err = np.r_[((u @ s) - oracle["qH"]).flat, ((v @ s) - oracle["qV"]).flat]
            long = [
                abs(
                    (s @ marks["longer"][i, j] @ s)
                    - (diff[i] + oracle["m"][i] * oracle["m"][j])
                )
                for i, j in locs
            ]
            row = dict(
                kind=kind,
                k=k,
                seconds=sec,
                F_gap=abs(marks["F"] - oracle["F"]),
                m_max=abs(marks["singleton"] @ s - oracle["m"]).max(),
                q_mae=abs(err).mean(),
                q_max=abs(err).max(),
                longer_gaps=long,
                negative=marks["negative_cells"],
                minimum=marks["minimum_probability"],
                tangents=marks["tangent_calls"],
            )
            if k == 3:
                assert max(row["q_max"], row["m_max"], max(long)) < 1e-8
            rows.append(row)
        # Evaluate both boundary covariance blocks through the established analytic susceptibility.
        hcut = H.copy()
        hcut[:, col - 1] = 0
        p = [(i + j) // 2 for i, j in zip(g["row_cuts"], g["row_cuts"][1:])]
        cut = sparse_cut(*a, col)
        mats = []
        for c in (col - 1, col):
            cols = []
            for i in p:
                d = np.zeros_like(h)
                d[i, c] = 1
                cols.append(
                    rectangle(hcut, V, h, "Cv", dict(**g, k=3, v=d))["Cv"][p, c]
                )
            mats.append(np.stack(cols, axis=1))
        response = 0.5 * np.sum(mats[0] * mats[1] * np.outer(cut.J, cut.J))
        assert abs(response - cut.weak_coefficient()) < 1e-11
        rows[-1].update(
            response_coefficient=response, mass_coefficient=cut.weak_coefficient()
        )
        phys = original_cut(H, V, h, col)
        rowgap = max(abs(cut.U - phys.U).max(), abs(cut.V - phys.V).max())
        assert rowgap < 1e-10
        rows[-1]["original_boundary_gap"] = rowgap
    return rows


def finite_comparison():
    from clamped_bp import clamped_bp

    rows = []
    for family, n, value in [
        ("Villain", 4, 0.56),
        ("Villain", 6, 0.8),
        ("dense islands", 8, 0.08),
    ]:
        if family == "Villain":
            H, V, h, g = generate("I", n, 13003, value, flux="all")
        else:
            H, V, h, g = generate("III", n, 13003, value, "irregular")
        col = n // 2 if family == "Villain" else g["col_cuts"][1]
        ref = original_cut(H, V, h, col)
        truth = ref.solve()
        methods = [("exact physical", lambda: original_cut(H, V, h, col))]
        for rank in (1, 2, 4, 8):
            methods.append(
                (f"MPS{rank}", lambda rank=rank: physical_mps_cut(H, V, h, col, rank))
            )
        for k in (1, 2, 3, n):
            methods.append((f"window{k}", lambda k=k: windows(H, V, h, g, col, k)))
        methods.append(("MPS1+window2", lambda: windows(H, V, h, g, col, 2, rank=1)))
        if n == 4:
            methods.append(("clamped BP", lambda: clamped_bp(H, V, h, col)))
        data = [comparison(name, fn, truth) for name, fn in methods]
        assert next(x for x in data if x["method"] == f"window{n}")["I_error"] < 1e-11
        if n <= 6:
            assert next(x for x in data if x["method"] == "MPS8")["I_error"] < 1e-11
        if family == "dense islands":
            try:
                sparse_cut(H, V, h, g, col)
            except ValueError as exc:
                refusal = str(exc)
            else:
                raise AssertionError("silently dropped physical seams")
        else:
            refusal = None
        rows.append(
            dict(
                family=family,
                n=n,
                parameter=value,
                col=col,
                seed=13003,
                exact=truth,
                methods=data,
                sparse_refusal=refusal,
            )
        )
    return rows


def cdl():
    # Four rows, two columns, one physical spin per site; two disjoint cycles at gamma=0.
    j = 0.6
    t = np.tanh(j)
    q = (t + t**3) / (1 + t**4)
    F = np.log(16) + 4 * np.log(np.cosh(j)) + np.log1p(t**4)
    pair = (1 + q * np.array([[1, -1], [-1, 1]])) / 4
    endpoint = 2 * (-2 * xlogy(pair, pair).sum() - F + 4 * j * q)
    rows = []
    for gamma in (0.0, 0.2, 0.6):
        H = np.full((4, 1), j)
        V = np.array([[j, j], [gamma, gamma], [j, j]])
        h = np.zeros((4, 2))
        ref = original_cut(H, V, h, 1)
        truth = ref.solve()
        methods = [
            (
                "isolated loops",
                lambda: original_cut(H, np.array([[j, j], [0.0, 0.0], [j, j]]), h, 1),
            )
        ]
        for rank in (1, 2, 4):
            methods.append(
                (f"MPS{rank}", lambda rank=rank: physical_mps_cut(H, V, h, 1, rank))
            )
        for k in (1, 2, 3, 4):
            methods.append((f"window{k}", lambda k=k: windows(H, V, h, {}, 1, k)))
        if gamma == 0:
            assert abs(truth["I"] - endpoint) < 2e-12
        rows.append(
            dict(
                gamma=gamma,
                analytic_isolated=endpoint,
                exact=truth,
                methods=[comparison(m, f, truth) for m, f in methods],
            )
        )
    return rows
