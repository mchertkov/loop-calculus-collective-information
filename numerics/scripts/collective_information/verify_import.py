"""Original-weight controls and independent checks of the external Villain package."""

from boundary import Cut, mutual, original_cut, pair_table, np, ROOT
from scipy.special import logsumexp, xlogy
from itertools import product
import sys, json, hashlib

ext = ROOT / "external/collective_information"
sys.path.insert(0, str(ext / "acadi_two_layer_gbp"))
import finite, checker


def states(n):
    return np.array(list(product((-1.0, 1.0), repeat=n)))


def joint_of(p, a, b):
    return np.bincount(
        a * (b.max() + 1) + b, weights=p, minlength=(a.max() + 1) * (b.max() + 1)
    ).reshape(a.max() + 1, b.max() + 1)


def codes(s):
    return (s < 0).astype(int) @ (1 << np.arange(s.shape[1]))


def square_oracle(n, edges, theta):
    s = states(n * n)
    O = np.column_stack([s, *[s[:, i] * s[:, j] for i, j in edges]])
    logw = O @ theta
    F = logsumexp(logw)
    p = np.exp(logw - F)
    return s, p, F, p @ O


def mechanisms():
    H = np.array([[0.38, -0.7], [0.44, 0.53], [-0.47, 0.61]])
    V = np.array([[0.55, -0.38, 0.8], [-0.67, 0.59, -0.3]])
    h = np.arange(9).reshape(3, 3) * 0.06 - 0.21
    E = [(3 * i + j, 3 * i + j + 1) for i in range(3) for j in range(2)] + [
        (3 * i + j, 3 * i + j + 3) for i in range(2) for j in range(3)
    ]
    s, p, F, marks = square_oracle(3, E, np.r_[h.ravel(), H.ravel(), V.ravel()])
    cols = np.arange(9).reshape(3, 3)
    A = cols[:, :1].ravel()
    B = cols[:, 1:].ravel()
    a = codes(s[:, cols[:, 0]])
    b = codes(s[:, cols[:, 1]])
    full = joint_of(p, codes(s[:, A]), codes(s[:, B]))
    P = joint_of(p, a, b)
    cut = original_cut(H, V, h, 1)
    ans = cut.solve()
    mi = mutual(full)
    assert max(abs(ans["I"] - mi), abs(mi - mutual(P)), abs(ans["F"] - F)) < 1e-12
    prod = P.sum(1)[:, None] * P.sum(0)
    reverse_kl = np.sum(xlogy(prod, prod / P))
    assert (
        abs(mi + reverse_kl - ans["upper_cov"]) < 1e-12
        and mi <= ans["upper_path"] + 1e-12
    )
    gaps = []
    for k, (i, j) in enumerate(E):
        actual = joint_of(p, codes(s[:, [i]]), codes(s[:, [j]]))
        gaps.append(abs(actual - pair_table(marks[i], marks[j], marks[9 + k])).max())
    assert max(gaps) < 1e-12
    # Differentiate the normalized joint under a physical coupling tilt.
    D = s[:, cols[:, 0]] @ (np.diag(H[:, 0]))
    score = np.sum(D * s[:, cols[:, 1]], axis=1)
    lr = np.log(P[a, b] / prod[a, b])
    analytic = p @ ((score - p @ score) * (lr - p @ lr))
    eps = 1e-5
    fd = (cut.solve(1 + eps)["I"] - cut.solve(1 - eps)["I"]) / (2 * eps)
    assert abs(analytic - fd) < 1e-9
    # Positive four-spin parity model. Each pair is independent.
    sp = states(4)
    rho = 0.8
    pp = (1 + rho * np.prod(sp, axis=1)) / 16
    parity = mutual(joint_of(pp, codes(sp[:, :2]), codes(sp[:, 2:])))
    parity_feat = mutual(
        joint_of(
            pp,
            (sp[:, 0] * sp[:, 1] > 0).astype(int),
            (sp[:, 2] * sp[:, 3] > 0).astype(int),
        )
    )
    assert (
        abs(parity - parity_feat) < 1e-12
        and max(
            abs(mutual(joint_of(pp, codes(sp[:, [i]]), codes(sp[:, [j]]))))
            for i in range(4)
            for j in range(i)
        )
        < 1e-12
    )
    single = Cut([0.5, 0.5], [0.5, 0.5], [0.7], np.log(4)).solve()["I"]
    assert abs(single - (0.7 * np.tanh(0.7) - np.log(np.cosh(0.7)))) < 1e-12
    coef = cut.weak_coefficient()
    series = []
    for t in (0.001, 0.01, 0.1, 0.5, 1.0):
        info = cut.solve(t)["I"]
        series.append(dict(t=t, I=info, quadratic=coef * t * t))
    assert abs(series[0]["I"] / 1e-6 - coef) < 1e-4 and abs(cut.solve(0)["I"]) < 1e-12
    return dict(
        physical_states=len(s),
        I_full=mi,
        I_boundary=ans["I"],
        area=ans["upper_area"],
        cov_upper=ans["upper_cov"],
        path_upper=ans["upper_path"],
        reverse_kl=reverse_kl,
        max_pair_gap=max(gaps),
        single=single,
        independent=cut.solve(0)["I"],
        parity=parity,
        parity_features=parity_feat,
        weak_coefficient=coef,
        series=series,
        dI=analytic,
        difference_gap=abs(fd - analytic),
    )


def imported():
    prov = json.loads((ext / "provenance.json").read_text())
    assert all(
        hashlib.sha256((ext / name).read_bytes()).hexdigest() == h
        for name, h in prov["members"].items()
    )
    E, theta = finite.fixture(3, 0.65, 12)
    s, p, z, m = square_oracle(3, E, theta)
    rows = []
    for model in (finite.Model(3, E), checker.Checker(3, E)):
        x, _, res, adj = model.bp(theta)
        if isinstance(model, checker.Checker):
            F, g, _, _ = model.corrected(theta, x, len(model.fs), adj)
        else:
            F, _, g, _ = model.corrected(theta, x, 2, adj)
        rows.append(
            dict(
                model=type(model).__name__,
                res=res,
                F_gap=abs(F - z),
                gradient_gap=np.max(abs(g - m)),
            )
        )
        assert max(abs(F - z), np.max(abs(g - m))) < 1e-9
    # Explicit torus topological sector: enumerate all bond assignments on a 3x2 torus,
    # retaining distinct parallel vertical edges. Face flux alone leaves four sectors.
    nr, nc = 2, 3

    def u(i, j):
        return (i % nr) * nc + j % nc

    edges = [(u(i, j), u(i, j + 1)) for i in range(nr) for j in range(nc)] + [
        (u(i, j), u(i + 1, j)) for i in range(nr) for j in range(nc)
    ]
    signs = np.array([1.0] * nc + [-1.0] * nc + [1.0] * (nr * nc))
    v = states(len(edges))
    raw = v * signs
    ok = np.ones(len(v), bool)
    for i in range(nr):
        for j in range(nc):
            es = [u(i, j), nr * nc + u(i, j + 1), u(i + 1, j), nr * nc + u(i, j)]
            ok &= np.prod(raw[:, es], axis=1) == 1
    fixed = (
        ok
        & (np.prod(raw[:, :nc], axis=1) == 1)
        & (np.prod(raw[:, nr * nc :: nc], axis=1) == 1)
    )
    # A periodic strip with odd x length has consistent fully-frustrated plaquette signs since the face count is even.
    spin = states(nr * nc)
    obs = np.stack([spin[:, i] * spin[:, j] for i, j in edges], axis=1)
    K = 0.63
    weight = K * (obs @ signs)
    dualw = K * v[fixed].sum(1)
    string = np.exp(dualw - logsumexp(dualw)) @ (raw[fixed, 0] * raw[fixed, 1])
    zz = np.exp(weight - logsumexp(weight)) @ (spin[:, 0] * spin[:, 2])
    assert (
        fixed.sum() == 2 ** (nr * nc - 1)
        and ok.sum() == 4 * fixed.sum()
        and abs(string - zz) < 1e-12
    )
    assert abs(np.log(2) + logsumexp(dualw) - logsumexp(weight)) < 1e-12
    # Independently recompute one of the archived 5x5 negative comparisons on the accepted physical transfer oracle.
    n = 5
    E, th = finite.fixture(n, 0.45, 20271)
    h = th[: n * n].reshape(n, n)
    H = np.zeros((n, n - 1))
    V = np.zeros((n - 1, n))
    for (i, j), w in zip(E, th[n * n :]):
        r, c = divmod(i, n)
        (H if j == i + 1 else V)[r, c] = w
    from base import exact

    oracle = exact((H, V, h, {}))
    q = [(oracle["qH"] if j == i + 1 else oracle["qV"])[divmod(i, n)] for i, j in E]
    ref = (oracle["F"], np.r_[oracle["m"].flat, q])
    M = finite.Model(n, E)
    x, _, _, adj = M.bp(th)
    saved = json.loads((ext / "acadi_two_layer_gbp/finite_results.json").read_text())[
        "rows"
    ]
    metrics = []
    for method in ("GBP", "BP+CCE"):
        if method == "GBP":
            F, g, _, res = M.gbp(th)
        else:
            F, _, g, _ = M.corrected(th, x, 2, adj)
        record = next(
            v
            for v in saved
            if v["seed"] == 20271
            and v["beta"] == 0.45
            and v["method"] == method
            and v.get("k", 2) == 2
        )
        gaps = finite.metrics(F, g, ref, n * n)
        assert max(abs(v - record[key]) for key, v in gaps.items()) < 1e-9
        metrics.append(dict(method=method, **gaps))
    return dict(
        full=rows,
        finite_field=metrics,
        torus=dict(
            physical_configurations=len(spin),
            face_only=int(ok.sum()),
            physical_dual=int(fixed.sum()),
            string=string,
            spin_pair=zz,
        ),
    )


def entropy_counts():
    E, theta = finite.fixture(3, 0.65, 12)
    s, p, _, _ = square_oracle(3, E, theta)
    faces = [[i, i + 1, i + 3, i + 4] for i in (0, 1, 3, 4)]

    def entropy(I):
        mass = np.bincount(codes(s[:, I]), weights=p)
        return -xlogy(mass, mass).sum()

    ef = np.array([entropy(f) for f in faces])
    ee = np.array([entropy([i, j]) for i, j in E])
    es = np.array([entropy([i]) for i in range(9)])
    cf = np.array([sum(i in f for f in faces) for i in range(9)])
    ce = np.array([1 - sum(i in f and j in f for f in faces) for i, j in E])
    cs = 1 - cf - np.array([sum(z for z, e in zip(ce, E) if i in e) for i in range(9)])
    H3 = ef.sum() + ee @ ce + es @ cs
    H2 = ef.sum() + es @ (1 - cf)
    shared = sum(es[i] + es[j] - u for u, (i, j), c in zip(ee, E, ce) if c == -1)
    assert abs(H3 - H2 - shared) < 1e-12
    return dict(H3=H3, H2=H2, shared_edge_MI=shared, shared_edges=int(np.sum(ce == -1)))


def physical_output():
    from marginals import physical_marginals
    from base import generate

    H, V, h, g = generate("I", 4, 13003, 0.56, flux="all")
    pairs = [((0, 0), (3, 3)), ((0, 1), (3, 3))]
    v = physical_marginals((H, V, h, g), pairs)
    edges = [(4 * r + c, 4 * r + c + 1) for r in range(4) for c in range(3)]
    edges.extend((4 * r + c, 4 * r + c + 4) for r in range(3) for c in range(4))
    s, p, F, _ = square_oracle(4, edges, np.r_[h.flat, H.flat, V.flat])
    gaps = [abs(v["F"] - F)]
    for k in range(16):
        gaps.append(
            abs(
                np.bincount(codes(s[:, [k]]), weights=p) - v["singleton"][divmod(k, 4)]
            ).max()
        )
    for i, j in edges:
        expected = joint_of(p, codes(s[:, [i]]), codes(s[:, [j]]))
        gaps.append(
            abs(
                expected - v["horizontal" if j - i == 1 else "vertical"][divmod(i, 4)]
            ).max()
        )
    for (i, j), value in v["longer"].items():
        expected = joint_of(
            p, codes(s[:, [4 * i[0] + i[1]]]), codes(s[:, [4 * j[0] + j[1]]])
        )
        gaps.append(abs(value - expected).max())
    assert max(gaps) < 1e-12 and v["negative_cells"] == 0
    v["longer"] = [
        dict(i=i, j=j, probabilities=value) for (i, j), value in v["longer"].items()
    ]
    return dict(family="4x4 Villain seed 13003", gap=max(gaps), states=len(p), output=v)


def general_interface():
    spin = states(3)
    pa = np.exp(spin @ [0.24, -0.2, 0.09] + 0.6 * spin[:, 0] * spin[:, 2])
    pa /= pa.sum()
    pb = np.exp(spin @ [-0.18, 0.32, -0.1] - 0.45 * spin[:, 1] * spin[:, 2])
    pb /= pb.sum()
    K = np.array([[0.3, -0.2, 0.06], [0.0, 0.4, -0.35], [-0.26, 0.0, 0.37]])
    centered_a = spin - pa @ spin
    centered_b = spin - pb @ spin
    CA = (centered_a.T * pa) @ centered_a
    CB = (centered_b.T * pb) @ centered_b
    coef = 0.5 * np.trace(CA @ K @ CB @ K.T)
    D = spin @ K @ spin.T

    def law(t):
        p = pa[:, None] * pb * np.exp(t * D)
        return p / p.sum()

    e = 0.002
    finite = (mutual(law(e)) + mutual(law(-e))) / (2 * e * e)
    assert abs(finite - coef) < 1e-6
    p = law(0.72)
    u = (spin[:, 0] * spin[:, 1] > 0).astype(int)
    v = (spin.sum(1) > 0).astype(int)
    P = np.array(
        [[p[np.ix_(u == i, v == j)].sum() for j in range(2)] for i in range(2)]
    )
    # I(a:b|u) and I(u:b|v) by direct conditioning of two joint laws.
    first = 0.0
    second = 0.0
    ub = np.array([p[u == i].sum(0) for i in range(2)])
    for k in range(2):
        block = p[u == k]
        first += block.sum() * mutual(block / block.sum())
        block = ub[:, v == k]
        second += block.sum() * mutual(block / block.sum())
    gap = mutual(p) - mutual(P) - first - second
    assert abs(gap) < 1e-12
    return dict(
        coefficient=coef,
        symmetric_estimate=finite,
        step=e,
        I=mutual(p),
        feature_MI=mutual(P),
        conditional_first=first,
        conditional_second=second,
        chain_gap=gap,
    )
