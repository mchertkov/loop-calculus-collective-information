"""Same outer spin rectangles; adapted derivatives from full re-solves on small grids."""

from lab import OUT, dump
from gbp_marks import fixture, marked, Ising, parents_for, Graph, gbp, Meter, BUDGET
from types import SimpleNamespace
import numpy as np
import time
from scipy.special import logsumexp


def benchmark(family, n=3):
    m, faces = fixture(family, n)
    pairs = [(a, b) for a, b, _ in m.edges]
    theta = np.r_[m.fields, [j for _, _, j in m.edges]]

    def model(x):
        return Ising(m.n, [(a, b, j) for (a, b), j in zip(pairs, x[m.n :])], x[: m.n])

    def cal(x, method, warm=None):
        if method == "free":
            return SimpleNamespace(
                logz=m.n * np.log(2.0),
                beliefs={(i,): np.log([0.5, 0.5]) for i in range(m.n)},
            )
        graph = Graph.from_model(model(x))
        result = gbp(
            graph,
            parents_for(graph, faces if method == "gbp" else "edges"),
            600,
            1e-11,
            0.77,
            Meter(BUDGET),
            initial=warm,
        )
        if not result.metrics["converged"]:
            raise ValueError((method, result.metrics))
        return result

    spins = 2 * ((np.arange(1 << m.n)[:, None] >> np.arange(m.n)) & 1) - 1
    obs = np.column_stack([spins, *[spins[:, a] * spins[:, b] for a, b in pairs]])
    z = logsumexp(obs @ theta)
    expect = np.exp(obs @ theta - z) @ obs
    ans = []
    for method in ("free", "bp", "gbp"):
        t = time.process_time()
        base = cal(theta, method)
        tc = time.process_time() - t

        def query(x, k, h=None):
            mm = model(x)
            h = cal(x, method, getattr(base, "messages", None)) if h is None else h
            return marked(mm, h, k, x if method == "free" else None)

        for k in (2, 3):
            start = time.process_time()
            f, fixed, identity = query(theta, k, base)
            contraction = time.process_time() - start
            start = time.process_time()
            if method == "free" or k == n:
                adapted = fixed
            else:
                eps = 2e-5
                adapted = np.array(
                    [
                        (query(theta + eps * v, k)[0] - query(theta - eps * v, k)[0])
                        / (2 * eps)
                        for v in np.eye(len(theta))
                    ]
                )
            response = time.process_time() - start
            v = np.random.default_rng(150137).normal(size=len(theta))
            v /= np.linalg.norm(v)
            eps = 1e-4
            check = (query(theta + eps * v, k)[0] - query(theta - eps * v, k)[0]) / (
                2 * eps
            )
            ans.append(
                dict(
                    family=family,
                    n=n,
                    k=k,
                    method=method,
                    F=f,
                    exact=z,
                    F_per_site=abs(f - z) / m.n,
                    fixed_m=np.mean(abs(fixed[: m.n] - expect[: m.n])),
                    fixed_q=np.mean(abs(fixed[m.n :] - expect[m.n :])),
                    adapted_m=np.mean(abs(adapted[: m.n] - expect[: m.n])),
                    adapted_q=np.mean(abs(adapted[m.n :] - expect[m.n :])),
                    adapted_minus_fixed=np.max(abs(adapted - fixed)),
                    adapted_direction_gap=abs(check - adapted @ v),
                    calibration_s=tc,
                    plan_sweep_marks_s=contraction,
                    adaptation_s=response,
                    adapted_method=(
                        "recalibrated central differences"
                        if method != "free" and k != n
                        else "exact moment derivative"
                    ),
                )
            )
            assert abs(check - adapted @ v) < 1e-5
            if k == n:
                assert np.max(abs(adapted - expect)) < 1e-8 and abs(f - z) < 1e-8
    return ans


if __name__ == "__main__":
    dump(
        OUT / "matched-gbp.json",
        sum((benchmark(f) for f in ("ferromagnet", "villain", "triangular")), []),
    )
