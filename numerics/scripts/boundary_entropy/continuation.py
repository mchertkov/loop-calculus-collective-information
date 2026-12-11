"""Matched estimator and adaptive public continuation. No reference is passed to a decision."""

from study import *
from exteriors import cluster_half


def regional():
    rows = []
    for key in [
        (16, 13001, "irregular", 0.65, 1),
        (16, 13073, "irregular", 1.1, 1.75),
        (16, 13073, "regular", 1.1, 1.75),
        (16, 311, "irregular", 1.1, 1.75),
    ]:
        H, V, h, g, col = fixture(*key)
        grid, tilecpu = timed(Grid, H, V, h, g)
        methods = []
        for size in [1, 2]:
            for depth in [1, 2]:
                start = CLOCK()
                a, ca = cluster_half(grid, False, depth, size)
                b, cb = cluster_half(grid, True, depth, size)
                chain = join(a, b, grid.J)
                build = CLOCK() - start
                law, audit = timed(
                    lambda: Cut(expand(a), expand(b), grid.J, 0).solve()["I"]
                )
                est, icpu = timed(bounds, chain, 3, True)
                methods.append(
                    dict(
                        size=size,
                        depth=depth,
                        calibration=[ca, cb],
                        build_cpu_after_tiles=build,
                        represented_I=law,
                        audit_cpu=audit,
                        estimate=est,
                        estimate_cpu=icpu,
                    )
                )
        rows.append(dict(key=key, tile_cpu=tilecpu, methods=methods))
        save("cluster-exteriors", rows)
        print(key, [round(v["represented_I"], 4) for v in methods], flush=True)


def independent_depth():
    H, V, h, g, col = fixture(4, 13001, "irregular", 0.65, 1)
    grid = Grid(H, V, h, g)
    cut = sparse_cut(H, V, h, g, col)
    gap = []
    for size in [1, 2]:
        for rev, ref in [(False, cut.U), (True, cut.V)]:
            c, _ = cluster_half(grid, rev, 2, size)
            gap.append(np.max(abs(expand(c) - ref)))
    assert max(gap) < 1e-12
    return gap


def refine(inp, tol=0.001):
    """Physical bound first. Positive projection gives a represented-law stopping diagnostic.
    Compare both rank and connected order. Escalate to direct MPS windows or finite exact cut.
    """
    H, V, h, g, col = inp
    j = H[:, col - 1]
    cap = min(np.count_nonzero(j) * np.log(2), 0.5 * sum(abs(j)) ** 2)
    trace = [dict(action="coupling", upper=cap)]
    if cap <= 2 * tol:
        # Certify the small-coupling branch using exact arithmetic on input binary floats.
        from fractions import Fraction

        limit = sum(Fraction.from_float(abs(float(x))) for x in j) ** 2 / 2
        cap = float(limit)
        if Fraction.from_float(cap) < limit:
            cap = float(np.nextafter(cap, np.inf))
        trace[-1]["upper"] = cap
    if cap <= 2 * tol:
        return dict(
            I=cap / 2, kind="physical analytic interval", interval=[0, cap], trace=trace
        )
    w = len(g["row_cuts"]) - 1
    if w <= 8:
        return dict(
            I=sparse_cut(H, V, h, g, col).solve()["I"],
            kind="exact feasible cut",
            trace=trace,
        )
    grid = Grid(H, V, h, g)
    previous = None
    for rank in [4, 8]:
        halves = grid.mps(rank)
        try:
            pos = [project(c, 2) for c in halves]
            chain = join(*pos, grid.J)
            r = bounds(chain, 4, True)
        except ValueError as error:
            trace.append(
                dict(action="projection refused", rank=rank, reason=str(error))
            )
            continue
        mid = np.mean(r["I_interval"])
        trace.append(dict(action="order2", rank=rank, interval=r["I_interval"]))
        if rank == 8 and previous is not None and abs(previous - mid) <= tol / 4:
            try:
                pos = [project(c, 3) for c in halves]
            except ValueError as error:
                trace.append(dict(action="order3 refused", reason=str(error)))
                continue
            chain = join(*pos, grid.J)
            for k in [4, 5, 6]:
                z = bounds(chain, k, True)["I_interval"]
                point = np.mean(z)
                trace.append(dict(action="order3", rank=rank, k=k, interval=z))
                if z[1] - z[0] <= tol and abs(mid - point) <= tol / 2:
                    return dict(
                        I=point,
                        kind="empirical exterior; represented interval",
                        interval=z,
                        trace=trace,
                    )
                if abs(mid - point) > tol and z[1] - z[0] <= tol:
                    break
        previous = mid
    if w <= 16:
        return dict(
            I=sparse_cut(H, V, h, g, col).solve()["I"],
            kind="exact feasible fallback",
            trace=trace,
        )
    # Wide signed cores yield observed-window diagnostics; a global positivity check would be exponential.
    chain = join(*halves, grid.J)
    prev = None
    try:
        for k in [4, 5, 6, 7]:
            val = bounds(chain, k)["I_k"]
            trace.append(dict(action="MPS8 observed window", k=k, I=val))
            if prev is not None and abs(val - prev) < tol / 3:
                return dict(I=val, kind="uncertified window stability", trace=trace)
            prev = val
        # Sample only if an independent score has enough precision to adjudicate the discrepancy.
        local = local_scores(chain, 4)
        pilot = sample_mi(chain, 256, 61503, local)
        needed = int(np.ceil(256 * (2 * pilot["corrected_se"] / tol) ** 2))
        n = min(8192, max(256, needed))
        mc = sample_mi(chain, n, 61504, local)
        trace.append(
            dict(action="sample residual", pilot=pilot, requested=needed, **mc)
        )
        return dict(
            I=mc["corrected_I"],
            kind="sampled represented correction; physical error unresolved",
            trace=trace,
        )
    except ValueError as e:
        trace.append(dict(action="signed observation refusal", reason=str(e)))
        if previous is None:
            return dict(I=None, kind="refused", trace=trace)
        return dict(I=previous, kind="unresolved exterior bias", trace=trace)


def wide_and_policy():
    rows = []
    for key in [
        (16, 13073, "irregular", 1.1, 0.001),
        (16, 13001, "irregular", 0.65, 1),
        (16, 13073, "regular", 1.1, 1.75),
        (16, 13073, "irregular", 1.1, 1.75),
        (8, 311, "irregular", 1.1, 1.75),
        (20, 13073, "regular", 1.1, 1.75),
        (20, 13073, "irregular", 1.1, 1.75),
        (32, 311, "irregular", 1.1, 1.75),
    ]:
        inp = fixture(*key)
        policy, cpu = timed(refine, inp)
        row = dict(key=key, policy=policy, policy_cpu=cpu)
        grid, tilecpu = timed(Grid, *inp[:4])
        halves, half_cpu = timed(grid.mps, 8)
        chain, jcpu = timed(join, *halves, grid.J)
        row["MPS8_build_cpu"] = tilecpu + half_cpu + jcpu
        try:
            row["MPS8_k6"], row["MPS8_k6_cpu"] = timed(bounds, chain, 6)
            row["MPS8_mc"], row["MPS8_mc_cpu"] = timed(sample_mi, chain, 2048, 17122)
        except ValueError as e:
            row["MPS8_refusal"] = str(e)
        if key[0] <= 16:
            row["truth"], row["reference_cpu"] = timed(
                lambda: sparse_cut(*inp).solve()["I"]
            )
        rows.append(row)
        save("policy", rows)
        print(key, policy["kind"], policy["I"], round(cpu, 4), flush=True)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "regional":
        v, c = timed(independent_depth)
        save("cluster-control", dict(assignment_errors=v, cpu=c))
        regional()
    elif sys.argv[1] == "policy":
        wide_and_policy()
