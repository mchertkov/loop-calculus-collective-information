"""Public attribution diagnostics; explicit oracle access confined to this program."""

from study import *
from laws import window_table
import itertools


def exact_project(v, w, m):
    vec = normalized(v).reshape((2,) * w, order="F")
    cores = []
    for i in range(w):
        j = max(0, i - m)
        block = vec.sum(axis=tuple(k for k in range(w) if k < j or k > i)).reshape(
            -1, 2
        )
        probs = block / block.sum(1, keepdims=True)
        size = 1 if i == w - 1 else min(2**m, 2 * len(block))
        c = np.zeros((len(block), 2, size))
        for hist, s in itertools.product(range(len(block)), range(2)):
            c[hist, s, (hist * 2 + s) % size] = probs[hist, s]
        cores.append(c)
    return cores


def fitted_amplitude(chain):
    # One nonzero path per observed sequence. Squaring this amplitude gives its Markov probability.
    return [np.sqrt(c) for c in chain]


def score_tables(tables, oracle, w):
    dist = lambda a, b: float(np.abs(a - b).sum() / 2)
    d = [np.array([dist(x, y) for x, y in zip(tables[k], oracle[k])]) for k in [1, 2]]
    mismatch = []
    for i, p in enumerate(tables[2]):
        four = p.reshape(2, 2, 2, 2)
        mismatch.extend(
            [
                dist(four.sum((0, 2)), tables[1][i]),
                dist(four.sum((1, 3)), tables[1][i + 1]),
            ]
        )
    c = sum(map(mutual, tables[2])) - sum(map(mutual, tables[1][1:-1]))
    return dict(
        C2=c,
        mean_tv=[v.mean() for v in d],
        max_tv=[v.max() for v in d],
        worst_overlap_tv=max(mismatch),
    )


def mps_tables(chain, w):
    left, right = ends(chain)
    tables = {}
    for k in [1, 2]:
        vals = []
        for i in range(w - k + 1):
            p = normalized(window_table(chain, right, i, i + k - 1) @ left[i])
            # axes a0,b0,a1,b1; little-endian a0,b0 in the output matrix codes
            vals.append(
                p.reshape((2, 2) * k)
                .transpose([*range(2 * k - 2, -1, -2), *range(2 * k - 1, 0, -2)])
                .reshape(2**k, 2**k)
            )
        tables[k] = vals
    return tables


def analyze(key):
    inp = fixture(*key)
    w = key[0]
    ref, rcpu = timed(sparse_cut, *inp)
    grid, tilecpu = timed(Grid, *inp[:4])
    oracles, ocpu = timed(
        lambda: {
            k: [interval(ref, list(range(i, i + k))) for i in range(w - k + 1)]
            for k in [1, 2]
        }
    )
    row = dict(
        key=key,
        reference_cpu=rcpu,
        oracle_windows_cpu=ocpu,
        tile_cpu=tilecpu,
        targets=score_tables(oracles, oracles, w),
        marginals={},
        marks=[],
    )
    for lab, size, cal in [("free", 1, False), ("BP", 1, True), ("blockGBP", 2, True)]:
        start = CLOCK()
        blk = Blocks(grid, size)
        if cal:
            blk.calibrate()
        tabs = {k: [blk.band(i, k, grid.J) for i in range(w - k + 1)] for k in [1, 2]}
        row["marginals"][lab] = dict(
            **score_tables(tabs, oracles, w), cpu_after_tiles=CLOCK() - start
        )
    for rank in [1, 8]:
        start = CLOCK()
        halves = grid.mps(rank)
        seq = join(*halves, grid.J)
        row["marginals"][f"MPS{rank}"] = dict(
            **score_tables(mps_tables(seq, w), oracles, w),
            cpu_after_tiles=CLOCK() - start,
        )
    for order in [0, 1, 2, 3]:
        start = CLOCK()
        pos = [exact_project(x, w, order) for x in [ref.U, ref.V]]
        oracle_I = Cut(*map(expand, pos), grid.J, 0).solve()["I"]
        oraclecost = CLOCK() - start
        approx = [project(x, order) for x in halves]
        fitted = Cut(*map(expand, approx), grid.J, 0)
        # Pointwise amplitude audit. expand() normalizes a vector; normalize its squared entries again.
        amp_gap = max(
            np.max(abs(normalized(expand(fitted_amplitude(c)) ** 2) - expand(c)))
            for c in approx
        )
        assert amp_gap < 1e-12
        row["marks"].append(
            dict(
                order=order,
                exact_source_Markov_I=oracle_I,
                compressed_source_Markov_I=fitted.solve()["I"],
                amplitude_gap=amp_gap,
                oracle_projection_cpu=oraclecost,
                comparison_cpu=CLOCK() - start - oraclecost,
            )
        )
    return row


def higher_orders():
    records = []
    for row in json.loads((OUT / "exact.json").read_text()):
        if row["key"][0] != 16 or max(row["orders"][-1]["excess"]) < 1e-3:
            continue
        key = row["key"]
        cut, rcpu = timed(sparse_cut, *fixture(*key))
        prev = row["orders"][-1]["sites"]
        more = []
        for k in [7, 8]:
            start = CLOCK()
            sites = []
            for i in range(16):
                if i + 1 < k:
                    sites.append(prev[i])
                    continue
                p = interval(cut, list(range(i - k + 1, i + 1)))
                sites.append(ent3(p) - prefix3(p))
            h = np.sum(sites, axis=0)
            ex = h - row["physical_entropy"]
            assert min(ex) > -1e-10 and max(h - np.sum(prev, axis=0)) < 1e-10
            more.append(
                dict(k=k, h=h, I=h[0] + h[1] - h[2], excess=ex, cpu=CLOCK() - start)
            )
            prev = sites
        records.append(dict(key=key, ref_cpu=rcpu, orders=more))
        save("higher-orders", records)


def gauge():
    key = (16, 13073, "irregular", 1.1, 1.75)
    H, V, h, g, col = fixture(*key)
    s = np.random.default_rng(14014).choice([-1, 1], h.shape)
    rec = []
    for a in [(H, V, h, g), (H * s[:, 1:] * s[:, :-1], V * s[1:] * s[:-1], h * s, g)]:
        start = CLOCK()
        grid = Grid(*a)
        halves = grid.mps(8)
        pos = [project(x, 3) for x in halves]
        rec.append(
            dict(
                MPS8=bounds(join(*halves, grid.J), 5)["I_k"],
                positive=bounds(join(*pos, grid.J), 5, True)["I_interval"],
                cpu=CLOCK() - start,
            )
        )
    gap = max(
        abs(
            np.array([rec[0]["MPS8"], *rec[0]["positive"]])
            - np.array([rec[1]["MPS8"], *rec[1]["positive"]])
        )
    )
    assert gap < 1e-9
    save("gauge", dict(key=key, seed=14014, runs=rec, gap=gap))


if __name__ == "__main__":
    rows = []
    for key in [
        (16, 13001, "irregular", 0.65, 1),
        (16, 13073, "irregular", 1.1, 1.75),
        (16, 13073, "regular", 1.1, 1.75),
    ]:
        r, c = timed(analyze, key)
        rows.append(dict(**r, cpu=c))
        save("attribution", rows)
    higher_orders()
    gauge()
