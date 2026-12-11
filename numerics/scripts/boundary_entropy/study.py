"""Public-only study. Each output is self-contained; run from the checkout root."""

import argparse, json, time, os
from laws import *
from exteriors import Grid, Blocks, capped_chain
from windows import windows
from check import checks

OUT = Path(os.environ.get("ACADI_BOUNDARY_OUTPUT", ROOT / "results/boundary_entropy"))
CLOCK = time.process_time


def timed(fn, *a, **kw):
    start = CLOCK()
    v = fn(*a, **kw)
    return v, CLOCK() - start


def save(name, obj):
    p = OUT / (name + ".json")
    p.write_text(
        json.dumps(obj, indent=1, allow_nan=False, default=lambda x: x.tolist()) + "\n"
    )


def fixture(w, seed, geometry, strength, t):
    H, V, h, g = generate("II", 4 * w, seed, strength, geometry)
    col = g["col_cuts"][(len(g["col_cuts"]) - 1) // 2]
    H[:, col - 1] *= t
    return H, V, h, g, col


def exact_panel():
    rows = []
    panel = [
        (16, 13073, s, 1.1, t)
        for s in ["regular", "irregular"]
        for t in [0.001, 0.4, 1.0, 1.75]
    ]
    panel += [
        (w, seed, s, b, t)
        for w, seed, b, t in [
            (8, 13001, 0.65, 1),
            (8, 311, 1.1, 1.75),
            (16, 13001, 0.65, 1),
            (16, 311, 1.1, 1.75),
            (16, 23002, 1.1, 1.75),
        ]
        for s in ["regular", "irregular"]
    ]
    for key in panel:
        w, seed, geom, b, t = key
        inp, setup = timed(fixture, *key)
        cut, refcpu = timed(sparse_cut, *inp[:4], inp[-1])
        (hs, r), entropy_cpu = timed(exact_orders, cut, 8 if w == 8 else 6)

        def diagnostics():
            sv = np.linalg.svd(cut.U.reshape(1 << (w // 2), -1), compute_uv=False)
            return [
                float(np.linalg.norm(sv[k:]) / np.linalg.norm(sv)) for k in [1, 2, 4, 8]
            ]

        tails, svc = timed(diagnostics)
        row = dict(
            key=key,
            physical_entropy=hs,
            physical_I=hs[0] + hs[1] - hs[2],
            TC=r[0]["excess"],
            orders=r,
            midpoint_open_left_relative_svd_tails=tails,
            setup_cpu=setup,
            reference_cpu=refcpu,
            entropy_cpu=entropy_cpu,
            svd_cpu=svc,
        )
        if key == (16, 13073, "irregular", 1.1, 1.75):

            def pair_diag():
                singles = np.array(r[0]["sites"])
                return [
                    dict(
                        i=i,
                        j=j,
                        tc=singles[i] + singles[j] - ent3(interval(cut, [i, j])),
                    )
                    for i in range(w)
                    for j in range(i + 1, w)
                ]

            row["pair_diagnostics"], row["pair_diagnostics_cpu"] = timed(pair_diag)
        rows.append(row)
        save("exact", rows)
        print(
            key,
            "I",
            round(row["physical_I"], 7),
            "TC",
            np.round(row["TC"], 4),
            flush=True,
        )


def cmp_case(key):
    H, V, h, g, col = fixture(*key)
    ref, oracle = timed(sparse_cut, H, V, h, g, col)
    truth, refsolve = timed(ref.solve)
    grid, tilecpu = timed(Grid, H, V, h, g)
    row = dict(
        key=key,
        truth=truth["I"],
        reference_cpu=oracle + refsolve,
        tile_cpu=tilecpu,
        methods={},
        regional={},
    )

    def compare(name, chain, law, makecpu, latent=False, kmax=4, sampling=False):
        # Every estimator sees the same ordered active physical pairs.
        rec = dict(
            build_cpu_after_tiles=makecpu, represented_I=law, estimate=[], sampling={}
        )
        start = CLOCK()
        for k in range(1, kmax + 1):
            res, secs = timed(bounds, chain, k, latent)
            rec["estimate"].append(dict(k=k, cpu=secs, **res))
        if sampling:
            for n in [256, 2048]:
                res, secs = timed(sample_mi, chain, n, 17122)
                rec["sampling"][n] = dict(cpu=secs, **res)
        rec["diagnostics_cpu"] = CLOCK() - start
        row["methods"][name] = rec
        return rec

    for pair in [False, True]:
        args = (H, V, h, col, grid.rr, pair)
        chain, capcpu = timed(capped_chain, *args)

        def audit_cap():
            zeros = H.copy()
            zeros[:, col - 1] = 0
            seq = capped_chain(zeros, *args[1:])
            a, b, _ = obs(seq)
            return Cut(expand(a), expand(b), grid.J, 0).solve()["I"]

        law, cpu = timed(audit_cap)
        r = compare("dimer" if pair else "unary", chain, law, capcpu, True, 4, True)
        r["dense_audit_cpu"] = cpu
        r["requires_tiles"] = False
    for rank in [1, 2, 4, 8]:
        halves, mcpu = timed(grid.mps, rank)
        chain, jcpu = timed(join, *halves, grid.J)
        audit_start = CLOCK()
        try:
            mm, cpu = timed(lambda: Cut(*map(expand, halves), grid.J, 0).solve()["I"])
        except ValueError as e:
            row["methods"][f"MPS{rank}"] = dict(
                refusal=str(e),
                build_cpu_after_tiles=mcpu + jcpu,
                dense_audit_cpu=CLOCK() - audit_start,
            )
            continue
        rec = compare(f"MPS{rank}", chain, mm, mcpu + jcpu, False, 5, rank == 8)
        rec["dense_audit_cpu"] = cpu
        if rank == 1:
            rank1 = mm
            base = rec["estimate"][1]["I_k"]
        if rank != 8:
            continue
        for m in [0, 1, 2, 3]:
            pos, pcpu = timed(lambda: [project(x, m) for x in halves])
            jchain, joincpu = timed(join, *pos, grid.J)
            law, acpu = timed(lambda: Cut(*map(expand, pos), grid.J, 0).solve()["I"])
            r = compare(
                f"MPS8-Markov{m}",
                jchain,
                law,
                mcpu + pcpu + joincpu,
                True,
                5,
                m in [1, 2],
            )
            r.update(dense_audit_cpu=acpu, open_source_MPS_I=mm, projection_cpu=pcpu)
    for label, size, calibrate in [
        ("free", 1, False),
        ("BP", 1, True),
        ("blockGBP", 2, True),
    ]:
        start = CLOCK()
        model = Blocks(grid, size)
        cal = model.calibrate() if calibrate else {}
        scpu = CLOCK() - start
        vals = {}
        for length in [1, 2]:
            vals[length] = [
                ent3(model.band(i, length, grid.J)) for i in range(grid.w - length + 1)
            ]
        he = np.sum(vals[2], axis=0) - np.sum(vals[1][1:-1], axis=0)
        approx = he[0] + he[1] - he[2]
        row["regional"][label] = dict(
            order=2,
            intervals=vals,
            entropy_signed=he,
            I=approx,
            corrected_rank1=rank1 + approx - base,
            calibration=cal,
            setup_cpu=scpu,
            cost_after_tiles=CLOCK() - start,
        )
    if key == (16, 13001, "irregular", 0.65, 1):
        value, cpu = timed(
            lambda: windows(H, V, h, g, col, 2, tiles=True, rank=1).solve()["I"]
        )
        row["released_log_weight_window2"] = dict(I=value, cpu=cpu)
    return row


def comparison():
    rows = []
    for key in [
        (16, 13001, "irregular", 0.65, 1),
        (16, 13073, "irregular", 1.1, 1.75),
        (16, 13073, "regular", 1.1, 1.75),
        (16, 311, "irregular", 1.1, 1.75),
        (8, 311, "irregular", 1.1, 1.75),
    ]:
        row, cpu = timed(cmp_case, key)
        rows.append(dict(**row, total_cpu=cpu))
        save("environments", rows)
        print(
            key,
            [
                (
                    k,
                    (
                        round(v["represented_I"] - row["truth"], 4)
                        if "represented_I" in v
                        else "refused"
                    ),
                )
                for k, v in row["methods"].items()
            ],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["control", "exact", "compare"])
    mode = p.parse_args().mode
    start = CLOCK()
    if mode == "control":
        r, cpu = timed(checks)
        save("controls", dict(**r, cpu_s=cpu))
    elif mode == "exact":
        exact_panel()
    else:
        comparison()
    print("total single-process CPU", CLOCK() - start)
