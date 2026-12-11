"""Retrospective fixed-window sensitivity after the 20-bridge reference check."""

from study import *


def run():
    rows = []
    for w, geometry, seed in [
        (20, "regular", 13073),
        (20, "irregular", 13073),
        (32, "irregular", 311),
    ]:
        key = (w, seed, geometry, 1.1, 1.75)
        grid, tiles = timed(Grid, *fixture(*key)[:4])
        row = dict(key=key, tile_cpu=tiles, ranks={})
        for rank, orders in [(8, [7, 8]), (12, [6])]:
            seq, build = timed(lambda: join(*grid.mps(rank), grid.J))
            res = []
            for k in orders:
                z, cpu = timed(bounds, seq, k)
                res.append(dict(k=k, I=z["I_k"], cpu=cpu))
            row["ranks"][rank] = dict(build_cpu=build, windows=res)
        rows.append(row)
        save("wide-windows", rows)
        print(key, row["ranks"], flush=True)


if __name__ == "__main__":
    run()
