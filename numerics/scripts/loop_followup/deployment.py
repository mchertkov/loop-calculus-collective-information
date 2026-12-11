"""Cold and repeated serial inference with actual full-output JSON transport."""

import sys, json, time, subprocess
from pathlib import Path
from lab import OUT, dump


def worker(method, n, geometry):
    from batched import solve
    from rectangle import solve as free
    from base import generate, joint, baseline

    H, V, h, g = generate("II", 32, 150101, 0.65, geometry)
    rows = []
    for k in range(n):
        field = h.copy()
        field[1, 1] += 0.003 * k
        a = H, V, field, g
        start = time.process_time()
        if method == "batch7":
            val = solve(a, 7)
        elif method == "free7":
            val = free(H, V, field, "full", {**g, "k": 7})
        elif method == "joint":
            val = joint(*a)
        else:
            val = baseline(a, "coarse_mps", rank=8)
        rows.append(
            dict(
                cpu_s=time.process_time() - start,
                output={
                    s: val[s].tolist() if hasattr(val[s], "tolist") else val[s]
                    for s in ("F", "m", "qH", "qV")
                },
            )
        )
    print(json.dumps(rows, allow_nan=False))


def panel():
    out = []
    for geometry in ("regular", "irregular"):
        for n in (1, 4):
            for method in ("free7", "batch7", "joint", "coarse_mps8"):
                start = time.monotonic()
                s = subprocess.check_output(
                    [sys.executable, __file__, method, str(n), geometry]
                )
                rows = json.loads(s)
                assert len(rows) == n and all(
                    sum(
                        sum(len(line) for line in r["output"][k])
                        for k in ("m", "qH", "qV")
                    )
                    + 1
                    == 3009
                    for r in rows
                )
                out.append(
                    dict(
                        geometry=geometry,
                        queries=n,
                        method=method,
                        wall_per_query_s=(time.monotonic() - start) / n,
                        kernel_s=[r["cpu_s"] for r in rows],
                        bytes=len(s),
                    )
                )
    dump(OUT / "deployment.json", out)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(sys.argv[1], int(sys.argv[2]), sys.argv[3])
    else:
        panel()
