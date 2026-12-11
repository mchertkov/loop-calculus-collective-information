"""Measure start-to-exit and per-changed-field deployment on the same public 32x32 input."""

import json, sys, subprocess, time, resource
from pathlib import Path


def worker(method, changes):
    from dressed import solve, np
    from base import generate, joint, baseline
    from rectangle import solve as free

    H, V, h, g = generate("II", 32, 140124, 0.65, "regular")
    rows = []
    for i in range(changes):
        fields = h.copy()
        fields[1, 1] += i * 0.003
        a = H, V, fields, g
        t = time.process_time()
        if method == "free7":
            q = free(H, V, fields, "full", {**g, "k": 7})
        elif method == "dressed7":
            q = solve(a, 7)
        elif method == "exact_joint":
            q = joint(*a)
        else:
            q = baseline(a, "coarse_mps", rank=8)
        duration = time.process_time() - t
        size = sum(np.asarray(q[k]).size for k in ("F", "m", "qH", "qV"))
        assert size == 3009
        # Serialize the actual complete output at the process boundary.
        rows.append(
            dict(
                cpu_s=duration,
                prediction={k: np.asarray(q[k]).tolist() for k in ("F", "m", "qH", "qV")},
            )
        )
    print(json.dumps(rows, allow_nan=False))


def bench():
    rows = []
    for name in ("free7", "dressed7", "exact_joint", "coarse_mps8"):
        for n in (1, 4):
            start = time.monotonic()
            u = resource.getrusage(resource.RUSAGE_CHILDREN)
            s = subprocess.run(
                [sys.executable, __file__, "--worker", name, str(n)],
                capture_output=True,
                check=True,
            )
            x = json.loads(s.stdout)
            assert len(x) == n
            v = resource.getrusage(resource.RUSAGE_CHILDREN)
            wall = time.monotonic() - start
            rows.append(
                dict(
                    method=name,
                    changes=n,
                    wall_s=wall,
                    amortized_wall_s=wall / n,
                    cpu_s=v.ru_utime + v.ru_stime - u.ru_utime - u.ru_stime,
                    kernel_s=[r["cpu_s"] for r in x],
                    returned_bytes=len(s.stdout),
                    F=[r["prediction"]["F"] for r in x],
                )
            )
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        worker(sys.argv[2], int(sys.argv[3]))
    else:
        start = time.process_time()
        rows = bench()
        with open(sys.argv[1], "x") as f:
            json.dump(
                dict(rows=rows, cpu_s=time.process_time() - start + sum(r["cpu_s"] for r in rows)),
                f,
                indent=2,
            )
