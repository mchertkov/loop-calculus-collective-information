"""Time fresh CLI launches and changed-field sequences with independent case scores."""

import json, resource, subprocess, sys, tempfile, time
from pathlib import Path
from base import ROOT, generate, np, assess, solve_sparse
from measure import run
from panel import candidate
from regions import partition


def child_cpu():
    stat = resource.getrusage(resource.RUSAGE_CHILDREN)
    return stat.ru_utime + stat.ru_stime


def main(j):
    child_start = child_cpu()
    with tempfile.TemporaryDirectory() as wd:
        tmp = Path(wd)
        for L, geo in ((32, "regular"), (64, "regular"), (64, "irregular")):
            a = generate("II", L, 130113, 0.65, geo)
            H, V, h, g = a
            rng = np.random.default_rng(130133)
            fields = np.stack([h] + [h + 0.008 * rng.choice([-1, 1], h.shape) for _ in range(8)])
            # Nine independent references, including changed physical fields.
            refs = j.call(
                "changed-field independent references",
                lambda: [
                    solve_sparse((H, V, hh, g), g["row_cuts"], g["col_cuts"])[0] for hh in fields
                ],
                L=L,
                geo=geo,
            )
            for count in (1, 9):
                grid = tmp / f"grid-{L}-{geo}-{count}.npz"
                np.savez_compressed(grid, H=H, V=V, h=h, **g, fields=fields[:count])
                for method in ("rectangle", "joint", "rank4", "responsive"):
                    for repeat in range(3 if L == 32 and count == 1 else 1):
                        for task in (
                            ("F", "Fm", "full") if count == 1 and repeat == 0 else ("full",)
                        ):
                            name = f"{method}-{L}-{geo}-{count}-{repeat}-{task}.npz"
                            dst = tmp / name
                            t = time.process_time() + child_cpu()
                            command = [
                                sys.executable,
                                str(Path(__file__).with_name("deploy.py")),
                                method,
                                str(grid),
                                str(dst),
                                "--task",
                                task,
                            ]
                            subprocess.run(command, check=True, capture_output=True)
                            cold = time.process_time() + child_cpu() - t
                            details = json.loads(dst.with_suffix(".receipt.json").read_text())
                            metrics = []
                            with np.load(dst) as f:
                                for i, ref in enumerate(refs[:count]):
                                    pre = f"{i}_" if count > 1 else ""
                                    if task == "full":
                                        metrics.append(
                                            assess(
                                                {
                                                    key: f[pre + key]
                                                    for key in ("F", "m", "qH", "qV")
                                                },
                                                ref,
                                            )
                                        )
                                    else:
                                        metrics.append(
                                            {
                                                "F_per_site": float(
                                                    abs(f[pre + "F"] - ref["F"]) / L**2
                                                )
                                            }
                                        )
                            j.rows.append(
                                dict(
                                    label="fresh CLI",
                                    method=method,
                                    L=L,
                                    geometry=geo,
                                    count=count,
                                    task=task,
                                    repeat=repeat,
                                    complete_cpu_s=cold,
                                    amortized_cpu_s=cold / count,
                                    status="ok",
                                    receipt=details,
                                    metrics=metrics,
                                )
                            )
    # Time in child processes is added to the journal total by the common runner.
    j.rows.append(dict(label="child CPU subtotal", cpu_s=child_cpu() - child_start, status="ok"))
    for seed in (130111, 130112, 130113):
        for L in (32, 64):
            for geo in ("regular", "irregular"):
                a = generate("II", L, seed, 0.65, geo)
                if seed == 130113:
                    a = (*a[:3], {})

                def choose():
                    rows, cols = partition(*a)
                    name = (
                        "rect7"
                        if np.all(np.diff(rows) == 4) and np.all(np.diff(cols) == 4)
                        else "joint"
                    )
                    return name, candidate(name, a)

                method, y = j.call(
                    "geometry-only primary ablation", choose, case=f"{seed}-{L}-{geo}"
                )
                j.rows[-1]["choice"] = method


if __name__ == "__main__":
    run(main)
