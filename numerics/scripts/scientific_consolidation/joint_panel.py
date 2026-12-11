"""Public timing and complete-table comparisons using released physical inputs and references."""

import gzip
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from compare import ROOT, OUT, THREADS, write

ARCH = ROOT / "results/collective_campaign/evaluation"


def input_for(cid):
    from joint import np

    row = next(
        r
        for r in json.loads((ARCH / "population/manifest.json").read_text())["cases"]
        if r["id"] == cid
    )
    p = ARCH / "population" / (cid + ".npz")
    assert hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"]
    with np.load(p) as f:
        return f["H"], f["V"], f["h"], row["cuts"], row["cut"]


def worker(cid, method, save=False):
    from joint import execute, np

    inp = input_for(cid)
    t = time.process_time()
    I, tables, gap = execute(inp, method)
    cpu = time.process_time() - t
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )
    p = ARCH / "references/outputs" / (cid + ".json.gz")
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest()
        == json.loads((ARCH / "references" / (cid + ".json")).read_text())["digest"]
    )
    ref = json.loads(gzip.decompress(p.read_bytes()))
    record = dict(
        case=cid,
        method=method,
        I=I,
        reference_I=ref["I"],
        I_error=I - ref["I"],
        cpu_s=cpu,
        peak_MiB=rss,
        negative_cells=tables["negative_cells"],
        minimum=tables["minimum_probability"],
        seam_disagreement_TV=gap,
    )
    for k in ["singleton", "horizontal", "vertical"]:
        a = tables[k]
        axes = (-1,) if k == "singleton" else (-2, -1)
        tv = abs(a - ref[k]).sum(axes) / 2
        record[k] = dict(
            count=tv.size,
            max_TV=float(tv.max()),
            mean_TV=float(tv.mean()),
            normalization=float(abs(a.sum(axes) - 1).max()),
        )
    if save and method.startswith("shared-"):
        target = OUT / "tables"
        target.mkdir(parents=True, exist_ok=True)
        with (target / (cid + "-" + method + ".npz")).open("xb") as f:
            np.savez_compressed(
                f,
                I=I,
                **{k: tables[k] for k in ("singleton", "horizontal", "vertical")},
            )
    print(json.dumps(record, allow_nan=False))


def main(extra=False):
    rows = []
    for size in (32, 64):
        for geom, n in [
            ("regular", 5 if size == 32 else 9),
            ("irregular", 7 if size == 32 else 11),
        ]:
            cid = f"II-{size}-{geom}-0-{n:03}"
            methods = (
                ["separate-t16", "separate-rect7"]
                if extra
                else [
                    "shared-exact",
                    "separate-exact",
                    "separate-production",
                    "separate-MPS8",
                    "matched-separate",
                    "shared-MPS8",
                ]
            )
            for method in methods:
                for rep in range(2):
                    start = time.monotonic()
                    proc = subprocess.run(
                        [sys.executable, __file__, cid, method, str(rep)],
                        env={**os.environ, **THREADS},
                        text=True,
                        capture_output=True,
                        check=True,
                    )
                    rec = json.loads(proc.stdout)
                    rows.append(
                        dict(repeat=rep + 1, job_wall_s=time.monotonic() - start, **rec)
                    )
                print(
                    cid,
                    method,
                    round(rows[-1]["cpu_s"], 3),
                    round(rows[-1]["I_error"], 6),
                    flush=True,
                )
    write("joint-comparators" if extra else "joint-public", rows)


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        worker(sys.argv[1], sys.argv[2], sys.argv[3:] == ["0"])
    else:
        main(sys.argv[1:] == ["comparators"])
