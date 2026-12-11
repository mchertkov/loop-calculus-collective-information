"""MI-only deployment on the ordered sparse island cut, with the weak physical interval."""

import json
import resource
import sys
import time
from compare import ROOT, read, write
from policy import core, baseline, adaptive_halves, weak


def infer_mi(inp):
    H, V, h, geometry, cut = inp
    if not isinstance(cut, (int, core.np.integer)) or not 0 < cut < h.shape[1]:
        raise ValueError("cut must be an interior vertical bond column")
    # The physical bound uses the actual crossing edges, even on a filled interface.
    stop = weak(H[:, cut - 1])
    if stop:
        return stop
    cols = geometry["col_cuts"]
    if cut != cols[(len(cols) - 1) // 2]:
        raise ValueError(
            "strong-cut inference requires the central tile-aligned vertical cut"
        )
    if len(geometry["row_cuts"]) - 1 <= 16:
        return baseline(inp, "MPS8-full")
    grid = core.Grid(H, V, h, geometry)
    _, _, record = adaptive_halves(grid.J, *grid.mps(8), False)
    return dict(I=record["I"], kind="rank-eight variable window", trace=[record])


def verify():
    predictions = read("predictions")
    rows = []
    for r in predictions:
        start = time.process_time()
        result = infer_mi(core.fixture(*r["key"]))
        gap = abs(result["I"] - r["methods"]["simple"]["I"])
        assert gap < 1e-10
        rows.append(
            dict(
                key=r["key"],
                I=result["I"],
                interval=result.get("interval"),
                difference_from_frozen=gap,
                cpu_including_fixture=time.process_time() - start,
            )
        )
    write("deployment-equivalence", rows)


def wide():
    # This is a released, previously studied case without a feasible exact physical MI.
    key = [32, 311, "irregular", 1.1, 1.75]
    public = json.loads(
        (ROOT / "results/boundary_entropy/wide-windows.json").read_bytes()
    )
    fixed = next(x for x in public if x["key"] == key)["ranks"]["8"]["windows"][-1]
    t = time.process_time()
    inp = core.fixture(*key)
    start = time.process_time()
    result = infer_mi(inp)
    trace = result["trace"][0]
    write(
        "wide-feasibility",
        dict(
            key=key,
            I=result["I"],
            max_orders=[max(z) for z in trace["orders"]],
            live_table_entries=trace["live_table_entries"],
            previous_fixed_k=fixed["k"],
            previous_fixed_I=fixed["I"],
            physical_reference=None,
            kernel_cpu_s=time.process_time() - start,
            fixture_cpu_s=start - t,
            peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (2**20 if sys.platform == "darwin" else 1024),
        ),
    )


if __name__ == "__main__":
    {"verify": verify, "wide": wide}[sys.argv[1]]()
