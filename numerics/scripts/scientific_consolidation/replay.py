"""Replay the registered MI competition, with isolated prediction and reference processes."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from compare import HERE, ROOT, THREADS, digest


def main():
    archived = ROOT / "results/scientific_consolidation"
    start = time.monotonic()
    stages = {}
    with tempfile.TemporaryDirectory(prefix="acadi-consolidation-replay-") as wd:
        tmp = Path(wd)
        shutil.copy(archived / "registration.json", tmp)
        env = {**os.environ, **THREADS, "ACADI_CONSOLIDATION_OUT": wd}
        for stage in ("predict", "score"):
            t = time.monotonic()
            subprocess.run(
                [sys.executable, str(HERE / "compare.py"), stage],
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            stages[stage] = time.monotonic() - t

        def read(where, file):
            return json.loads((where / (file + ".json")).read_bytes())

        gaps = []
        fresh = read(tmp, "predictions")
        record = read(archived, "predictions")
        for a, b in zip(fresh, record, strict=True):
            assert a["key"] == b["key"] and a["methods"].keys() == b["methods"].keys()
            for method, x in a["methods"].items():
                y = b["methods"][method]
                assert x.get("route") == y.get("route") and x.get("refusal") == y.get(
                    "refusal"
                )
                if x["I"] is None:
                    assert y["I"] is None
                else:
                    gaps.append(abs(x["I"] - y["I"]))
        refs = read(tmp, "scores")
        ref_gaps = []
        for a, b in zip(refs["cases"], read(archived, "scores")["cases"], strict=True):
            assert a["key"] == b["key"]
            ref_gaps.append(abs(a["physical_I"] - b["physical_I"]))
        assert max(gaps + ref_gaps) < 1e-10
        print(
            json.dumps(
                dict(
                    registration=digest(tmp / "registration.json"),
                    completed_predictions=len(gaps),
                    references=len(ref_gaps),
                    max_prediction_difference=max(gaps),
                    max_reference_difference=max(ref_gaps),
                    tolerance=1e-10,
                    stage_wall_s=stages,
                    total_wall_s=time.monotonic() - start,
                    prediction_cpu_to_worker_receipts_s=sum(
                        m["cold_cpu_s"]
                        for row in fresh
                        for m in row["methods"].values()
                    ),
                    reference_cpu_s=sum(r["half_cpu_s"] for r in refs["references"])
                    + sum(r["join_cpu_s"] for r in refs["cases"]),
                ),
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
