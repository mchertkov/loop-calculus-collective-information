"""Deploy a public research primitive or the fixed portfolio on physical H,V,h arrays."""

import argparse
import json
import hashlib
import time
from pathlib import Path
from base import ROOT, np
from rectangle import solve
from dense import cumulant, physical_jet
from panel import candidate
from portfolio import deploy


def predict(a, method, task, rules, direction=None, k=7):
    H, V, h, g = a
    if method in ("responsive", "feasible", "geometry"):
        if task == "Cv":
            raise ValueError("use analytic for the susceptibility contract")
        return deploy(a, rules, method, task)
    if method in ("rectangle", "analytic"):
        if task == "Cv" and direction is None:
            raise ValueError("Cv requires a direction array")
        policy = {**g, "k": k}
        if task == "Cv":
            policy["v"] = direction
        return solve(H, V, h, task, policy), method, []
    if method in ("dense1", "dense2", "promote"):
        if task != "full":
            raise ValueError("dense variants expose their common full bundle")
        y = (
            physical_jet(a, 2)
            if method == "dense2"
            else cumulant(a, 1, 2 if method == "promote" else 0, reserve_tilt=True)
        )
        return y, method, []
    return candidate(method, a, task), method, []


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "solver",
        choices=[
            "responsive",
            "feasible",
            "geometry",
            "rectangle",
            "analytic",
            "dense1",
            "dense2",
            "promote",
            "rank2",
            "rank4",
            "rank8",
            "joint",
            "window7",
            "original7",
            "physical8",
        ],
    )
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--task", choices=("F", "Fm", "full", "Cv"), default="full")
    p.add_argument(
        "--k",
        type=int,
        default=7,
        help="bounded row and column order; use the full coarse width for exact Cv",
    )
    p.add_argument("--policy", type=Path, default=ROOT / "results/regional_focus/policy.json")
    args = p.parse_args()
    receipt = args.output.with_suffix(".receipt.json")
    if args.output.exists() or receipt.exists():
        p.error("use a fresh output path")
    begin = time.process_time()
    record = dict(solver=args.solver, task=args.task, k=args.k)
    try:
        raw = args.input.read_bytes()
        record["input_sha256"] = hashlib.sha256(raw).hexdigest()
        rules = json.loads(args.policy.read_bytes()) if args.solver == "responsive" else {}
        with np.load(args.input, allow_pickle=False) as f:
            H, V, h = (np.asarray(f[key], dtype=float) for key in ("H", "V", "h"))
            fields = np.asarray(f["fields"], dtype=float) if "fields" in f else h[None]
            if fields.ndim != 3 or fields.shape[1:] != h.shape or not np.array_equal(fields[0], h):
                raise ValueError(
                    "fields must start with the supplied h and match its physical shape"
                )
            g = {key: f[key].tolist() for key in ("row_cuts", "col_cuts") if key in f}
            direction = f["direction"] if "direction" in f else None
        arrays = {}
        record["queries"] = []
        for idx, field in enumerate(fields):
            tick = time.process_time()
            result, method, trace = predict(
                (H, V, field, g), args.solver, args.task, rules, direction, args.k
            )
            keys = {
                "F": ["F"],
                "Fm": ["F", "m"],
                "full": ["F", "m", "qH", "qV"],
                "Cv": ["Cv", "within", "collective"],
            }[args.task]
            for key in keys:
                value = np.asarray(result[key])
                if not np.isfinite(value).all():
                    raise ArithmeticError("nonfinite " + key)
                arrays[(str(idx) + "_" if len(fields) > 1 else "") + key] = value
            record["queries"].append(
                dict(method=method, trace=trace, kernel_s=time.process_time() - tick)
            )
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        record.update(
            status="ok", output_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest()
        )
    except (ValueError, KeyError, ArithmeticError) as err:
        record.update(status="failed", reason=str(err))
    record["in_process_cpu_s"] = time.process_time() - begin
    with receipt.open("x") as f:
        json.dump(record, f, indent=2)
    return 0 if record["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
