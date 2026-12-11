"""Train on named public calibration cases, then deploy without reference values."""

import json
from itertools import product
from base import ROOT, np, exact, baseline
from regions import partition, sparse_reference
from panel import candidate, diagnostic, DESIGN
from dense import physical_jet, reference

METHODS = ("rect3", "rect5", "rect7", "rank2", "rank4", "rank8", "joint")


def risk(m):
    return max(m["F_per_site"] / 1e-8, m["m"]["mean"] / 1e-6, m["q"]["mean"] / 1e-6)


def fit(rows):
    # No input, numeric result or timing from comparison seeds enters fitting.
    train = [r for r in rows if r.get("split") == "calibration"]
    rules = {}
    for L in DESIGN["sparse_primary"]["widths"]:
        by = {}
        for r in train:
            if r["L"] != L:
                continue
            case = by.setdefault(r["case"], {})
            if r["label"] == "patch response":
                case["probe"] = r["indicator"], r["cpu_s"]
            if r.get("task") == "full" and r["label"] in METHODS:
                case[r["label"]] = (risk(r["metrics"]), r["cpu_s"])
        xs = sorted({c["probe"][0] for c in by.values()})
        thresholds = [(x + y) / 2 for x, y in zip(xs, xs[1:])]
        policies = [(None, n, n) for n in METHODS] + [
            (t, a, b) for t in thresholds for a, b in product(METHODS, repeat=2) if a != b
        ]

        def score(policy):
            t, lo, hi = policy
            fails = 0
            cost = 0.0
            for c in by.values():
                probe, probe_cpu = c["probe"]
                method = lo if t is None or probe <= t else hi
                err, timer = c[method]
                fails += int(err > 1)
                cost += timer + (probe_cpu if t is not None else 0.0)
            return fails, cost

        best = min(policies, key=score)
        rules[str(L)] = dict(
            threshold=best[0],
            low=best[1],
            high=best[2],
            calibration_misses=score(best)[0],
            calibration_seconds=score(best)[1],
            policies_tested=len(policies),
        )
    return rules


def deploy(a, rules, mode="responsive", task="full"):
    H, V, h, g = a
    trace = []
    if task not in ("F", "Fm", "full"):
        raise ValueError("portfolio supports F, Fm and full")
    if mode not in ("feasible", "responsive", "geometry"):
        raise ValueError("unknown selection rule")
    try:
        rr, cc = partition(H, V, h, g)
        x, y = sparse_reference(H, V, rr, cc)
        sparse = np.array_equal(H, x) and np.array_equal(V, y)
    except ValueError:
        sparse = False
    if sparse:
        w = max(len(rr) - 1, len(cc) - 1)
        method = "joint" if w <= 8 else "rank4"
        if mode == "geometry" and (len(rr) - 1, len(cc) - 1) in ((8, 8), (16, 16)):
            method = "rect7" if np.all(np.diff(rr) == 4) and np.all(np.diff(cc) == 4) else "joint"
        # The response rule is calibrated only on the represented 8x8/16x16
        # island grids. Outside these shapes the structural selection still works.
        if (
            mode == "responsive"
            and h.shape[0] == h.shape[1]
            and str(h.shape[0]) in rules
            and w == h.shape[0] // 4
        ):
            rule = rules[str(h.shape[0])]
            threshold = rule["threshold"]
            method = rule["low"]
            if threshold is not None:
                d = diagnostic(a)
                trace.append(dict(patch_response=d, threshold=threshold))
                if d > threshold:
                    method = rule["high"]
        try:
            return candidate(method, a, task), method, trace
        except (ValueError, ArithmeticError) as exc:
            trace.append(dict(attempt=method, reason=str(exc)))
    if min(h.shape) <= 16:
        if h.shape[0] <= h.shape[1]:
            z = exact(a)
        else:
            z = exact((V.T, H.T, h.T, {}))
            z = dict(F=z["F"], m=z["m"].T, qH=z["qV"].T, qV=z["qH"].T)
        keys = {"F": ["F"], "Fm": ["F", "m"], "full": ["F", "m", "qH", "qV"]}[task]
        return {k: z[k] for k in keys}, "physical exact", trace
    return baseline(a, "mps", task, rank=8), "physical MPS8", trace


def residual_trial(a):
    # A specific public heuristic. Compare successive response orders and charge
    # both evaluations. A disagreement beyond the target triggers exact transfer.
    y1 = physical_jet(a, 1)
    y2 = physical_jet(a, 2)
    from base import assess

    gap = risk(assess(y1, y2))
    base, _, _ = reference(a)
    strength = max(float(np.max(abs(x - y))) for x, y in zip(a[:2], base))
    if gap <= 1:
        return y1, "order1", gap
    if strength * gap <= 1:
        return y2, "order2", gap
    return exact(a), "physical exact", gap
