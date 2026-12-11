"""Trusted, finite interpreter for frozen ACADI workflows. No reference evaluator."""
from dataclasses import asdict
import math
import time

import numpy as np

from .factors import log_partition, sample
from .minibucket import mini_bucket_interval, model_factors
from .solvers import bp, generic_variable_elimination
from .workflow import Budget, OPS, Workflow
from .workflow_factors import (BudgetExceeded, Meter, TableCache, decompose,
                              elimination_cost, reduce_components)


def validate_model(model, meter):
    n = model.n
    if type(n) is not int or not 1 <= n <= meter.budget.max_spins:
        raise BudgetExceeded("spin count outside budget")
    if len(model.edges) > n * (n - 1) // 2:
        raise ValueError("expected a simple graph")
    if np.shape(model.fields) != (n,) or not np.isfinite(model.fields).all():
        raise ValueError("invalid fields")
    if model.block_id is not None and (np.shape(model.block_id) != (n,) or
                                        not np.issubdtype(np.asarray(model.block_id).dtype, np.integer)):
        raise ValueError("invalid block labels")
    seen = set()
    for i, j, coupling in model.edges:
        if not all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) and 0 <= v < n
                   for v in (i, j)):
            raise ValueError("invalid edge endpoints")
        pair = tuple(sorted((i, j)))
        if i == j or pair in seen or not math.isfinite(coupling):
            raise ValueError("expected unique finite pair interactions")
        seen.add(pair)
    meter.charge(n + len(seen), 4 if seen else 2)


def inspect_model(model):
    degrees = [0] * model.n
    ports = set()
    for i, j, _ in model.edges:
        degrees[i] += 1
        degrees[j] += 1
        if model.block_id is not None and model.block_id[i] != model.block_id[j]:
            ports.update((int(i), int(j)))
    return {"degrees": degrees, "ports": sorted(ports), "has_blocks": model.block_id is not None}


def point(value, basis):
    if not math.isfinite(value):
        raise ArithmeticError("nonfinite log partition")
    return {"kind": "logz", "value": float(value), "basis": basis}


def dispatch(step, args, meter, cache, pending, detail):
    op = step.op
    params = dict(step.parameters)
    first = args[0]
    if op == "inspect":
        structure = inspect_model(first)
        detail.update(spins=first.n, edges=len(first.edges), ports=structure["ports"])
        return structure
    if op == "select_separator":
        if params["strategy"] == "ports":
            if not first["has_blocks"]:
                raise ValueError("port selection requires block labels")
            separator = tuple(first["ports"])
        else:
            degrees = first["degrees"]
            separator = (max(range(len(degrees)), key=degrees.__getitem__),)
        detail["separator"] = separator
        return separator
    if op == "decompose":
        parts = decompose(first, args[1])
        detail["components"] = [c.nodes for c in parts.components]
        return parts
    if op == "cache":
        keys = tuple(c.key() for c in first.components)
        detail["dependency_keys"] = keys
        return first, keys
    if op in {"conditional_exact", "conditional_cached"}:
        parts, keys = first if op == "conditional_cached" else (first, None)
        return reduce_components(parts, keys, cache, pending, meter, detail)
    if op == "aggregate":
        meter.charge(*elimination_cost([f.vars for f in first]))
        return point(log_partition(first), "separator_identity_float64")
    if op in {"sample", "eliminate"}:
        factors = model_factors(first)
        work, peak = elimination_cost([f.vars for f in factors])
        if op == "eliminate":
            meter.charge(work, peak)
            return point(generic_variable_elimination(first).logz, "exact_ve_float64")
        count = params["count"]
        meter.charge(work + first.n * count, max(peak, first.n * count))
        draws = sample(factors, np.random.default_rng(params["seed"]), count)
        spins = [[d[i] for i in range(first.n)] for d in draws]
        if len(spins) != count or any(s not in (-1, 1) for row in spins for s in row):
            raise ArithmeticError("invalid sample output")
        return {"kind": "samples", "spins": spins, "basis": "exact_backward_sampling_float64"}
    if op == "bp":
        iterations = params["iterations"]
        meter.charge(iterations * (first.n + 2 * len(first.edges)))
        result = bp(first, maxiter=iterations)
        detail.update(result.details)
        return point(result.logz, "bethe_approximation")
    if op == "mini_bucket":
        width = params["width"]
        entries = 1 << min(first.n, width)
        meter.charge(first.n * (first.n + len(first.edges)) * entries, entries)
        result = mini_bucket_interval(first, i_bound=width)
        low, high = result["lower"], result["upper"]
        if not (math.isfinite(low) and math.isfinite(high) and low <= high):
            raise ArithmeticError("invalid mini-bucket interval")
        detail.update(splits=result["splits"], max_scope=result["max_scope"])
        return {"kind": "interval", "lower": low, "upper": high, "basis": "real_bound_float64"}
    if op == "verify_bound":
        interval = args[1]
        if not interval["lower"] <= first["value"] <= interval["upper"]:
            raise ValueError("estimate outside computed interval")
        detail["inside_interval"] = True
        return first
    raise ValueError(f"missing handler for {op}")


def execute(workflow: Workflow, model, budget=Budget(), cache=None):
    cache = TableCache() if cache is None else cache
    meter = Meter(budget)
    pending = {}
    start, cpu = time.perf_counter(), time.process_time()
    events = []
    result = {"workflow_sha256": workflow.sha256, "budget": asdict(budget), "events": events}
    try:
        if len(workflow.steps) > budget.max_steps or cache.entries > budget.max_cache_entries:
            raise BudgetExceeded("step or initial cache budget exceeded")
        validate_model(model, meter)
        values = {"model": model}
        for step in workflow.steps:
            event = {**step.record(), "output_type": OPS[step.op].output, "details": {}}
            events.append(event)
            tick, cpu_tick, initial = time.perf_counter(), time.process_time(), meter.work
            event["status"] = "failed"
            try:
                meter.charge(1)
                values[step.id] = dispatch(step, [values[i] for i in step.inputs], meter,
                                           cache, pending, event["details"])
                event["status"] = "ok"
            finally:
                event.update(wall_s=time.perf_counter() - tick, cpu_s=time.process_time() - cpu_tick,
                             work_units=meter.work - initial)
        output = values[workflow.output]
        if output["kind"] != OPS[workflow.steps[-1].op].output:
            raise ValueError("wrong terminal output type")
        cache.commit(pending)
        result.update(status="ok", output=output)
    except (ArithmeticError, ValueError, TypeError, TimeoutError) as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    result.update(work_units=meter.work, peak_table_entries=meter.peak_entries,
                  cache_entries=cache.entries, wall_s=time.perf_counter()-start,
                  cpu_s=time.process_time()-cpu)
    return result
