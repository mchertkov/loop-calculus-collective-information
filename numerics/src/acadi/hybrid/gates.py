"""Frozen accuracy gates from the two scientific proposals."""
from dataclasses import replace
from fractions import Fraction
from time import perf_counter

import numpy as np

from ..workflow_factors import BudgetExceeded
from .factors import envelope, partial, tighten
from .inference import Reference
from .verified import LIMITS, verified_correction


def within(point, bounds, tolerance):
    """Check this binary64 point against both outward endpoints exactly."""
    z = Fraction(point)
    return max(abs(z - Fraction(endpoint)) for endpoint in bounds) <= Fraction(tolerance)


def resolve(kind, graph, ref, order, model, cache, meter, reuse, params):
    """Only acceptance uses certified endpoints. A cheap screen can select fallback."""
    detail = {"policy": kind}
    tolerance = params["tolerance"]
    reason = "replay requires an original graph or one original elimination stage"
    if order is not None and model.n <= LIMITS.max_spins and isinstance(ref, Reference):
        residual = ref.residual(graph)
        meter.charge(sum(f.logv.size for f in residual.factors))
        limits = replace(LIMITS, max_entries=min(LIMITS.max_entries, meter.budget.max_entries),
                         max_work=min(LIMITS.max_work, meter.budget.max_work - meter.work))
        checking = False
        try:
            moves = []
            if kind == "checked_is":
                tick = perf_counter()
                residual, optimization = tighten(residual, meter)
                moves = optimization["moves"]
                detail.update(optimization=optimization, optimization_s=perf_counter()-tick)
            lo, hi = envelope(residual)
            width = hi - lo
            detail["screen_log_weight_range"] = width
            admissible = width <= tolerance if kind == "checked_is" else width**2 / 16 <= tolerance
            reason = "local range screen exceeded tolerance"
            if admissible:
                tick = perf_counter()
                checking = True
                limits = replace(limits, max_work=min(limits.max_work,meter.budget.max_work-meter.work))
                if kind == "checked_is":
                    proof = verified_correction(model, order, ref, moves=moves, count=params["draws"],
                                                seed=params["seed"], limits=limits)
                    point = proof["sample_logmean"]
                    endpoints = proof["deterministic_logz"]
                    work, peak = proof["work_units"], proof["peak_table_cells"]
                else:
                    from .forest_bound import forest_bound
                    proof = forest_bound(model, order, ref, limits=limits)
                    endpoints = proof["logz_interval"]
                    point = sum(endpoints) / 2
                    work, peak = proof["work"], proof["peak_entries"]
                checking = False
                meter.charge(work, peak)
                detail.update(verification_s=perf_counter()-tick, proof=proof)
                if within(point, endpoints, tolerance):
                    detail["branch"] = "certified"
                    return {"logz": point, "basis": "deterministic_log_error_enclosure",
                            "certified_interval": endpoints}, detail
                reason = "outward endpoints missed prescribed absolute tolerance"
        except BudgetExceeded as exc:
            if checking:
                # A checker interrupted before returning its meter may have used the full allowance.
                meter.charge(limits.max_work)
            reason = str(exc)
    elif not isinstance(ref, Reference):
        reason = "outward replay supports single-spin dyadic conditionals"
    elif model.n > LIMITS.max_spins:
        reason = f"outward replay capped at {LIMITS.max_spins} spins"
    tick = perf_counter()
    result, cost = partial(graph, graph.nodes, meter, cache, reuse)
    detail.update(branch="exact_fallback", reason=reason, fallback=cost, fallback_s=perf_counter()-tick)
    return {"logz":float(result.evaluate(np.zeros((1,0),int))[0]),"basis":"exact_identity_float64"},detail
