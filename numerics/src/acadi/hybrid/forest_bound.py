"""Deterministic Jensen and Hoeffding-lemma bounds under a dyadic forest law."""
from decimal import Context, ROUND_CEILING, ROUND_FLOOR

from ..model import Ising
from ..stage2.enclosure import ONE, ZERO, outward_float
from ..workflow_executor import validate_model
from ..workflow_factors import Meter
from .inference import DEN
from .verified import LIMITS, PRECISION, _eliminated_factors, _merge, _node_index, _proposal


def _ancestral_rows(scope, reverse_rows):
    # Descendants outside the paths to the roots integrate to one.
    active = set(scope)
    rows = []
    for child, parent, nums in reverse_rows:
        if child in active:
            rows.append((child, parent, nums))
            if parent is not None:
                active.add(parent)
    return rows


def _clamped_mass(rows, observed):
    """Numerator of q(observed), with common denominator DEN**len(rows)."""
    children = {}
    root_product = 1
    for child, parent, nums in rows:
        low, high = children.pop(child, (1, 1))
        bit = observed.get(child)
        if bit == 0:
            high = 0
        elif bit == 1:
            low = 0
        if parent is None:
            root_product *= (DEN - nums[0]) * low + nums[0] * high
        else:
            # Each message sums over this child's states conditional on its parent.
            message = children.setdefault(parent, [1, 1])
            for parent_bit, plus in enumerate(nums):
                message[parent_bit] *= (DEN - plus) * low + plus * high
    return root_product


def _float_interval(lo, hi):
    if not (lo.is_finite() and hi.is_finite() and lo <= hi):
        raise ArithmeticError("invalid directed endpoints")
    return [outward_float(lo, False), outward_float(hi, True)]


def forest_bound(model, order, ref, *, limits=LIMITS):
    """Return a deterministic enclosure of logZ of the supplied binary64 Ising model.

    With W(y) = sum_x exp(H(x,y))/q(y), compute E_q[log W] from the
    exact local forest marginals and outward local log-factor endpoints.
    A range bound D on log W gives logZ <= E_q[log W] + D**2/8.
    Jensen gives the lower bound. No variance or independence approximation
    among local contributions is used.
    """
    if not isinstance(model, Ising):
        raise ValueError("verification requires the original positive Ising model")
    meter = Meter(limits)
    validate_model(model, meter)
    order = tuple(order)
    if (len(order) > model.n or any(not _node_index(v) or not 0 <= v < model.n for v in order)
            or len(set(order)) != len(order)):
        raise ValueError("invalid original elimination order")
    eliminated = set(order)
    nodes = tuple(i for i in range(model.n) if i not in eliminated)
    down = Context(prec=PRECISION, rounding=ROUND_FLOOR)
    up = Context(prec=PRECISION, rounding=ROUND_CEILING)
    proposal, inverse = _proposal(ref, nodes, down, up)
    reduced = _eliminated_factors(model, order, meter, down, up)
    factors = _merge(reduced + inverse, meter, down, up)
    rows = [(v, p, tuple(map(int, nums))) for v, p, nums in reversed(proposal.rows)]

    mean_lo = mean_hi = sum_min = sum_max = width = ZERO
    for f in factors:
        meter.charge(len(rows))
        plan = _ancestral_rows(f.vars, rows)
        denominator = DEN ** len(plan)
        # Each active row has at most two parent states and two child states.
        meter.charge(len(f.values) * (12 + len(f.vars) + 10 * len(plan)), len(f.values))
        min_log = max_log = None
        mass_sum = 0
        local_lo = local_hi = ZERO
        for state, (lo, hi) in f.values.items():
            if not (ZERO < lo <= hi and hi.is_finite()):
                raise ArithmeticError("invalid positive residual table")
            # Decimal ln rounds to nearest. Enlarge each endpoint by one ulp.
            log_lo = down.next_minus(down.ln(lo)) if lo != ONE else ZERO
            log_hi = up.next_plus(up.ln(hi)) if hi != ONE else ZERO
            mass = _clamped_mass(plan, dict(zip(f.vars, state)))
            mass_sum += mass
            local_lo = down.add(local_lo, down.multiply(log_lo, mass))
            local_hi = up.add(local_hi, up.multiply(log_hi, mass))
            min_log = log_lo if min_log is None else min(min_log, log_lo)
            max_log = log_hi if max_log is None else max(max_log, log_hi)
        if mass_sum != denominator:
            raise ArithmeticError("unnormalized local forest marginal")
        mean_lo = down.add(mean_lo, down.divide(local_lo, denominator))
        mean_hi = up.add(mean_hi, up.divide(local_hi, denominator))
        sum_min = down.add(sum_min, min_log)
        sum_max = up.add(sum_max, max_log)
        width = up.add(width, up.subtract(max_log, min_log))

    correction = up.divide(up.multiply(width, width), 8)
    upper = up.add(mean_hi, correction)
    return {
        "logz_interval": _float_interval(max(sum_min, mean_lo), min(sum_max, upper)),
        "expectation_interval": _float_interval(mean_lo, mean_hi),
        "residual_range_upper": outward_float(width, True),
        "pointwise_interval": _float_interval(sum_min, sum_max),
        "hoeffding_penalty_upper": outward_float(correction, True),
        "work": meter.work, "peak_entries": meter.peak_entries, "precision": PRECISION,
        "basis": "directed original Ising replay, exact dyadic forest marginals, Jensen and Hoeffding lemma",
    }
