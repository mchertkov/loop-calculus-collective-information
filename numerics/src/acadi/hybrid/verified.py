"""Outward replay of positive Ising elimination and a frozen dyadic proposal.

For retained assignment y, W(y) = sum_x exp(H(x,y)) / q(y). The deterministic
result bounds log E_q[W] using local factor extrema. The confidence interval
also uses independent draws. Historical floating-point bucket values, BP
messages, and the nominal reference log normalizer are never used as weights.
"""
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from itertools import product
import math

import numpy as np

from ..model import Ising
from ..stage2.enclosure import ONE, ZERO, PositiveFactor, outward_float
from ..workflow import Budget
from ..workflow_executor import validate_model
from ..workflow_factors import BudgetExceeded, Meter
from .inference import DEN, Reference


PRECISION = 56
LIMITS = Budget(max_spins=64, max_entries=16384, max_work=2_000_000)
MAX_DRAWS = 4096
MAX_MOVES = 4096


def _binary64(value):
    number = float(value)
    if not math.isfinite(number) or number != value or abs(number) > 100:
        raise ValueError("expected an exact binary64 coefficient of magnitude at most 100")
    return Decimal.from_float(number)


def _exp_interval(value, down, up):
    # exp, ln and sqrt are correctly rounded to nearest, even in directed contexts.
    if value.is_zero():
        return ONE, ONE
    return down.next_minus(down.exp(value)), up.next_plus(up.exp(value))


def _table_product(group, meter, down, up):
    axes = tuple(sorted({v for f in group for v in f.vars}))
    cells = 1 << len(axes)
    meter.charge(cells * sum(1 + len(f.vars) for f in group), cells)
    positions = [tuple(axes.index(v) for v in f.vars) for f in group]
    values = {}
    for state in product((0, 1), repeat=len(axes)):
        lower = upper = ONE
        for f, indices in zip(group, positions):
            lo, hi = f.values[tuple(state[i] for i in indices)]
            lower = down.multiply(lower, lo)
            upper = up.multiply(upper, hi)
        values[state] = lower, upper
    return PositiveFactor(axes, values)


def _merge(factors, meter, down, up):
    # First-occurrence ordering matches Graph.merged and the LP's factor indices.
    groups = {}
    for f in factors:
        groups.setdefault(tuple(sorted(f.vars)), []).append(f)
    return [_table_product(g, meter, down, up) for g in groups.values()]


def _eliminated_factors(model, order, meter, down, up):
    factors = []
    terms = [((v,), h) for v, h in enumerate(model.fields)]
    terms.extend(((int(i), int(j)), coupling) for i, j, coupling in model.edges)
    for axes, value in terms:
        value = _binary64(value)
        signs = {-1: _exp_interval(value.copy_negate(), down, up),
                 1: _exp_interval(value, down, up)}
        meter.charge(2 + (1 << len(axes)))
        values = {bits: signs[math.prod(2 * b - 1 for b in bits)]
                  for bits in product((0, 1), repeat=len(axes))}
        factors.append(PositiveFactor(axes, values))
    for v in order:
        bucket = [f for f in factors if v in f.vars]
        table = _table_product(bucket, meter, down, up)
        factors = [f for f in factors if v not in f.vars]
        i = table.vars.index(v)
        axes = table.vars[:i] + table.vars[i+1:]
        meter.charge(1 << len(axes))
        values = {}
        for state in product((0, 1), repeat=len(axes)):
            a = table.values[state[:i] + (0,) + state[i:]]
            b = table.values[state[:i] + (1,) + state[i:]]
            values[state] = down.add(a[0], b[0]), up.add(a[1], b[1])
        factors.append(PositiveFactor(axes, values))
    return _merge(factors, meter, down, up)


def _node_index(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _proposal(ref, nodes, down, up):
    if not isinstance(ref, Reference) or tuple(ref.nodes) != nodes or len(ref.rows) != len(nodes):
        raise ValueError("proposal nodes must match retained nodes")
    seen = set()
    rows, inverse = [], []
    for v, p, raw in ref.rows:
        if (not _node_index(v) or v not in nodes or v in seen or
                (p is not None and (not _node_index(p) or p not in seen))):
            raise ValueError("expected unique nodes in topological proposal order")
        nums = np.asarray(raw)
        if (nums.shape != (1 if p is None else 2,) or nums.dtype.kind not in "iu" or
                np.any(nums <= 0) or np.any(nums >= DEN)):
            raise ValueError("expected strictly positive dyadic conditional probabilities")
        seen.add(v)
        rows.append((v, p, nums.astype(np.int64, copy=True)))
        values = {}
        for i, numerator in enumerate(nums):
            for b, num in enumerate((DEN - int(numerator), int(numerator))):
                state = (b,) if p is None else (i, b)
                values[state] = down.divide(DEN, num), up.divide(DEN, num)
        inverse.append(PositiveFactor((v,) if p is None else (p, v), values))
    # q is normalized exactly by its conditional rows. logz0 cancels from
    # the corrected estimator. Keep a constant slot to match residual LP indices.
    inverse.append(PositiveFactor((), {(): (ONE, ONE)}))
    return Reference(nodes, rows, 0.), inverse


def _apply_moves(factors, moves, meter, down, up):
    if len(moves) > MAX_MOVES:
        raise BudgetExceeded("too many verification gauge moves")
    for src, dest, v, x in moves:
        if (not all(_node_index(i) and 0 <= i < len(factors) for i in (src, dest)) or
                not _node_index(v) or src == dest or
                any(v not in factors[i].vars for i in (src, dest))):
            raise ValueError("invalid unary gauge transfer")
        value = _binary64(x)
        positive = _exp_interval(value, down, up)
        negative = _exp_interval(value.copy_negate(), down, up)
        for idx, sign in ((src, -1), (dest, 1)):
            f = factors[idx]
            axis = f.vars.index(v)
            meter.charge(len(f.values))
            for bits, (lo, hi) in f.values.items():
                shift = positive if (2 * bits[axis] - 1) * sign == 1 else negative
                f.values[bits] = down.multiply(lo, shift[0]), up.multiply(hi, shift[1])


def _log_bounds(lower, upper, down, up):
    if not (ZERO < lower <= upper and upper.is_finite()):
        raise ArithmeticError("invalid positive weight enclosure")
    lo = down.next_minus(down.ln(lower)) if lower != ONE else ZERO
    hi = up.next_plus(up.ln(upper)) if upper != ONE else ZERO
    return [outward_float(lo, False), outward_float(hi, True)]


def verified_correction(model, order, ref, *, moves=(), count=256, seed=None, alpha=.05, limits=LIMITS):
    """Enclose original logZ and bound its sampling error for a fixed design.

    'order' is the executed elimination order; 'moves' are residual LP unary
    transfers. The proposal may come from rounded BP or another construction.
    The conditional confidence claim assumes independent uniform draw bits,
    fixed count and a proposal/gauge selected independently of these draws.
    A supplied seed enables reproducibility and does not establish independence.
    """
    if not isinstance(model, Ising):
        raise ValueError("verification requires the original positive Ising model")
    if type(count) is not int or not 1 <= count <= MAX_DRAWS:
        raise BudgetExceeded(f"verification requires 1 to {MAX_DRAWS} draws")
    if not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    failure = Decimal(str(alpha))
    meter = Meter(limits)
    validate_model(model, meter)
    order = tuple(order)
    if (len(order) > model.n or any(not _node_index(v) or not 0 <= v < model.n for v in order)
            or len(order) != len(set(order))):
        raise ValueError("invalid original elimination order")
    eliminated = set(order)
    nodes = tuple(i for i in range(model.n) if i not in eliminated)
    down = Context(prec=PRECISION, rounding=ROUND_FLOOR)
    up = Context(prec=PRECISION, rounding=ROUND_CEILING)
    proposal, inverse = _proposal(ref, nodes, down, up)
    factors = _eliminated_factors(model, order, meter, down, up)
    factors = _merge(factors + inverse, meter, down, up)
    _apply_moves(factors, moves, meter, down, up)

    lower = upper = ONE
    for f in factors:
        meter.charge(len(f.values))
        lower = down.multiply(lower, min(lo for lo, hi in f.values.values()))
        upper = up.multiply(upper, max(hi for lo, hi in f.values.values()))
    meter.charge(count * (1 + len(nodes) + sum(1 + len(f.vars) for f in factors)))
    draws = proposal.draw(count, np.random.default_rng(seed))
    positions = [tuple(nodes.index(v) for v in f.vars) for f in factors]
    sum_lo = sum_hi = ZERO
    for sample in draws:
        weight_lo = weight_hi = ONE
        for f, indices in zip(factors, positions):
            lo, hi = f.values[tuple(sample[i] for i in indices)]
            weight_lo = down.multiply(weight_lo, lo)
            weight_hi = up.multiply(weight_hi, hi)
        sum_lo, sum_hi = down.add(sum_lo, weight_lo), up.add(sum_hi, weight_hi)
    mean_lo, mean_hi = down.divide(sum_lo, count), up.divide(sum_hi, count)

    log_term = up.next_plus(up.ln(up.divide(2, failure)))
    multiplier = up.next_plus(up.sqrt(up.divide(log_term, 2 * count)))
    radius = up.multiply(up.subtract(upper, lower), multiplier)
    ci_lo = max(lower, down.subtract(mean_lo, radius))
    ci_hi = min(upper, up.add(mean_hi, radius))
    sample_bounds = _log_bounds(mean_lo, mean_hi, down, up)
    return {
        "deterministic_logz": _log_bounds(lower, upper, down, up),
        "hoeffding_logz": _log_bounds(ci_lo, ci_hi, down, up),
        "sample_logmean": (sample_bounds[0] + sample_bounds[1]) / 2,
        "sample_logmean_interval": sample_bounds,
        "alpha": alpha, "draws": count, "precision": PRECISION,
        "work_units": meter.work, "peak_table_cells": meter.peak_entries,
        "basis": "positive original binary64 Ising weights divided by exactly normalized dyadic q",
        "confidence_assumptions": "Fixed design and count, independent uniform random bits for fresh draws",
    }
