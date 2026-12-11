"""Outward mini-bucket logZ bounds for the exact binary64 input coefficients."""
from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from itertools import product
import math

from ..factors import order_minfill
from ..workflow import Budget
from ..workflow_executor import validate_model
from ..workflow_factors import Meter

ONE = Decimal(1)
ZERO = Decimal(0)


@dataclass
class PositiveFactor:
    vars: tuple
    values: dict


def outward_float(x, upper):
    value = float(x)
    rounded = Decimal.from_float(value)
    if (upper and rounded < x) or (not upper and rounded > x):
        value = math.nextafter(value, math.inf if upper else -math.inf)
    if not math.isfinite(value):
        raise ArithmeticError("endpoint exceeds binary64 range")
    return value


def certified_mini_bucket(model, width=3, budget=Budget()):
    """Positive products and sums are rounded up. Lower bound uses two feasible spins."""
    meter = Meter(budget)
    validate_model(model, meter)
    if type(width) is not int or not 2 <= width <= 8:
        raise ValueError("certified width must be an integer from 2 through 8")
    entries = 1 << min(model.n, width)
    meter.charge(model.n * (model.n + len(model.edges)) * entries, entries)
    up = Context(prec=50, rounding=ROUND_CEILING)
    down = Context(prec=50, rounding=ROUND_FLOOR)
    factors = []
    energies = [ZERO, ZERO]
    terms = [((i,), h) for i, h in enumerate(model.fields)]
    terms.extend(((int(i), int(j)), jval) for i, j, jval in model.edges)
    for axes, value in terms:
        if value != float(value):
            raise ValueError("certificate requires losslessly representable binary64 coefficients")
        weight = Decimal.from_float(float(value))
        if abs(float(value)) > 100:
            raise ValueError("certified coefficient outside supported magnitude 100")
        neg = weight.copy_negate()
        energies[0] = down.add(energies[0], neg if len(axes) == 1 else weight)
        energies[1] = down.add(energies[1], weight)
        vals = {}
        for spins in product((-1, 1), repeat=len(axes)):
            x = weight if math.prod(spins) == 1 else neg
            # Decimal.exp/ln are correctly rounded to nearest irrespective of context rounding.
            vals[spins] = up.next_plus(up.exp(x))
        factors.append(PositiveFactor(axes, vals))

    for v in order_minfill(factors):
        bucket = [f for f in factors if v in f.vars]
        factors = [f for f in factors if v not in f.vars]
        groups = []
        for f in sorted(bucket, key=lambda f: (-len(f.vars), f.vars)):
            for scope, group in groups:
                if len(scope.union(f.vars)) <= width:
                    scope.update(f.vars)
                    group.append(f)
                    break
            else:
                groups.append((set(f.vars), [f]))
        for scope, group in groups:
            axes = tuple(sorted(scope - {v}))
            values = {}
            for spins in product((-1, 1), repeat=len(axes)):
                assignment = dict(zip(axes, spins))
                total = ZERO
                for spin in (-1, 1):
                    assignment[v] = spin
                    term = ONE
                    for f in group:
                        term = up.multiply(term, f.values[tuple(assignment[i] for i in f.vars)])
                    total = up.add(total, term)
                values[spins] = total
            factors.append(PositiveFactor(axes, values))
    bound = ONE
    for f in factors:
        bound = up.multiply(bound, f.values[()])
    lo, hi = max(energies), up.next_plus(up.ln(bound))
    if not (lo.is_finite() and hi.is_finite() and lo <= hi):
        raise ArithmeticError("invalid directed endpoints")
    return {"kind": "interval", "basis": "directed_decimal_minibucket_v1",
            "lower": outward_float(lo, False), "upper": outward_float(hi, True),
            "decimal_lower": str(lo), "decimal_upper": str(hi), "precision": up.prec,
            "width": width, "work_units": meter.work}
