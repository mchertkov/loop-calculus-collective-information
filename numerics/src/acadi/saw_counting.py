"""Partition increments and sequential counting from certified binary root probabilities."""
from decimal import Decimal
from fractions import Fraction
import math

from .landscape_increments import (
    Increment, _change, _contexts, _scope, _vertex_weights, binary_log_ratio, model_fingerprint,
)
from .hybrid.verified import _log_bounds
from .landscape_region_table import verify_region
from .stage2.enclosure import outward_float
from .workflow_executor import validate_model


def _decimal(x, context):
    return context.divide(Decimal(x.numerator), Decimal(x.denominator))


def _float_interval(low, high):
    down, up = _contexts()
    return (outward_float(_decimal(low, down), False), outward_float(_decimal(high, up), True))


def _query(model, site, pins, meter, options, cache, trace):
    from .saw import marginal
    options = dict(options)
    # Trusted Python composition. Data-only workflow programs cannot supply callbacks.
    conditional = options.pop("conditional_oracle", marginal)
    out = conditional(model, site, meter, pins=pins, cache=cache, **options)
    lo, hi = map(Fraction, out["interval"])
    if not (0 <= lo <= hi <= 1):
        raise ArithmeticError("invalid root probability enclosure")
    trace.append({**out,"root":site,"pins":tuple(sorted(pins.items()))})
    return lo, hi


def _binary_moment(p):
    return 2*p[0] - 1, 2*p[1] - 1


def _pair(model, i, j, meter, options, cache, trace):
    p = _query(model, i, {}, meter, options, cache, trace)
    a = _binary_moment(_query(model, j, {i: 1}, meter, options, cache, trace))
    b = _binary_moment(_query(model, j, {i: -1}, meter, options, cache, trace))
    return (min(x*a[0] - (1-x)*b[1] for x in p),
            max(x*a[1] - (1-x)*b[0] for x in p))


def boundary_law(model, scope, meter, *, options=None, cache=None, trace=None):
    """Return intervals for bit assignments in the caller's order, using pinned conditionals."""
    scope = tuple(scope)
    _scope(scope, model.n)
    trace = [] if trace is None else trace
    opts = {} if options is None else options
    meter.charge(1, 1 << len(scope))
    law = {(): (Fraction(1), Fraction(1))}
    for pos, site in enumerate(scope):
        expanded = {}
        for bits, (prefix_lo, prefix_hi) in law.items():
            pins = {v: 2*bit-1 for v, bit in zip(scope[:pos], bits)}
            lower, upper = _query(model, site, pins, meter, opts, cache, trace)
            expanded[bits + (0,)] = prefix_lo*(1-upper), prefix_hi*(1-lower)
            expanded[bits + (1,)] = prefix_lo*lower, prefix_hi*upper
        meter.charge(8*len(expanded), len(expanded))
        law = expanded
    return law


def _expectation(law, weights, meter):
    """Min and max over the normalized probability box, using positive branch weights."""
    floor_mass = sum(lo for lo,_ in law.values())
    if floor_mass > 1 or sum(hi for _,hi in law.values()) < 1:
        raise ArithmeticError("conditional enclosures exclude every normalized boundary law")
    meter.charge(len(weights)*(6 + len(weights).bit_length()), len(weights))
    extremes = []
    for side in (0,1):
        remaining = 1-floor_mass
        target = sum(Fraction(weights[k][side])*lo for k,(lo,_) in law.items())
        for k in sorted(law, key=lambda k: weights[k][side], reverse=bool(side)):
            lo, hi = law[k]
            extra = min(remaining, hi-lo)
            target += extra*Fraction(weights[k][side])
            remaining -= extra
            if not remaining:
                break
        extremes.append(target)
    down, up = _contexts()
    return tuple(_log_bounds(_decimal(extremes[0], down), _decimal(extremes[1], up), down, up))


def saw_increment(parent, child, meter, *, options=None, cache=None, region_cache=None):
    """Certified change only. Supply an independently certified seed to obtain absolute logZ."""
    validate_model(parent, meter)
    validate_model(child, meter)
    kind, sites, coeff = _change(parent, child)
    options = {} if options is None else options
    trace = []
    down, up = _contexts()
    moment = None
    if kind in ("field", "coupling"):
        if kind == "field":
            moment = _binary_moment(_query(parent, sites[0], {}, meter, options, cache, trace))
        else:
            moment = _pair(parent, *sites, meter, options, cache, trace)
        decimal_m = _decimal(moment[0], down), _decimal(moment[1], up)
        ratio = binary_log_ratio(*coeff, decimal_m)
    else:
        law = boundary_law(parent, sites, meter, options=options, cache=cache, trace=trace)
        if kind == "vertex":
            weights = _vertex_weights(child, sites, down, up)
        else:
            table = verify_region(child, tuple(range(parent.n,child.n)), sites, meter, cache=region_cache)
            weights = table.effective_factor().values
        ratio = _expectation(law, weights, meter)
    return (Increment(model_fingerprint(parent), model_fingerprint(child), kind, sites, ratio, (),
                      _float_interval(*moment) if moment else None), trace)


def sequential_count(model, meter, *, options=None, cache=None, order="label", reference="likely",
                     epsilon=.05):
    """Enclose H(s*) − sum log P(s*_i | prefix) for the realized full assignment."""
    validate_model(model, meter)
    if not math.isfinite(epsilon) or epsilon <= 0 or reference not in ("plus","likely","fields"):
        raise ValueError("positive epsilon and a supported reference configuration required")
    if order == "label":
        sites = tuple(range(model.n))
    elif order == "degree":
        degrees = [0]*model.n
        for i,j,_ in model.edges:
            degrees[i] += 1
            degrees[j] += 1
        sites = tuple(sorted(range(model.n), key=lambda v: (-degrees[v],v)))
    else:
        raise ValueError("order must be degree or label")
    down, up = _contexts()
    pins = {}
    trace = []
    losses = []
    lo = hi = Decimal(0)
    share = 2*Fraction(epsilon)/model.n
    opts = dict(options or {})
    # A probability near one half needs probability radius of order log-width/4.
    # Zero is the oracle's request for maximal resolution under the supplied caps.
    if opts.get("tolerance", 0.0) > 0:
        opts["tolerance"] = min(opts["tolerance"], float(share/8))
    for i in sites:
        p = _query(model, i, pins, meter, opts, cache, trace)
        spin = 1
        if (reference == "likely" and sum(p)<1) or (reference=="fields" and model.fields[i]<0):
            spin = -1
        pins[i] = spin
        lower, upper = p if spin == 1 else (1-p[1],1-p[0])
        if not lower:
            return dict(status="unresolved", reason="conditional lower bound is zero",
                        interval=None, trace=trace, reference=pins, loss_width=losses,
                        allocated_log_width=float(share), total_log_width_upper=None)
        ql = down.next_minus(down.ln(_decimal(lower, down)))
        qu = up.next_plus(up.ln(_decimal(upper, up)))
        losses.append(outward_float(up.subtract(qu,ql), True))
        lo, hi = down.subtract(lo, qu), up.subtract(hi, ql)
    energy = sum(Fraction(float(h))*pins[i] for i,h in enumerate(model.fields))
    energy += sum(Fraction(float(j))*pins[i]*pins[k] for i,k,j in model.edges)
    meter.charge(model.n+len(model.edges))
    ends = (outward_float(down.add(lo,_decimal(energy,down)),False),
            outward_float(up.add(hi,_decimal(energy,up)),True))
    point = float((Fraction(ends[0]) + Fraction(ends[1]))/2)
    meets = max(abs(Fraction(point)-Fraction(x)) for x in ends)<=Fraction(epsilon)
    return dict(status="certified" if meets else "unresolved", interval=ends, value=point, trace=trace,
                reference=pins, order=sites, loss_width=losses, allocated_log_width=float(share),
                total_log_width_upper=outward_float(_decimal(sum(map(Fraction,losses)),up),True),
                individual_allocations_met=all(Fraction(w)<=share for w in losses))
