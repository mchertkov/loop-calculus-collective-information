"""Anytime conditional Jensen–Hoeffding enclosure for a frozen positive product law."""
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
import math

from ..stage2.enclosure import ONE, ZERO
from ..workflow_executor import validate_model
from .inference import DEN
from .verified import (_apply_moves, _eliminated_factors, _log_bounds, _merge,
                       _proposal, PRECISION)


def certify(model, order, ref, moves, max_leaves, tolerance, meter, *, fixed_bits=None):
    if not 1<=max_leaves<=256 or not 0<=tolerance<=1 or model.n>64:
        raise ValueError("conditional verification caps: 64 spins and 256 leaves")
    validate_model(model,meter)
    order = tuple(order)
    if len(set(order))!=len(order) or not set(order)<=set(range(model.n)):
        raise ValueError("invalid verification order")
    nodes = tuple(v for v in range(model.n) if v not in set(order))
    down = Context(prec=PRECISION,rounding=ROUND_FLOOR)
    up = Context(prec=PRECISION,rounding=ROUND_CEILING)
    proposal,inverse = _proposal(ref,nodes,down,up)
    if any(parent is not None for _,parent,_ in proposal.rows):
        raise ValueError("conditional verifier requires an independent product proposal")
    probs = {v:(DEN-int(row[0]),int(row[0])) for v,_,row in proposal.rows}
    fs = _merge(_eliminated_factors(model,order,meter,down,up)+inverse,meter,down,up)
    _apply_moves(fs,moves,meter,down,up)
    logs = [(f.vars,[(bits,down.next_minus(down.ln(lo)),up.next_plus(up.ln(hi)))
                     for bits,(lo,hi) in f.values.items()]) for f in fs]

    given = dict(fixed_bits or {})
    if any(v not in nodes or type(b) is not int or b not in (0,1) for v,b in given.items()):
        raise ValueError("conditional clamp must select retained binary spins")
    initial = {}

    def branch(fixed):
        mean_lo = mean_hi = minlog = maxlog = width = ZERO
        score = dict.fromkeys((v for v in nodes if v not in fixed),0.)
        for scope,table in logs:
            meter.charge((10+len(scope))*len(table),len(table))
            free = [(i,v) for i,v in enumerate(scope) if v not in fixed]
            required = [(i,fixed[v]) for i,v in enumerate(scope) if v in fixed]
            mn,mx = Decimal("Infinity"),Decimal("-Infinity")
            denom = DEN**len(free)
            for bits,lo,hi in table:
                if any(bits[i]!=b for i,b in required):
                    continue
                weight = math.prod(probs[v][bits[i]] for i,v in free)
                mean_lo = down.add(mean_lo,down.divide(down.multiply(lo,weight),denom))
                mean_hi = up.add(mean_hi,up.divide(up.multiply(hi,weight),denom))
                mn,mx = min(mn,lo),max(mx,hi)
            osc = up.subtract(mx,mn)
            width = up.add(width,osc)
            minlog,maxlog = down.add(minlog,mn),up.add(maxlog,mx)
            for _,v in free:
                score[v] += float(osc)
        lo = down.next_minus(down.exp(max(mean_lo,minlog)))
        upper_log = min(maxlog,up.add(mean_hi,up.divide(up.multiply(width,width),8)))
        hi = up.next_plus(up.exp(upper_log))
        mass = math.prod(probs[v][b] for v,b in fixed.items())
        denom = DEN**len(fixed)
        if fixed_bits is not None and fixed == given:
            initial.update(mean=[str(mean_lo),str(mean_hi)], log_range=[str(minlog),str(maxlog)],
                           oscillation_upper=str(width), proposal_mass=[mass,denom])
        return (fixed,down.divide(down.multiply(lo,mass),denom),
                up.divide(up.multiply(hi,mass),denom),max(score,key=score.get) if score else None)

    leaves = [branch(given)]
    history = []
    splits = []
    for _ in range(max_leaves):
        a = b = ZERO
        for _,lo,hi,_ in leaves:
            a,b = down.add(a,lo),up.add(b,hi)
        interval = _log_bounds(a,b,down,up)
        if history:
            interval = [max(interval[0],history[-1][0]),min(interval[1],history[-1][1])]
        history.append(interval)
        # Distances to outward endpoints are checked again by the caller.
        if len(leaves)==max_leaves or interval[1]-interval[0]<=2*tolerance:
            break
        options = [(up.subtract(hi,lo),i) for i,(_,lo,hi,v) in enumerate(leaves) if v is not None]
        if not options:
            break
        _,i = max(options)
        fixed,_,_,v = leaves.pop(i)
        splits.append(dict(path=list(fixed.items()),spin=v))
        for bit in (0,1):
            leaves.append(branch({**fixed,v:bit}))
    result = dict(interval=interval,history=history,splits=splits,leaves=len(leaves))
    if fixed_bits is not None:
        result["initial_conditional"] = initial
    return result
