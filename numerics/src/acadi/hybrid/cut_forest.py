"""Verified sector-forest bounds from the designer–critic exchange."""
from decimal import Context, ROUND_CEILING, ROUND_FLOOR
from itertools import product
import networkx as nx
from ..factors import order_minfill
from ..stage2.enclosure import ONE,ZERO,PositiveFactor
from ..workflow_executor import validate_model
from ..workflow_factors import BudgetExceeded,elimination_cost
from .gates import within
from .verified import PRECISION,_eliminated_factors,_table_product,_log_bounds


def _restrict(f,evidence):
    free=tuple(v for v in f.vars if v not in evidence)
    vals={}
    for state in product((0,1),repeat=len(free)):
        assignment={**evidence,**dict(zip(free,state))}
        vals[state]=f.values[tuple(assignment[v] for v in f.vars)]
    return PositiveFactor(free,vals)


def _contract(fs,order,meter,lo,hi):
    for v in order:
        bucket=[f for f in fs if v in f.vars]
        joint=_table_product(bucket,meter,lo,hi)
        axis=joint.vars.index(v);scope=joint.vars[:axis]+joint.vars[axis+1:]
        vals={}
        for bits in product((0,1),repeat=len(scope)):
            a=joint.values[bits[:axis]+(0,)+bits[axis:]]
            b=joint.values[bits[:axis]+(1,)+bits[axis:]]
            vals[bits]=lo.add(a[0],b[0]),hi.add(a[1],b[1])
        fs=[f for f in fs if v not in f.vars]+[PositiveFactor(scope,vals)]
    return _table_product(fs,meter,lo,hi).values[()]


def bound(model,meter,ve_cap=0,max_evaluations=63,tolerance=.05,*,audit=False):
    validate_model(model,meter)
    if model.n>64 or not 1<=max_evaluations<=255 or not 0<=ve_cap<=meter.budget.max_entries:
        raise ValueError("invalid forest certificate budget")
    lo=Context(prec=PRECISION,rounding=ROUND_FLOOR)
    hi=Context(prec=PRECISION,rounding=ROUND_CEILING)
    original=_eliminated_factors(model,(),meter,lo,hi)
    edges=sorted(((abs(w),min(u,v),max(u,v)) for u,v,w in model.edges),key=lambda a:(-a[0],a[1],a[2]))
    trace=[]
    def sector(evidence):
        fs=[_restrict(f,evidence) for f in original]
        meter.charge(sum(len(f.values) for f in fs))
        work,peak=elimination_cost([f.vars for f in fs])
        meter.charge((model.n+len(model.edges))**2)
        direct=ve_cap and peak<=ve_cap and work<=meter.budget.max_work-meter.work
        omitted=set()
        next_spin=None
        if not direct:
            sets=nx.utils.UnionFind()
            scores={}
            for w,u,v in edges:
                if u in evidence or v in evidence:continue
                if sets[u]==sets[v]:
                    omitted.add((u,v))
                    for site in (u,v):scores[site]=scores.get(site,0.)+w
                else:sets.union(u,v)
            if scores:next_spin=min(scores,key=lambda v:(-scores[v],v))
        kept=[];left=right=ONE
        for f in fs:
            if f.vars in omitted:
                # Product of original edge extrema encloses exp(± sum |J|).
                left=lo.multiply(left,min(x for x,_ in f.values.values()))
                right=hi.multiply(right,max(y for _,y in f.values.values()))
            else:kept.append(f)
        a,b=_contract(kept,order_minfill(kept),meter,lo,hi)
        pair=(lo.multiply(left,a),hi.multiply(right,b))
        event=dict(fixed=sorted(evidence.items()),peak_estimate=peak,
                   direct=bool(direct),omitted=len(omitted),split_vertex=next_spin)
        if audit:event["log_mass"]=_log_bounds(*pair,lo,hi)
        trace.append(event)
        return evidence,*pair,next_spin

    cells=[sector({})]
    lower,upper=cells[0][1:3]
    history=[];stopped="sector cap"
    while True:
        endpoints=_log_bounds(lower,upper,lo,hi)
        point=sum(endpoints)/2
        history.append(endpoints)
        if within(point,endpoints,tolerance):
            stopped="target";break
        options=[(hi.subtract(b,a),-i) for i,(_,a,b,v) in enumerate(cells) if v is not None]
        if not options or len(trace)+2>max_evaluations:break
        _,neg=max(options);i=-neg
        fixed,_,_,v=cells[i]
        try:
            children=[sector({**fixed,v:bit}) for bit in (0,1)]
            proposed=cells[:i]+children+cells[i+1:]
            a=b=ZERO
            for _,x,y,_ in proposed:
                a,b=lo.add(a,x),hi.add(b,y)
            lower,upper=max(a,lower),min(b,upper)
            cells=proposed
        except (TimeoutError,BudgetExceeded) as exc:
            stopped=str(exc);break
    return dict(logz=point,certified_interval=endpoints,meets_tolerance=within(point,endpoints,tolerance),
                basis="outward_sector_forest"),dict(sectors=trace,history=history,stopped=stopped)
