"""Successive regional contraction with uniform, pointwise error accounting."""
from dataclasses import dataclass
from decimal import Context,Decimal,ROUND_CEILING,ROUND_FLOOR
from fractions import Fraction
from itertools import product
from time import perf_counter

import numpy as np

from .factors import Factor,order_minfill
from .hybrid import fractional,regions
from .hybrid.cut_forest import _contract,_restrict
from .hybrid.factors import Graph
from .hybrid.gates import within
from .hybrid.sectors import from_graph,sectors
from .hybrid.tensor import bp_gauges,apply_gauges,vacuum_residual
from .hybrid.verified import PRECISION,_eliminated_factors,_exp_interval,_log_bounds
from .landscape_region_table import RegionalTable,RegionCache,verify_region
from .stage2.enclosure import PositiveFactor,outward_float
from .workflow_executor import validate_model

METHODS=("ve","bp","fbp","gbp","loop2","loop_full","identity2","identity_full")


def contexts():
    return Context(prec=PRECISION,rounding=ROUND_FLOOR),Context(prec=PRECISION,rounding=ROUND_CEILING)


@dataclass(frozen=True)
class RegionalState:
    factors: tuple
    log_error: Fraction = Fraction()

    @classmethod
    def start(cls,model,meter):
        validate_model(model,meter)
        return cls(tuple(_eliminated_factors(model,(),meter,*contexts())))


def _estimate(fs,mode,meter):
    factors=[]
    for f in fs:
        vals=np.empty((2,)*len(f.vars))
        for bits,(lo,hi) in f.values.items():
            vals[bits]=0.5*(float(lo.ln())+float(hi.ln()))
        factors.append(Factor(f.vars,vals))
    g=Graph(factors)
    if mode in ("bp","fbp"):
        s=fractional.solve(g,1. if mode=="bp" else .5,80,1e-8,meter)
        return s.leading,{"converged":s.metrics["converged"]}
    if mode=="gbp":
        parents=regions.parents_for(g,"cycles")
        s=regions.solve(g,parents,80,1e-8,.45,meter)
        return s.logz,{"converged":s.metrics["converged"]}
    net=from_graph(g,meter)
    if mode.startswith("loop"):
        matrices,stats=bp_gauges(net,max_sweeps=100,tol=1e-8)
        meter.charge(stats["bp_cavity_tensor_entries"])
        net=apply_gauges(net,matrices)
    degree=len(net.wires) if mode.endswith("full") else 2
    value,detail=sectors(vacuum_residual(net),degree,meter)
    return value,detail


def contract_region(state,interior,mode,meter):
    """Consume all factors incident to this interior and install one owned boundary factor."""
    if mode not in METHODS:raise ValueError("unknown local method")
    interior=tuple(interior);a=set(interior)
    active={v for f in state.factors for v in f.vars}
    if not a or not a<=active or len(a)!=len(interior):
        raise ValueError("region selects distinct remaining spins")
    inside=[f for f in state.factors if a.intersection(f.vars)]
    outside=tuple(f for f in state.factors if not a.intersection(f.vars))
    boundary=tuple(sorted({v for f in inside for v in f.vars}-a))
    count=1<<len(boundary)
    meter.charge(count,count)
    down,up=contexts()
    rows=[];table={};radius=Fraction()
    for bits in product((0,1),repeat=len(boundary)):
        tick=perf_counter()
        evidence=dict(zip(boundary,bits))
        fs=[_restrict(f,evidence) for f in inside]
        meter.charge(sum(len(f.values) for f in fs))
        lower,upper=_contract(fs,order_minfill(fs),meter,down,up)
        ends=_log_bounds(lower,upper,down,up)
        verification_s=perf_counter()-tick
        record=dict(bits=bits,exact_log_interval=ends,verification_s=verification_s)
        if mode=="ve":
            table[bits]=(lower,upper)
        else:
            tick=perf_counter()
            est,info=_estimate(fs,mode,meter)
            value=float(est)
            if not np.isfinite(value):raise ValueError("invalid regional estimate")
            r=max(abs(Fraction(value)-Fraction(z)) for z in ends)
            radius=max(r,radius)
            record.update(estimate=value,estimator_s=perf_counter()-tick,diagnostics=info)
            table[bits]=_exp_interval(Decimal.from_float(value),down,up)
        rows.append(record)
    combined=state.log_error+radius
    state=RegionalState(outside+(PositiveFactor(boundary,table),),combined)
    def upper_float(x):return outward_float(up.divide(Decimal(x.numerator),Decimal(x.denominator)),True)
    return state,dict(interior=interior,boundary=boundary,rows=rows,method=mode,
                      uniform_log_error=upper_float(radius),cumulative_log_error=upper_float(combined))


def finish(state,meter,epsilon):
    down,up=contexts()
    fs=list(state.factors)
    a,b=_contract(fs,order_minfill(fs),meter,down,up)
    lo,hi=_log_bounds(a,b,down,up)
    err=up.divide(Decimal(state.log_error.numerator),Decimal(state.log_error.denominator))
    ends=[outward_float(down.subtract(Decimal.from_float(lo),err),False),
          outward_float(up.add(Decimal.from_float(hi),err),True)]
    pt=sum(ends)/2
    return dict(logz=pt,certified_interval=ends,meets_tolerance=within(pt,ends,epsilon),
                basis="outward_pointwise_regional_replacement")
