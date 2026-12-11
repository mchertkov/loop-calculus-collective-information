"""Outward conditional partition tables for explicitly owned Ising factors."""
from dataclasses import dataclass,field
from decimal import Context,ROUND_CEILING,ROUND_FLOOR
from itertools import product
from types import MappingProxyType

from .factors import order_minfill
from .hybrid.cut_forest import _contract,_restrict
from .hybrid.verified import PRECISION,_eliminated_factors
from .model_space import key
from .stage2.enclosure import ZERO,PositiveFactor
from .workflow_executor import validate_model
from .workflow_factors import BudgetExceeded


@dataclass
class RegionCache:
    entries: dict = field(default_factory=dict)
    hits: int = 0
    cells: int = 0


@dataclass(frozen=True)
class RegionalTable:
    interior: tuple
    boundary: tuple
    dependencies: tuple
    signature: str
    weights: MappingProxyType
    moments: MappingProxyType
    complete: bool

    def effective_factor(self):
        if not self.complete:raise ValueError("global replacement requires every boundary assignment")
        return PositiveFactor(self.boundary,dict(self.weights))

    def plus_probability(self, bits, spin):
        """Enclose P(s_spin=+1 | boundary), for a queried singleton moment."""
        mean_lo, mean_hi = self.moments[tuple(bits)][(spin,)]
        down=Context(prec=PRECISION,rounding=ROUND_FLOOR)
        up=Context(prec=PRECISION,rounding=ROUND_CEILING)
        return down.divide(down.add(1,mean_lo),2), up.divide(up.add(1,mean_hi),2)


def verify_region(model, interior, boundary, meter, *, queries=None, moments=(), cache=None):
    """Condition only boundary spins. Every factor touching the interior is owned once."""
    validate_model(model,meter)
    a,b=tuple(interior),tuple(boundary)
    if not a or len(set(a+b))!=len(a+b) or any(type(i) is not int or not 0<=i<model.n for i in a+b):
        raise ValueError("distinct interior and boundary spin labels required")
    aset=set(a)
    owned=[(int(i),int(j),float(w)) for i,j,w in model.edges if i in aset or j in aset]
    if {v for i,j,_ in owned for v in (i,j) if v not in aset}!=set(b):
        raise ValueError("boundary must equal all external neighbors")
    deps=tuple([("h",i,float(model.fields[i]).hex()) for i in sorted(a)]+
               [("J",i,j,w.hex()) for i,j,w in sorted((*sorted((u,v)),w) for u,v,w in owned)])
    moments=tuple(tuple(m) for m in moments)
    if any(len(m) not in (1,2) or len(set(m))!=len(m) or not set(m)<=aset for m in moments):
        raise ValueError("moments select one or two distinct interior spins")
    count=1<<len(b)
    if queries is None:
        if count>meter.budget.max_entries:raise BudgetExceeded("complete boundary table exceeds entry budget")
        queries=product((0,1),repeat=len(b))
    sig=key(["regional-binary64-weights-v1",sorted(a),b,deps])
    lo,hi=Context(prec=PRECISION,rounding=ROUND_FLOOR),Context(prec=PRECISION,rounding=ROUND_CEILING)
    from .model import Ising
    import numpy as np
    nodes=tuple(sorted(a))+b
    index={v:i for i,v in enumerate(nodes)}
    restricted=Ising(len(nodes),[(index[i],index[j],w) for i,j,w in owned],
                     np.array([model.fields[v] if v in aset else 0. for v in nodes]))
    # Boundary unary factors have weight one; discard them so ownership is literal.
    fs=None
    weights={};observables={}
    for bits in queries:
        bits=tuple(bits)
        if len(bits)!=len(b) or any(type(v) is not int or v not in (0,1) for v in bits):
            raise ValueError("invalid boundary assignment")
        if bits in weights:raise ValueError("duplicate boundary query")
        meter.charge(1,(len(weights)+1)*(1+len(moments)))
        cache_key=(sig,bits,moments)
        cached=cache.entries.get(cache_key) if cache else None
        if cached is None:
            if fs is None:
                fs=[f for f in _eliminated_factors(restricted,(),meter,lo,hi)
                    if len(f.vars)!=1 or f.vars[0]<len(a)]
            evidence={index[v]:x for v,x in zip(b,bits)}
            factors=[_restrict(f,evidence) for f in fs]
            weight=_contract(factors,order_minfill(factors),meter,lo,hi)
            obs={}
            for m in moments:
                plus_lo=plus_hi=ZERO
                for state in product((0,1),repeat=len(m)):
                    if sum(x==0 for x in state)%2:continue
                    fixed={index[v]:s for v,s in zip(m,state)}
                    sub=[_restrict(f,fixed) for f in factors]
                    l,u=_contract(sub,order_minfill(sub),meter,lo,hi)
                    plus_lo,plus_hi=lo.add(plus_lo,l),hi.add(plus_hi,u)
                obs[m]=(max(-1,lo.subtract(lo.multiply(2,lo.divide(plus_lo,weight[1])),1)),
                        min(1,hi.subtract(hi.multiply(2,hi.divide(plus_hi,weight[0])),1)))
            cached=weight,MappingProxyType(obs)
            if cache is not None and cache.cells+2*(1+len(obs))<=meter.budget.max_cache_entries:
                cache.entries[cache_key]=cached
                cache.cells+=2*(1+len(obs))
        else:cache.hits+=1
        weights[bits],observables[bits]=cached
    return RegionalTable(a,b,deps,sig,MappingProxyType(weights),MappingProxyType(observables),len(weights)==count)


def bound_boundary(model, table, bits):
    """Enclose an unqueried log mass using a global energy bound and queried neighbors."""
    from .hybrid.verified import _log_bounds
    from .stage2.enclosure import outward_float
    from fractions import Fraction
    from decimal import Decimal
    bits=tuple(bits)
    if len(bits)!=len(table.boundary) or any(type(x) is not int or x not in (0,1) for x in bits):
        raise ValueError("invalid boundary configuration")
    a=set(table.interior); bs=set(table.boundary)
    deps=[("h",i,float(model.fields[i]).hex()) for i in sorted(a)]
    edges=sorted((*sorted((i,j)),float(w)) for i,j,w in model.edges if i in a or j in a)
    deps.extend(("J",i,j,w.hex()) for i,j,w in edges)
    if tuple(deps)!=table.dependencies:raise ValueError("stale regional dependencies")
    down,up=Context(prec=PRECISION,rounding=ROUND_FLOOR),Context(prec=PRECISION,rounding=ROUND_CEILING)
    absolute=sum((abs(Fraction.from_float(float.fromhex(d[-1]))) for d in deps),Fraction())
    def upwards(x):return up.divide(Decimal(x.numerator),Decimal(x.denominator))
    nstates=Decimal(1<<len(a))
    lo=down.subtract(down.next_minus(down.ln(nstates)),upwards(absolute))
    hi=up.add(up.next_plus(up.ln(nstates)),upwards(absolute))
    sensitivity={v:Fraction() for v in bs}
    for i,j,w in edges:
        for v in (i,j):
            if v in bs:sensitivity[v]+=2*abs(Fraction.from_float(w))
    for state,(lower,upper) in table.weights.items():
        displacement=sum((sensitivity[v] for v,s,t in zip(table.boundary,state,bits) if s!=t),Fraction())
        rad=upwards(displacement)
        l,u=_log_bounds(lower,upper,down,up)
        lo=max(lo,down.subtract(Decimal.from_float(l),rad))
        hi=min(hi,up.add(Decimal.from_float(u),rad))
    return outward_float(lo,False),outward_float(hi,True)


def adaptive_queries(model,interior,boundary,candidates,meter,limit,*,cache=None):
    """Choose the largest remaining certified gap in a supplied bounded frontier."""
    candidates=tuple(tuple(x) for x in candidates)
    if len(set(candidates))!=len(candidates) or not 0<=limit<=len(candidates):
        raise ValueError("invalid query frontier or limit")
    meter.charge(len(candidates),len(candidates))
    cache=RegionCache() if cache is None else cache
    chosen=[]
    table=verify_region(model,interior,boundary,meter,queries=chosen,cache=cache)
    for _ in range(limit):
        def priority(bits):
            meter.charge(1+(len(chosen)+1)*(len(table.dependencies)+len(bits)))
            l,u=bound_boundary(model,table,bits)
            return (l-u,bits)
        chosen.append(min((b for b in candidates if b not in chosen),key=priority))
        table=verify_region(model,interior,boundary,meter,queries=chosen,cache=cache)
    return table,chosen
