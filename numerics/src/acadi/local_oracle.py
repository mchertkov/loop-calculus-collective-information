"""Indexed local conditional inference for positive binary pairwise Ising models."""
from contextlib import nullcontext
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
import math
from time import perf_counter
from types import MappingProxyType

import numpy as np

from .hybrid.gates import within
from .landscape_increments import Knowledge, joint_law
from .marginal_portfolio import odds_interval
from .model import Ising
from .model_space import key
from .saw import _Arithmetic, marginal
from .stage2.enclosure import outward_float
from .workflow_executor import validate_model
from .workflow_factors import BudgetExceeded
from .cutset import cutset_logz


class Index:
    """Immutable owned factor snapshot. Charge preprocessing once per new model."""
    def __init__(self, model, meter):
        if type(model) is not Ising:
            raise ValueError("original finite simple binary pairwise model required")
        validate_model(model,meter)
        from numbers import Real
        if any(not isinstance(v,Real) or v!=float(v) for v in (*model.fields,*(w for _,_,w in model.edges))):
            raise ValueError("coefficients must be real and losslessly represented in binary64")
        self.n=model.n
        self.fields=tuple(Fraction(float(h)) for h in model.fields)
        neighbors=[{} for _ in self.fields]
        for i,j,w in model.edges:
            if w:
                neighbors[int(i)][int(j)]=neighbors[int(j)][int(i)]=Fraction(float(w))
        self.adj=tuple(MappingProxyType(dict(sorted(v.items()))) for v in neighbors)
        self.logarithmic=max((abs(x) for x in self.fields),default=0)>256 or any(
            abs(h)+sum(map(abs,nb.values()))>256 for h,nb in zip(self.fields,self.adj))
        self.topology=key([tuple(v) for v in self.adj])
        self.coefficients=key([self.topology,[float(h).hex() for h in self.fields],
                              [[float(w).hex() for w in nb.values()] for nb in self.adj]])
        meter.charge(self.n+2*len(model.edges))


class OrdersOnly(Knowledge):
    def remember(self, law, cap):
        # Structural reuse intentionally retains no numerical VE law.
        pass


@dataclass
class Cache:
    # Certificates retain immutable intervals. Shape data never authorize numerical hits.
    orders: Knowledge = field(default_factory=OrdersOnly)
    answers: dict = field(default_factory=dict)


def _field(x):
    y=float(x)
    if not math.isfinite(y) or Fraction(y)!=x:
        raise ValueError("conditional field is outside the lossless VE representation")
    return y


def _gauge(index,inside,root):
    gauges={root:1}
    stack=[root]
    while stack:
        v=stack.pop()
        for j,k in index.adj[v].items():
            if j not in inside:continue
            expected=gauges[v]*(1 if k>0 else -1)
            if j in gauges:
                if gauges[j]!=expected:raise ValueError("frustrated regional interior")
            else:
                gauges[j]=expected
                stack.append(j)
    return gauges


def local_model(index,sites,pins,signs=None,corner=0):
    labels=sorted(sites);ids={v:i for i,v in enumerate(labels)}
    fields=[];edges=[]
    for i in labels:
        g=signs[i] if signs else 1
        h=g*index.fields[i]
        for j,w in index.adj[i].items():
            if j in pins:h+=g*w*pins[j]
            elif j in ids:
                if i<j:edges.append((ids[i],ids[j],float(g*w*(signs[j] if signs else 1))))
            elif corner:h+=corner*abs(w)
            else:raise ValueError("unaccounted exterior spin")
        fields.append(_field(h))
    return Ising(len(labels),edges,np.array(fields)),ids


def _ve(index,sites,pins,root,meter,corner=0,signs=None,knowledge=None):
    m,ids=local_model(index,sites,pins,signs,corner)
    result=joint_law(m,(ids[root],),meter,knowledge).probabilities[(1,)]
    return [outward_float(result[0],False),outward_float(result[1],True)]


def regional(index,inside,root,pins,meter,knowledge=None):
    signs=_gauge(index,inside,root)
    lower=_ve(index,inside,pins,root,meter,-1,signs,knowledge)[0]
    upper=_ve(index,inside,pins,root,meter,1,signs,knowledge)[1]
    return [lower,upper]


def saw_region(index,inside,root,pins,meter):
    """Stop at the first edge leaving the interior with full unknown child odds."""
    ar=_Arithmetic(index.logarithmic)
    nodes=unknown=0
    def visit(path):
        nonlocal nodes,unknown
        v=path[-1];nodes+=1
        h=index.fields[v];children=[]
        meter.charge(10+len(path)+18*len(index.adj[v]))
        for j,w in index.adj[v].items():
            if len(path)>1 and j==path[-2]:continue
            if j in pins:h+=w*pins[j]
            elif j in path:
                h+=w*(1 if v>path[path.index(j)+1] else -1)
            elif j not in inside:
                unknown+=1
                children.append((w,ar.unknown))
            else:children.append((w,visit((*path,j))))
        return ar.combine(ar.field(h),children)
    interval=ar.probability(visit((root,)))
    return interval,nodes,unknown


def _global(index,root,pins,meter,method,eps):
    sites=set(range(index.n))-pins.keys()
    meter.charge(index.n+sum(len(index.adj[v]) for v in sites))
    if method=="ve":return _ve(index,sites,pins,root,meter),{}
    m,ids=local_model(index,sites,pins)
    if method in ("saw","saw_ve"):
        r=marginal(m,ids[root],meter,tolerance=eps,depth=12,max_nodes=2048,
                   hybrid_entries=32 if method=="saw_ve" else 0)
        return r["interval"],{k:r[k] for k in ("nodes","unresolved","depth")}
    from .marginal_portfolio import clamped
    from .hybrid.cut_forest import bound
    masses=[]
    for spin in (1,-1):
        sub,_=clamped(m,ids[root],spin)
        if sub.n==0:ends=[0.,0.]
        elif method=="forest":ends=bound(sub,meter,ve_cap=0,max_evaluations=15,tolerance=eps)[0]["certified_interval"]
        else:
            heuristic="degree" if method=="degree_cutset" else "first_bucket"
            ends=cutset_logz(sub,meter,heuristic=heuristic,epsilon=eps,max_sectors=128)[0]["certified_interval"]
        masses.append(ends)
    return odds_interval(*masses,2*Fraction(float(m.fields[ids[root]]))),{}


LOCAL=("ball_ve","physical_ve","ball_saw","physical_saw")
GLOBAL=("ve","cutset","degree_cutset","saw","saw_ve","forest")


def query(index,root,pins,epsilon,meter,*,method="physical_saw",stages=5,region_cap=64,
          cache=None,numeric=False,seconds=1.,stop=None,decision=None,sensitivity=None):
    """Return the best completed proof under the aggregate work and time allowance."""
    from .workflow_evaluation import deadline
    if (type(root) is not int or not 0<=root<index.n or not math.isfinite(epsilon) or not 0<=epsilon<=1 or
        method not in LOCAL+GLOBAL or not 1<=stages<=16 or not 1<=region_cap<=512 or (seconds is not None and seconds<=0)):
        raise ValueError("invalid marginal request")
    if any(type(i) is not int or not 0<=i<index.n or type(s) is not int or s not in (-1,1) for i,s in pins.items()):
        raise ValueError("invalid evidence")
    if index.n>meter.budget.max_spins:raise BudgetExceeded("indexed graph exceeds spin budget")
    if cache is not None and cache.orders.cells + cache.orders.order_cells > meter.budget.max_cache_entries:
        raise BudgetExceeded("retained knowledge exceeds this query's cache budget")
    if numeric and sensitivity is not None:raise ValueError("guided numerical caching needs a guide key")
    start=perf_counter();before=meter.work;trace=[];ends=[0.,1.];reason="stage cap"
    token=(index.coefficients,root,tuple(sorted(pins.items())),method,epsilon,stages,region_cap)
    hits=False
    def done():
        return within(sum(ends)/2,ends,epsilon) or (decision is not None and decision(ends))
    try:
        with (deadline(seconds) if seconds is not None else nullcontext()):
            meter.charge(1+len(pins))
            if root in pins:
                ends=[float(pins[root]==1)]*2;reason="pinned"
            elif cache is not None and numeric and token in cache.answers:
                ends=list(cache.answers[token]);hits=True;reason="cached certificate"
            elif method in GLOBAL:
                ends,info=_global(index,root,pins,meter,method,epsilon)
                trace.append(dict(work=meter.work-before,interval=ends,**info));reason="global return"
            else:
                inside={root};ranks={root:1.};depths={root:0};front={}
                new={root}
                for step in range(stages):
                    for i in sorted(new):
                        meter.charge(1+len(index.adj[i]))
                        for j,w in index.adj[i].items():
                            if j not in inside and j not in pins:
                                score=ranks[i]*abs(math.tanh(float(w)))
                                if sensitivity is not None:score*=sensitivity[j]
                                front[j]=max(front.get(j,0.),score)
                                depths[j]=min(depths.get(j,999),1+depths[i])
                    if method.endswith("ve"):
                        raw=regional(index,inside,root,pins,meter,cache.orders if cache else None)
                        nodes=unresolved=None
                    else:raw,nodes,unresolved=saw_region(index,inside,root,pins,meter)
                    ends=[max(ends[0],raw[0]),min(ends[1],raw[1])]
                    if ends[1]<ends[0]:raise ArithmeticError("inconsistent proof intervals")
                    trace.append(dict(step=step,interior=sorted(inside),boundary=len(front),
                                radius=max(depths[v] for v in inside),nodes=nodes,unresolved=unresolved,
                                interval=list(ends),work=meter.work-before,wall_s=perf_counter()-start))
                    if done() and stop!="profile":reason="target";break
                    if not front:reason="component complete";break
                    if method.startswith("ball"):new=set(front)
                    else:
                        count=min(len(front),max(1,len(inside)))
                        new=set(sorted(front,key=lambda v:(-front[v],v))[:count])
                    if len(inside)+len(new)>region_cap:reason="region cap";break
                    for v in new:ranks[v]=front.pop(v)
                    inside.update(new)
    except (ValueError,ArithmeticError,TimeoutError) as exc:
        if isinstance(exc,ArithmeticError) and str(exc)=="inconsistent proof intervals":raise
        reason=str(exc) or type(exc).__name__
    cost=perf_counter()-start
    certified=within(sum(ends)/2,ends,epsilon) and (seconds is None or cost<=seconds)
    if certified and numeric and cache is not None and token not in cache.answers:
        size=8+2*len(pins)
        if size+cache.orders.cells+cache.orders.order_cells<=meter.budget.max_cache_entries:
            cache.answers[token]=tuple(ends)
            cache.orders.cells+=size
    return dict(interval=ends,value=sum(ends)/2,certified=certified,status="certified" if certified else "unresolved",
                reason=reason,trace=trace,
                work=meter.work-before,peak_entries=meter.peak_entries,wall_s=cost,numeric_hit=hits)


def owned_signature(index,interior,pins,meter):
    """All factors and evidence needed by a uniform regional root certificate."""
    sites=sorted(interior);adjacent=set(sites);owned=[]
    for i in sites:
        meter.charge(2+len(index.adj[i]));adjacent.update(index.adj[i])
        owned.append((i,float(index.fields[i]).hex(),[(j,float(w).hex()) for j,w in index.adj[i].items()]))
    return key([owned,[(j,pins[j]) for j in sorted(adjacent) if j in pins]])


def joint(index,sites,pins,epsilon,meter,*,method="ball_saw",seconds=1.,cache=None):
    """A small labeled joint under evidence, with one aggregate work and time cap."""
    from .saw_counting import _float_interval
    sites=tuple(sites)
    if not 1<=len(sites)<=8 or len(set(sites))!=len(sites) or any(type(v)is not int or not 0<=v<index.n for v in sites):
        raise ValueError("expected one to eight distinct valid sites")
    if not 0<epsilon<=1 or seconds<=0:raise ValueError("invalid joint accuracy or runtime")
    start=perf_counter();meter.charge(1,1<<len(sites));law={(): (Fraction(1),Fraction(1))};calls=[]
    for k,v in enumerate(sites):
        following={}
        for bits,(l,u) in law.items():
            e={**pins,**{j:2*b-1 for j,b in zip(sites[:k],bits) if j not in pins}}
            left=seconds-(perf_counter()-start)
            if u==0 or left<=0:p,q=Fraction(0),Fraction(1)
            else:
                r=query(index,v,e,epsilon/(2*len(sites)),meter,method=method,seconds=left,cache=cache)
                p,q=map(Fraction,r['interval']);calls.append(r)
            following[(*bits,0)]=(l*(1-q),u*(1-p));following[(*bits,1)]=(l*p,u*q)
        law=following
    intervals={bits:_float_interval(*bounds) for bits,bounds in law.items()}
    return intervals,all(within(sum(b)/2,b,epsilon) for b in intervals.values()) and perf_counter()-start<=seconds,calls


def pair(index,i,j,pins,epsilon,meter,**kwargs):
    from .saw_counting import _float_interval
    table,_,calls=joint(index,(i,j),pins,epsilon/4,meter,**kwargs)
    lo=sum(Fraction(table[k][0]) for k in ((0,0),(1,1)))
    hi=sum(Fraction(table[k][1]) for k in ((0,0),(1,1)))
    return _float_interval(max(-1,2*lo-1),min(1,2*hi-1)),calls
