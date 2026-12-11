"""A common marginal request, audited action costs, and state-dependent dispatch."""
from dataclasses import replace
from decimal import Context,Decimal,ROUND_CEILING,ROUND_FLOOR
from fractions import Fraction
from time import perf_counter
import math

import networkx as nx
import numpy as np

from .cutset import cutset_logz
from .hybrid.cut_forest import bound
from .hybrid.gates import within
from .landscape_increments import joint_law
from .landscape_policy import execute_policy
from .landscape_region_table import verify_region
from .model import Ising
from .stage2.enclosure import outward_float
from .workflow_evaluation import deadline
from .workflow_executor import validate_model
from .workflow_factors import BudgetExceeded,Meter,elimination_cost

ACTIONS=("symmetry","ve","cutset","old_selector","forest","local","saw","saw_hybrid")
DOWN=Context(prec=64,rounding=ROUND_FLOOR)
UP=Context(prec=64,rounding=ROUND_CEILING)


def clamped(model,root,spin):
    """Lossless binary64 specialization for exact dyadic subproblems. Return log constant separately."""
    keep=[v for v in range(model.n) if v!=root]
    ids={v:i for i,v in enumerate(keep)}
    fields=[Fraction(float(model.fields[v])) for v in keep]
    edges=[]
    for i,j,w in model.edges:
        if i==root or j==root:fields[ids[j if i==root else i]]+=spin*Fraction(w)
        else:edges.append((ids[i],ids[j],w))
    vals=list(map(float,fields))
    if any(Fraction(v)!=f for v,f in zip(vals,fields)):
        raise ValueError("conditional field cannot be represented losslessly in binary64")
    return Ising(len(keep),edges,np.array(vals)),Fraction(float(model.fields[root]))*spin


def odds_interval(pos,neg,const):
    """P(+) from log masses excluding fixed-root constants, using directed operations."""
    shift_lo=DOWN.divide(Decimal(const.numerator),Decimal(const.denominator))
    shift_hi=UP.divide(Decimal(const.numerator),Decimal(const.denominator))
    lo=DOWN.add(DOWN.subtract(Decimal.from_float(pos[0]),Decimal.from_float(neg[1])),shift_lo)
    hi=UP.add(UP.subtract(Decimal.from_float(pos[1]),Decimal.from_float(neg[0])),shift_hi)
    # sigmoid(x)=1/(1+exp(-x)). All inputs here are bounded by the positive-VE contract.
    den=UP.add(1,UP.next_plus(UP.exp(lo.copy_negate())))
    lower=outward_float(DOWN.divide(1,den),False)
    ex=max(Decimal(0),DOWN.next_minus(DOWN.exp(hi.copy_negate())))
    upper=outward_float(UP.divide(1,DOWN.add(1,ex)),True)
    return [max(0.,lower),min(1.,upper)]


def features(model,root,meter):
    graph=nx.Graph();graph.add_nodes_from(range(model.n))
    graph.add_weighted_edges_from(model.edges)
    scopes=[(v,) for v in graph]+list(graph.edges)
    meter.charge((model.n+len(model.edges))**2)
    predicted,peak=elimination_cost(scopes)
    return dict(peak=peak,estimated_work=predicted,max_degree=max(dict(graph.degree).values()),
                max_coupling=max((abs(w) for _,_,w in model.edges),default=0.),
                rooted_field=float(model.fields[root]),cycle_rank=len(model.edges)-model.n+nx.number_connected_components(graph),
                max_influence_sum=max(sum(math.tanh(abs(a['weight'])) for a in g.values()) for g in graph.adj.values()),
                root_degree=graph.degree(root))


def key_bin(f,cap):
    return f"{int(f['peak']>cap)}:{int(f['max_coupling']>.4)}"


def action(model,root,name,meter,eps,depth,nodes):
    validate_model(model,meter)
    if name=="symmetry":
        graph=nx.Graph()
        graph.add_nodes_from(range(model.n));graph.add_edges_from((i,j) for i,j,w in model.edges if w)
        meter.charge(model.n+len(model.edges))
        if any(model.fields[v]!=0 for v in nx.node_connected_component(graph,root)):
            raise ValueError("root component has a nonzero field")
        return [.5,.5],dict(identity="component spin reversal")
    if name=="ve":
        law=joint_law(model,(root,),meter)
        lo,hi=law.probabilities[(1,)]
        return [outward_float(lo,False),outward_float(hi,True)],{}
    if name in ("cutset","old_selector","forest"):
        masses={};details={}
        for sign in (1,-1):
            meter.charge(model.n+len(model.edges))
            small,constant=clamped(model,root,sign)
            if small.n==0:r={"certified_interval":[0.,0.]};t={}
            elif name=="cutset":r,t=cutset_logz(small,meter,epsilon=eps,max_sectors=32)
            elif name=="old_selector":r,t=execute_policy(small,meter,"prefix_then_degree",eps)
            else:r,t=bound(small,meter,ve_cap=0,max_evaluations=15,tolerance=eps)
            masses[sign]=r["certified_interval"]
            details[str(sign)]={"sector_count":len(t["sectors"]) if isinstance(t.get("sectors"),list) else t.get("sectors")}
        return odds_interval(masses[1],masses[-1],2*Fraction(float(model.fields[root]))),details
    if name=="local":
        # Arbitrary exterior distribution mixes these exact conditional probabilities.
        graph=nx.Graph();graph.add_nodes_from(range(model.n));graph.add_edges_from((i,j) for i,j,_ in model.edges)
        inside={root,*graph[root]}
        boundary=sorted({v for u in inside for v in graph[u]}-inside)
        table=verify_region(model,tuple(sorted(inside)),tuple(boundary),meter,moments=((root,),))
        bounds=[table.plus_probability(bits,root) for bits in table.weights]
        return [outward_float(min(x for x,_ in bounds),False),outward_float(max(y for _,y in bounds),True)],dict(
               interior=len(inside),separator=len(boundary),configs=len(bounds))
    if name in ("saw","saw_hybrid"):
        from .saw import marginal
        r=marginal(model,root,meter,depth=depth,max_nodes=nodes,strategy="adaptive",tolerance=eps,
                   hybrid_entries=meter.budget.max_entries if name=="saw_hybrid" else 0)
        return r["interval"],{k:v for k,v in r.items() if k not in ("interval","trace","history","events")}
    raise ValueError("unknown marginal action")


def evaluate(model,root,policy,budget,seconds,epsilon,*,depth=8,nodes=120,learned=None):
    start=perf_counter();used=0;peak=0;attempts=[];interval=[0.,1.];f=None
    def remaining():return seconds-(perf_counter()-start)
    if policy in ("adaptive","learned"):
        planning=Meter(budget)
        try:
            with deadline(seconds):f=features(model,root,planning)
        except (BudgetExceeded,TimeoutError) as exc:
            return dict(certified=False,status="budget_failure",error=str(exc),work=planning.work,peak=0,wall_s=perf_counter()-start,attempts=[])
        used=planning.work
        fits=f["peak"]<=budget.max_entries
        if policy=="learned":
            first=learned.get(key_bin(f,budget.max_entries),learned["default"])
        else:
            first="ve" if fits else ("saw" if f["max_influence_sum"]<1. else "cutset")
        schedule=list(dict.fromkeys(["symmetry",first,"saw" if fits else "saw_hybrid","cutset"]))
    elif policy=="fixed_schedule":schedule=["ve","saw","cutset"]
    elif policy in ACTIONS:schedule=[policy]
    else:raise ValueError("unknown portfolio")
    for index,name in enumerate(schedule):
        left=remaining()
        if left<=0 or used>=budget.max_work:break
        fraction=1. if index==len(schedule)-1 or name=="symmetry" else .65
        allowance=max(1,int((budget.max_work-used)*fraction))
        m=Meter(replace(budget,max_work=allowance))
        t=perf_counter()
        try:
            with deadline(left*fraction):
                ends,detail=action(model,root,name,m,epsilon,depth,nodes)
            candidate=[max(interval[0],ends[0]),min(interval[1],ends[1])]
            if not (0<=candidate[0]<=candidate[1]<=1):raise ArithmeticError("inconsistent bounds")
            interval=candidate
            event=dict(interval=ends,details=detail,status="returned")
        except (ValueError,TimeoutError,ArithmeticError) as exc:
            event=dict(status="failed",reason=str(exc))
        used+=m.work;peak=max(peak,m.peak_entries)
        attempts.append(dict(action=name,allowance=allowance,work=m.work,wall_s=perf_counter()-t,**event))
        if within(sum(interval)/2,interval,epsilon):break
    elapsed=perf_counter()-start
    accepted=elapsed<=seconds and within(sum(interval)/2,interval,epsilon)
    return dict(certified=accepted,status="deterministic" if accepted else "budget_failure",value=sum(interval)/2,
            interval=interval,work=used,peak=peak,wall_s=elapsed,attempts=attempts,features=f)
