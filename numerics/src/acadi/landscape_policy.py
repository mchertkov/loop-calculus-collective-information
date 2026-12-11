"""Weak-edge deletion and cutset conditioning proposed in four independent contexts."""
from decimal import Decimal,Context,ROUND_CEILING,ROUND_FLOOR
from fractions import Fraction
from itertools import combinations,product
import networkx as nx

from .hybrid.cut_forest import _restrict,_contract
from .hybrid.verified import PRECISION,_log_bounds,_eliminated_factors
from .hybrid.gates import within
from .stage2.enclosure import ZERO,outward_float
from .workflow_factors import BudgetExceeded

POLICIES=("forest_then_degree","prefix_optimize","nonbridge_then_minpeak","prefix_then_degree")


def _forecast(scopes,cap,meter):
    """Match (fill, degree, label) ordering and the directed table-product charges."""
    active=[set(s) for s in scopes]
    graph={v:set() for s in active for v in s}
    for scope in active:
        for v in scope:graph[v].update(scope-{v})
    order=[];first=();peak=1;work=sum(1<<len(s) for s in active)
    while graph:
        meter.charge(sum(1+len(nb)*(len(nb)-1)//2 for nb in graph.values()))
        v=min(graph,key=lambda u:(sum(b not in graph[a] for a,b in combinations(graph[u],2)),len(graph[u]),u))
        neighbors=graph.pop(v)
        if not first and 1<<(1+len(neighbors))>cap:first=tuple(sorted({v}|neighbors))
        entries=1<<(1+len(neighbors))
        bucket=[s for s in active if v in s]
        work+=entries*sum(1+len(s) for s in bucket)
        peak=max(peak,entries)
        active=[s for s in active if v not in s]+[neighbors.copy()]
        for u in neighbors:
            graph[u].discard(v)
            graph[u].update(neighbors-{u})
        order.append(v)
    return order,first,peak,work+len(active)+2


def _plan(fs,cap,meter,split=None):
    fixed=[]
    while True:
        scopes=[set(f.vars)-set(fixed) for f in fs]
        order,first,peak,charge=_forecast(scopes,cap,meter)
        estimated=charge*(1<<len(fixed))
        if peak<=cap:
            return (estimated,tuple(fixed),order) if estimated<=meter.budget.max_work-meter.work else None
        if split is None or (1<<len(fixed))>=meter.budget.max_work-meter.work:return None
        candidates={i for s in scopes for i in s}
        if split=="minpeak":
            v=min(candidates,key=lambda i:(_forecast([s-{i} for s in scopes],cap,meter)[2],i))
        else:
            if split=="oversized":candidates.intersection_update(first)
            v=min(candidates,key=lambda i:(-sum(len(s)>1 and i in s for s in scopes),i))
        fixed.append(v)


def execute_policy(model,meter,policy,epsilon):
    if policy not in POLICIES:raise ValueError("unknown frozen pruning policy")
    down=Context(prec=PRECISION,rounding=ROUND_FLOOR)
    up=Context(prec=PRECISION,rounding=ROUND_CEILING)
    fs=_eliminated_factors(model,(),meter,down,up)
    weights={(min(u,v),max(u,v)):Fraction.from_float(float(abs(j))) for u,v,j in model.edges}
    sorted_edges=sorted(weights,key=lambda e:(weights[e],e))
    cap=meter.budget.max_entries
    limit=Fraction.from_float(float(epsilon))
    options=[]

    def add(omit,loss,split=None):
        keep=[f for f in fs if f.vars not in omit]
        plan=_plan(keep,cap,meter,split)
        if plan:
            options.append((plan,tuple(sorted(omit)),loss,keep))
            return True
        return False

    if policy=="forest_then_degree":
        uf=nx.utils.UnionFind()
        omit=set()
        for u,v in sorted(weights,key=lambda e:(-weights[e],e)):
            if uf[u]==uf[v]:omit.add((u,v))
            else:uf.union(u,v)
        loss=sum((weights[e] for e in omit),Fraction())
        if loss<limit:add(omit,loss)
        if not options:add(set(),Fraction(),"degree")
    else:
        graph=nx.Graph()
        graph.add_edges_from(weights)
        omit=set();loss=Fraction()
        split="oversized" if policy=="prefix_optimize" else None
        add(omit,loss,split)
        for e in sorted_edges:
            if policy!="prefix_optimize" and options:break
            if loss+weights[e]>limit:break
            if policy=="nonbridge_then_minpeak":
                meter.charge(len(graph)+len(graph.edges))
                if e in {tuple(sorted(s)) for s in nx.bridges(graph)}:continue
                graph.remove_edge(*e)
            omit.add(e);loss+=weights[e]
            add(omit,loss,split)
        if not options and policy!="prefix_optimize":
            add(set(),Fraction(),"minpeak" if policy=="nonbridge_then_minpeak" else "degree")
    if not options:raise BudgetExceeded("no affordable table-limited plan")
    (estimated,fixed,order),omitted,loss,keep=min(options,key=lambda x:(x[0][0],len(x[1]),x[1]))
    low=high=ZERO
    for bits in product((0,1),repeat=len(fixed)):
        evidence=dict(zip(fixed,bits))
        reduced=[_restrict(f,evidence) for f in keep]
        meter.charge(sum(len(f.values) for f in reduced))
        a,b=_contract(reduced,order,meter,down,up)
        low,high=down.add(low,a),up.add(high,b)
    lo,hi=_log_bounds(low,high,down,up)
    width=up.divide(Decimal(loss.numerator),Decimal(loss.denominator))
    ends=[outward_float(down.subtract(Decimal.from_float(lo),width),False),
          outward_float(up.add(Decimal.from_float(hi),width),True)]
    midpoint=sum(ends)/2
    return (dict(logz=midpoint,certified_interval=ends,meets_tolerance=within(midpoint,ends,epsilon),
                 basis="outward_weak_edge_cutset"),dict(conditioned=fixed,sectors=1<<len(fixed),estimated_work=estimated,
                   deleted=omitted,omitted_abs_upper=str(width),policy=policy))
