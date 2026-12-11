"""Positive classical region graph, Kikuchi functional and log-domain GBP."""
from dataclasses import dataclass
from itertools import combinations
import networkx as nx
import numpy as np
from scipy.special import logsumexp
from ..factors import Factor,combine
from .factors import Graph
from .inference import DEN,Reference


def parents_for(graph,mode,positions=None):
    scopes={tuple(sorted(f.vars)) for f in graph.factors if f.vars}
    topology=nx.Graph()
    topology.add_nodes_from(graph.nodes)
    for f in scopes:
        topology.add_edges_from(combinations(f,2))
    if isinstance(mode,list):
        extra=[tuple(sorted(region)) for region in mode]
        if any(not r or len(r)!=len(set(r)) or not set(r)<=set(graph.nodes) for r in extra):
            raise ValueError("invalid parent region")
    elif mode=="edges":
        extra=[]
    elif mode=="cycles":
        extra=[tuple(sorted(c)) for c in nx.minimum_cycle_basis(topology) if len(c)<=5]
    else:
        if positions is None:raise ValueError("lattice coordinates required")
        at={tuple(positions[v]):v for v in graph.nodes}
        extra=[]
        for x,y in at:
            square=[(x,y),(x+1,y),(x+1,y+1),(x,y+1)]
            if all(z in at for z in square):
                r=[at[z] for z in square]
                if all(topology.has_edge(v,r[(k+1)%4]) for k,v in enumerate(r)):
                    extra.append(tuple(sorted(r)))
        if mode=="large":
            extra+=[tuple(sorted(set(a)|set(b))) for a,b in combinations(extra,2) if len(set(a)&set(b))==2]
        elif mode=="active":
            # Rank by the leading zero-field cycle magnitude, emphasizing frustration.
            from .fractional import parameters
            _,_,edges,j=parameters(graph)
            js={frozenset((graph.nodes[i],graph.nodes[k])):w for (i,k),w in zip(edges,j)}
            def score(r):
                prod=np.prod([np.tanh(js.get(frozenset((v,w)),0)) for v,w in combinations(r,2)
                              if topology.has_edge(v,w)])
                return (prod<0,abs(prod))
            extra=sorted(extra,key=score,reverse=True)[:max(1,len(extra)//2)]
        elif mode!="plaquettes":
            raise ValueError("unknown region policy")
    candidates=scopes|set(extra)
    return sorted(r for r in candidates if not any(set(r)<set(s) for s in candidates))


def structure(graph,parents,meter):
    regions=set(parents)
    if not regions:raise ValueError("GBP needs a nonempty graph")
    if len(regions)>256 or any(len(r)>12 for r in regions):raise ValueError("region graph capacity")
    while True:
        new=set()
        for r,s in combinations(regions,2):
            overlap=tuple(sorted(set(r)&set(s)))
            if overlap:new.add(overlap)
        meter.charge(len(regions)**2)
        if new<=regions:break
        regions.update(new)
        if len(regions)>256:raise ValueError("intersection closure capacity")
    ordered=sorted(regions,key=lambda r:(-len(r),r))
    counts={}
    for r in ordered:counts[r]=1-sum(c for t,c in counts.items() if set(r)<set(t))
    factors={}
    for r in ordered:
        cells=1<<len(r)
        fs=[f for f in graph.factors if f.vars and set(f.vars)<=set(r)]
        meter.charge(cells*(1+len(fs)),cells)
        factors[r]=combine([Factor(r,np.zeros((2,)*len(r)))]+fs).logv
    links={c:[p for p in parents if set(c)<set(p)] for c in ordered if c not in parents}
    constant=sum(float(f.logv) for f in graph.factors if not f.vars)
    return counts,factors,links,constant


def norm(a):
    return a-logsumexp(a)


def expand(x,p,c):
    return x.reshape(tuple(2 if v in c else 1 for v in p))


@dataclass
class Regions:
    beliefs: dict
    logz: float
    messages: dict
    metrics: dict


def solve(graph,parents,sweeps,tol,damping,meter,outer=0,initial=None):
    counts,f,links,const=structure(graph,parents,meter)
    msgs={(p,c):np.zeros_like(f[c]) for c in links for p in links[c]}
    if initial is not None:
        if set(initial)!=set(msgs):raise ValueError("GBP warm topology mismatch")
        msgs={key:val.copy() for key,val in initial.items()}
    old={c:norm(np.zeros_like(f[c])) for c in links}
    change=0.;history=[];total=0
    for stage in range(max(1,outer)):
        weights={c:max(1,counts[c]) if outer else counts[c] for c in links}
        fields={c:counts[c]*f[c]+(weights[c]-counts[c])*old[c] for c in links}
        for it in range(sweeps+1):
            meter.charge(sum((2+len(p))*f[p].size for p in parents)+
                         sum(len(ps)*f[p].size for c,ps in links.items() for p in ps))
            beliefs={p:f[p].copy() for p in parents}
            for (p,c),msg in msgs.items():beliefs[p]+=expand(msg,p,c)
            beliefs={p:norm(x) for p,x in beliefs.items()}
            updates={}
            mismatch=change=0.
            for c,ps in links.items():
                marginal={p:logsumexp(beliefs[p],axis=tuple(i for i,v in enumerate(p) if v not in c)) for p in ps}
                denom=weights[c]+len(ps)
                if denom<=0:raise ValueError("singular GBP group update")
                cav={p:marginal[p]-msgs[p,c] for p in ps}
                beliefs[c]=norm((fields[c]+sum(cav.values()))/denom)
                for p in ps:
                    new=norm(beliefs[c]-cav[p])
                    prev=norm(msgs[p,c])
                    change=max(change,float(np.max(abs(new-prev))))
                    mismatch=max(mismatch,float(np.max(abs(np.exp(marginal[p])-np.exp(beliefs[c])))))
                    updates[p,c]=damping*prev+(1-damping)*new
            if (mismatch<=tol and change<=tol) or it==sweeps:break
            msgs=updates
            total+=1
        val=const+sum(counts[r]*float(np.sum(np.exp(b)*(f[r]-b))) for r,b in beliefs.items())
        outer_change=max((float(np.max(abs(np.exp(old[c])-np.exp(beliefs[c])))) for c in links),default=0.)
        history.append(dict(logz=val,overlap=mismatch,message_residual=change,outer_change=outer_change))
        if not outer or max(mismatch,change)>tol or outer_change<=tol:break
        old={c:beliefs[c] for c in links}
    metrics=dict(sweeps=total,outer_iterations=len(history),converged=bool(max(change,mismatch)<=tol and
                 (not outer or outer_change<=tol)),overlap=mismatch,message_residual=change,
                 counts=[[r,k] for r,k in counts.items()],peak_cells=max(v.size for v in f.values()),history=history)
    return Regions(beliefs,val,msgs,metrics)


def proposal(graph,out):
    rows=[]
    for v in graph.nodes:
        r=min((s for s in out.beliefs if v in s),key=lambda s:(len(s),s))
        marginal=logsumexp(out.beliefs[r],axis=tuple(i for i,w in enumerate(r) if v!=w))
        num=int(np.clip(np.rint(np.exp(marginal[1])*DEN),1,DEN-1))
        rows.append((v,None,np.array([num])))
    return Reference(graph.nodes,rows,out.logz)
