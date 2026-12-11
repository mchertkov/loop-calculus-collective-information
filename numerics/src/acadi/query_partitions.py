"""Publicly testable proposals for a bipartition of one actual effective factor.

Every selector is an inspection. Only pointwise checks on the subsequent
factor replacement, and a verified continuation, can certify the query.
"""
from itertools import combinations
from math import comb
from time import perf_counter

import numpy as np
from scipy.special import softmax

from .factors import Factor
from .query_envelope import select_factor as selected_table
from .hybrid import fractional
from .hybrid.factors import Graph
from .hybrid.inference import messages, project
from .trajectory_corrections import (_Meter, _cross_influence, _mid_logs,
                                    _require_factorwise_target, reference)

METHODS = ("balanced", "random", "structural", "width", "walsh", "spectral",
           "bp", "gbp", "fractional", "influence", "mc")


def candidates(scope, seed=0, limit=16):
    """Balanced labeled cuts. Opposite row orientations are distinct proposals."""
    n = len(scope)
    k = n // 2
    if not k:
        raise ValueError("a cut requires two sites")
    if comb(n,k) <= limit:
        return list(combinations(scope,k))
    rng = np.random.default_rng(seed)
    out = {tuple(scope[:k]), tuple(scope[-k:])}
    while len(out)<limit:
        out.add(tuple(sorted(map(int,rng.choice(scope,size=k,replace=False)))))
    return sorted(out)


def walsh_coefficients(logs):
    """Coefficient at a bit mask is the uniform expectation of g times its character."""
    a = np.asarray(logs, dtype=float)
    for axis in range(a.ndim):
        low,high = a.take(0,axis),a.take(1,axis)
        a = np.stack(((low+high)/2,(high-low)/2),axis=axis)
    return a


def _cross_score(pair, axes, left):
    row = set(left)
    return sum(pair[i,j] for i in range(len(axes)) for j in range(i)
               if (axes[i] in row) != (axes[j] in row))


def _covariance(law):
    """All connected spin correlations. Conditioning of the input law is explicit."""
    bits = np.indices(law.shape).reshape(law.ndim,-1).T
    s = 2*bits-1
    masses = law.ravel()
    mean = masses @ s
    return (s.T*masses) @ s - np.outer(mean,mean)


def _local_conditions(state, target, meter):
    """Two actual conditional tables, with every exterior axis set to 0 or to 1."""
    scope = target.scope
    fs = [f for f in state.factors if set(scope).intersection(f.scope)]
    laws=[]
    for bit in (0,1):
        log_mass=np.zeros_like(target.lo)
        for f in fs:
            kept=tuple(v for v in f.scope if v in scope)
            ids=tuple(slice(None) if v in scope else bit for v in f.scope)
            meter.charge(3*f.lo.size+log_mass.size,max(log_mass.size,f.lo.size))
            term=(_mid_logs(f)[ids]).reshape([2 if v in kept else 1 for v in scope])
            log_mass+=term
        laws.append(softmax(log_mass.ravel()).reshape(log_mass.shape))
    return laws


def _physical_pairs(state, f, method, seed, meter, supplied):
    axes=f.scope
    d=len(axes)
    positions={v:i for i,v in enumerate(axes)}
    pair=np.zeros((d,d))
    meta={}
    if method=="influence":
        for a,b in combinations(axes,2):
            # These are factorwise contributions under arbitrary cavity fields.
            value=_cross_influence(f,a,b,meter)
            i,j=positions[a],positions[b]
            pair[i,j]=pair[j,i]=value
        meta["source"]="uniform TV influence upper bounds for the selected positive table"
    elif method=="mc":
        _require_factorwise_target(state)
        count=96
        rng=np.random.default_rng(seed)
        laws=_local_conditions(state,f,meter)
        means=[]
        for law in laws:
            meter.charge(count*(2*d+d*d)+law.size, max(law.size,d*d,count*d))
            ix=rng.choice(law.size, size=count, p=law.ravel())
            samples=2*np.array(np.unravel_index(ix,law.shape)).T-1
            # Sample second moments on independent conditional draws, fixed exterior.
            centered=samples-samples.mean(axis=0)
            pair+=np.abs(centered.T@centered/count)/len(laws)
            means.append(samples.mean(axis=0).tolist())
        meta.update(source="absolute empirical conditional spin covariance",
                    draws_per_exterior=count, exterior_bits=[0,1], sampled_means=means,
                    boundary_mean_change=float(max(abs(np.array(means[0])-means[1]))))
    elif method=="gbp":
        proposal=reference(state,"gbp",2) if supplied is None else supplied
        if proposal.family!="gbp" or tuple(proposal.nodes)!=state.remaining:
            raise ValueError("GBP region object does not cover the current support")
        meter.charge(proposal.work,proposal.peak_entries)
        for block,counts in proposal.blocks:
            inside=set(block).intersection(axes)
            if len(inside)<2:
                continue
            meter.charge(counts.size*len(block)**2,counts.size*len(block))
            cov=_covariance(counts.astype(float)/counts.sum())
            for a,b in combinations(sorted(inside),2):
                i,j=positions[a],positions[b]
                pair[i,j]=pair[j,i]=abs(cov[block.index(a),block.index(b)])
        meta.update(source="covariance inside disjoint dyadic blocks from finite GBP parent beliefs",
                    blocks=[list(b) for b,_ in proposal.blocks if set(b)&set(axes)],
                    parent_count=len(proposal.diagnostics["parents"]),
                    sweeps=proposal.diagnostics["sweeps"])
    else:
        meter.charge(sum(3*t.lo.size for t in state.factors),max(t.lo.size for t in state.factors))
        graph=Graph([Factor(t.scope,_mid_logs(t)) for t in state.factors])
        if method=="bp":
            fit=messages(graph,2,meter)
            idx=next(k for k,t in enumerate(state.factors) if t is f)
            row=fit["messages"][idx]
            logs=graph.factors[idx].logv.copy()
            for i,v in enumerate(axes):
                shape=[1]*d;shape[i]=2
                logs+=(np.array([0.,2*fit["fields"][v]])-row[i]).reshape(shape)
            meter.charge(logs.size*(d*d+3*d+3),d*logs.size)
            pair=np.abs(_covariance(softmax(logs.ravel()).reshape(logs.shape)))
            meta.update(source="frozen-cavity BP factor susceptibility",sweeps=fit["sweeps"],
                        message_change=fit["message_change"])
        else:
            meter.charge(sum(t.logv.size*(1+len(t.vars)**2) for t in graph.factors))
            h,couplings=project(graph,pairs=True)
            spin=np.array([-1.,1.])
            surrogate=Graph([Factor((v,),w*spin) for v,w in h.items()]+
                            [Factor(p,w*np.outer(spin,spin)) for p,w in couplings.items() if w])
            fit=fractional.solve(surrogate,.5,2,0.,meter)
            for p,table in zip(fit.metrics["edges"],fit.log_edges,strict=True):
                a,b=(surrogate.nodes[k] for k in p)
                if a in positions and b in positions:
                    meter.charge(24,4)
                    i,j=positions[a],positions[b]
                    pair[i,j]=pair[j,i]=abs(_covariance(np.exp(table))[0,1])
            meta.update(source="finite fractional pair beliefs on order-two Walsh projection",
                        sweeps=fit.metrics["sweeps"],overlap=fit.metrics["overlap"],lam=.5)
    return pair,meta


def _widths(state,f,choices,meter):
    """Symbolic dense contraction under ONE common order; only scopes are materialized."""
    original=[set(g.scope) for g in state.factors if g is not f]
    order=state.minfill()
    meter.charge(sum(len(g.scope)**2 for g in state.factors))
    fresh=[]
    for left in choices:
        scopes=original+[set(left),set(f.scope)-set(left)]
        work=0;peak=1
        for v in order:
            meter.charge(len(scopes))
            bucket=[a for a in scopes if v in a]
            u=set.union(*bucket)
            cells=1<<len(u)
            work+=cells*(2*len(bucket)-1)
            peak=max(peak,cells)
            scopes=[a for a in scopes if v not in a]+[u-{v}]
        fresh.append((peak,work))
    return fresh


def choose_partition(state, method="walsh", *, seed=0, ref=None):
    """Return a charged identity checkpoint, selected left labels, and measured features."""
    tick=perf_counter()
    if method not in METHODS or type(seed)!=int or seed<0:
        raise ValueError("invalid partition selector or seed")
    if ref is not None and method!="gbp":
        raise ValueError("only GBP consumes a supplied proposal in partition search")
    meter=_Meter(state)
    meter.charge(len(state.factors))
    f=selected_table(state)
    scope=f.scope
    d=len(scope)
    if method=="balanced":
        choices=[scope[:d//2]]
    elif method=="random":
        choices=[tuple(sorted(map(int,np.random.default_rng(seed).choice(scope,size=d//2,replace=False))))]
    else:
        choices=candidates(scope,seed)
    meter.charge(d*len(choices))
    meta={}
    if method in ("balanced","random"):
        scores=[(0.,)]
    elif method=="width":
        scores=_widths(state,f,choices,meter)
        meta["score_fields"]=["prospective_peak_entries","prospective_table_work"]
    elif method=="spectral":
        base=.5*f.lo+.5*f.hi
        scores=[]
        for left in choices:
            shape=(1<<len(left), -1)
            right=[v for v in scope if v not in left]
            axes=tuple(scope.index(v) for v in (*left,*right))
            meter.charge(f.lo.size*(8*(1<<min(len(left),len(right)))+4),f.lo.size)
            values=np.linalg.svd(base.transpose(axes).reshape(shape),compute_uv=False)
            scores.append((float(np.linalg.norm(values[1:])/np.linalg.norm(values)),))
        meta["score_fields"]=["relative_frobenius_tail_after_rank_one"]
    elif method=="walsh":
        meter.charge(f.lo.size*(3*d+3),f.lo.size)
        coeff=walsh_coefficients(_mid_logs(f)).ravel()
        masks=np.arange(f.lo.size)
        scores=[]
        for side in choices:
            meter.charge(5*f.lo.size,f.lo.size)
            mask=sum(1<<(d-1-scope.index(v)) for v in side)
            cross=((masks&mask)!=0)&((masks&((1<<d)-1-mask))!=0)
            scores.append((float(np.sum(np.abs(coeff[cross]))),))
        meta["score_fields"]=["crossing_log_Walsh_l1"]
    else:
        if method=="structural":
            pair=np.zeros((d,d))
            for j in range(d):
                for i in range(j):
                    meter.charge(len(state.factors))
                    pair[j,i]=pair[i,j]=sum(1 for g in state.factors
                                           if g is not f and scope[i] in g.scope and scope[j] in g.scope)
            meta["source"]="co-occurrence in other surviving factor scopes"
        else:
            pair,meta=_physical_pairs(state,f,method,seed,meter,ref)
        meter.charge(d*d*len(choices),d*d)
        scores=[(float(_cross_score(pair,scope,left)),) for left in choices]
        meta.update(pair_scores=pair.tolist(),score_fields=["crossing_pair_sum"])
    k=min(range(len(scores)),key=lambda j:(scores[j],choices[j]))
    detail=dict(method=method,seed=seed,scope=list(scope),left=list(choices[k]),
                candidates=[dict(left=list(a),score=list(s)) for a,s in zip(choices,scores)],
                work=meter.work,peak_entries=meter.peak_entries,**meta)
    # Timing is external to the deterministic checkpoint hash.
    s=state._advance(state.factors,"inspect_partition",detail,meter.work,meter.peak_entries)
    return s,choices[k],{**detail,"seconds":perf_counter()-tick}
