"""Generic log-domain binary factor elimination and backward sampling."""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp

@dataclass
class Factor:
    vars: tuple[int,...]
    logv: np.ndarray
    def __post_init__(self):
        self.vars=tuple(self.vars)
        self.logv=np.asarray(self.logv,float).reshape((2,)*len(self.vars))

def combine(fs):
    if not fs:return Factor((),np.array(0.))
    allv=tuple(sorted(set().union(*(f.vars for f in fs))))
    val=np.zeros((2,)*len(allv))
    for f in fs:
        if not f.vars: val+=f.logv;continue
        # Align factor axes with global variables by transpose then insert singleton axes.
        sorted_f=tuple(sorted(f.vars))
        f_val=np.transpose(f.logv,[f.vars.index(k) for k in sorted_f])
        shape=[2 if v in sorted_f else 1 for v in allv]
        val+=f_val.reshape(shape)
    return Factor(allv,val)

def eliminate_one(fs,v,keep_cond=False):
    touching=[f for f in fs if v in f.vars]
    if not touching:return fs,None
    other=[f for f in fs if v not in f.vars]
    f=combine(touching)
    ax=f.vars.index(v)
    rest=Factor(tuple(x for x in f.vars if x!=v),logsumexp(f.logv,axis=ax))
    return other+[rest],f if keep_cond else None

def order_minfill(factors, retained=()):
    retained=set(retained)
    adj={v:set() for f in factors for v in f.vars}
    for f in factors:
        for v in f.vars:adj[v].update(set(f.vars)-{v})
    order=[]
    while any(v not in retained for v in adj):
        remaining=[v for v in adj if v not in retained and v not in order]
        v=min(remaining,key=lambda z:(sum((b not in adj[a]) for i,a in enumerate(sorted(adj[z])) for b in sorted(adj[z])[i+1:]),len(adj[z]),z))
        nb=list(adj[v]);order.append(v)
        for a in nb:
            adj[a].update(set(nb)-{a});adj[a].discard(v)
        adj.pop(v)
        for a in adj:adj[a].discard(v)
    return order

def log_partition(factors):
    fs=list(factors)
    # min fill recomputed before changes
    for v in order_minfill(fs):fs,_=eliminate_one(fs,v)
    return float(combine(fs).logv)

def marginal(factors, query):
    fs=list(factors); query=tuple(query)
    for v in order_minfill(fs,query):fs,_=eliminate_one(fs,v)
    f=combine(fs)
    if set(f.vars)!=set(query):raise ValueError('query absent')
    vals=np.transpose(f.logv,[f.vars.index(v) for v in query])
    return np.exp(vals-logsumexp(vals))

def sample(factors,rng,nsamples=1):
    fs=list(factors); trace=[]
    for v in order_minfill(fs):
        fs,cond=eliminate_one(fs,v,True);trace.append((v,cond))
    ans=[]
    for _ in range(nsamples):
        chosen={}
        for v,cond in trace[::-1]:
            ix=tuple(slice(None) if x==v else (chosen[x]+1)//2 for x in cond.vars)
            lp=np.asarray(cond.logv[ix])
            pr=np.exp(lp-logsumexp(lp))
            chosen[v]=[-1,1][rng.choice(2,p=pr)]
        ans.append(chosen)
    return ans
