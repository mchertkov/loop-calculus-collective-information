"""Mini-bucket upper bound (positive-factor sum-product), with constructive lower bound.

The real-arithmetic inequality sum_x prod_g f_g(x) <= prod_g sum_x f_g(x)
holds when f_g>=0. Replacing any elimination bucket by sub-buckets
thus yields an upper bound on Z. The maximal clique table size is
bounded by i_bound if initial factors fit. A feasible configuration
provides Z >= exp(logweight(s)). Floating point is not outward rounded.
"""
import time
import numpy as np
from scipy.special import logsumexp
from .factors import Factor,order_minfill,combine


def model_factors(model):
    spins=np.array([-1.,1.]); fs=[]
    for i,h in enumerate(model.fields):fs.append(Factor((i,),h*spins))
    for i,j,J in model.edges:fs.append(Factor((i,j),J*spins[:,None]*spins[None,:]))
    return fs


def mini_bucket_interval(model,i_bound=3):
    if i_bound<2:raise ValueError('i_bound must >=2 for pairwise model')
    t=time.perf_counter();fs=model_factors(model)
    order=order_minfill(fs)
    splits=0;max_scope=0
    for v in order:
        bucket=[f for f in fs if v in f.vars]
        fs=[f for f in fs if v not in f.vars]
        # Greedily pack factors with their variables; deterministic tie-breaking
        bucket.sort(key=lambda f:(-len(f.vars),f.vars))
        groups=[]
        for f in bucket:
            placed=False
            for g in groups:
                scope=set(f.vars).union(*(set(ff.vars) for ff in g))
                if len(scope)<=i_bound:
                    g.append(f);placed=True;break
            if not placed:groups.append([f])
        splits+=max(0,len(groups)-1)
        for group in groups:
            joint=combine(group);max_scope=max(max_scope,len(joint.vars))
            vals=logsumexp(joint.logv,axis=joint.vars.index(v))
            fs.append(Factor(tuple(x for x in joint.vars if x!=v),vals))
    upper=float(combine(fs).logv)
    # Guaranteed constructive lower bound using greedy coordinate flip improvement
    starts=[np.ones(model.n,dtype=int),-np.ones(model.n,dtype=int)]
    nb=model.neighbors()
    best=-np.inf
    for start in starts:
        s=start.copy()
        for _ in range(8):
            flips=0
            for i in range(model.n):
                eff=model.fields[i]+sum(J*s[j] for j,J in nb[i]);delta=-2*s[i]*eff
                if delta>1e-12:s[i]*=-1;flips+=1
            if flips==0:break
        best=max(best,float(model.energy_logweight(s)))
    return {'lower':best,'upper':upper,'radius':(upper-best)/2,
            'i_bound':i_bound,'splits':splits,'max_scope':max_scope,
            'elapsed':time.perf_counter()-t,
            'certificate':'real-arithmetic mini-bucket upper; feasible-configuration lower; float64 evaluation'}
