"""Public model laws. Draws are independent across indices and paired across settings."""
from common import *
import os
os.environ.update({k:"1" for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS")})
import numpy as np
from functools import lru_cache
sys.path.extend([str(PUBLIC),str(PUBLIC/"dependencies")])
import ports, functional

def cuts(L, irregular):
    if not irregular:
        return list(range(0,L,4))+[L]
    # Alternate 3 and 5; a terminal four sites forms one tile.
    bounds=[0]
    while L-bounds[-1]>=8:
        bounds.extend([bounds[-1]+3,bounds[-1]+8])
    if bounds[-1]<L:
        bounds.append(L)
    return bounds

def generate(family,L,seed,setting,geometry="regular",flux="iid",supplied=True):
    rng=np.random.default_rng(seed)
    if family=="I":
        f=(rng.random((L-1,L-1))<.75)
        if flux=="all": f[:]=True
        if flux=="stripe": f[:]=np.arange(L-1)%3!=0
        signs=np.vstack((np.ones((1,L-1)),np.cumprod(1-2*f,axis=0)))
        H=setting*signs*rng.uniform(.98,1.02,(L,L-1))
        V=setting*rng.uniform(.98,1.02,(L-1,L))
        h=rng.uniform(-.1,.1,(L,L))
        return H,V,h,{}
    if L%4: raise ValueError("island widths are multiples of four")
    if geometry=="irregular":
        r=cuts(L,True); c=[L-i for i in r[::-1]]
        H=2.5*rng.uniform(.98,1.02,(L,L-1))
        V=2.5*rng.uniform(.98,1.02,(L-1,L))*(-1.)**np.arange(L)[None,:]
        h=rng.uniform(-.1,.1,(L,L))
        bridge=setting if family=="II" else .65
        for j in c[1:-1]:
            H[:,j-1]=0
            for a,b in zip(r,r[1:]): H[(a+b)//2,j-1]=bridge*rng.uniform(.85,1.15)*rng.choice([-1,1])
        for i in r[1:-1]:
            V[i-1,:]=0
            for a,b in zip(c,c[1:]): V[i-1,(a+b)//2]=bridge*rng.uniform(.85,1.15)*rng.choice([-1,1])
    else:
        r=c=cuts(L,False)
        H,V,h=ports.model(L,4,seed,2.5,setting if family=="II" else .65)
    if family=="III":
        extra=np.random.default_rng(seed+82)
        for arr in H,V:
            mask=arr==0
            arr[mask]=setting*extra.uniform(.85,1.15,mask.sum())*extra.choice([-1.,1.],mask.sum())
    return H,V,h,dict(row_cuts=r,col_cuts=c) if supplied else {}

def packet(arrays, task="full",policy=None):
    H,V,h,geo=arrays
    return dict(H=H.tolist(),V=V.tolist(),h=h.tolist(),task=task,policy={**geo,**(policy or {})})

def exact(arrays):
    H,V,h,_=arrays
    F,m,u,v=functional.transfer(H,V,h)
    return dict(F=F,m=m,qH=u,qV=v)

def enumerate_original(arrays):
    H,V,h,_=arrays
    spins=(1-2*((np.arange(2**h.size)[:,None]>>np.arange(h.size))&1)).reshape((-1,*h.shape))
    u=spins[:,:,:-1]*spins[:,:,1:]
    v=spins[:,:-1]*spins[:,1:]
    e=(spins*h).sum((1,2))+(u*H).sum((1,2))+(v*V).sum((1,2))
    w=np.exp(e-e.max()); z=w.sum(); w/=z
    return dict(F=float(np.log(z)+e.max()),**{k:np.einsum('s,sij->ij',w,a) for k,a in [('m',spins),('qH',u),('qV',v)]})
