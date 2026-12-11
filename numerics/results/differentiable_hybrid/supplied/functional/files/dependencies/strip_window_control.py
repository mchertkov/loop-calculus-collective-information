"""Open exploratory follow-up to ACADI's strip-pair discovery.
Only public readiness seeds 710421 and 710422; no hidden population. NumPy.
Fixed height interval (seam-block CCE), exact full transfer and tiny brute force.
Times are local numerical kernel times, not comparable to Mac cold CPU gate.
"""
import json, math, time
from functools import lru_cache
import numpy as np

@lru_cache(None)
def states(H):
    s=2*((np.arange(1<<H)[:,None]>>np.arange(H))&1)-1
    return s, s[:,:-1]*s[:,1:]

def logz(HJ,VJ,h):
    """Exact rectangular strip; transfer across columns, height is exponential width."""
    H,W=h.shape
    s,ss=states(H)
    energies=s@h+ss@VJ
    shift=energies.max(axis=0)
    weights=np.exp(energies-shift)
    v=weights[:,0].copy(); z=v.sum(); v/=z
    scale=float(shift.sum()+np.log(z))
    for c in range(W-1):
        for i,k in enumerate(HJ[:,c]):
            a=v.reshape(-1,2,1<<i); x=a[:,0,:].copy(); y=a[:,1,:].copy()
            p,q=np.exp(k),np.exp(-k)
            a[:,0,:]=p*x+q*y; a[:,1,:]=q*x+p*y
        v*=weights[:,c+1]; z=v.sum();v/=z;scale+=np.log(z)
    return float(scale)

def model(L,seed,beta,p):
    rng=np.random.default_rng(seed);M=2*L*(L-1)
    sign=rng.random(M)<p
    J=beta*rng.uniform(.85,1.15,M)*np.where(sign,-1,1)
    return J[:M//2].reshape(L,L-1), J[M//2:].reshape(L-1,L),rng.uniform(-.25,.25,(L,L))

def window(H,V,h,k,block=2):
    L=len(h);bounds=list(range(0,L,block))+[L];n=len(bounds)-1;k=min(k,n)
    def sub(i,j):
        a,b=bounds[i],bounds[j]
        return logz(H[a:b],V[a:b-1],h[a:b])
    return math.fsum(sub(i,i+k) for i in range(n-k+1)) - (math.fsum(sub(i,i+k-1) for i in range(1,n-k+1)) if k>1 else 0.)

def controls():
    H,V,h=model(3,41,.6,.2)
    s=states(9)[0].reshape(-1,3,3)
    e=(s[:,:,:-1]*s[:,:,1:]*H).sum((1,2))+(s[:,:-1,:]*s[:,1:,:]*V).sum((1,2))+(s*h).sum((1,2))
    exact=float(np.log(np.exp(e).sum()))
    assert abs(logz(H,V,h)-exact)<1e-12
    assert abs(logz(V.T,H.T,h.T)-exact)<1e-12
    assert abs(window(H,V,h,2)-exact)<1e-12
    # Explicit restricted seam inclusion/exclusion on a three-block system.
    H,V,h=model(5,43,.4,.25)
    assert abs(window(H,V,h,3)-logz(H,V,h))<1e-12
    V0=V.copy();V0[1::2]=0
    assert abs(window(H,V,h,1)-logz(H,V0,h))<1e-12

def run():
    controls();rows=[]
    for seed in [710421,710422]:
        for beta in [.35,.55,.75]:
            for p in [.05,.15,.25]:
                L=16;H,V,h=model(L,seed,beta,p);t=time.process_time();z=logz(H,V,h);ref_s=time.process_time()-t
                r=dict(seed=seed,beta=beta,p=p,L=L,exact=z,exact_cpu_s=ref_s)
                for k in [1,2,3,4]:
                    ts=[]
                    for _ in range(3):
                        t=time.process_time();a=window(H,V,h,k);ts.append(time.process_time()-t)
                    r[str(k)]=dict(value=a,error=abs(a-z)/L**2,signed_error=(a-z)/L**2,cpu_s=float(np.median(ts)))
                rows.append(r)
    with open('strip_window_results.json','w') as f:json.dump(rows,f,indent=2)
    for k in [1,2,3,4]:
        e=np.array([r[str(k)]['error'] for r in rows]);t=np.array([r[str(k)]['cpu_s'] for r in rows]);print(k,'median',np.median(e),'max',max(e),'successes',[int(sum(e<=x)) for x in (1e-3,1e-4,1e-5)],'median ms',1000*np.median(t))
    print('exact median ms',1000*np.median([r['exact_cpu_s'] for r in rows]))
if __name__=='__main__':run()
