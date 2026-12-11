"""Tilt susceptibilities using only represented laws; exact physical halves enter separate audits."""
from common_refine import *
from adaptive_windows import draw
def score_kernel(base,other,j):
    # Conditional expected information density given the first side. Scaled gates cancel.
    w=other;d=np.zeros_like(w)
    for i,g in enumerate(j):
        d=gate(d,i,g)+g*gate(w,i,g,signed=True)
        w=gate(w,i,g)
    z=base@w;back=apply(base,j)
    conditional=(d-apply(other*np.log(back),j))/w+np.log(z)-sum(abs(j))-np.log(w)
    p=base*w/z
    return p,conditional
def kernel(halves,j):
    u,v=halves
    pa,a=score_kernel(u,v,j);pb,b=score_kernel(v,u,j)
    return float(pa@a),[pa*(a-pa@a),pb*(b-pb@b)]
def cov_response(base,cand,k):
    return [float(ki@np.log(v/u)) for u,v,ki in zip(base,cand,k)]
def mi(halves,j):return Cut(*halves,j,0).solve()['I']
def loghalf(chain,path):
    right=ends(chain)[1];n=len(path[0]);x=np.ones((n,1));log=np.zeros(n)
    for i,(c,z) in enumerate(zip(chain,path)):
        weights=x@(c@right[i+1]);p=weights/weights.sum(1,keepdims=True)
        if p.min()<0:raise ValueError('invalid half conditional')
        log+=np.log(p[np.arange(n),z]);nx=np.zeros((n,c.shape[2]))
        for s in range(2):
            mask=z==s;nx[mask]=x[mask]@c[:,s,:]
        x=nx/abs(nx).max(1,keepdims=True)
    return log
def sample_probe(seq,base,candidates,n=1024):
    _,path,sc=draw(seq,n,90043)
    old=[loghalf(c,p) for c,p in zip(base,path)]
    out={}
    for name,cand in candidates.items():
        r=sum(loghalf(c,p)-o for c,p,o in zip(cand,path,old))
        vals=(sc-sc.mean())*(r-r.mean())*len(sc)/(len(sc)-1)
        out[name]=dict(response=vals.mean(),approx_se=vals.std(ddof=1)/np.sqrt(len(vals)))
    return out
