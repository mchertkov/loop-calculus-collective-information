"""Exact rectangular transfer and derivative of overlapping-window free energy.
Physical inputs: H (R,C-1), V (R-1,C), h (R,C). All field and bond derivatives.
"""
import numpy as np
from functools import lru_cache
@lru_cache(None)
def states(n):
    s=(1-2*((np.arange(1<<n)[:,None]>>np.arange(n))&1)).astype(float)
    return s,s[:,:-1]*s[:,1:]

def gate(v,j,k,marked=False):
    a=v.reshape(-1,2,1<<j);x=a[:,0].copy();y=a[:,1].copy();p=np.exp(k-abs(k));q=np.exp(-k-abs(k));q=-q if marked else q
    a[:,0]=p*x+q*y;a[:,1]=q*x+p*y
    return v

def transfer(H,V,h):
    R,C=h.shape; s,ss=states(R); e=s@h+ss@V;sh=e.max(axis=0);w=np.exp(e-sh); f=[w[:,0]/w[:,0].sum()]; norms=[w[:,0].sum()]; b=[None]*C;b[-1]=np.ones(len(s));
    for c in range(C-1):
        x=f[-1].copy()
        for j,k in enumerate(H[:,c]):gate(x,j,k)
        x*=w[:,c+1];z=x.sum();f.append(x/z);norms.append(z)
    for c in range(C-2,-1,-1):
        x=b[c+1]*w[:,c+1]
        for j,k in enumerate(H[:,c]):gate(x,j,k)
        b[c]=x/x.max()
    m=np.empty_like(h);v=np.empty_like(V);u=np.empty_like(H)
    for c in range(C):
        p=f[c]*b[c];p/=p.sum();m[:,c]=p@s;v[:,c]=p@ss
        if c<C-1:
            # Forward partial Kronecker products and backward partial products.
            p=[f[c].copy()]
            for j,k in enumerate(H[:,c]):p.append(gate(p[-1].copy(),j,k))
            x=b[c+1]*w[:,c+1];z=p[-1]@x
            for j in range(R-1,-1,-1):
                u[j,c]=gate(p[j].copy(),j,H[j,c],True)@x/z
                gate(x,j,H[j,c])
    F=float(sh.sum()+np.log(norms).sum()+np.abs(H).sum())
    return F,m,u,v

def windows(H,V,h,width,axis=0,step=1):
    if axis:
        F,m,u,v=windows(V.T,H.T,h.T,width,0,step);return F,m.T,v.T,u.T
    R,C=h.shape; width=min(width,R); F=0.;m=np.zeros_like(h);u=np.zeros_like(H);v=np.zeros_like(V)
    # cover all rows; exact overlaps of successive windows
    starts=list(range(0,R-width+1,step));
    if starts[-1]!=R-width: starts.append(R-width)
    for i,a in enumerate(starts):
        b=a+width
        for l,r,sign in [(a,b,1)]+([(a,starts[i-1]+width,-1)] if i and a<starts[i-1]+width else []):
            z,mm,uu,vv=transfer(H[l:r],V[l:r-1],h[l:r]);F+=sign*z;m[l:r]+=sign*mm;u[l:r]+=sign*uu;v[l:r-1]+=sign*vv
    return F,m,u,v

def controls():
    rng=np.random.default_rng(7);h=rng.normal(size=(3,4));H=rng.normal(size=(3,3));V=rng.normal(size=(2,4));F,m,u,v=transfer(H,V,h);s=states(12)[0].reshape(-1,3,4);e=(s*h).sum((1,2))+(s[:,:,:-1]*s[:,:,1:]*H).sum((1,2))+(s[:,:-1]*s[:,1:]*V).sum((1,2));p=np.exp(e-e.max());z=p.sum();p/=z
    for a,b in [(F,np.log(z)+e.max()),(m,np.einsum('n,nij->ij',p,s)),(u,np.einsum('n,nij->ij',p,s[:,:,:-1]*s[:,:,1:])),(v,np.einsum('n,nij->ij',p,s[:,:-1]*s[:,1:]))]:assert np.max(abs(a-b))<1e-11
    assert np.max(abs(windows(H,V,h,3)[1]-m))<1e-12
    assert np.max(abs(windows(H,V,h,4,1)[1]-m))<1e-12
    H1=H.copy();H1[1,1]+=1e-5;fd=(windows(H1,V,h,2)[0]-windows(H,V,h,2)[0])/1e-5;assert abs(fd-windows(H,V,h,2)[2][1,1])<1e-4
if __name__=='__main__':controls()
