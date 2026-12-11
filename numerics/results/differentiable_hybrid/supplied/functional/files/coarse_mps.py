"""Whole-row MPS on the identical positive four-port coarse factors.
All field marginals via independently compressed two-sided environments.
"""
import numpy as np
from ports import local_tensors
from functools import lru_cache
@lru_cache(None)
def path(expr,shapes):
    return np.einsum_path(expr,*[np.empty(s) for s in shapes],optimize="greedy")[0]
def einsum(expr,*a):
    return np.einsum(expr,*a,optimize=path(expr,tuple(x.shape for x in a)))

def factors(T,Hc,Vc):
    n=T.shape[0];s=np.array([1.,-1.]);f=[]
    for i in range(n):
        row=[]
        for j in range(n):
            z=T[i,j].copy()
            for d,k in [(1,Vc[i,j] if i<n-1 else None),(3,Hc[i,j] if j<n-1 else None)]:
                if k is not None:
                    K=np.exp(k*np.outer(s,s));z=np.moveaxis(np.moveaxis(z,d,-1)@K,-1,d)
            for d,active in enumerate((i>0,i<n-1,j>0,j<n-1)):
                if not active:z=z.sum(d,keepdims=True)
            row.append(z)
        f.append(row)
    return f

def advance(A,T,rank):
    n=len(A);x=[]
    for a,t in zip(A,T):
        # a[l,u,r], t[u,d,p,q] -> b[(l,p),d,(r,q)]
        z=einsum('lur,udpq->lpdrq',a,t);x.append(z.reshape(a.shape[0]*t.shape[2],t.shape[1],a.shape[2]*t.shape[3]))
    for i in range(n-1,0,-1):
        z=x[i];q,r=np.linalg.qr(z.reshape(z.shape[0],-1).T);x[i]=q.T.reshape(-1,z.shape[1],z.shape[2]);x[i-1]=x[i-1]@r.T
    for i in range(n-1):
        z=x[i];u,d,v=np.linalg.svd(z.reshape(z.shape[0]*z.shape[1],-1),full_matrices=False);k=min(rank,len(d));x[i]=u[:,:k].reshape(z.shape[0],z.shape[1],k);x[i+1]=np.tensordot(d[:k,None]*v[:k],x[i+1],axes=(1,0))
    norm=np.linalg.norm(x[-1]);assert norm>0;x[-1]/=norm
    return x,np.log(norm)

def coarse_mps(H,V,h,b,rank):
    n=len(h)//b;p=b//2;T,M,base=local_tensors(H,V,h,b);Hc=H[p::b,b-1::b];Vc=V[b-1::b,p::b];f=factors(T,Hc,Vc);a=[[np.ones((1,1,1)) for _ in range(n)]];z=base
    for row in f:
        x,v=advance(a[-1],row,rank);a.append(x);z+=v
    end=np.ones(1)
    for x in a[-1]:end=end@x.sum(1)
    if end[0]<=0:raise ArithmeticError('nonpositive coarse mass')
    z+=np.log(end[0]);bb=[None]*(n+1);bb[n]=[np.ones((1,1,1)) for _ in range(n)]
    for i in range(n-1,-1,-1):bb[i]=advance(bb[i+1],[x.transpose(1,0,2,3) for x in f[i]],rank)[0]
    s=np.array([1.,-1.]);P=np.empty_like(T)
    for i in range(n):
        A=a[i];B=bb[i+1];row=f[i];l=[np.ones((1,1,1))];r=[None]*(n+1);r[n]=np.ones((1,1,1))
        for j in range(n):l.append(einsum('abl,aui,bdj,udlr->ijr',l[-1],A[j],B[j],row[j]))
        for j in range(n-1,-1,-1):r[j]=einsum('ijr,aui,bdj,udlr->abl',r[j+1],A[j],B[j],row[j])
        den=l[-1][0,0,0]
        if den<=0:raise ArithmeticError('nonpositive coarse row')
        for j in range(n):
            g=einsum('abl,aui,bdj,ijr->udlr',l[j],A[j],B[j],r[j+1])/den;g=np.broadcast_to(g,(2,2,2,2)).copy()
            for d,k in [(3,Hc[i,j] if j<n-1 else None),(1,Vc[i,j] if i<n-1 else None)]:
                if k is not None:g=np.moveaxis(np.moveaxis(g,d,-1)@np.exp(k*np.outer(s,s)).T,-1,d)
            P[i,j]=g*T[i,j]
    m=np.sum(P[...,None,None]*M,axis=(2,3,4,5)).transpose(0,2,1,3).reshape(h.shape);return float(z),m
if __name__=='__main__':
    from ports import coarse,model
    H,V,h=model(12,4,143,2.5,.65);ex=coarse(H,V,h,4,3);a=coarse_mps(H,V,h,4,16);assert abs(a[0]-ex[0])<1e-10 and np.max(abs(a[1]-ex[1]))<1e-10;print('coarse MPS control passed')
