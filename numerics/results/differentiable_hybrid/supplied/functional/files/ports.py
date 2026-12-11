"""Exact frustrated islands -> four-port tensors -> coarse rectangular CCE.
All physical field derivatives. Positive port representation, no fitted truth.
Mechanism test: square blocks with single nonzero bridge per interface.
"""
import numpy as np
from functools import lru_cache
from collections import defaultdict
from tiles import interval_coeff,batchgate
from functional import states

def model(L,b,seed,beta,bridge):
    rng=np.random.default_rng(seed);assert L%b==0;n=L//b
    H=beta*rng.uniform(.98,1.02,(L,L-1));V=beta*rng.uniform(.98,1.02,(L-1,L))*((-1.)**np.arange(L))[None,:];h=rng.uniform(-.1,.1,(L,L));p=b//2
    # Every inter-island interface has precisely one nonzero bond, sign random.
    for a in range(1,n):
        H[:,a*b-1]=0.;V[a*b-1,:]=0.
        H[p::b,a*b-1]=bridge*rng.uniform(.85,1.15,n)*rng.choice([-1.,1.],n)
        V[a*b-1,p::b]=bridge*rng.uniform(.85,1.15,n)*rng.choice([-1.,1.],n)
    return H,V,h

def local_tensors(H,V,h,b):
    L=len(h);n=L//b;p=b//2;hs=np.stack([h[i*b:(i+1)*b,j*b:(j+1)*b] for i in range(n) for j in range(n)]);us=np.stack([H[i*b:(i+1)*b,j*b:(j+1)*b-1] for i in range(n) for j in range(n)]);vs=np.stack([V[i*b:(i+1)*b-1,j*b:(j+1)*b] for i in range(n) for j in range(n)])
    # Each of 16 port assignments; constrained exact transfer, forward/backward.
    s,ss=states(b);zstates=states(4)[0];nblocks=len(hs);B=nblocks*16
    weights=np.exp(np.matmul(s,hs)+np.matmul(ss,vs)-np.max(np.matmul(s,hs)+np.matmul(ss,vs),axis=1)[:,None,:]);shift=np.max(np.matmul(s,hs)+np.matmul(ss,vs),axis=1).sum(1)
    w=np.repeat(weights,16,axis=0);u=np.repeat(us,16,axis=0)
    for q,(i,j) in enumerate([(0,p),(b-1,p),(p,0),(p,b-1)]):w[:,:,j]*=np.tile(s[None,:,i]==zstates[:,q,None],(nblocks,1))
    z=w[:,:,0].sum(1);f=[w[:,:,0]/z[:,None]];logZ=np.repeat(shift,16)+np.log(z)+np.abs(u).sum((1,2));bk=[None]*b;bk[-1]=np.ones_like(f[0])
    for c in range(b-1):
        x=f[-1].copy()
        for j in range(b):batchgate(x,j,u[:,j,c])
        x*=w[:,:,c+1];z=x.sum(1);assert np.all(z>0);f.append(x/z[:,None]);logZ+=np.log(z)
    for c in range(b-2,-1,-1):
        x=bk[c+1]*w[:,:,c+1]
        for j in range(b):batchgate(x,j,u[:,j,c])
        bk[c]=x/x.max(1)[:,None]
    m=np.empty((B,b,b))
    for c in range(b):
        q=f[c]*bk[c];q/=q.sum(1)[:,None];m[:,:,c]=q@s
    # states(4) enumerates little-endian bit order; transpose to axis order U,D,L,R.
    logZ=logZ.reshape(nblocks,16);base=logZ.max(1);mass=np.exp(logZ-base[:,None]);Z=mass.reshape(n,n,2,2,2,2).transpose(0,1,5,4,3,2).copy();M=m.reshape(n,n,2,2,2,2,b,b).transpose(0,1,5,4,3,2,6,7).copy()
    return Z,M,base.sum()

def label(r,c,k,d):return (r,c,d) if d in (1,3) else ((r-1,c,1) if d==0 else (r,c-1,3))

def coarse_batch(T,Hc,Vc):
    """Batched exact contraction + adjoint of log mass w.r.t each original four-port tensor."""
    B,R,C=T.shape[:3];s=np.array([1.,-1.]);factors=[];transforms=[]
    for i in range(R):
        for j in range(C):
            z=T[:,i,j].copy();active=[i>0,i<R-1,j>0,j<C-1]
            # Apply physical bridge to lower/right legs only (outgoing), including full exp(J ss).
            for d,k in [(1,Vc[:,i,j] if active[1] else None),(3,Hc[:,i,j] if active[3] else None)]:
                if k is not None:
                    K=np.exp(k[:,None,None]*s[None,:,None]*s[None,None,:]);a=np.moveaxis(z,d+1,-1);a=np.einsum('b...i,bij->b...j',a,K);z=np.moveaxis(a,-1,d+1)
            shape=z.shape
            for d in reversed(range(4)):
                if not active[d]:z=z.sum(d+1)
            labels=[label(i,j,C,d) for d in range(4) if active[d]];factors.append((z,labels));transforms.append((i,j,active,shape))
    X=np.ones(B);ls=[];tape=[];scale=np.zeros(B)
    for Y,lt in factors:
        common=[a for a in ls if a in lt];aa=[a for a in ls if a not in common];bb=[a for a in lt if a not in common];ix=[0]+[ls.index(a)+1 for a in aa+common];iy=[0]+[lt.index(a)+1 for a in common+bb];A=X.transpose(ix).reshape(B,2**len(aa),2**len(common));D=Y.transpose(iy).reshape(B,2**len(common),2**len(bb));E=A@D;norm=np.max(E,axis=(1,2));assert np.all(norm>0);scale+=np.log(norm);tape.append((A,D,ix,iy,X.shape,Y.shape,norm));X=(E/norm[:,None,None]).reshape((B,)+(2,)*(len(aa)+len(bb)));ls=aa+bb
    F=scale+np.log(X);g=1/X;grads=[]
    for A,D,ix,iy,xshape,yshape,norm in reversed(tape):
        G=g.reshape(B,A.shape[1],D.shape[2])/norm[:,None,None];gx=G@D.transpose(0,2,1);gy=A.transpose(0,2,1)@G;g=gx.reshape(tuple(xshape[i] for i in ix)).transpose(np.argsort(ix));grads.append(gy.reshape(tuple(yshape[i] for i in iy)).transpose(np.argsort(iy)))
    P=np.empty_like(T)
    for g,(i,j,active,shape) in zip(reversed(grads),transforms):
        g=g.reshape((B,)+tuple(2 if x else 1 for x in active));g=np.broadcast_to(g,shape).copy()
        for d,k in [(3,Hc[:,i,j] if active[3] else None),(1,Vc[:,i,j] if active[1] else None)]:
            if k is not None:
                K=np.exp(k[:,None,None]*s[None,:,None]*s[None,None,:]);a=np.moveaxis(g,d+1,-1);a=np.einsum('b...j,bij->b...i',a,K);g=np.moveaxis(a,-1,d+1)
        P[:,i,j]=g*T[:,i,j]
    assert np.max(abs(P.sum(axis=(3,4,5,6))-1))<1e-9
    return F,P

def coarse(H,V,h,b,k,return_parts=False):
    n=len(h)//b;p=b//2;T,M,base=local_tensors(H,V,h,b);Hc=H[p::b,b-1::b];Vc=V[b-1::b,p::b];rows=interval_coeff(list(range(n+1)),k);g=defaultdict(list)
    for a,z,s in rows:
        for c,d,t in rows:g[z-a,d-c].append((a,z,c,d,s*t))
    P=np.zeros_like(T);F=base
    for shape,parts in g.items():
        ts=np.stack([T[a:z,c:d] for a,z,c,d,_ in parts]);us=np.stack([Hc[a:z,c:d-1] for a,z,c,d,_ in parts]);vs=np.stack([Vc[a:z-1,c:d] for a,z,c,d,_ in parts]);f,prob=coarse_batch(ts,us,vs)
        for i,(a,z,c,d,s) in enumerate(parts):F+=s*f[i];P[a:z,c:d]+=s*prob[i]
    m=np.sum(P[...,None,None]*M,axis=(2,3,4,5)).transpose(0,2,1,3).reshape(h.shape)
    return float(F),m

def controls():
    from functional import transfer
    H,V,h=model(8,4,321,1.2,.4);z,m=coarse(H,V,h,4,2);ex=transfer(H,V,h);assert abs(z-ex[0])<1e-10 and np.max(abs(m-ex[1]))<1e-10,(z,ex[0],np.max(abs(m-ex[1])))
    H,V,h=model(12,4,324,2.5,.4);h1=h.copy();h2=h.copy();h1[5,7]+=1e-5;h2[5,7]-=1e-5;z,m=coarse(H,V,h,4,2);assert abs((coarse(H,V,h1,4,2)[0]-coarse(H,V,h2,4,2)[0])/2e-5-m[5,7])<1e-7

if __name__=='__main__':
    controls();print('coarse controls passed',flush=True)
