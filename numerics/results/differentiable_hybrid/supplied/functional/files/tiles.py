"""Batched finite-lattice / block-coordinate connected resummation, with exact gradients.
Full rectangular grid, no hidden data. Block size is given or chosen from coupling structure.
"""
import numpy as np
from collections import defaultdict
from functional import states,transfer

def batchgate(v,j,k,marked=False):
    a=v.reshape(len(v),-1,2,1<<j);x=a[:,:,0].copy();y=a[:,:,1].copy();p=np.exp(k-np.abs(k))[:,None,None];q=np.exp(-k-np.abs(k))[:,None,None];q=-q if marked else q
    a[:,:,0]=p*x+q*y;a[:,:,1]=q*x+p*y;return v

def batch_transfer(H,V,h):
    B,R,C=h.shape;s,ss=states(R);e=np.matmul(s,h)+np.matmul(ss,V);sh=e.max(axis=1);w=np.exp(e-sh[:,None,:]);z=w[:,:,0].sum(axis=1);f=[w[:,:,0]/z[:,None]];F=sh.sum(axis=1)+np.log(z)+np.abs(H).sum(axis=(1,2));b=[None]*C;b[-1]=np.ones_like(f[0]);
    for c in range(C-1):
        x=f[-1].copy()
        for j in range(R):batchgate(x,j,H[:,j,c])
        x*=w[:,:,c+1];z=x.sum(axis=1);f.append(x/z[:,None]);F+=np.log(z)
    for c in range(C-2,-1,-1):
        x=b[c+1]*w[:,:,c+1]
        for j in range(R):batchgate(x,j,H[:,j,c])
        b[c]=x/x.max(axis=1)[:,None]
    m=np.empty_like(h);u=np.empty_like(H);v=np.empty_like(V)
    for c in range(C):
        p=f[c]*b[c];p/=p.sum(axis=1)[:,None];m[:,:,c]=p@s;v[:,:,c]=p@ss
        if c<C-1:
            p=[f[c].copy()]
            for j in range(R):p.append(batchgate(p[-1].copy(),j,H[:,j,c]))
            x=b[c+1]*w[:,:,c+1];z=(p[-1]*x).sum(axis=1)
            for j in range(R-1,-1,-1):
                u[:,j,c]=(batchgate(p[j].copy(),j,H[:,j,c],True)*x).sum(axis=1)/z;batchgate(x,j,H[:,j,c])
    return F,m,u,v

def interval_coeff(bounds,k):
    n=len(bounds)-1;k=min(k,n)
    return [(bounds[i],bounds[i+k],1) for i in range(n-k+1)]+([(bounds[i],bounds[i+k-1],-1) for i in range(1,n-k+1)] if k>1 else [])

def rectangle(H,V,h,block=4,k=2,ky=None):
    R,C=h.shape;ky=k if ky is None else ky;rr=interval_coeff(list(range(0,R,block))+[R],k);cc=interval_coeff(list(range(0,C,block))+[C],ky);g=defaultdict(list)
    for a,b,sgn in rr:
        for c,d,sgn2 in cc:g[b-a,d-c].append((a,b,c,d,sgn*sgn2))
    F=0.;m=np.zeros_like(h);u=np.zeros_like(H);v=np.zeros_like(V)
    for (r,c),parts in g.items():
        # orient each exact cluster with shorter dimension as transfer width
        hs=np.stack([h[a:b,c:d] for a,b,c,d,_ in parts]);us=np.stack([H[a:b,c:d-1] for a,b,c,d,_ in parts]);vs=np.stack([V[a:b-1,c:d] for a,b,c,d,_ in parts]);
        if r<=c:z,mm,uu,vv=batch_transfer(us,vs,hs)
        else:
            z,mm,vv,uu=batch_transfer(vs.transpose(0,2,1),us.transpose(0,2,1),hs.transpose(0,2,1));mm=mm.transpose(0,2,1);uu=uu.transpose(0,2,1);vv=vv.transpose(0,2,1)
        for i,(a,b,c,d,s) in enumerate(parts):F+=s*z[i];m[a:b,c:d]+=s*mm[i];u[a:b,c:d-1]+=s*uu[i];v[a:b-1,c:d]+=s*vv[i]
    return float(F),m,u,v

def controls():
    rng=np.random.default_rng(9);h=rng.normal(size=(3,4));u=rng.normal(size=(3,3));v=rng.normal(size=(2,4));a=transfer(u,v,h);b=batch_transfer(u[None],v[None],h[None]);assert max(np.max(abs(x-y[0])) for x,y in zip(a,b))<1e-11
    assert max(np.max(abs(x-y)) for x,y in zip(a,rectangle(u,v,h,2,2)))<1e-11
    # differentiate a genuinely truncated rectangle functional
    h1=h.copy();h2=h.copy();h1[1,1]+=1e-5;h2[1,1]-=1e-5
    assert abs((rectangle(u,v,h1,2,1)[0]-rectangle(u,v,h2,2,1)[0])/2e-5-rectangle(u,v,h,2,1)[1][1,1])<1e-8

if __name__=='__main__':
    controls()
    import json,time
    from pathlib import Path
    from screen import compare,make,mps_obs
    rows=[]
    for block in (2,3,4):
        L=18 if block==3 else 16
        for seed in (120201,120202,120203):
            for weak in (.05,.1,.2,.3,.5):
                H,V,h=make(L,seed,2.5,1.,'tiles',weak,block);t=time.process_time();ex=transfer(H,V,h);row=dict(L=L,seed=seed,block=block,weak=weak,refcpu=time.process_time()-t,methods={})
                for k,ky in [(1,1),(2,1),(1,2),(2,2),(3,2),(2,3),(3,3)]:
                    row['methods'][f'rect{k}{ky}']=compare(lambda:rectangle(H,V,h,block,k,ky),ex)
                for r in (2,4,8,16):
                    for axis in (0,1):row['methods'][f'mps{r}a{axis}']=compare(lambda:mps_obs(H,V,h,r,axis),ex)
                rows.append(row);Path(__file__).with_name('tiles.json').write_text(json.dumps(rows,indent=2));print(block,L,seed,weak,[(k,round(v.get('mag',99),7),round(v['cpu']*1000)) for k,v in row['methods'].items() if k in ('rect22','rect32','rect33','mps2a0','mps4a0','mps8a0','mps16a0')],flush=True)
