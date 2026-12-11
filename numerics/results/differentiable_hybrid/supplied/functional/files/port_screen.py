"""Compare all field derivatives for port CCE and whole-row MPS, both orientations.
Public designed block-structured models only. Same NumPy process and one BLAS thread.
"""
import time,json,sys
from pathlib import Path
import numpy as np
from ports import coarse,model,controls
from screen import prefixes

def mag_cut(A,B,J):
    W=len(A);s=np.array([1.,-1.]);w=np.exp(J[:,None,None]*np.outer(s,s));
    # Contract two boundary MPS with a local 2x2 vertical Boltzmann factor.
    # Precontract B with W(s,t), then reuse the two spin sectors for marginals.
    C=[np.einsum('st,atb->asb',w[j],B[j]) for j in range(W)]
    def adv(l,j):return np.einsum('asi,ab,bsj->ij',A[j],l,C[j],optimize=False) if False else A[j][:,0].T@l@C[j][:,0]+A[j][:,1].T@l@C[j][:,1]
    l=[np.ones((1,1))];r=[None]*(W+1);r[-1]=np.ones((1,1))
    for j in range(W):l.append(adv(l[-1],j))
    for j in range(W-1,-1,-1):r[j]=A[j][:,0]@r[j+1]@C[j][:,0].T+A[j][:,1]@r[j+1]@C[j][:,1].T
    z=l[-1][0,0];
    if not np.isfinite(z) or z<=0:raise ArithmeticError('nonpositive cut')
    a=np.empty(W);b=np.empty(W)
    for j in range(W):
        x=A[j][:,0].T@l[j];y=A[j][:,1].T@l[j];rr=r[j+1];a[j]=np.sum((x@C[j][:,0]-y@C[j][:,1])*rr)/z
        b[j]=np.sum((x@(w[j,0,0]*B[j][:,0]-w[j,0,1]*B[j][:,1])+y@(w[j,1,0]*B[j][:,0]-w[j,1,1]*B[j][:,1]))*rr)/z
    return a,b

def mps_mag(H,V,h,rank,axis=0):
    if axis:
        F,m=mps_mag(V.T,H.T,h.T,rank,0);return F,m.T
    L,W=h.shape;f=prefixes(H,V,h,rank,True);b=prefixes(H[::-1],V[::-1],h[::-1],rank,True)[::-1];m=np.zeros_like(h);prev=None
    for i in range(L-1):
        a,bb=mag_cut(f[i][0],b[i+1][0],V[i]);m[i]=a if prev is None else .5*(a+prev);prev=bb
    m[-1]=bb;z=np.ones(1)
    for a in f[-1][0]:z=z@a.sum(axis=1)
    if z[0]<=0:raise ArithmeticError('nonpositive MPS mass')
    return float(np.log(z[0])+f[-1][1]),m

def measure(fn,ref,rep=1):
    times=[];out=None
    for _ in range(rep):
        t=time.process_time()
        try:
            F,m=fn();e=abs(m-ref[1]);out=dict(Ferr=abs(F-ref[0])/m.size,mae=float(e.mean()),max=float(e.max()),unphysical=int((abs(m)>1+1e-8).sum()));times.append(time.process_time()-t)
        except (ArithmeticError,np.linalg.LinAlgError,AssertionError) as err:return dict(failure=str(err),cpu=time.process_time()-t)
    return dict(cpu=float(np.median(times)),times=times,**out)

if __name__=='__main__':
    controls();H,V,h=model(8,4,321,1.2,.4);ex=coarse(H,V,h,4,2);a=mps_mag(H,V,h,16);assert abs(a[0]-ex[0])<1e-8 and np.max(abs(a[1]-ex[1]))<1e-7
    rows=[]
    for L in (16,32,48):
        for seed in (120401,120402,120403):
            for bridge in (.15,.35,.65,1.):
                b=4;H,V,h=model(L,b,seed,2.5,bridge);t=time.process_time();ex=coarse(H,V,h,b,L//b);rt=time.process_time()-t;row=dict(L=L,b=b,seed=seed,beta=2.5,bridge=bridge,exact_coarse_cpu=rt,methods={})
                for k in (1,2,3,4):row['methods'][f'cce{k}']=measure(lambda:coarse(H,V,h,b,k),ex,2)
                for rank in (2,4,8,16,32):
                    for axis in (0,1):row['methods'][f'mps{rank}a{axis}']=measure(lambda:mps_mag(H,V,h,rank,axis),ex,2)
                rows.append(row);Path(__file__).with_name('port_screen.json').write_text(json.dumps(rows,indent=2));print(L,seed,bridge,[(k,round(v.get('mae',99),8),round(v['cpu']*1000)) for k,v in row['methods'].items() if k in ('cce2','cce3','cce4','mps2a0','mps4a0','mps8a0','mps16a0','mps32a0')], 'exact',round(rt*1000),flush=True)
