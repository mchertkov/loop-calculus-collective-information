"""Public shared-environment magnetization and bond-moment control.
Run with PYTHONPATH pointing to extracted ACADI_v012_MPS_stress_controls.
Two independently compressed boundaries; not AD of refitted MPS log Z.
"""
import inspect, time, json
from pathlib import Path
import numpy as np
from mps_stress import mps,model
from strip_window_control import states,logz
from boundary_diagnostic import vertical
src=inspect.getsource(mps).replace('def mps(', 'def prefixes(').replace('    for row in range(L):','    saved=[]\n    for row in range(L):',1)
src=src.replace('cores[-1]/=norm;scale+=np.log(norm)','cores[-1]/=norm;scale+=np.log(norm)\n        saved.append((tuple(x.copy() for x in cores),float(scale)))')
src=src[:src.index('    z=np.ones(1)')]+ '    return saved\n'
exec(src)
def exact(H,V,h):
    L,W=h.shape;s,ss=states(W);s=s.astype(float);ss=ss.astype(float);e=s@h.T+ss@H.T;wt=np.exp(e-e.max(axis=0))
    f=[];b=[None]*L
    for i in range(L):
        x=wt[:,i].copy() if i==0 else vertical(f[-1],V[i-1])*wt[:,i];f.append(x/x.sum())
    for i in range(L-1,-1,-1):
        x=wt[:,i].copy() if i==L-1 else vertical(b[i+1],V[i])*wt[:,i];b[i]=x/x.sum()
    m=[];c=[]
    for i in range(L):
        w=f[i] if i==L-1 else f[i]*vertical(b[i+1],V[i]);w=w/w.sum();m.append(w@s);c.append(w@ss)
    return np.array(m),np.array(c)
def joined(A,B,J):
    W=len(A);s=np.array([1.,-1.]);w=np.exp(J[:,None,None]*np.outer(s,s));
    def adv(l,j,p=0,q=0):return sum(w[j,i,k]*s[i]**p*s[k]**q*(A[j][:,i,:].T@l@B[j][:,k,:]) for i in range(2) for k in range(2))
    def back(r,j):return sum(w[j,i,k]*(A[j][:,i,:]@r@B[j][:,k,:].T) for i in range(2) for k in range(2))
    l=[np.ones((1,1))];r=[None]*(W+1);r[-1]=np.ones((1,1))
    for j in range(W):l.append(adv(l[-1],j))
    for j in range(W-1,-1,-1):r[j]=back(r[j+1],j)
    z=float(l[-1][0,0]);
    if not np.isfinite(z) or z<=0:return None,z
    def val(x,j):return float(np.sum(x*r[j+1])/z)
    m=[np.array([val(adv(l[j],j,p,q),j) for j in range(W)]) for p,q in ((1,0),(0,1))]
    c=[np.array([val(adv(adv(l[j],j,p,q),j+1,p,q),j+1) for j in range(W-1)]) for p,q in ((1,0),(0,1))]
    return (*m,*c),z
def two_sweep(H,V,h,rank,whole):
    L,W=h.shape;f=prefixes(H,V,h,rank,whole);b=prefixes(H[::-1],V[::-1],h[::-1],rank,whole)[::-1];m=np.full((L,W),np.nan);c=np.full((L,W-1),np.nan);gaps=[];logs=[];prev=None;fail=0
    for i in range(L-1):
        v,z=joined(f[i][0],b[i+1][0],V[i]);
        if v is None:fail+=1;prev=None;continue
        a,bb,ca,cb=v;m[i]=a;c[i]=ca;logs.append(np.log(z)+f[i][1]+b[i+1][1])
        if prev is not None:gaps.extend(abs(a-prev))
        prev=bb
        if i==L-2:m[-1]=bb;c[-1]=cb
    return (m,c),dict(failed_cuts=fail,overlap_mismatch=float(max(gaps,default=0)),cut_logZ_range=float(max(logs)-min(logs)) if logs else None)
def stats(a,b):
    ok=np.isfinite(a);e=abs(a[ok]-b[ok]);return dict(count=int(a.size),valid=int(ok.sum()),unphysical=int((abs(a[ok])>1+1e-8).sum()),mae=float(e.mean()) if len(e) else None,max_error=float(e.max()) if len(e) else None)
def controls():
    H,V,h=model(3,123,.7,.25);ex=exact(H,V,h)
    for whole in (False,True):
        a,d=two_sweep(H,V,h,16,whole);assert max(np.max(abs(x-y)) for x,y in zip(a,ex))<1e-11
    s=states(9)[0].reshape(-1,3,3);ss=s[:,:,:-1]*s[:,:,1:];e=(s*h).sum((1,2))+(ss*H).sum((1,2))+(s[:,:-1,:]*s[:,1:,:]*V).sum((1,2));p=np.exp(e-e.max());p/=p.sum();assert np.max(abs(ex[0]-np.tensordot(p,s,axes=1)))<1e-12;assert np.max(abs(ex[1]-np.tensordot(p,ss,axes=1)))<1e-12
if __name__=='__main__':
    controls();rows=[]
    for seed in (110301,110302):
        for beta,kind,p,spread,field in ((.75,'iid',.25,.15,.25),(2.5,'flux',1.,.02,.1),(3.5,'flux',1.,.02,.1)):
            H,V,h=model(18,seed,beta,p,kind,field,spread);t=time.process_time();ex=exact(H,V,h);refcpu=time.process_time()-t;row=dict(seed=seed,beta=beta,kind=kind,refcpu=refcpu,methods={})
            for whole in (False,True):
                for rank in (8,16,32):
                    t=time.process_time();a,d=two_sweep(H,V,h,rank,whole);key=('row' if whole else 'seq')+str(rank);row['methods'][key]=dict(cpu=time.process_time()-t,**d,mag=stats(a[0],ex[0]),horizontal=stats(a[1],ex[1]),center=float(a[0][9,9]) if np.isfinite(a[0][9,9]) else None,exact_center=float(ex[0][9,9]))
            rows.append(row);Path(__file__).with_name('two_sweep_results.json').write_text(json.dumps(rows,indent=2,allow_nan=False));print(seed,beta,[(k,round(v['mag']['mae'],6) if v['mag']['mae'] is not None else None,v['failed_cuts']) for k,v in row['methods'].items()],flush=True)
