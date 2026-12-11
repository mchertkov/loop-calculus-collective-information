import sys,time,json,inspect
from pathlib import Path
import numpy as np
from functional import transfer,windows,controls
sys.path.extend([str(Path(__file__).parent/'dependencies'),'/mnt/data/acadi_mps_stress','/mnt/data/acadi_marginal_controls'])
from mps_stress import model
from two_sweep import prefixes,joined
# Reuse accepted two-boundary contraction; add all vertical moments.
src=inspect.getsource(joined).replace('def joined(', 'def joined_all(').replace('return (*m,*c),z','v=np.array([val(adv(l[j],j,1,1),j) for j in range(W)])\n    return (*m,*c,v),z')
exec(src)
def mps_obs(H,V,h,rank,axis=0,whole=True):
    if axis:
        F,m,u,v=mps_obs(V.T,H.T,h.T,rank,0,whole);return F,m.T,v.T,u.T
    L,W=h.shape;f=prefixes(H,V,h,rank,whole);b=prefixes(H[::-1],V[::-1],h[::-1],rank,whole)[::-1];m=np.zeros_like(h);u=np.zeros_like(H);v=np.zeros_like(V);prev=None
    for i in range(L-1):
        val,z=joined_all(f[i][0],b[i+1][0],V[i])
        if val is None:raise ArithmeticError('nonpositive cut')
        a,bb,ca,cb,vv=val;m[i]=a if prev is None else .5*(a+prev[0]);u[i]=ca if prev is None else .5*(ca+prev[1]);v[i]=vv;prev=(bb,cb)
    m[-1]=bb;u[-1]=cb
    z=np.ones(1)
    for a in f[-1][0]:z=z@a.sum(axis=1)
    if z[0]<=0:raise ArithmeticError('nonpositive mass')
    return float(np.log(z[0])+f[-1][1]),m,u,v

def compare(fn,ref):
    t=time.process_time()
    try:
        F,m,u,v=fn();e=[np.abs(a-b) for a,b in zip((m,u,v),ref[1:])];N=m.size;return dict(cpu=time.process_time()-t,Ferr=abs(F-ref[0])/N,mag=float(e[0].mean()),magmax=float(e[0].max()),bond=float((e[1].sum()+e[2].sum())/(u.size+v.size)),bondmax=float(max(e[1].max(),e[2].max())),nonphysical=int(sum((abs(a)>1+1e-8).sum() for a in (m,u,v))))
    except (ArithmeticError,np.linalg.LinAlgError) as e:return dict(cpu=time.process_time()-t,fail=str(e))

def make(L,seed,beta,p,kind,weak=.08,block=4):
    H,V,h=model(L,seed,beta,p,'flux' if kind!='iid' else 'iid',.1,.02)
    if kind=='seams':V[block-1::block]*=weak
    if kind=='tiles':V[block-1::block]*=weak;H[:,block-1::block]*=weak
    if kind=='anisotropic':V*=weak
    return H,V,h

if __name__=='__main__':
    controls();H,V,h=make(4,1,1.5,1,'full');ex=transfer(H,V,h);assert max(np.max(abs(a-b)) for a,b in zip(mps_obs(H,V,h,16),ex))<1e-10
    rows=[]
    jobs=[(16,s,b,p,k,w) for s in (120101,120102) for b,p,k,w in [(2.5,1,'full',1),(3.5,1,'full',1),(2.5,.75,'full',1),(1.5,1,'full',1),(2.5,1,'seams',.1),(2.5,1,'seams',.3),(2.5,1,'tiles',.1),(2.5,1,'tiles',.3),(2.5,1,'anisotropic',.3)]]
    for L,seed,beta,p,kind,weak in jobs:
        H,V,h=make(L,seed,beta,p,kind,weak);t=time.process_time();ex=transfer(H,V,h);rec=dict(L=L,seed=seed,beta=beta,p=p,kind=kind,weak=weak,refcpu=time.process_time()-t,methods={})
        for w in (3,4,5,6,8,10):
            for step in (1,2):rec['methods'][f'win{w}s{step}']=compare(lambda:windows(H,V,h,w,0,step),ex)
        for r in (2,4,8,16,32):
            for axis in (0,1):rec['methods'][f'mps{r}a{axis}']=compare(lambda:mps_obs(H,V,h,r,axis),ex)
        rows.append(rec);Path(__file__).with_name('screen.json').write_text(json.dumps(rows,indent=2));print(seed,beta,p,kind,weak,[(k,round(v.get('mag',99),6),round(v['cpu']*1000)) for k,v in rec['methods'].items() if k in ('win4s2','win6s2','win8s2','win10s2','mps4a0','mps8a0','mps16a0','mps8a1')],flush=True)
