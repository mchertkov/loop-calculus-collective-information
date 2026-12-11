"""Fresh public confirmation of designed island family; not blinded."""
import time,json
from pathlib import Path
import numpy as np
from ports import coarse,model,controls
from coarse_mps import coarse_mps
from port_screen import mps_mag,measure
from functional import transfer
from tiles import rectangle

def dense_variant(L,b,seed,beta,bridge,weak):
    H,V,h=model(L,b,seed,beta,bridge);rng=np.random.default_rng(seed+82)
    u=H.copy();v=V.copy();u[H==0]=weak*rng.uniform(.85,1.15,int((H==0).sum()))*rng.choice([-1.,1.],int((H==0).sum()));v[V==0]=weak*rng.uniform(.85,1.15,int((V==0).sum()))*rng.choice([-1.,1.],int((V==0).sum()));return (H,V,h),(u,v,h)

def hybrid(H,V,h,H0,V0,b,k=4,q=2):
    z,m=coarse(H0,V0,h,b,k);z0,m0=coarse(H0,V0,h,b,q);z1,m1,*_=rectangle(H,V,h,b,q);return z+z1-z0,m+m1-m0

def run():
    controls();rows=[];dest=Path(__file__).parent/'confirm.json'
    for L,seed,bridge in [(L,s,J) for L in (32,48,64) for s in (120501,120502,120503) for J in (.35,.65)]:
        H,V,h=model(L,4,seed,2.5,bridge);t=time.process_time();ex=coarse(H,V,h,4,L//4);refcpu=time.process_time()-t;t=time.process_time();xt=coarse(V.T,H.T,h.T,4,L//4);transcpu=time.process_time()-t;errF=abs(ex[0]-xt[0]);errM=float(np.max(abs(ex[1]-xt[1].T)));assert errF<1e-8 and errM<1e-9
        row=dict(L=L,seed=seed,bridge=bridge,refcpu=refcpu,transpose_cpu=transcpu,ref_discrepancies=[errF,errM],methods={});fns={**{f'cce{k}':lambda k=k:coarse(H,V,h,4,k) for k in (2,3,4,5,6)},**{f'cmps{r}':lambda r=r:coarse_mps(H,V,h,4,r) for r in (1,2,4,8)},**{f'mps{r}a{a}':lambda r=r,a=a:mps_mag(H,V,h,r,a) for r in (2,4,8) for a in (0,1)}}
        for k,fn in fns.items():row['methods'][k]=measure(fn,ex,3 if k.startswith(('cce','cmps')) else 1)
        rows.append(row);dest.write_text(json.dumps(rows,indent=2));print(L,seed,bridge,[(k,round(v.get('mae',99),8),round(v['cpu']*1000)) for k,v in row['methods'].items() if k in ('cce4','cce5','cce6','cmps2','cmps4','cmps8','mps4a0','mps8a0')], 'exact',round(refcpu*1000),flush=True)

def dense():
    rows=[];dest=Path(__file__).parent/'dense.json'
    for seed in (120601,120602,120603):
        for weak in (.01,.03,.06):
            (H0,V0,h),(H,V,h)=dense_variant(16,4,seed,2.5,.65,weak);t=time.process_time();ex=transfer(H,V,h);row=dict(seed=seed,L=16,bridge=.65,weak=weak,refcpu=time.process_time()-t,methods={});ref=ex[:2]
            for k in (2,3,4):row['methods'][f'port{k}']=measure(lambda:coarse(H0,V0,h,4,k),ref,2)
            for q in (2,3):row['methods'][f'hybrid4_{q}']=measure(lambda:hybrid(H,V,h,H0,V0,4,4,q),ref,2);row['methods'][f'rect{q}']=measure(lambda:rectangle(H,V,h,4,q)[:2],ref,2)
            for r in (2,4,8,16):
                for a in (0,1):row['methods'][f'mps{r}a{a}']=measure(lambda:mps_mag(H,V,h,r,a),ref,2)
            rows.append(row);dest.write_text(json.dumps(rows,indent=2));print('dense',seed,weak,[(k,round(v.get('mae',99),8),round(v['cpu']*1000)) for k,v in row['methods'].items() if k in ('port4','hybrid4_2','hybrid4_3','rect2','rect3','mps4a0','mps8a0','mps8a1','mps16a0')],flush=True)
if __name__=='__main__':
    import sys
    (dense if 'dense' in sys.argv else run)()
