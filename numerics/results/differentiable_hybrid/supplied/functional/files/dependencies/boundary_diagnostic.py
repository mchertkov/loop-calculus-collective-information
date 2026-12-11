"""Public exact middle-row boundary and bulk magnetization diagnostics.
Truncates a single central unfolding of the exact forward message, not full MPS.
All forward/backward positive messages are independently L2 normalized.
"""
import json,math,time
from pathlib import Path
import numpy as np
from strip_window_control import states,logz
from mps_stress import model,mps,timed

def vertical(v,js):
    v=v.copy()
    for i,k in enumerate(js):
        a=v.reshape(-1,2,1<<i);x=a[:,0,:].copy();y=a[:,1,:].copy();p,q=np.exp(k),np.exp(-k);a[:,0,:]=p*x+q*y;a[:,1,:]=q*x+p*y
    return v

def prefix(H,V,h,n):
    W=h.shape[1];s,ss=states(W);v=np.ones(1<<W)
    for i in range(n):
        if i:v=vertical(v,V[i-1])
        e=s@h[i]+ss@H[i];v*=np.exp(e-e.max());v/=np.linalg.norm(v)
    return v

def boundary(H,V,h):
    L,W=h.shape;n=L//2
    a=prefix(H,V,h,n);b=prefix(H[::-1],V[::-1],h[::-1],L-n);b=vertical(b,V[n-1]);b/=np.linalg.norm(b)
    dot=float(a@b);assert dot>0
    u,s,v=np.linalg.svd(a.reshape(1<<(W//2),1<<(W-W//2)),full_matrices=False)
    out={'overlap_cosine':dot,'condition':1/dot,'singular_values':s.tolist(),'effective_rank_99.99pct_squared_norm':int(np.searchsorted(np.cumsum(s*s)/sum(s*s),.9999)+1)}
    for r in (4,8,16,32):
        approx=((u[:,:r]*s[:r])@v[:r]).ravel();num=float(approx@b);tail=np.linalg.norm(s[r:]);out[str(r)]={'relative_L2_tail':float(tail),'relative_scalar_error':abs(num/dot-1),'approx_dot':num,'bound':float(tail/dot)}
    return out

def magnetization(H,V,h,z,rank,whole):
    h1=h.copy();L,W=h.shape;h1[L//2,W//2]+=1.
    ex=(np.exp(logz(H,V,h1)-z)-np.cosh(1.))/np.sinh(1.)
    start=time.process_time()
    try:
        z0=mps(H,V,h,rank,whole);z1=mps(H,V,h1,rank,whole);a=float((np.exp(z1-z0)-np.cosh(1.))/np.sinh(1.))
        return {'exact':float(ex),'value':a,'error':abs(a-ex),'cpu':time.process_time()-start,'physical_range':bool(abs(a)<=1+1e-12)}
    except ArithmeticError as e:return {'exact':float(ex),'failure':str(e),'cpu':time.process_time()-start}

if __name__=='__main__':
    out=[];start=time.process_time()
    for seed in (110301,110302):
        for beta,p,kind,spread,field in ((.75,.25,'iid',.15,.25),(2.5,.5,'iid',.02,.10),(2.5,.75,'flux',.02,.1),(2.5,1.,'flux',.02,.1),(3.5,1.,'flux',.02,.1)):
            H,V,h=model(18,seed,beta,p,kind,field,spread);z=logz(H,V,h)
            row=dict(L=18,seed=seed,beta=beta,p=p,kind=kind,field=field,spread=spread,boundary=boundary(H,V,h),mag={})
            for r in (8,16):
                for n,whole in [('seq',False),('row',True)]:row['mag'][n+str(r)]=magnetization(H,V,h,z,r,whole)
            out.append(row)
            print(seed,beta,p,kind,'cond',f"{row['boundary']['condition']:.2e}", 'tail8',f"{row['boundary']['8']['relative_L2_tail']:.2e}", 'scalar8',f"{row['boundary']['8']['relative_scalar_error']:.2e}", 'mag',[(k,v.get('error',v.get('failure'))) for k,v in row['mag'].items()],flush=True)
    Path('boundary_diagnostic_results.json').write_text(json.dumps({'rows':out,'process_cpu':time.process_time()-start},indent=2));print('CPU',time.process_time()-start)
