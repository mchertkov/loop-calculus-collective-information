"""Selected Hessian-vector probe via centered finite differences of all-field gradients.
Not an analytic HVP implementation; MPS uses two-sided environment estimates.
"""
import numpy as np,time,json
from pathlib import Path
from ports import model,coarse
from coarse_mps import coarse_mps
from port_screen import mps_mag,measure
from functional import transfer

def detect(H,V):
    # public structure control, threshold is fixed for this family, not general graph discovery
    a=np.flatnonzero(np.max(abs(H),axis=0)<1.2)+1;b=np.flatnonzero(np.max(abs(V),axis=1)<1.2)+1
    if not np.array_equal(a,b) or len(a)==0:raise ValueError('no common rectangular seam grid')
    q=int(a[0]);L=len(H)
    if q<3 or L%q or not np.array_equal(a,np.arange(q,L,q)):raise ValueError('irregular tile grid')
    p=q//2;u=H[:,q-1::q].copy();v=V[q-1::q,:].copy();u[p::q]=0;v[:,p::q]=0
    if np.any(u!=0) or np.any(v!=0):raise ValueError('not a four-port pattern')
    return q

def detected(H,V,h,k):return coarse(H,V,h,detect(H,V),k)

def hvp(fn,h,v,d):
    x=fn(h+d*v)[1];y=fn(h-d*v)[1];return (x-y)/(2*d)

if __name__=='__main__':
    rows=[]
    # Independently check original physical model at width 16 (no precontracted representation).
    checks=[]
    for seed in (120501,120502,120503):
        H,V,h=model(16,4,seed,2.5,.65);z,m,*_=transfer(H,V,h);a,b=coarse(H,V,h,4,4);checks.append([abs(a-z),float(np.max(abs(b-m)))]);assert max(checks[-1])<1e-9
    print('original transfer checks',checks,flush=True)
    for seed in (120501,120502,120503):
        L=64;H,V,h=model(L,4,seed,2.5,.65);v=np.random.default_rng(seed+99).choice([-1.,1.],h.shape);d=1e-4
        exact=lambda hh:coarse(H,V,hh,4,L//4);t=time.process_time();ref=hvp(exact,h,v,d);ref2=hvp(exact,h,v,d/2);rt=time.process_time()-t;refcheck=float(np.max(abs(ref-ref2)));r=dict(seed=seed,L=L,bridge=.65,step=d,ref_cpu=rt,ref_step_max_difference=refcheck,methods={})
        for name,fn in [('cce6',lambda hh:detected(H,V,hh,6)),('cce7',lambda hh:detected(H,V,hh,7)),('cmps2',lambda hh:coarse_mps(H,V,hh,4,2)),('cmps3',lambda hh:coarse_mps(H,V,hh,4,3)),('cmps4',lambda hh:coarse_mps(H,V,hh,4,4)),('mps8a0',lambda hh:mps_mag(H,V,hh,8,0)),('mps8a1',lambda hh:mps_mag(H,V,hh,8,1))]:
            t=time.process_time();a=hvp(fn,h,v,d);cpu=time.process_time()-t;err=abs(a-ref2);r['methods'][name]=dict(cpu=cpu,mae=float(err.mean()),max=float(err.max()),directional_response=float(np.sum(a*v)/v.size),reference_directional=float(np.sum(ref2*v)/v.size))
        rows.append(r);Path(__file__).with_name('response.json').write_text(json.dumps(dict(independent_original_transfer=checks,rows=rows),indent=2));print(seed,'ref-step check',refcheck,[(k,round(v['mae'],8),round(v['cpu']*1000)) for k,v in r['methods'].items()],flush=True)
