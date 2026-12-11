"""Final orientation and source-derivative checks on the three open L=64 parents."""
import numpy as np,time,json
from pathlib import Path
from ports import model,coarse
from coarse_mps import coarse_mps
from port_screen import measure
from response_check import detected
if __name__=='__main__':
    rows=[]
    for seed in (120501,120502,120503):
        H,V,h=model(64,4,seed,2.5,.65);ex=coarse(H,V,h,4,16);r={'seed':seed,'methods':{}}
        for k in (6,7):r['methods'][f'cce{k}_detected']=measure(lambda:detected(H,V,h,k),ex,3)
        for k in (1,2,3,4):
            for axis in (0,1):
                def fn():
                    if axis:
                        z,m=coarse_mps(V.T,H.T,h.T,4,k);return z,m.T
                    return coarse_mps(H,V,h,4,k)
                r['methods'][f'cmps{k}a{axis}']=measure(fn,ex,3)
        v=np.random.default_rng(seed+19).choice([-1.,1.],h.shape);eps=1e-5;z,m=detected(H,V,h,6);fd=(detected(H,V,h+eps*v,6)[0]-detected(H,V,h-eps*v,6)[0])/(2*eps);g=float((m*v).sum());r['gradient_check']={'fd':fd,'dot':g,'abs_diff':abs(fd-g)};assert abs(fd-g)<1e-4
        rows.append(r);Path(__file__).with_name('final_check.json').write_text(json.dumps(rows,indent=2));print(seed,r['gradient_check'],[(k,round(v['mae'],9),round(v['cpu']*1000)) for k,v in r['methods'].items()],flush=True)
