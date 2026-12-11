"""Separate three-tile-per-axis stationary mechanism comparison and independent readout."""
from lab import OUT,ROOT,dump,digest
from stationary import BoundaryLaw
from batched import solve
from dressed import PortBP,np
from base import generate,exact,assess
from evaluation import archive
import sys,json,secrets,time
folder=OUT/'stationary-evaluation'
def read(name):return json.loads((folder/name).read_text())
def seal_source():
    return {p:digest(ROOT/('scripts/loop_followup/'+p)) for p in ('stationary.py','stationary_check.py','batched.py','lab.py')}
def freeze():
    folder.mkdir()
    dump(folder/'nomination.json',dict(sources=seal_source(),dependency_base='68a31fc5',public=digest(OUT/'stationarity.json'),
         comparison='L12 sparse 3x3 tile laws, k=2; BP-adjoint vs fixed marks at stationary continuation; report both geometries. Reject residual>1e-8 or max field>6. No fallback.',
         endpoint='per-site scalar error and all field and bond MAEs'))
    dump(folder/'population.json',dict(nomination=digest(folder/'nomination.json'),seeds=sorted(secrets.SystemRandom().sample(range(10**8,10**9),3))))
def run(ref=False):
    pop=read('population.json')
    assert pop['nomination']==digest(folder/'nomination.json') and read('nomination.json')['sources']==seal_source()
    if ref:
        seal=read('prediction-seal.json')
        assert seal['population']==digest(folder/'population.json')
        for row in seal['rows']:
            if 'sha256' in row:assert row['sha256']==digest(folder/(row['label']+'.npz'))
    rows=[]
    for i,seed in enumerate(pop['seeds']):
        for geo in ('regular','irregular'):
            a=generate('II',12,seed,.65,geo);label=f'{i}-{geo}'
            if ref:
                t=time.process_time();truth=exact(a)
                rows.append(dict(case=label,method='reference',sha256=archive(folder,label+'-truth',truth),cpu_s=time.process_time()-t))
                for m in ('bp','stationary'):
                    p=folder/(label+'-'+m+'.npz')
                    if p.exists():
                        with np.load(p) as v:rows.append(dict(case=label,method=m,metrics=assess(v,truth)))
                continue
            for method in ('bp','stationary'):
                t=time.process_time();env=PortBP(a);out=dict(label=label+'-'+method)
                if method=='bp':v=solve(a,2,env=env)
                else:
                    law=BoundaryLaw(a,env);x=env.x;g=law.value(x)[1];v=None
                    for frac in (.25,.5,.75,1.):
                        x,rec=law.branch(x,(1-frac)*g)
                        if rec['residual']>1e-8 or rec['field_max']>6:break
                    else:v=solve(a,2,env=env,x=x,adapt=False)
                    out['last_solve']=rec
                out['cpu_s']=time.process_time()-t
                if v is not None:out['sha256']=archive(folder,out['label'],v)
                rows.append(out)
    if ref:dump(folder/'scores.json',dict(prediction_seal=digest(folder/'prediction-seal.json'),rows=rows))
    else:dump(folder/'prediction-seal.json',dict(population=digest(folder/'population.json'),rows=rows))
if __name__=='__main__':{'freeze':freeze,'predict':run,'score':lambda:run(True)}[sys.argv[1]]()
