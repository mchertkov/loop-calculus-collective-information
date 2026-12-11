"""Separate public-only candidate registration, prediction sealing, and physical reference join."""
import hashlib
import secrets
from common_refine import *
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(name):return json.loads((DIR/(name+'.json')).read_text())
def register():
    # Source is fixed before generating fresh parent seeds. Settings are paired within each parent.
    files=[ROOT/'scripts/information_refinement'/f for f in ['refine.py','adaptive_windows.py','response.py','common_refine.py','evaluate.py']]
    seeds={secrets.randbelow(2**30)+210000 for _ in range(4)}
    assert len(seeds)==4
    parents=[(w,s,shape,1.1) for (w,shape),s in zip([(16,'regular'),(16,'irregular'),(20,'regular'),(20,'irregular')],sorted(seeds))]
    dump('registration',dict(parent='8b26a86d',sources={str(p.relative_to(ROOT)):sha(p) for p in files},
         parents=parents,scales=[.001,1.75],tolerance=.001,
         methods=['variable8','portfolio','MPS8-4','MPS8-6','MPS8-8','MPS8-full'],
         endpoint='Casewise physical MI absolute error <= .001, complete CPU and failures. Four independent parents; two settings per parent.',
         conditions='Use every prediction, including refusals. Evaluate accepted physical exact cut after sealing all outputs. No claims of population generality.'))
def registration():
    cfg=read('registration')
    for file,h in cfg['sources'].items():assert sha(ROOT/file)==h,file
    return cfg
def predict():
    from refine import signed_window,portfolio,baseline
    cfg=registration();rows=[]
    for par in cfg['parents']:
        for t in cfg['scales']:
            key=[*par,t];inp,setup=timed(fixture,*key);methods={}
            for name in cfg['methods']:
                start=time.process_time()
                try:
                    v=signed_window(inp) if name=='variable8' else portfolio(inp) if name=='portfolio' else baseline(inp,name)
                except (ValueError,ArithmeticError) as e:v=dict(I=None,refusal=str(e))
                methods[name]=dict(**v,cpu=time.process_time()-start)
            rows.append(dict(key=key,fixture_cpu=setup,methods=methods))
    dump('predictions',rows)
    dump('prediction-seal',dict(registration=sha(DIR/'registration.json'),predictions=sha(DIR/'predictions.json')))
def score():
    cfg=registration();seal=read('prediction-seal')
    assert all(sha(DIR/(file+'.json'))==seal[file] for file in ['registration','predictions'])
    from wide_reference import exact_halves
    rows=read('predictions');references=[];results=[]
    for par in cfg['parents']:
        inp=fixture(*par,1.);grid,tile=timed(Grid,*inp[:4])
        uv,cpu=timed(exact_halves,grid)
        references.append(dict(parent=par,exact_halves_cpu=cpu,tile_cpu=tile))
        for t in cfg['scales']:
            key=[*par,t];row=next(r for r in rows if r['key']==key)
            truth,ct=timed(lambda:Cut(*uv,grid.J*t,0).solve()['I'])
            methods={k:dict(error=v['I']-truth if v['I'] is not None else None,passed=v['I'] is not None and abs(v['I']-truth)<=cfg['tolerance'],
                            cpu=v['cpu']) for k,v in row['methods'].items()}
            results.append(dict(key=key,truth=truth,join_cpu=ct,methods=methods))
    dump('scores',dict(seal=seal,parents=references,cases=results))
if __name__=='__main__':{'register':register,'predict':predict,'score':score}[sys.argv[1]]()
