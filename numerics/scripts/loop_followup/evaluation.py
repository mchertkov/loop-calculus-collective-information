"""Freeze implementations, draw fresh paired disorder, seal full predictions, then join independent references."""
from lab import OUT,ROOT,digest,dump
from batched import solve
from rectangle import solve as free
from base import generate,joint,baseline,np,assess,solve_sparse
from pathlib import Path
import secrets,sys,json,time,subprocess
D=OUT/"evaluation"
METHODS=["free3","batch3","free7","batch7","exact_joint","coarse_mps8"]
def read(name):return json.loads((D/name).read_text())
def draw(case):return generate("II",case["L"],case["seed"],.65,case["geometry"])
def source_seal():
    paths=["scripts/loop_followup/"+n for n in ("evaluation.py","batched.py","lab.py")]+["configs/loop_followup/design.json"]
    return {p:digest(ROOT/p) for p in paths}
def archive(folder,label,values):
    p=folder/(label+".npz")
    with p.open("xb") as f:np.savez_compressed(f,**{k:values[k] for k in ("F","m","qH","qV")})
    return digest(p)
def freeze():
    D.mkdir(parents=True,exist_ok=True)
    assert subprocess.check_output(["git","rev-parse","--short=8","HEAD"],text=True).strip()=="68a31fc5"
    dump(D/"nomination.json",dict(base="68a31fc5",methods=METHODS,sources=source_seal(),T3=[1e-8,1e-6,1e-6],development=digest(OUT/"batch-public.json")))
    seeds=sorted(secrets.SystemRandom().sample(range(10**7,10**9),3))
    cases=[dict(id=f"p{i}{g[0]}{L}",seed=seed,geometry=g,L=L) for i,seed in enumerate(seeds) for g in ("regular","irregular") for L in (32,64)]
    dump(D/"population.json",dict(nomination=digest(D/"nomination.json"),cases=cases))
def predict():
    f=read("nomination.json");pop=read("population.json")
    assert f["sources"]==source_seal() and pop["nomination"]==digest(D/"nomination.json")
    rows=[];folder=D/"predictions";folder.mkdir()
    for case in pop["cases"]:
        a=draw(case);H,V,h,g=a
        for name in METHODS:
            t=time.process_time()
            if name.startswith("free"):v=free(H,V,h,"full",{**g,"k":int(name[-1])})
            elif name.startswith("batch"):v=solve(a,int(name[-1]))
            elif name=="exact_joint":v=joint(*a)
            else:v=baseline(a,"coarse_mps",rank=8)
            secs=time.process_time()-t
            label=case["id"]+"-"+name
            for k,shape in [("F",()),("m",h.shape),("qH",H.shape),("qV",V.shape)]:
                assert np.shape(v[k])==shape and np.isfinite(v[k]).all()
            rows.append(dict(case=case["id"],method=name,kernel_s=secs,sha256=archive(folder,label,v)))
    assert len(rows)==len(pop["cases"])*len(METHODS)
    dump(D/"prediction-seal.json",dict(population=digest(D/"population.json"),nomination=digest(D/"nomination.json"),rows=rows))
def score():
    s=read("prediction-seal.json");pop=read("population.json")
    assert s["population"]==digest(D/"population.json") and s["nomination"]==digest(D/"nomination.json")
    for r in s["rows"]:
        assert digest(D/"predictions"/(r['case']+'-'+r['method']+'.npz'))==r["sha256"]
    folder=D/"references";folder.mkdir();rows=[];refs=[]
    for case in pop["cases"]:
        a=draw(case);g=a[3];t=time.process_time()
        ref=solve_sparse(a,g['row_cuts'],g['col_cuts'])[0]
        refs.append(dict(case=case["id"],cpu_s=time.process_time()-t,sha256=archive(folder,case['id'],ref)))
        for r in s["rows"]:
            if r['case']!=case['id']:continue
            with np.load(D/"predictions"/(r['case']+'-'+r['method']+'.npz')) as vals:m=assess(vals,ref)
            rows.append(dict(**r,**{k:case[k] for k in ("L","geometry","seed")},F_site=m['F_per_site'],m=m['m']['mean'],q=m['q']['mean'],worst_q=m['q']['maximum'],T3=bool(m['F_per_site']<=1e-8 and m['m']['mean']<=1e-6 and m['q']['mean']<=1e-6)))
    dump(D/"scores.json",dict(predictions=digest(D/"prediction-seal.json"),references=refs,rows=rows))
if __name__=="__main__":dict(freeze=freeze,predict=predict,score=score)[sys.argv[1]]()
