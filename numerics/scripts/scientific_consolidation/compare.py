"""Offline registration, isolated cold workers, prediction seal and independent reference join."""
import argparse
import hashlib
import json
import os
import resource
import secrets
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = Path(os.environ.get("ACADI_CONSOLIDATION_OUT", ROOT / "results/scientific_consolidation"))
THREADS = {s: "1" for s in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(name):
    return json.loads((OUT / (name + ".json")).read_text())

def write(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (name + ".json")).open("x") as f:
        json.dump(obj, f, indent=1, allow_nan=False)
        f.write("\n")

def register():
    sources = [HERE / "policy.py", Path(__file__).resolve()]
    seeds = sorted(secrets.SystemRandom().sample(range(10**8, 2**30), 4))
    write("registration", dict(base="6bff4c78", sources={str(p.relative_to(ROOT)): digest(p) for p in sources},
          parents=[[w, s, g, 1.1] for (w,g), s in zip([(16,"regular"),(16,"irregular"),(20,"regular"),(20,"irregular")],seeds)],
          scales=[.001,1.75], methods=["simple","MPS8-full","MPS8-4","MPS8-6","MPS8-8","variable","portfolio"],
          threshold="absolute MI error <= 0.001 nat on each setting", rule="physical r^2/2 upper <= 0.002; otherwise full MPS8 entropy at <=16 bridges, variable MPS8 windows at 17 through 20",
          memory="whole isolated child maximum RSS in MiB including Python, generation, arrays and inference; no baseline subtraction",
          timing="cold wall includes interpreter startup/fixture; kernel CPU from physical arrays to MI. One timing per method/case. Paired seam settings, four disorder parents."))

def config():
    cfg = read("registration")
    for name, expected in cfg["sources"].items():
        if digest(ROOT/name) != expected: raise ValueError("changed frozen source")
    return cfg

def worker(key, method):
    from policy import compare, core
    inp = core.fixture(*key)
    t = time.process_time()
    try:
        val, route = compare(inp, method)
        row = dict(I=val, route=route)
    except (ValueError, ArithmeticError) as e:
        row = dict(I=None, refusal=str(e))
    row["kernel_cpu_s"] = time.process_time()-t
    row["cold_cpu_s"] = time.process_time()
    row["peak_MiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=="darwin" else 1024)
    print(json.dumps(row, allow_nan=False))

def predict():
    cfg=config()
    rows=[]
    for par in cfg["parents"]:
        for mult in cfg["scales"]:
            key=[*par,mult]
            methods={}
            for method in cfg["methods"]:
                t=time.monotonic()
                cmd=[sys.executable,str(Path(__file__).resolve()),"worker",json.dumps(key),method]
                sub=subprocess.run(cmd,env={**os.environ,**THREADS},capture_output=True,text=True,check=True)
                methods[method]=dict(**json.loads(sub.stdout),cold_wall_s=time.monotonic()-t)
            rows.append(dict(key=key,methods=methods))
            print(key,flush=True)
    write("predictions",rows)
    write("prediction-seal",{n:digest(OUT/(n+".json")) for n in ["registration","predictions"]})

def score():
    cfg=config()
    for name, expected in read("prediction-seal").items():
        if digest(OUT/(name+".json"))!=expected:raise ValueError("invalid prediction seal")
    from policy import core
    rows=read("predictions"); result=[]; refs=[]
    for par in cfg["parents"]:
        inp=core.fixture(*par,1.)
        t=time.process_time()
        grid=core.Grid(*inp[:4]);a,b=core.exact_halves(grid)
        refs.append(dict(parent=par,half_cpu_s=time.process_time()-t))
        for scale in cfg["scales"]:
            t=time.process_time(); truth=core.Cut(a,b,scale*grid.J,0).solve()["I"]
            row=next(r for r in rows if r["key"]==[*par,scale])
            errors={k: (v["I"]-truth if v["I"] is not None else None) for k,v in row["methods"].items()}
            result.append(dict(key=row["key"],physical_I=truth,errors=errors,join_cpu_s=time.process_time()-t))
    write("scores",dict(seal=read("prediction-seal"),references=refs,cases=result))

if __name__=="__main__":
    if sys.argv[1]=="worker":worker(json.loads(sys.argv[2]),sys.argv[3])
    else:{"register":register,"predict":predict,"score":score}[sys.argv[1]]()
