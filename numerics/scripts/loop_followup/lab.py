"""Single-core public/evaluation process runner and write-once receipts."""
from pathlib import Path
import os, sys, json, time, subprocess, resource, hashlib, fcntl
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results/loop_followup"
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
sys.path.insert(0,str(ROOT/"scripts/comparative_loops"))
def dump(path,data):
    with Path(path).open("x") as f:json.dump(data,f,indent=2,allow_nan=False,default=lambda v:v.item())
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main(stage,name,command):
    d=OUT/"meters"/stage
    d.mkdir(parents=True,exist_ok=True)
    with (d/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        target=d/(name+".json")
        if target.exists():raise ValueError("use a fresh job ID")
        remaining={"development":1800-120,"evaluation":900-60}[stage]-sum(json.loads(p.read_text())["cpu_s"] for p in d.glob("*.json"))
        cap=min(int(remaining)-1,300 if stage=="development" else 600)
        if cap<=0:raise RuntimeError("resource ceiling")
        cmd=[sys.executable,*command]
        start=time.monotonic()
        p=subprocess.Popen(cmd,preexec_fn=lambda:resource.setrlimit(resource.RLIMIT_CPU,(cap,cap+1)))
        _,status,m= os.wait4(p.pid,0);p.returncode=os.waitstatus_to_exitcode(status)
        dump(target,dict(command=command,cpu_s=m.ru_utime+m.ru_stime,wall_s=time.monotonic()-start,status=p.returncode,limit_s=cap))
        raise SystemExit(p.returncode)
if __name__=="__main__":main(sys.argv[1],sys.argv[2],sys.argv[3:])
