"""Charge command startup, descendants, unsuccessful attempts and verification within each allowance."""
import resource,fcntl,subprocess,sys,time,json,os
from pathlib import Path
root=Path(__file__).resolve().parents[2];out=root/'results/information_refinement'
stage=sys.argv[1];limit={'development':1200,'validation':600}[stage]
log=out/(stage+'-seconds.jsonl')
with log.open('a+') as f:
    fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
    used=sum(json.loads(l)['cpu'] for l in f)
    remaining=int(limit-used)-2
    if remaining<1:raise SystemExit('allocation exhausted')
    env=dict(os.environ)
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[k]='1'
    def cap():resource.setrlimit(resource.RLIMIT_CPU,(remaining,remaining+1))
    t=time.monotonic()
    a=subprocess.run([sys.executable,*sys.argv[2:]],cwd=root,env=env,preexec_fn=cap)
    s=resource.getrusage(resource.RUSAGE_CHILDREN)
    row=dict(command=sys.argv[2:],exit=a.returncode,cpu=s.ru_utime+s.ru_stime,wall=time.monotonic()-t)
    f.write(json.dumps(row)+'\n');f.flush()
    print(stage,round(used+row['cpu'],3),'of',limit,flush=True)
    sys.exit(a.returncode)
