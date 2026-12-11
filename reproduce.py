"""Offline entry points for the paper's distributed evidence and numerical controls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
NUM = ROOT / 'numerics'
THREADS = ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']

def verify():
    manifest=json.loads((ROOT/'MANIFEST.json').read_text())
    failures=[]
    for name,expected in manifest['sha256'].items():
        path=ROOT/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            failures.append(name)
    if failures:
        raise SystemExit('Changed or missing files\n'+'\n'.join(failures))
    print(json.dumps({'verified_files':len(manifest['sha256']),'failures':0}))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=['verify','figures','controls','replay'])
    parser.add_argument('--output',type=Path,help='New directory for execution logs and receipt')
    args=parser.parse_args()
    if args.task=='verify':
        verify()
        return
    output=args.output
    if output is None:
        output=Path(tempfile.mkdtemp(prefix='loop-paper-'+args.task+'-'))
    else:
        output=output.resolve()
        output.mkdir(parents=True,exist_ok=False)
    env={**os.environ,**{k:'1' for k in THREADS},
         'PYTHONPATH':str(NUM/'src'),'MPLCONFIGDIR':str(output/'matplotlib'),
         'ACADI_CONSOLIDATION_OUT':str(output/'joint')}
    scripts=NUM/'scripts'
    if args.task=='figures':
        jobs=[(name,[sys.executable,str(ROOT/(name+'.py'))])
              for name in ['make_figures','make_new_schematics','make_collective_figures']]
    elif args.task=='controls':
        jobs=[('joint',[sys.executable,str(scripts/'scientific_consolidation/controls.py')]),
              ('entropy',[sys.executable,str(scripts/'boundary_entropy/check.py')]),
              ('six-spin',[sys.executable,str(ROOT/'six_spin_control.py')])]
    else:
        jobs=[('frozen-replay',[sys.executable,str(scripts/'scientific_consolidation/replay.py')])]
    receipts=[]
    for name,command in jobs:
        before=resource.getrusage(resource.RUSAGE_CHILDREN)
        start=time.monotonic()
        with (output/(name+'.stdout')).open('w') as stdout, (output/(name+'.stderr')).open('w') as stderr:
            result=subprocess.run(command,cwd=NUM,env=env,stdout=stdout,stderr=stderr)
        after=resource.getrusage(resource.RUSAGE_CHILDREN)
        receipts.append(dict(job=name,returncode=result.returncode,wall_s=time.monotonic()-start,
                             child_cpu_s=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime))
        print(name, result.returncode, flush=True)
        if result.returncode:
            break
    receipt=dict(task=args.task,python=sys.version,platform=platform.platform(),
                 single_thread_environment={k:env[k] for k in THREADS},jobs=receipts)
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(output)
    if any(r['returncode'] for r in receipts):
        raise SystemExit(1)

if __name__=='__main__':
    main()
