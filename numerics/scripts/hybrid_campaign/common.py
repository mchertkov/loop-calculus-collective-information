"""Standalone paths and write-once numerical records for the paper export."""
import sys
from pathlib import Path
import hashlib, json, resource, time
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/differentiable_hybrid'))
OUT = ROOT/'results/hybrid_campaign'
PUBLIC = ROOT/'results/differentiable_hybrid/supplied/functional/files'
def read(path):
    return json.loads(Path(path).read_bytes())
def write(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
def sha(value):
    return hashlib.sha256(value).hexdigest()
def cpu():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time()+r.ru_utime+r.ru_stime
