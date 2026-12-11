"""The accepted physical contractions and scoped input/output helpers."""
import json
import os
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/'results/information_refinement'
sys.path.insert(0,str(ROOT/'scripts/boundary_entropy'))
from laws import np, Cut, normalized, project, join, obs, ends, expand, local_scores, sample_mi, cond_entropy
from study import fixture
from exteriors import Grid, gate as pair_gate, cluster_half
from wide_reference import exact_halves
from boundary import apply,gate
def dump(name,v):
    with (DIR/(name+'.json')).open('x') as f:
        json.dump(v,f,indent=1,default=lambda x:x.tolist(),allow_nan=False)
        f.write('\n')
def timed(fn,*args,**kwargs):
    start=time.process_time()
    v=fn(*args,**kwargs)
    return v,time.process_time()-start
