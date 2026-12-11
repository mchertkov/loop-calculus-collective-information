"""Rank individual connected half corrections using scored physical-label samples."""
from panel import PUBLIC,physical
from response import *
from adaptive_windows import draw

def row_log_ratio(old,new,i):
    small=old[i].sum(2);big=new[i].sum(2)
    return np.log(big/small[np.arange(len(big))%len(small)])

def mixed(old,new,selected):
    mats=[(b if i in selected else a).sum(2) for i,(a,b) in enumerate(zip(old,new))]
    need=[int(np.log2(len(m))) for m in mats]+[0]
    for i in range(len(mats)-1,-1,-1):need[i]=max(need[i],need[i+1]-1)
    cores=[]
    for i,p in enumerate(mats):
        left=2**need[i];right=2**need[i+1];hist=np.arange(left);c=np.zeros((left,2,right))
        for s in range(2):c[hist,s,(2*hist+s)%right]=p[hist%len(p),s]
        cores.append(c)
    return cores

def run(key):
    inp=fixture(*key);grid,tile=timed(Grid,*inp[:4]);mps,mcpu=timed(grid.mps,8)
    old,ocpu=timed(lambda:[project(s,2) for s in mps]);new,ncpu=timed(lambda:[project(s,3) for s in mps])
    start=time.process_time();chain=join(*old,grid.J)
    _,path,score=draw(chain,2048,38618);sc=score-score.mean()
    candidates=[]
    for side in [0,1]:
        h=np.zeros(len(score),dtype=int)
        for i,v in enumerate(path[side]):
            r=row_log_ratio(old[side],new[side],i)
            rr=r[h%len(r),v];h=2*h+v
            if i>=3:
                vals=(rr-rr.mean())*sc*(len(sc)/(len(sc)-1))
                candidates.append(dict(side=side,site=i,estimated=vals.mean(),se=vals.std(ddof=1)/np.sqrt(len(sc)),span=float(np.ptp(r))))
    diagnostic=time.process_time()-start
    rng=np.random.default_rng(38619);random=rng.permutation(len(candidates))
    sequences={'response':np.argsort([-abs(x['estimated']) for x in candidates]),'log_span':np.argsort([-x['span'] for x in candidates]),'random':random}
    base=[expand(s) for s in old];I,k=kernel(base,grid.J);out={}
    for rule,order in sequences.items():
        plans=[]
        for count in [2,4,8,len(order)]:
            flags=[(candidates[j]['side'],candidates[j]['site']) for j in order[:count]]
            start=time.process_time()
            f=[mixed(old[d],new[d],{i for dd,i in flags if dd==d}) for d in [0,1]]
            v=[expand(s) for s in f];value=mi(v,grid.J)
            cost=time.process_time()-start
            pred=sum(cov_response(base,v,k))
            plans.append(dict(count=count,chosen=flags,finite=value-I,I=value,exact_response=pred,
                             sampled_response=sum(candidates[j]['estimated'] for j in order[:count]),construction_and_exact_estimator_cpu=cost))
        out[rule]=plans
    return dict(key=key,base=I,tile_cpu=tile,source_cpu=mcpu,projection_cpu=ocpu+ncpu,
                diagnostic_cpu=diagnostic,candidates=candidates,rules=out)

if __name__=='__main__':
    idx=int(sys.argv[1]);v,c=timed(run,PUBLIC[idx]);dump(f'local-{idx}',dict(**v,total_cpu=c))
