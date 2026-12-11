"""Public matched experiments; the physical reference enters only the final comparisons."""
from response import *
from adaptive_windows import Windows,fixed_scores
from projective import sweep
PUBLIC=[(16,13073,'regular',1.1,1.75),(16,13073,'irregular',1.1,1.75),
        (16,13073,'regular',1.1,.4),(16,13073,'irregular',1.1,.4),(16,13001,'irregular',.65,1),
        (20,13073,'regular',1.1,1.75),(20,13073,'irregular',1.1,1.75)]

def fit(chain,m):return [project(c,m) for c in chain]
def representations(grid):
    start=time.process_time();sets={};cost={}
    sets['r8'],cost['r8']=timed(grid.mps,8)
    for m in (1,2,3):sets[f'm{m}'],cost[f'm{m}']=timed(fit,sets['r8'],m)
    r4,c=timed(grid.mps,4)
    try:sets['r4m2'],cc=timed(fit,r4,2);cost['r4m2']=c+cc
    except ValueError:cost['r4m2_refused']=time.process_time()-start
    sets['block2'],cost['block2']=timed(lambda:[cluster_half(grid,rev,2,2)[0] for rev in [False,True]])
    sets['pos2'],cost['pos2']=timed(lambda:sweep(grid,2)[0])
    return sets,cost

def physical(key,grid):
    if key[0]<=16:return sparse_physical(key)
    return exact_halves(grid)
def sparse_physical(key):
    from boundary import sparse_cut
    c=sparse_cut(*fixture(*key))
    return [c.U,c.V]
def public_response(key):
    inp=fixture(*key);grid,tile=timed(Grid,*inp[:4]);sets,cost=representations(grid)
    halves={};expand_cost={}
    for label,s in sets.items():halves[label],expand_cost[label]=timed(lambda:list(map(expand,s)))
    audit={};finite_cost={}
    for label,v in halves.items():audit[label],finite_cost[label]=timed(mi,v,grid.J)
    records=[]
    for source,targets in [('m1',['m2','m3','pos2','block2']),('m2',['m3','r8','pos2','block2']),('r4m2',['m2'])]:
        if source not in sets:continue
        (orig,k),ker_cpu=timed(kernel,halves[source],grid.J)
        seq,jcpu=timed(join,*sets[source],grid.J)
        mc,mc_cpu=timed(sample_probe,seq,sets[source],{name:sets[name] for name in targets})
        vals={}
        for name in targets:
            pred,c=timed(cov_response,halves[source],halves[name],k)
            vals[name]=dict(direct=pred,pred=sum(pred),finite=audit[name]-orig,pred_cpu=c,mc=mc[name])
        records.append(dict(base=source,I=orig,kernel_cpu=ker_cpu,join_cpu=jcpu,mc_cpu=mc_cpu,comparisons=vals))
    exact,rcpu=timed(physical,key,grid);truth,zcpu=timed(mi,exact,grid.J)
    sv,scpu=timed(lambda:np.linalg.svd(halves['r8'][0].reshape(1<<(key[0]//2),-1),compute_uv=False))
    tails=[np.linalg.norm(sv[r:])/np.linalg.norm(sv) for r in [1,2,4,8]]
    return dict(key=key,tile_cpu=tile,build_cpu=cost,expand_cpu=expand_cost,finite_cpu=finite_cost,
                audited_I=audit,response=records,truth=truth,reference_cpu=rcpu+zcpu,spectrum=tails,spectrum_cpu=scpu)

def public_windows(key):
    inp=fixture(*key);grid,tile=timed(Grid,*inp[:4]);halves,mcpu=timed(grid.mps,8)
    rows=[]
    for name,pos in [('Markov3',True),('MPS8',False)]:
        s,pcpu=timed(fit,halves,3) if pos else (halves,0.)
        chain,jcpu=timed(join,*s,grid.J)
        dense,dcpu=timed(lambda:mi(list(map(expand,s)),grid.J))
        methods={};cv={}
        for k in [4,6,8]:
            (r,sc),c=timed(fixed_scores,chain,k,pos)
            methods[str(k)]=dict(**r,cpu=c)
            if k in [4,6]:cv[str(k)]=sc
        def adaptive():
            a=Windows(chain,pos);moves=a.adaptive(.001,8);return dict(moves=moves,**a.result()),a.scores()
        (v,cv['variable']),c=timed(adaptive);methods['variable']=dict(**v,cpu=c)
        # Identical seeds per separately timed estimator, charging the full sampler each time.
        for lab,control in [('full',[]),('4',[cv['4']]),('6',[cv['6']]),('variable',[cv['variable']])]:
            draws=[]
            for seed in [7704,7705,7706]:
                (z,_,_),sc=timed(draw,chain,512,seed,control)
                draws.append(dict(seed=seed,cpu=sc,**z))
            methods.setdefault(lab,{})['draws']=draws
        rows.append(dict(name=name,build_cpu=tile+mcpu+pcpu+jcpu,dense_I=dense,dense_after_build_cpu=dcpu,methods=methods))
    return dict(key=key,rows=rows)
def resids(key):
    inp=fixture(*key);grid,tile=timed(Grid,*inp[:4]);exact,ec=timed(physical,key,grid)
    truth,ic=timed(mi,exact,grid.J)
    rows=[]
    for m in [1,2,3]:
        (f,steps),total=timed(sweep,grid,m,True,True)
        def audit():
            a=list(map(expand,f));delta=sum(np.ptp(np.log(v/u)) for v,u in zip(exact,a))
            return delta,mi(a,grid.J)
        (delta,qmi),ac=timed(audit)
        upper=sum(min(s[n] for n in ['block1','block3','conditional'] if s[n] is not None) for s in steps)
        observed=sum(s['exact_step'] for s in steps)
        assert delta<observed+1e-9 and observed<upper+1e-9
        B=lambda d:4*abs(grid.J).sum()*np.tanh(d/4)+d*d/8
        assert abs(truth-qmi)<=B(delta)+1e-10
        rows.append(dict(memory=m,steps=steps,actual_delta=delta,accumulated_exact_steps=observed,certified_delta_real_arithmetic=upper,
                         MI_bound=B(upper),oracle_MI_bound=B(delta),I=qmi,total_sweep_cpu=total,final_audit_cpu=ac))
    return dict(key=key,truth=truth,reference_cpu=ec+ic,tile_cpu=tile,rows=rows)

if __name__=='__main__':
    mode=sys.argv[1];idx=int(sys.argv[2]);key=PUBLIC[idx]
    fn={'susceptibility':public_response,'windows':public_windows,'bounds':resids}[mode]
    result,c=timed(fn,key);dump(f'dev-{mode}-{idx}',dict(**result,total_cpu=c))
