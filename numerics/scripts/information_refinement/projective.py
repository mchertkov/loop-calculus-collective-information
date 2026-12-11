"""Positive physical transfer, Markov fit, and compatible-context ratio envelopes."""
from itertools import product
from common_refine import *

def update(grid,chain,col,first,last,reverse):
    new=[]
    for i,a in enumerate(chain):
        f=grid.nodes[i,col].transpose((3,2,0,1) if reverse else (2,3,0,1))
        if first:f=f.sum(0,keepdims=True)
        if not last:
            f=np.moveaxis(np.moveaxis(f,1,-1)@pair_gate(grid.hj[i,col-int(reverse)]),-1,1)
        if not i:f=f.sum(2,keepdims=True)
        f=f@pair_gate(grid.vj[i,col]) if i+1<grid.w else f.sum(3,keepdims=True)
        v=np.einsum('lir,iouv->luorv',a,f,optimize=True)
        b=v.reshape(a.shape[0]*f.shape[2],2,a.shape[2]*f.shape[3])
        new.append(b/b.max())
    return new

def ratio_envelope(chain,approx,block):
    """Sol's backward relaxation. The context transition is deterministic for the Markov fit."""
    hi=lo=np.ones((1,1))
    end=len(chain)
    while end:
        start=max(0,end-block)
        h=approx[start].shape[0]
        upper=np.full((chain[start].shape[0],h),-np.inf)
        lower=np.full_like(upper,np.inf)
        for symbols in product(range(2),repeat=end-start):
            ctx=np.arange(h);prob=np.ones(h);mat=np.eye(chain[start].shape[0])
            for i,symbol in enumerate(symbols,start):
                mat=mat@chain[i][:,symbol,:]
                q=approx[i][ctx,symbol,:]
                prob*=q.sum(1);ctx=(2*ctx+symbol)%q.shape[1]
            upper=np.maximum(upper,(mat@hi[:,ctx])/prob)
            lower=np.minimum(lower,(mat@lo[:,ctx])/prob)
        scale=upper.max();hi=upper/scale;lo=lower/scale;end=start
    return float(np.log(hi.item()/lo.item()))

def conditional_envelope(chain,approx,k):
    """Bound observed conditional ratios by extrema over latent states before the context."""
    from laws import window_table
    left,right=ends(chain)
    high=low=np.zeros(1)
    for i,core in enumerate(chain):
        j=max(0,i-k);t=window_table(chain,right,j,i)
        v=(t*left[j]).reshape(-1,2,t.shape[1])
        mass=v.sum(1,keepdims=True)
        p=np.divide(v,mass,out=np.zeros_like(v),where=mass>0)
        ctx=np.arange(len(v))%approx[i].shape[0]
        denom=approx[i].sum(2)[ctx]
        r=np.divide(p,denom[:,:,None])
        lb=np.min(np.where(mass>0,r,np.inf),axis=2)
        ub=np.max(np.where(mass>0,r,-np.inf),axis=2)
        if np.min(lb)<=0:return None
        lower=(low[:,None]+np.log(lb)).ravel();upper=(high[:,None]+np.log(ub)).ravel()
        n=min(2**k,len(lower))
        low=lower.reshape(-1,n).min(0);high=upper.reshape(-1,n).max(0)
    return float(high.max()-low.min())

def sweep(grid,m,diagnose=False,audit=False):
    halves=[];measure=[]
    for rev,order in [(False,list(range(grid.cut))),(True,list(range(grid.n-1,grid.cut-1,-1)))]:
        chain=[np.ones((1,1,1)) for i in range(grid.w)]
        for j,c in enumerate(order):
            new=update(grid,chain,c,j==0,j==len(order)-1,rev)
            chain=project(new,m)
            if diagnose:
                r=dict(side=int(rev),column=c)
                for label,fn in [('block1',lambda:ratio_envelope(new,chain,1)),('block3',lambda:ratio_envelope(new,chain,3)),
                                 ('conditional',lambda:conditional_envelope(new,chain,max(4,m)))]:
                    r[label],r[label+'_cpu']=timed(fn)
                if audit:
                    r['exact_step'],r['audit_cpu']=timed(lambda:float(np.ptp(np.log(expand(new)/expand(chain)))))
                    assert all(v is None or r['exact_step']<=v+1e-9 for v in [r['block1'],r['block3'],r['conditional']])
                measure.append(r)
        halves.append(chain)
    return halves,measure
