"""Original-weight enumeration and independent full-path controls for the mathematical claims."""
from response import *
from projective import ratio_envelope,conditional_envelope
from adaptive_windows import Windows
from itertools import product
def table(half,j):
    s=1-2*((np.arange(2**len(j))[:,None]>>np.arange(len(j)))&1)
    return normalized(half[0][:,None]*half[1]*np.exp((s*j)@s.T))
def info(p):
    score=np.log(p/(p.sum(1)[:,None]*p.sum(0)))
    return float((p*score).sum()),score
def run():
    rng=np.random.default_rng(3608);gaps=[];slack=[];endgap=0.
    for i in range(60):
        w=1+i%4;n=2**w
        u,v=normalized(np.exp(rng.normal(size=n))),normalized(np.exp(rng.normal(size=n)))
        j=rng.uniform(-1.2,1.2,w);ra,rb=rng.normal(size=(2,n));R=ra[:,None]+rb
        p=table([u,v],j);I,s=info(p)
        brute=((R-(p*R).sum())*s*p).sum()
        pa=p.sum(1);cond=((p/pa[:,None])*s).sum(1)
        one=(pa*(ra-pa@ra))@cond
        def shifted(t):return normalized(p*np.exp(t*R))
        fd=(info(shifted(1e-5))[0]-info(shifted(-1e-5))[0])/2e-5
        i0,k=kernel([u,v],j)
        gaps.append(max(abs(fd-brute),abs(ra@k[0]-one),abs(ra@k[0]+rb@k[1]-brute),abs(i0-I)))
        q=shifted(.3);delta=.3*(np.ptp(ra)+np.ptp(rb))
        tv=abs(p-q).sum()/2;kl=(q*np.log(q/p)).sum()
        slack.append([np.tanh(delta/4)-tv,delta**2/8-kl,4*abs(j).sum()*np.tanh(delta/4)+delta**2/8-abs(info(q)[0]-I)])
    assert max(gaps)<1e-8 and np.min(slack)>-1e-12
    # Sol's three-bit parity hidden transfer with a terminal likelihood. Independent enumeration.
    spins=np.array([1.,-1.]);M=np.stack([(1+np.outer(spins,spins)*s/2)/4 for s in spins],axis=1)
    F=[M[:1].copy(),M.copy(),(M@(1+spins/2))[:,:,None]]
    uniform=[np.full((1,2,1),.5) for _ in F]
    vals=expand(F);par=np.prod(1-2*((np.arange(8)[:,None]>>np.arange(3))&1),axis=1)
    endgap=np.max(abs(8*vals-(1+par/16)))
    be=[ratio_envelope(F,uniform,k) for k in (1,3)]
    np.testing.assert_allclose(be,np.log([5/3,17/15]),atol=1e-12)
    # Stronger positive parity law. All length-one/two marginals are uniform; both axes symmetric at baseline.
    base=[np.ones(8)/8]*2;cand=[normalized(np.exp(1.2*par)),base[1]];j=np.full(3,1.1)
    p0,k=kernel(base,j);actual=info(table(cand,j))[0]-p0;pred=sum(cov_response(base,cand,k))
    assert abs(pred)<1e-12 and abs(actual)>.01 and endgap<1e-12
    # Terra's copied Markov chain also checks a nonmonotone (growing then shrinking) history list.
    s=np.array([[.9,.1],[.1,.9]]);binary=[np.zeros((1 if i==0 else 2,4,1 if i==3 else 2)) for i in range(4)]
    for i,b in enumerate(binary):
        for h in range(len(b)):
            for z in [0,1]:b[h,3*z,0 if i==3 else z]=.5 if i==0 else s[h,z]
    chain=Windows(binary,True);orders=[[1,2,1,3],[1,1,2,1],[1,2,2,3]]
    for g,ks in zip(chain.groups,orders):
        for x,k in zip(g,ks):
            while x.k<k:x.grow()
    local=chain.scores();expct=0.;full=0.
    for seq in product(range(2),repeat=4):
        mass=.5*np.prod([s[a,b] for a,b in zip(seq,seq[1:])]);l=[]
        for q,sy,tabs in zip([2,2,4],[seq,seq,[3*x for x in seq]],local['tables']):
            code=0;ll=0.
            for z,t in zip(sy,tabs):
                code=code*q+z;ll+=np.log(t.ravel()[code%t.size])
            l.append(ll)
        expct+=mass*(l[2]-l[0]-l[1]);full-=mass*np.log(mass)
    iv=chain.result()['interval'];assert iv[0]-1e-12<=full<=iv[1]+1e-12 and abs(expct-local['I'])<1e-12
    # Luna's table has R=2a+b. Independent direct conditional expectation checks the one-sided identity.
    p=np.array([[.4,.1],[.2,.3]]);rr=np.array([[0,1],[2,3]]);I,s=info(p)
    lc=((rr-(p*rr).sum())*s*p).sum()
    lf=(info(normalized(p*np.exp(1e-5*rr)))[0]-info(normalized(p*np.exp(-1e-5*rr)))[0])/2e-5
    assert abs(lc-lf)<1e-8
    dump('small-controls',dict(random_networks=60,max_response_or_fd_gap=max(gaps),minimum_slacks=np.min(slack,axis=0),
            parity_mass_error=endgap,sol_log_envelopes=be,stationary_parity=dict(response=pred,finite_delta=actual),
            luna=dict(cov=lc,finite_difference=lf),nonuniform_score_gap=abs(expct-local['I']),nonuniform_interval=iv))
if __name__=='__main__':run()
