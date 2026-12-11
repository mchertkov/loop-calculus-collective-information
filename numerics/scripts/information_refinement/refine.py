"""Frozen deployable policies; the oracle and reference joins are outside this module."""
from fractions import Fraction
from common_refine import *
from response import sample_probe,mi
from adaptive_windows import Windows,draw
TOL=.001
def weak(j):
    r=sum(Fraction.from_float(abs(float(v))) for v in j)
    b=r*r/2
    if b>2*Fraction.from_float(TOL):return None
    upper=float(b)
    if Fraction.from_float(upper)<b:upper=float(np.nextafter(upper,np.inf))
    return dict(I=upper/2,kind='physical coupling interval',interval=[0.,upper],trace=['physical coupling bound'])

def adaptive_halves(j,a,b,positive):
    seq=join(a,b,j);win=Windows(seq,positive);moves=win.adaptive(TOL,8);stats=win.result()
    return seq,win,dict(moves=moves,**stats)

def signed_window(inp):
    H,V,h,g,col=inp
    stop=weak(H[:,col-1])
    if stop:return stop
    grid=Grid(H,V,h,g);ha=grid.mps(8)
    _,_,v=adaptive_halves(grid.J,*ha,False)
    return dict(I=v['I'],kind='rank-eight observable-window estimate',trace=[v])

def portfolio(inp):
    H,V,h,g,col=inp;stop=weak(H[:,col-1])
    if stop:return stop
    trace=[];grid=Grid(H,V,h,g)
    rank8=grid.mps(8);r8m2=[project(c,2) for c in rank8];r8m3=[project(c,3) for c in rank8]
    try:
        rank4=grid.mps(4);base=[project(c,2) for c in rank4]
    except ValueError:
        base=r8m2;trace.append(dict(action='rank-four local positivity refusal'))
    # Same observed paths for feasible alternative half systems. SE is diagnostic for a covariance estimate.
    seq=join(*base,grid.J)
    candidates={'rank8m2':r8m2,'rank8m3':r8m3,'retained_MPS8':rank8}
    try:responses=sample_probe(seq,base,candidates,1024)
    except ValueError as e:
        trace.append(dict(action='sampled likelihood refusal',reason=str(e)))
        responses={}
    trace.append(dict(action='information response',source='positive memory two',probes=responses))
    # A small response can hide finite curvature. Only take the reduced positive route when
    # both the rank/memory probes and the unprojected endpoint probe pass the conservative screen.
    small=responses and all(abs(v['response'])+2*v['approx_se']<=TOL/2 for v in responses.values())
    if small:
        _,_,v=adaptive_halves(grid.J,*base,True)
        trace.append(dict(action='positive exterior with variable windows',estimate=v))
        if v['interval'][1]-v['interval'][0]<=TOL:
            return dict(I=np.mean(v['interval']),kind='represented interval; empirical exterior',trace=trace)
    seq,win,v=adaptive_halves(grid.J,*rank8,False)
    trace.append(dict(action='retain full rank-eight exterior; refine selected windows',estimate=v))
    local=win.scores()
    pilot,_,_=draw(seq,256,9937,[local])
    est=pilot['cv'][0];need=int(np.ceil(256*(2*est['se']/TOL)**2))
    trace.append(dict(action='independent residual pilot',seed=9937,n=256,requested=need,estimate=est))
    if need<=1024:
        n=max(256,need);prod,_,_=draw(seq,n,9938,[local])
        trace.append(dict(action='sample residual',seed=9938,n=n,estimate=prod['cv'][0]))
        return dict(I=prod['cv'][0]['I'],kind='sampled rank-eight law',trace=trace)
    I=mi(list(map(expand,rank8)),grid.J)
    trace.append(dict(action='dense rank-eight entropy within supported width',width=len(grid.J)))
    return dict(I=I,kind='full entropy of rank-eight exterior',trace=trace)

def baseline(inp,method):
    H,V,h,g,col=inp;grid=Grid(H,V,h,g);a,b=grid.mps(8)
    if method=='MPS8-full':return dict(I=mi([expand(a),expand(b)],grid.J),kind='dense rank-eight')
    from laws import bounds
    return dict(I=bounds(join(a,b,grid.J),int(method[-1]))['I_k'],kind='fixed observable window')
