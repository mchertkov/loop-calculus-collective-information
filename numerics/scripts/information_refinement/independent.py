"""Independent enumerated checks of residual envelopes, source seals and finite-law controls."""
from fractions import Fraction as F
from itertools import product
import hashlib
import subprocess
from common_refine import *
from projective import ratio_envelope, conditional_envelope,update
from adaptive_windows import Windows
from laws import bounds
def verify():
    # Exact rational Sol parity test, including the hidden path sum at every observed state.
    ratios=[]
    for y in product([-1,1],repeat=3):
        f=F(0)
        for path in product([-1,1],repeat=3):
            last=1;w=F(1)
            for h,spin in zip(path,y):
                w*=F(2+last*h*spin,8);last=h
            f+=w*(1+F(last,2))
        assert 8*f==1+F(int(np.prod(y)),16)
        ratios.append(8*f)
    # Two endpoint laws attain the TV constant. At small oscillation KL approaches its constant.
    alpha=.61
    p=np.array([np.exp(alpha),1.]);p/=p.sum();q=p[::-1]
    tv=abs(p-q).sum()/2
    assert abs(tv-np.tanh(2*alpha/4))<1e-15
    d=1e-3;v=np.array([np.exp(d/2),np.exp(-d/2)]);v/=v.sum()
    kl_ratio=float((v*np.log(v/.5)).sum()/(d*d/8))
    assert abs(kl_ratio-1)<1e-5
    # All strings, nontrivial site-varying hidden dimension, untouched random seed.
    rng=np.random.default_rng(69083);minmargin=np.inf;closed=0.
    for rep in range(24):
        seq=[rng.uniform(.03,2,(a,2,b)) for a,b in [(1,3),(3,2),(2,3),(3,2),(2,1)]]
        proj=project(seq,1);exact=np.ptp(np.log(expand(seq)/expand(proj)))
        env=[ratio_envelope(seq,proj,b) for b in [1,2,5]]+[conditional_envelope(seq,proj,2)]
        minmargin=min(minmargin,min(env)-exact);closed=max(closed,abs(env[2]-exact))
    assert minmargin>-1e-11 and closed<1e-11
    inp=fixture(4,69083,'irregular',1.1,1.75);grid=Grid(*inp[:4])
    from boundary import original_cut
    orig=original_cut(inp[0],inp[1],inp[2],inp[4])
    side_gaps=[]
    for rev,order,target in [(False,list(range(grid.cut)),orig.U),(True,list(range(grid.n-1,grid.cut-1,-1)),orig.V)]:
        chain=[np.ones((1,1,1)) for i in range(grid.w)]
        for j,c in enumerate(order):chain=update(grid,chain,c,j==0,j==len(order)-1,rev)
        side_gaps.append(np.max(abs(expand(chain)-target)))
    assert max(side_gaps)<1e-11
    old=ROOT/'results/collective_campaign/evaluation'
    accept=json.loads((old/'release.json').read_text())
    for name,digest in accept['sha256'].items():assert hashlib.sha256((old/name).read_bytes()).hexdigest()==digest
    def read(n):return json.loads((DIR/(n+'.json')).read_text())
    seal=read('prediction-seal')
    for k,v in seal.items():assert hashlib.sha256((DIR/(k+'.json')).read_bytes()).hexdigest()==v
    checks=0;gap=0.
    for p in DIR.glob('dev-windows-*.json'):
        for row in json.loads(p.read_text())['rows']:
            for method,r in row['methods'].items():
                if not r.get('interval'):continue
                lo,hi=r['interval'];gap=max(gap,lo-hi,lo-row['dense_I'],row['dense_I']-hi)
                checks+=1
    assert gap<1e-10
    dump('validation-controls',dict(parity_extrema=[str(min(ratios)),str(max(ratios))],tight_TV=tv,
        small_KL_ceiling_fraction=kl_ratio,envelope_min_slack=minmargin,full_block_gap=closed,random_networks=24,
        physical_assignment_gaps=side_gaps,accepted_archive_hashes=len(accept['sha256']),matched_intervals=checks,
        max_float_interval_violation=gap))
if __name__=='__main__':verify()
