"""Boundary-field cumulants from exact exposed-port laws on bounded public patches."""
from lab import OUT,dump
from dressed import np,PortBP,embedded_rectangles
from regions import BITS
from batched import solve
from base import generate,exact,assess
from scipy.optimize import root
from scipy.special import logsumexp
import itertools,time

class BoundaryLaw:
    def __init__(self,a,env,k=2):
        self.patches=[];self.used=set();self.offset=env.bank.base
        n=len(env.x);self.n=n;b=env.bank
        for coef,r,s,c,d,_,bounds in embedded_rectangles(a,k,env):
            nodes=[u for u in b.tiles if r<=b.rows[u[0]]<s and c<=b.cols[u[1]]<d]
            if len(nodes)>4:raise ValueError("enumerated patch law supports four tiles")
            ii=np.indices((16,)*len(nodes),dtype=np.int16).reshape(len(nodes),-1);ix=dict(zip(nodes,ii))
            lg=sum(env.logmass[u][p] for u,p in ix.items())
            for (i,j),p in ix.items():
                for v,side in (((i,j+1),3),((i+1,j),1)):
                    if v in ix:
                        y,x=env.sites[i,j][side]
                        lg+=a[int(side==1)][y,x]*BITS[p,side]*BITS[ix[v],side^1]
            ids=[];cols=[]
            for u,p in ix.items():
                for side,j in enumerate(env.inbox[u]):
                    if j>=0 and any(e==j for e,_,__ in bounds):
                        ids.append(j);cols.append(BITS[p,side])
            ids=np.array(ids,dtype=int);self.used.update(ids)
            codes=np.zeros(ii.shape[1],int)
            for j,col in enumerate(cols):codes+=(col>0).astype(int)<<j
            mx=lg.max();w=np.bincount(codes,weights=np.exp(lg-mx),minlength=1<<len(ids))
            states=2*((np.arange(len(w))[:,None]>>np.arange(len(ids)))&1)-1
            self.patches.append((coef,ids,states[w>0],np.log(w[w>0])+mx))
        self.active=np.array(sorted(self.used),dtype=int)
    def value(self,x):
        F=self.offset;g=np.zeros(self.n);K=np.zeros((self.n,self.n))
        for c,idx,O,lg in self.patches:
            a=lg+O@x[idx];z=logsumexp(a);p=np.exp(a-z);m=p@O
            F+=c*z;g[idx]+=c*m;K[np.ix_(idx,idx)]+=c*((O-m).T*p)@(O-m)
        return F,g,K
    def branch(self,x0,target=None):
        ids=self.active;x=x0.copy()
        def fun(y):
            x[ids]=y
            _,g,K=self.value(x)
            return g[ids]-(0. if target is None else target[ids]),K[np.ix_(ids,ids)]
        r=root(fun,x[ids],jac=True,tol=1e-10,options={"maxfev":500})
        x[ids]=r.x
        return x,dict(solver_success=bool(r.success),evaluations=r.nfev,field_max=float(np.max(abs(x))),residual=float(max(abs(fun(r.x)[0]))))
def saddle():
    ss=2*((np.arange(16)[:,None]>>np.arange(4))&1)-1
    def F(x,y):
        total=0.
        for cols,c in [((0,1,2),1),((1,2,3),1),((1,2),-1)]:
            v=np.unique(ss[:,cols],axis=0);s=dict(zip(cols,v.T))
            h=.53*s[1]*s[2]
            h+=.37*s[0]*s[1] if 0 in s else x*s[1]
            h+=-.46*s[2]*s[3] if 3 in s else y*s[2]
            total+=c*logsumexp(h)
        return total
    c=np.tanh(.53);gap=max(abs(F(x,y)-F(0,0)+np.log1p(c*np.tanh(x)*np.tanh(y))) for x,y in itertools.product([-.4,0,.23],repeat=2))
    return dict(correlation=c,grid_error=gap,eigenvalues=[-c,c])
def experiment():
    rows=[]
    for geo in ('regular','irregular'):
        for seed in (150101,150102):
            a=generate("II",12,seed,.65,geo);env=PortBP(a);law=BoundaryLaw(a,env);ids=law.active;base=env.x
            truth=exact(a);F,g,K=law.value(base)
            r=dict(seed=seed,geometry=geo,total=len(g),active=len(ids),BP_gradient=np.max(abs(g)),paths=[])
            prov=solve(a,2,env=env)
            assert abs(prov['F']-F)<1e-9 and np.max(abs(prov['boundary_gradient']-g))<1e-10
            r['bp_errors']=assess(prov,truth)
            rng=np.random.default_rng(seed)
            random=base+rng.normal(0,.22,len(base));v=rng.normal(size=len(base));v/=np.linalg.norm(v)
            _,grad,hess=law.value(random);e=1e-5
            fp,gp,_=law.value(random+e*v);fm,gm,_=law.value(random-e*v)
            r['off_shell_slope_gap']=abs((fp-fm)/(2*e)-grad@v);r['hessian_action_gap']=np.max(abs((gp-gm)/(2*e)-hess@v))
            for route,init in [('homotopy',base),('offset',random),('zero',np.zeros_like(base))]:
                x=init.copy();path=[]
                for frac in ([.25,.5,.75,1.] if route=='homotopy' else [1.]):
                    x,rec=law.branch(x,(1-frac)*g);path.append(rec)
                    if rec['residual']>1e-8 or rec['field_max']>6:break
                F2,gg,KK=law.value(x);ev=np.linalg.eigvalsh(KK[np.ix_(ids,ids)])
                valid=bool(max(abs(gg))<1e-8 and max(abs(x))<6)
                rr=dict(route=route,path=path,finite_root=valid,F=F2,x=x.tolist(),gradient=np.max(abs(gg)),eigenvalues=ev.tolist())
                if valid:
                    y=solve(a,2,env=env,x=x,adapt=False);r0=assess(y,truth);rr['stationary_errors']=r0
                    if route=='homotopy':
                        coord=(4,5);fs=[]
                        for sign in [-1,1]:
                            h=a[2].copy();h[coord]+=sign*1e-4;aa=(a[0],a[1],h,a[3]);ee=PortBP(aa);ll=BoundaryLaw(aa,ee)
                            xx,rec=ll.branch(x);assert rec['residual']<1e-8
                            fs.append(ll.value(xx)[0])
                        rr['envelope_fd_gap']=abs((fs[1]-fs[0])/2e-4-y['m'][coord])
                r['paths'].append(rr)
            rows.append(r)
    dump(OUT/'stationarity.json',dict(saddle=saddle(),rows=rows))
if __name__=='__main__':experiment()
