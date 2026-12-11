"""Edge-disjoint checkerboard BP+connected factor CCE on same finite square controls.
Uncovered perimeter bonds are ordinary pair factors. All subsets through size K, with
leaf-factor pruning (exact at a calibrated singleton BP reference). Fixed-point adjoint.
"""
import time,json,itertools
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from collections import defaultdict, Counter
from two_layer import spins
from finite import fixture,exact,metrics
class Checker:
 def __init__(self,n,E):
  self.n=n;self.N=n*n;self.E=E;self.P=self.N+len(E)
  fs=[(i*n+j,i*n+j+1,(i+1)*n+j,(i+1)*n+j+1) for i in range(n-1) for j in range(n-1) if (i+j)%2==0]
  fs += [e for e in E if not any(set(e)<=set(f) for f in fs)]
  self.fs=fs;self.ps=[];self.D=[];self.inc=[[] for i in range(self.N)];self.pi=[];count=np.zeros(self.P);self.M=0
  for f in fs:
   ids=list(f)+[self.N+j for j,e in enumerate(E) if set(e)<=set(f)];count[ids]+=1;self.ps.append(ids);S=spins(len(f));self.D.append(np.column_stack([S[:,f.index(i)] if i<self.N else S[:,f.index(E[i-self.N][0])]*S[:,f.index(E[i-self.N][1])] for i in ids]));ii=np.arange(self.M,self.M+len(f));self.pi.append(ii);self.M+=len(f)
   for j,i in enumerate(f):self.inc[i].append(ii[j])
  self.weights=[1/count[ids] for ids in self.ps];self.R=np.zeros((self.M,self.M));self.d=np.array([len(x) for x in self.inc]);assert np.all(count>0)
  for f,ii in zip(fs,self.pi):
   for j,i in enumerate(f):
    for a in self.inc[i]:
     if a!=ii[j]:self.R[ii[j],a]=1
  self.caches={}
 def bp(self,t,cap=1800,tol=1e-10):
  x=np.zeros(self.M);E=[d@(t[ids]*w) for d,ids,w in zip(self.D,self.ps,self.weights)]
  def phi(x,der=False):
   a=self.R@x;y=np.zeros_like(x);A=np.zeros((self.M,self.M));B=np.zeros((self.M,self.P))
   for p,(f,ii) in enumerate(zip(self.fs,self.pi)):
    S=spins(len(f));v=E[p]+S@a[ii]
    for j,row in enumerate(ii):
     pos=S[:,j]>0;lp=logsumexp(v[pos]);ln=logsumexp(v[~pos]);y[row]=(lp-ln)/2-a[row]
     if der:
      w=np.where(pos,np.exp(v-lp)/2,-np.exp(v-ln)/2);G=w@S;G[j]-=1;A[row]=G@self.R[ii];B[row,self.ps[p]]=w@self.D[p]*self.weights[p]
   return (y,A,B) if der else y
  for it in range(cap):
   y=phi(x);res=np.max(abs(y-x))
   if res<tol:break
   x+=.4*(y-x)
  return x,it,float(res),phi(x,True)[1:] if res<tol else None
 def coefficients(self,k):
  if k in self.caches:return self.caches[k]
  c=Counter();n=len(self.fs);sets=[set(f) for f in self.fs];count=0
  for m in range(2,k+1):
   for A in itertools.combinations(range(n),m):
    # Only leafless connected supports can have nonzero cumulants.
    if any(len(sets[p].intersection(set().union(*(sets[q] for q in A if q!=p))))<2 for p in A):continue
    seen={A[0]}
    while True:
     more=seen|{p for p in A if any(sets[p]&sets[q] for q in seen)}
     if more==seen:break
     seen=more
    if len(seen)!=m:continue
    count+=1
    for z in range(1,m+1):
     for B in itertools.combinations(A,z):c[B]+=(-1)**(m-z)
  # Scalar F_B + sum c logY; each singleton has logY=0 on BP branch.
  node=1-self.d;pp=np.ones(n,dtype=int);regions={}
  for A,v in c.items():
   if not v:continue
   regions[A]=v;cnt=Counter(i for p in A for i in self.fs[p]);
   for p in A:pp[p]-=v
   for i,a in cnt.items():node[i]+=v*(a-1)
  for p,v in enumerate(pp):
   if v:regions[(p,)]=regions.get((p,),0)+int(v)
  regions={A:v for A,v in regions.items() if v};self.caches[k]=(regions,node,count);return regions,node,count
 def corrected(self,t,x,k,adj):
  F=0.;g=np.zeros(self.P);gx=np.zeros(self.M);regions,node,count=self.coefficients(k);maxvars=0
  for A,c in regions.items():
   vs=sorted(set(i for p in A for i in self.fs[p]));maxvars=max(maxvars,len(vs));loc={i:j for j,i in enumerate(vs)};S=spins(len(vs));ids=sorted(set(i for p in A for i in self.ps[p]));idx={i:j for j,i in enumerate(ids)};ws=np.zeros(len(ids))
   for p in A:
    for i,w in zip(self.ps[p],self.weights[p]):ws[idx[i]]+=w
   D=np.column_stack([S[:,loc[i]] if i<self.N else S[:,loc[self.E[i-self.N][0]]]*S[:,loc[self.E[i-self.N][1]]] for i in ids])*ws
   inside=set(a for p in A for a in self.pi[p]);outside=[(loc[i],a) for i in vs for a in self.inc[i] if a not in inside];h=np.zeros(len(vs))
   for j,a in outside:h[j]+=x[a]
   v=D@t[ids]+S@h;z=logsumexp(v);prob=np.exp(v-z);F+=c*z;g[ids]+=c*(prob@D);mu=prob@S
   for j,a in outside:gx[a]+=c*mu[j]
  for i,c in enumerate(node):
   H=x[self.inc[i]].sum();F+=c*np.logaddexp(H,-H);gx[self.inc[i]]+=c*np.tanh(H)
  A,B=adj;lam=np.linalg.solve((np.eye(self.M)-A).T,gx);return F,g+B.T@lam,g,dict(clusters=count,contractions=len(regions),max_spins=maxvars)

if __name__=='__main__':
 n=5;rows=[];start=time.process_time()
 for b in [.45,1.,2.]:
  for seed in [20271,20272]:
   E,t=fixture(n,b,seed);M=Checker(n,E);ref=exact(n,E,t);tick=time.process_time();x,it,res,adj=M.bp(t);bt=time.process_time()-tick;print(b,seed,'BP',it,res,flush=True)
   if adj is None:rows.append(dict(beta=b,seed=seed,failed=True,residual=res));continue
   for k in [1,4,5,6]:
    tick=time.process_time();F,g,ma,stat=M.corrected(t,x,k,adj);row=dict(beta=b,seed=seed,k=k,bp_s=bt,cce_s=time.process_time()-tick,**stat,**metrics(F,g,ref,n*n),anchored=metrics(F,ma,ref,n*n));rows.append(row);print(k,row['F_per_site'],row['m_mae'],row['q_mae'],stat,flush=True)
    if seed==20271 and k==4:
     v=np.random.default_rng(8).normal(size=len(t));v/=np.linalg.norm(v);eps=5e-5;vals=[]
     for sign in [-1,1]:
      tt=t+sign*eps*v;xx,_,rr,aa=M.bp(tt);assert rr<1e-9;vals.append(M.corrected(tt,xx,k,aa)[0])
     row['direction_check']=float(abs((vals[1]-vals[0])/(2*eps)-g@v))
   Path(__file__).with_name('checker_results.json').write_text(json.dumps(dict(rows=rows,cpu_s=time.process_time()-start),indent=2))
 print('CPU',time.process_time()-start)
