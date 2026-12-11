"""Finite open square Villain with heterogeneous fields. BP+face CCE and physical GBP.
All-coordinate derivatives via a fixed-point adjoint for BP+CCE; exact row transfer reference."""
import time,json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from two_layer import spins

def fixture(n,beta,seed):
 rng=np.random.default_rng(seed);E=[];J=[]
 for i in range(n):
  for j in range(n):
   if j+1<n:E.append((i*n+j,i*n+j+1));J.append(beta*(-1.)**i*rng.uniform(.98,1.02))
   if i+1<n:E.append((i*n+j,(i+1)*n+j));J.append(beta*rng.uniform(.98,1.02))
 return E,np.r_[rng.uniform(-.15,.15,n*n),J]

def exact(n,edges,theta):
 S=spins(n);N=n*n;h=theta[:N].reshape(n,n);J=np.zeros((n,n-1));V=np.zeros((n-1,n));mp={e:i for i,e in enumerate(edges)}
 for (i,j),v in zip(edges,theta[N:]):
  r,c=divmod(i,n)
  if j==i+1:J[r,c]=v
  else:V[r,c]=v
 ss=S[:,:-1]*S[:,1:];E=S@h.T+ss@J.T;shift=E.max(0);w=np.exp(E-shift);K=[np.exp((S*V[r])@S.T) for r in range(n-1)];a=w[:,0];z=a.sum();F=[a/z];logz=shift.sum()+np.log(z)
 for r in range(n-1):
  a=(F[-1]@K[r])*w[:,r+1];z=a.sum();logz+=np.log(z);F.append(a/z)
 b=np.ones(len(S));m=np.zeros((n,n));q=np.zeros(len(edges))
 for r in reversed(range(n)):
  p=F[r]*b;p/=p.sum();m[r]=p@S
  for c,t in enumerate(p@ss):q[mp[(r*n+c,r*n+c+1)]]=t
  if r:
   p2=F[r-1][:,None]*K[r-1]*(b*w[:,r])[None,:];p2/=p2.sum()
   for c in range(n):q[mp[((r-1)*n+c,r*n+c)]]=np.einsum('a,ab,b->',S[:,c],p2,S[:,c])
   b=K[r-1]@(b*w[:,r]);b/=b.max()
 return logz,np.r_[m.ravel(),q]

class Model:
 def __init__(self,n,edges):
  self.n=n;self.N=n*n;self.edges=edges;self.P=n*n+len(edges);self.faces=[(i*n+j,i*n+j+1,(i+1)*n+j,(i+1)*n+j+1) for i in range(n-1) for j in range(n-1)];self.S=spins(4);self.D=[];self.pids=[];self.inc=[[] for _ in range(self.N)];self.np=len(self.faces);cnt=np.zeros(self.P)
  for p,f in enumerate(self.faces):
   ids=list(f)+[self.N+e for e,(i,j) in enumerate(edges) if i in f and j in f];self.pids.append(ids);cnt[ids]+=1
   self.D.append(np.column_stack([self.S[:,f.index(i)] if i<self.N else self.S[:,f.index(edges[i-self.N][0])]*self.S[:,f.index(edges[i-self.N][1])] for i in ids]))
   for j,i in enumerate(f):self.inc[i].append(4*p+j)
  self.weights=[1/cnt[ids] for ids in self.pids];self.M=4*self.np;self.R=np.zeros((self.M,self.M));self.cache={}
  for p,f in enumerate(self.faces):
   for j,i in enumerate(f):
    for a in self.inc[i]:
     if a!=4*p+j:self.R[4*p+j,a]=1
 def bp(self,theta,tol=1e-10,cap=1500,x0=None):
  x=np.zeros(self.M) if x0 is None else x0.copy();E=np.array([d@(theta[ids]*w) for d,ids,w in zip(self.D,self.pids,self.weights)])
  def phi(x,der=False):
   a=(self.R@x).reshape(-1,4);v=E+a@self.S.T;out=np.empty((self.np,4));B=np.zeros((self.M,self.P));A=np.zeros((self.M,self.M))
   for i in range(4):
    pos=self.S[:,i]>0;neg=~pos;vp=v[:,pos];vn=v[:,neg];lp=logsumexp(vp,axis=1);ln=logsumexp(vn,axis=1);out[:,i]=(lp-ln)/2-a[:,i]
    if der:
     w=np.zeros_like(v);w[:,pos]=np.exp(vp-lp[:,None])/2;w[:,neg]=-np.exp(vn-ln[:,None])/2
     for p in range(self.np):
      row=4*p+i;G=w[p]@self.S;G[i]-=1;A[row]=G@self.R[4*p:4*p+4];B[row,self.pids[p]]=w[p]@self.D[p]*self.weights[p]
   return (out.ravel(),A,B) if der else out.ravel()
  for it in range(cap):
   y=phi(x);res=float(np.max(abs(y-x)))
   if res<tol:break
   x+=.4*(y-x)
  return x,it,res,phi(x,True)[1:] if res<tol else None
 def prepare(self,k):
  if k in self.cache:return self.cache[k]
  a=self.n-1;b=min(a,k);iv=[(i,i+b,1) for i in range(a-b+1)]+([(i,i+b-1,-1) for i in range(1,a-b+1)] if b>1 else []);out=[];cover=np.zeros(self.N)
  for r,s,c in iv:
   for u,v,d in iv:
    ps=tuple(i*a+j for i in range(r,s) for j in range(u,v));vs=sorted(set(i for p in ps for i in self.faces[p]));cover[vs]+=c*d;S=spins(len(vs));loc={i:j for j,i in enumerate(vs)};ids=sorted(set(i for p in ps for i in self.pids[p]));idx={i:j for j,i in enumerate(ids)};weights=np.zeros(len(ids))
    for p in ps:
     for i,w in zip(self.pids[p],self.weights[p]):weights[idx[i]]+=w
    D=np.column_stack([S[:,loc[i]] if i<self.N else S[:,loc[self.edges[i-self.N][0]]]*S[:,loc[self.edges[i-self.N][1]]] for i in ids])*weights
    inside=set(4*p+j for p in ps for j in range(4));outside=[(loc[i],x) for i in vs for x in self.inc[i] if x not in inside];out.append((c*d,vs,S,ids,D,outside))
  self.cache[k]=(out,1-cover);return out,1-cover
 def corrected(self,theta,x,k,adj):
  F=0.;grad=np.zeros(self.P);gx=np.zeros(self.M);reg,node=self.prepare(k)
  for c,vs,S,ids,D,outside in reg:
   h=np.zeros(len(vs))
   for j,a in outside:h[j]+=x[a]
   u=D@theta[ids]+S@h;z=logsumexp(u);p=np.exp(u-z);F+=c*z;grad[ids]+=c*(p@D);mu=p@S
   for j,a in outside:gx[a]+=c*mu[j]
  for i,cs in enumerate(node):
   H=x[self.inc[i]].sum();F+=cs*np.logaddexp(H,-H);gx[self.inc[i]]+=cs*np.tanh(H)
  if adj is None:return F,grad,grad,np.nan
  A,B=adj;lam=np.linalg.solve((np.eye(self.M)-A).T,gx);return F,grad,grad+B.T@lam,float(np.linalg.cond(np.eye(self.M)-A))
 def gbp(self,theta,tol=1e-8,cap=2500,damp=.20):
  # Simultaneous parent-to-child log update with all pair and vertex consistency.
  children=[(i,) for i in range(self.N)]+list(self.edges);cn=[];link=[];phi=[];maps=[]
  for ch in children:
   ps=[p for p,f in enumerate(self.faces) if set(ch)<=set(f)];link.append(ps);maps.append([((self.S[:,[self.faces[p].index(i) for i in ch]]+1)/2).astype(int)@(1<<np.arange(len(ch))) for p in ps])
   if len(ch)==2:
    i,j=ch;phi.append(spins(2)@theta[[i,j]]+theta[self.N+self.edges.index(ch)]*np.prod(spins(2),axis=1));cn.append(1-len(ps))
   else:phi.append(spins(1)[:,0]*theta[ch[0]]);cn.append(None)
  for i in range(self.N):cn[i]=1-len(link[i])-sum(cn[self.N+e] for e,edge in enumerate(self.edges) if i in edge)
  E=[d@theta[ids] for d,ids in zip(self.D,self.pids)];msgs=[[np.zeros(2**len(ch)) for p in ps] for ch,ps in zip(children,link)]
  for it in range(cap+1):
   b=[a.copy() for a in E]
   for j,ps in enumerate(link):
    for p,ix,m in zip(ps,maps[j],msgs[j]):b[p]+=m[ix]
   probs=[np.exp(t-logsumexp(t)) for t in b];cp=[];up=[];res=0.
   for j,ps in enumerate(link):
    marg=[np.bincount(ix,weights=probs[p],minlength=len(phi[j])) for p,ix in zip(ps,maps[j])];cav=[np.log(np.maximum(q,1e-300))-m for q,m in zip(marg,msgs[j])];q=(cn[j]*phi[j]+sum(cav))/(cn[j]+len(ps));q-=logsumexp(q);pr=np.exp(q);cp.append(pr);res=max(res,max(np.sum(abs(pr-a)) for a in marg));up.append([m+damp*((q-c)-(q-c).mean()-m) for m,c in zip(msgs[j],cav)])
   if res<tol or it==cap:break
   msgs=up
  F=sum(p@(e-np.log(np.maximum(p,1e-300))) for p,e in zip(probs,E))+sum(c*(p@(e-np.log(np.maximum(p,1e-300)))) for c,p,e in zip(cn,cp,phi));m=np.array([p@spins(1)[:,0] for p in cp[:self.N]]);q=np.array([p@np.prod(spins(2),axis=1) for p in cp[self.N:]])
  return F,np.r_[m,q],it,res

def metrics(F,m,ref,N):
 z,y=ref;e=abs(m-y);return dict(F_per_site=float(abs(F-z)/N),m_mae=float(e[:N].mean()),q_mae=float(e[N:].mean()),max_m=float(e[:N].max()),max_q=float(e[N:].max()))

if __name__=='__main__':
 n=5;rows=[];begin=time.process_time()
 # Exact oracle cross-check on a 3x3 original grid.
 E,t=fixture(3,.8,1);S=spins(9);D=np.column_stack([S]+[S[:,i]*S[:,j] for i,j in E]);Z=logsumexp(D@t);g=np.exp(D@t-Z)@D;z,gg=exact(3,E,t);assert abs(Z-z)<1e-12 and np.max(abs(g-gg))<1e-12
 for beta in [.45,1.,2.]:
  for seed in [20271,20272]:
   E,theta=fixture(n,beta,seed);M=Model(n,E);ref=exact(n,E,theta);t=time.process_time();x,it,res,adj=M.bp(theta);t_bp=time.process_time()-t;print('bp',beta,seed,it,res,flush=True)
   t=time.process_time();g,gm,git,gres=M.gbp(theta);rows.append(dict(beta=beta,seed=seed,method='GBP',iterations=git,residual=gres,cpu_s=time.process_time()-t,**metrics(g,gm,ref,M.N)));print('gbp',git,gres,flush=True)
   if adj is None:continue
   for k in [1,2,3]:
    t=time.process_time();F,ma,m,cond=M.corrected(theta,x,k,adj);tm=time.process_time()-t;row=dict(beta=beta,seed=seed,method='BP+CCE',k=k,bp_iterations=it,residual=res,cond=cond,bp_cpu_s=t_bp,corrected_cpu_s=tm,**metrics(F,m,ref,M.N),anchored=metrics(F,ma,ref,M.N))
    if seed==20271 and k==3:
     v=np.random.default_rng(9).normal(size=len(theta));v/=np.linalg.norm(v);h=1e-4;vals=[]
     for sign in [-1,1]:
      th=theta+sign*h*v;xx,_,rr,_=M.bp(th,x0=x);assert rr<1e-9;vals.append(M.corrected(th,xx,k,None)[0])
     row['direction_check']=float(abs((vals[1]-vals[0])/(2*h)-m@v))
    rows.append(row);print(k,row['F_per_site'],row['m_mae'],row['q_mae'],flush=True)
   Path(__file__).with_name('finite_results.json').write_text(json.dumps(dict(n=n,rows=rows,cpu_s=time.process_time()-begin),indent=2))
 print('CPU',time.process_time()-begin)
