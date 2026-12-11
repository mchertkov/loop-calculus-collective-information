"""Two-layer edge-parity BP: physical-spin plaquette GBP on the symmetry branch at h=0.
Rectangular CCE over dual face factors, including collective beta derivative of the BP branch.
"""
import json,time
import numpy as np
from functools import lru_cache
from scipy.optimize import brentq
from two_layer import spins,gbp,exact
from pathlib import Path

def face(n,beta):
 S=spins(n);s=S[S.prod(1)==-1];E=s.sum(1)
 def qf(u):
  w=np.exp(u*(E-E.max()));p=w/w.sum();q=(p@E)/n;var=p@((E-p@E)**2);return q,var/n
 u=brentq(lambda u:np.tanh(2*u-beta)-qf(u)[0],beta/2,beta/2+1)
 q,qdot=qf(u);udot=(1-q*q)/(2*(1-q*q)-qdot)
 return u,udot,q

def faces(kind,r,c):
 out=[]
 for i in range(r):
  for j in range(c):
   v=[(i,j),(i,j+1),(i+1,j+1),(i+1,j)]
   ps=[v] if kind=='square' else [[v[0],v[1],v[3]],[v[2],v[1],v[3]]]
   for p in ps:out.append([tuple(sorted((p[k],p[(k+1)%len(p)]))) for k in range(len(p))])
 return out
@lru_cache(None)
def cluster(kind,r,c,beta):
 if not r or not c:return np.zeros(2)
 fs=faces(kind,r,c);count={v:sum(v in f for f in fs) for f in fs for v in f};last={v:i for i,f in enumerate(fs) for v in f};n=len(fs[0]);u,du,q=face(n,beta);s=spins(n);mask=s.prod(1)==-1
 a=np.array(1.);da=np.array(0.);L=dL=0.;prev=[]
 for i,f in enumerate(fs):
  coef=np.array([u if count[v]==1 else beta/2 for v in f]);dc=np.array([du if count[v]==1 else .5 for v in f]);E=s@coef;dE=s@dc;top=E[mask].max();w=np.exp(E-top)*mask
  w=w.reshape((2,)*n).transpose(tuple(reversed(range(n))));dw=w*dE.reshape((2,)*n).transpose(tuple(reversed(range(n))))
  new=[v for v in f if v not in prev];vs=prev+new;keep=[v for v in vs if last[v]>i];ix=[vs.index(v) for v in prev];iy=[vs.index(v) for v in f];iz=[vs.index(v) for v in keep]
  def con(a,w):return np.einsum(a,ix,w,iy,iz,optimize=False)
  z=con(a,w);dz=con(da,w)+con(a,dw);norm=z.sum();dn=dz.sum();L+=np.log(norm)+top;dL+=dn/norm;a=z/norm;da=(dz-a*dn)/norm;prev=keep
 return np.array([L,dL])
def rect(kind,k,beta):
 # The k=1 label is the Bethe reference (no closed dual cycle).
 if k==1:return gbp(kind,beta)
 p,dp=cluster(kind,k,k,beta)-cluster(kind,k-1,k,beta)-cluster(kind,k,k-1,beta)+cluster(kind,k-1,k-1,beta)
 return dict(pressure=float(p),energy=float(-dp),entropy=float(p-beta*dp))
if __name__=='__main__':
 st=time.process_time();rows=[]
 for kind,b in [('square',.5),('square',1.),('square',2.),('square',4.),('tri',.5),('tri',1.),('tri',2.),('tri',3.)]:
  q=gbp(kind,b);n=4 if kind=='square' else 3;u,du,qq=face(n,b);s=spins(n);E=s[s.prod(1)==-1].sum(1);p0=(1 if n==4 else 2)*np.log(np.exp(u*E).sum())-(2 if n==4 else 3)*np.logaddexp(2*u-b,-2*u+b);assert abs(p0-q['pressure'])<1e-11
  print(kind,b,'GBP',q['entropy'],flush=True)
  for k in [1,2,3,4,5,6,8,10,12]:
   v=rect(kind,k,b);rows.append(dict(kind=kind,beta=b,k=k,**v));print(k,v['pressure'],v['entropy'],flush=True)
  # derivative by central finite differences of pressure, with new BP branch each time.
  eps=1e-5;d=(rect(kind,4,b+eps)['pressure']-rect(kind,4,b-eps)['pressure'])/(2*eps);assert abs(d+rect(kind,4,b)['energy'])<1e-7
 Path(__file__).with_name('dual_results.json').write_text(json.dumps(dict(rows=rows,cpu_s=time.process_time()-st),indent=2));print('CPU',time.process_time()-st)
