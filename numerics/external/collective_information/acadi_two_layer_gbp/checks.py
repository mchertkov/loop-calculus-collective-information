import json,time,numpy as np
from pathlib import Path
from two_layer import rect,cluster,factors,spins
from finite import fixture,exact,Model
from checker import Checker
from scipy.special import logsumexp
st=time.process_time();out={};extended=[]
for kind,b in [('square_all',4.),('square_checker',4.),('tri_all',3.),('tri_up',3.)]:
 for k in (10,12):
  t=time.process_time();v=rect(kind,k,b);extended.append(dict(kind=kind,beta=b,k=k,cpu_s=time.process_time()-t,**v))
out['extended']=extended
E,t=fixture(4,.65,11);M=Model(4,E);x,it,r,adj=M.bp(t);F,ma,g,c=M.corrected(t,x,3,adj);z,y=exact(4,E,t);out['all_face_full']={'F':float(abs(F-z)),'gradient':float(np.max(abs(g-y)))};assert max(out['all_face_full'].values())<1e-9
E,t=fixture(3,.65,12);C=Checker(3,E);x,it,r,adj=C.bp(t);F,g,ma,stat=C.corrected(t,x,len(C.fs),adj);z,y=exact(3,E,t);out['checker_full']={'F':float(abs(F-z)),'gradient':float(np.max(abs(g-y)))};assert max(out['checker_full'].values())<1e-9
# independent direct enumeration of each 2x2 factor rectangle
for kind in ['square_all','square_checker','tri_all','tri_up']:
 fs=factors(kind,2,2);vs=sorted(set(v for f,e in fs for v in f));i={v:j for j,v in enumerate(vs)};S=spins(len(vs));en=np.zeros(len(S))
 for f,es in fs:
  for a,b,w in es:en+=w*S[:,i[f[a]]]*S[:,i[f[b]]]
 beta=.73;z=logsumexp(beta*en);mu=np.exp(beta*en-z)@en;L,d,sh=cluster(kind,2,2,beta);err=max(abs(L+beta*sh+len(vs)*np.log(2)-z),abs(d+sh-mu));out[kind+'_cluster']=float(err);assert err<1e-11
E,t=fixture(5,1,20271);M=Model(5,E);x,it,r,adj=M.bp(t,tol=1e-12);F,ma,g,c=M.corrected(t,x,3,adj);v=np.random.default_rng(9).normal(size=len(t));v/=np.linalg.norm(v);rr=[]
for eps in [1e-4,5e-5,2.5e-5]:
 vals=[]
 for sign in [-1,1]:
  tt=t+sign*eps*v;xx,_,r,_=M.bp(tt,tol=1e-12,x0=x);assert r<1e-11;vals.append(M.corrected(tt,xx,3,None)[0])
 rr.append(dict(eps=eps,err=float(abs((vals[1]-vals[0])/(2*eps)-g@v))))
out['sensitive_direction']=rr;out['cpu_s']=time.process_time()-st;Path('extended.json').write_text(json.dumps(out,indent=2));print(out)
