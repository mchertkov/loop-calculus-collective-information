"""Zero-field bulk plaquette-factor BP and rectangular CCE, vs physical-spin GBP.
Run with OPENBLAS_NUM_THREADS=1. No paid calls. β=inf uses simultaneous local ground constraints.
Rectangles in factor coordinates: checkerboard rotated basis; triangles all: rhombi of two triangles.
"""
import numpy as np, math, json, time
from functools import lru_cache
from scipy.optimize import brentq
from scipy.special import logsumexp
from pathlib import Path

@lru_cache(None)
def spins(n):
    return (2*((np.arange(2**n)[:,None]>>np.arange(n))&1)-1).astype(float)

def factors(kind,r,c):
    out=[]
    for a in range(r):
      for b in range(c):
        x,y=(a+b,a-b) if kind=='square_checker' else (b,a)
        v=[(x,y),(x+1,y),(x+1,y+1),(x,y+1)]
        if kind.startswith('square'):
          scale=1 if kind=='square_checker' else .5
          out.append((v,[(0,1,scale*(-1.)**y),(1,2,scale),(2,3,scale*(-1.)**(y+1)),(3,0,scale)]))
        else:
          scale=1 if kind=='tri_up' else .5
          for vv in ([v[0],v[1],v[3]],) if kind=='tri_up' else ([v[0],v[1],v[3]],[v[2],v[1],v[3]]):
            out.append((vv,[(0,1,-scale),(1,2,-scale),(2,0,-scale)]))
    return out

@lru_cache(None)
def cluster(kind,r,c,beta):
    if r==0 or c==0:return (0.,0.,0.)
    fs=factors(kind,r,c); last={v:i for i,(vs,es) in enumerate(fs) for v in vs};
    prev=[]; a=np.array(1.); da=np.array(0.); logz=0.; dlog=0.; shift=0.
    for i,(vs,es) in enumerate(fs):
        s=spins(len(vs)); en=sum(w*s[:,j]*s[:,k] for j,k,w in es); top=en.max(); en=en-top; shift+=top
        # spins bit order: reshape then reverse axes
        w=(np.exp(beta*en) if np.isfinite(beta) else (en==0).astype(float)).reshape((2,)*len(vs)).transpose(tuple(reversed(range(len(vs)))))
        dw=(w * en.reshape((2,)*len(vs)).transpose(tuple(reversed(range(len(vs)))))) if np.isfinite(beta) else np.zeros_like(w)
        new=[v for v in vs if v not in prev]; universe=prev+new
        keep=[v for v in universe if last[v]>i]; inds=[universe.index(v) for v in prev]; inds2=[universe.index(v) for v in vs]; indsout=[universe.index(v) for v in keep]
        def con(p,q):return np.einsum(p,inds,q,inds2,indsout,optimize=False)
        z=con(a,w); dz=con(da,w)+con(a,dw); norm=z.sum(); dn=dz.sum(); assert norm>0
        logz+=np.log(norm)-len(new)*np.log(2); dlog+=dn/norm
        a=z/norm; da=(dz-a*dn)/norm;prev=keep
    return float(logz),float(dlog),float(shift)

def result(beta,L,dL,shift):
    s=L-beta*dL if np.isfinite(beta) else L
    return dict(pressure=float(L+beta*shift) if np.isfinite(beta) else None,energy=float(-shift-dL),entropy=float(s))

def rect(kind,k,beta):
    density=.5 if kind=='square_checker' else 1.
    d=np.zeros(3)
    for r,c,sgn in [(k,k,1),(k-1,k,-1),(k,k-1,-1),(k-1,k-1,1)]:d+=sgn*np.array(cluster(kind,r,c,beta))
    d*=density;d[0]+=np.log(2)
    return result(beta,*d)

def face_bp(kind,beta,pair=False):
    n=4 if kind.startswith('square') else 3; density=1 if n==4 else 2
    s=spins(n); es=[1]*(n-1)+[-1] if n==4 else [-1]*n
    edge=np.stack([es[j]*s[:,j]*s[:,(j+1)%n] for j in range(n)],axis=1)
    en=edge.sum(1)/2; top=en.max(); E=en-top
    a=np.exp(beta*E) if np.isfinite(beta) else (E==0).astype(float); p=a/a.sum(); q=p@edge[:,0]; de=p@E
    L=np.log(2)+density*np.log(a.mean()); dL=density*de; shift=density*top
    if pair:
      dq=p@(edge[:,0]*E)-q*de
      L+=(n*density/2)*np.log1p(q*q);dL+=(n*density/2)*2*q*dq/(1+q*q)
    return result(beta,L,dL,shift)

def gbp(kind,beta):
    # physical-spin plaquette-edge-site CVM, invariant in satisfaction coordinates.
    n=4 if kind.startswith('square') else 3; density=1 if n==4 else 2; e=n*density/2
    if not np.isfinite(beta):
        q=1-2/n; Sface=np.log(2*n)
    else:
        # effective positive satisfaction coupling u; q_face = (t-t^(n-1))/(1-t^n)
        # stable equivalent q=t*(1+...+t^(n-3))/(1+...+t^(n-1)).
        def qface(u):
            t=np.tanh(u);return t*sum(t**j for j in range(n-2))/sum(t**j for j in range(n))
        u=brentq(lambda u:np.tanh(2*u-beta)-qface(u),beta/2,beta/2+1.)
        q=qface(u);s=spins(n);es=[1]*(n-1)+[-1] if n==4 else [-1]*n
        E=sum(es[j]*s[:,j]*s[:,(j+1)%n] for j in range(n)); lz=logsumexp(u*E);Sface=lz-u*n*q
    Sedge=-(1+q)/2*np.log((1+q)/4)-(1-q)/2*np.log((1-q)/4)
    S=density*Sface-e*Sedge+np.log(2)
    return dict(pressure=float(S+beta*e*q) if np.isfinite(beta) else None,energy=float(-e*q),entropy=float(S))

def exact(kind,beta,M=1024):
    if not np.isfinite(beta):return dict(pressure=None,energy=-1.,entropy=0.291560904 if kind.startswith('square') else 0.323065947)
    k=(np.arange(M)+.5)*2*np.pi/M
    if kind.startswith('square'):
        t=np.tanh(beta);dt=1-t*t; C=np.cos(k)[:,None]+np.cos(k)[None,:]
        # stable as sum of positive pieces: (1-t²)²+2t²(2-C)
        Q=(1-t*t)**2+2*t*t*(2-C);dQ=4*t*dt*(t*t-1+2-C)
        P=np.logaddexp(beta,-beta)+.25*np.log(Q).mean();dp=t+.25*(dQ/Q).mean()
    else:
        C=np.cos(k)[:,None]+np.cos(k)[None,:]+np.cos(k[:,None]+k[None,:]);q=np.exp(-4*beta)
        Q=(3+2*C*(1-q)+q*q)/4;dQ=2*q*(C-q)
        P=np.log(2)+beta+.5*np.log(Q).mean();dp=1+.5*(dQ/Q).mean()
    return dict(pressure=float(P),energy=float(-dp),entropy=float(P-beta*dp))

if __name__=='__main__':
    start=time.process_time();rows=[]
    for b in [.5,1.,2.,3.,4.,float('inf')]:
      for kind in ['square_all','square_checker','tri_all','tri_up']:
        ref=exact(kind,b); g=gbp(kind,b)
        for k in [1,2,3,4,5,6,7,8]:
          v=rect(kind,k,b);rows.append(dict(kind=kind,beta=b if np.isfinite(b) else 'inf',method='rect',k=k,**v))
        if kind in ['square_all','tri_all']:
          for p in [False,True]:rows.append(dict(kind=kind,beta=b if np.isfinite(b) else 'inf',method='bp_pair' if p else 'bp',**face_bp(kind,b,p)))
          rows.extend([dict(kind=kind,beta=b if np.isfinite(b) else 'inf',method='gbp',**g),dict(kind=kind,beta=b if np.isfinite(b) else 'inf',method='exact',**ref)])
    out=Path(__file__).with_name('bulk_results.json');out.write_text(json.dumps(dict(rows=rows,cpu_s=time.process_time()-start),indent=2));print('cpu',time.process_time()-start)
    for b in [2.,4.,'inf']:
      print('\nBETA',b)
      for kind in ['square_all','square_checker','tri_all','tri_up']:
        print(kind,[(x.get('k',x['method']),round(x['entropy'],8),round(x['energy'],8)) for x in rows if x['kind']==kind and x['beta']==b])
