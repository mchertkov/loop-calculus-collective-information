"""Public exploratory ACADI MPS stress screen. No hidden cases.
Sequential MPS from accepted 439d6bb scripts/synthesis_readiness/panel.py,
blob 1a6f488c67875f1771b2530723d059f40ab6f115, adapted to rectangular inputs.
Whole-row alternative multiplies full horizontal MPO before QR/SVD.
All times in-process CPU with single-thread BLAS, not Mac cold deployment.
"""
import json,time,argparse
from pathlib import Path
import numpy as np
from strip_window_control import logz,window

def mps(H,V,h,rank,whole=False):
    L,W=h.shape;s=np.array([1.,-1.]);ss=np.outer(s,s);eye=np.eye(2)
    cores=[np.ones((1,2,1)) for _ in range(W)];scale=0.
    for row in range(L):
        for i in range(W):
            a=cores[i]
            if row:a=np.einsum('xy,ayb->axb',np.exp(V[row-1,i]*ss),a)
            a=a*np.exp(h[row,i]*s)[None,:,None]
            if whole:
                if W==1:g=np.ones((1,2,1))
                elif i==0:g=eye[None,:,:]
                elif i==W-1:g=np.exp(H[row,i-1]*ss)[:,:,None]
                else:g=np.exp(H[row,i-1]*ss)[:,:,None]*eye[None,:,:]
                a=np.einsum('asb,lsr->alsbr',a,g).reshape(a.shape[0]*g.shape[0],2,a.shape[2]*g.shape[2])
            cores[i]=a
        for i in range(W-1,0,-1):
            a=cores[i];q,r=np.linalg.qr(a.reshape(a.shape[0],-1).T)
            cores[i]=q.T.reshape(-1,2,a.shape[2]);cores[i-1]=cores[i-1]@r.T
        for i in range(W-1):
            a,b=cores[i:i+2]
            if whole:
                u,d,v=np.linalg.svd(a.reshape(2*a.shape[0],-1),full_matrices=False)
                k=min(rank,len(d));cores[i]=u[:,:k].reshape(a.shape[0],2,k)
                cores[i+1]=np.tensordot(d[:k,None]*v[:k],b,axes=(1,0))
            else:
                pair=np.tensordot(a,b,axes=(2,0))*np.exp(H[row,i]*ss)[None,:,:,None]
                u,d,v=np.linalg.svd(pair.reshape(2*a.shape[0],-1),full_matrices=False)
                k=min(rank,len(d));cores[i]=u[:,:k].reshape(a.shape[0],2,k)
                cores[i+1]=(d[:k,None]*v[:k]).reshape(k,2,b.shape[2])
        norm=np.linalg.norm(cores[-1])
        if norm<=0 or not np.isfinite(norm):raise ArithmeticError('invalid MPS scale')
        cores[-1]/=norm;scale+=np.log(norm)
    z=np.ones(1)
    for a in cores:z=z@a.sum(axis=1)
    if z[0]<=0 or not np.isfinite(z[0]):raise ArithmeticError('nonpositive MPS mass')
    return float(scale+np.log(z[0]))

def model(L,seed,beta,p,kind='iid',field=.25,spread=.15):
    rng=np.random.default_rng(seed);M=2*L*(L-1);u=rng.random(M)
    magn=beta*rng.uniform(1-spread,1+spread,M);signs=np.where(u<p,-1.,1.);h=rng.uniform(-field,field,(L,L))
    if kind=='full':
        signs[:M//2]=1.; signs[M//2:]=np.broadcast_to((-1.)**np.arange(L),(L-1,L)).ravel()
    if kind=='flux':
        # Direct plaquette flux control: H signs +, V signs cumulative products.
        # p is now target probability of negative plaquette, NOT negative bond.
        f=np.where(rng.random((L-1,L-1))<p,-1.,1.); signs[:M//2]=1.
        signs[M//2:]=np.concatenate([np.ones((L-1,1)),np.cumprod(f,axis=1)],axis=1).ravel()
    if kind=='gauge':
        g=rng.choice([-1.,1.],size=(L,L));signs=np.r_[(g[:,:-1]*g[:,1:]).ravel(),(g[:-1]*g[1:]).ravel()];h=h*g
    J=magn*signs
    return J[:M//2].reshape(L,L-1),J[M//2:].reshape(L-1,L),h

def timed(fn,ref,N):
    t=time.process_time()
    try:
        z=fn()
        if not np.isfinite(z):raise ArithmeticError('nonfinite')
        return dict(z=z,err=abs(z-ref)/N,signed=(z-ref)/N,cpu=time.process_time()-t)
    except (ArithmeticError,np.linalg.LinAlgError,ValueError) as e:return dict(error=str(e),cpu=time.process_time()-t)

def controls():
    for L in (2,3,4,5):
        H,V,h=model(L,221,.9,.5);z=logz(H,V,h)
        assert abs(z-logz(V.T,H.T,h.T))<1e-10
        for whole in (False,True):assert abs(mps(H,V,h,2**L,whole)-z)<1e-10
    H,V,h=model(8,221,1.2,0);Hg,Vg,hg=model(8,221,1.2,0,'gauge')
    z=logz(H,V,h);assert abs(logz(Hg,Vg,hg)-z)<1e-10
    for whole in (False,True):assert abs(mps(Hg,Vg,hg,8,whole)-mps(H,V,h,8,whole))<1e-9

def case(L,seed,beta,p,kind='iid',field=.25,spread=.15,extended=False):
    H,V,h=model(L,seed,beta,p,kind,field,spread);N=L*L
    t=time.process_time();z=logz(H,V,h);cpu=time.process_time()-t
    zr=logz(V.T,H.T,h.T);assert abs(zr-z)<1e-8,(L,seed,beta,p,z,zr)
    F=np.sign(H[:-1]*H[1:]*V[:,:-1]*V[:,1:])
    out=dict(L=L,seed=seed,beta=beta,p=p,kind=kind,field=field,spread=spread,frustrated=float(np.mean(F<0)),negative=float(np.mean(np.r_[H.ravel(),V.ravel()]<0)),exact=z,exact_cpu=cpu,ref_delta=zr-z)
    for name,whole in [('seq',False),('row',True)]:
        for r in (8,16) if not extended else (4,8,16,32):out[f'{name}{r}']=timed(lambda:mps(H,V,h,r,whole),z,N)
        if extended:out[f'{name}8_transpose']=timed(lambda:mps(V.T,H.T,h.T,8,whole),z,N)
    for height in (4,8):out[f'window{height}']=timed(lambda:window(H,V,h,height//2),z,N)
    return out

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['screen','extension','flux'],default='screen');parser.add_argument('--start',type=int,default=0);parser.add_argument('--stop',type=int,default=999);args=parser.parse_args()
    controls();t=time.process_time();rows=[];dest=Path(__file__).parent/(args.phase+f'_{args.start}.json')
    if args.phase=='screen':
        jobs=[(16,seed,b,p,'iid',.25,.15,False) for b in (.55,.75,1.,1.5,2.,3.) for p in (0.,.05,.15,.25,.35,.5) for seed in (110101,110102,110103)]
    elif args.phase=='extension':
        jobs=[(18,seed,b,p,'iid',.25,.15,True) for b in (.75,1.5,2.,3.) for p in (.15,.35,.5) for seed in (110201,110202)]
        jobs += [(16,seed,b,.5,'full',.25,.15,True) for b in (1.,1.5,2.,3.) for seed in (110201,110202)]
        jobs += [(16,seed,b,.5,'iid',.10,0.,True) for b in (1.5,2.,3.) for seed in (110201,110202)]
    else:
        jobs=[(18,seed,b,p,'flux',.10,.02,True) for b in (1.5,2.5,3.5) for p in (.5,.75,1.) for seed in (110301,110302)]
        jobs += [(20,seed,b,p,'flux',.10,.02,True) for b,p in ((2.5,.75),(2.5,1.),(3.5,1.)) for seed in (110301,110302)]
    jobs=jobs[args.start:args.stop]
    for i,job in enumerate(jobs):
        rows.append(case(*job))
        if (i+1)%3==0 or i+1==len(jobs):
            dest.write_text(json.dumps(dict(phase=args.phase,rows=rows,process_cpu=time.process_time()-t),indent=2))
    print('tiny full-rank and spin-gauge checks passed;',len(rows),'cases;',time.process_time()-t,'CPU s',dest,flush=True)
if __name__=='__main__':main()
