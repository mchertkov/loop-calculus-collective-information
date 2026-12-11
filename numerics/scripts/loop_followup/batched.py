"""Exact conditional tiles with cut-specific fields and shared marked rectangle sweeps."""
from lab import ROOT
from dressed import np,PortBP
from rectangle import rectangles,oriented,joined
from regions import BITS
from collections import defaultdict
import time


def solve(a,k,env=None,x=None,adapt=True):
    start=time.process_time()
    if k<2:raise ValueError("adjacent tiles must have covering count one")
    if adapt and x is not None:raise ValueError("BP adjoint requires the calibrated field")
    env=PortBP(a) if env is None else env
    b=env.bank;nr,nc=b.nr,b.nc
    # The sparse bank deliberately removes all omitted edges. Dense inputs require a Taylor jet.
    from dense import reference
    retained,_,_=reference(a)
    if any(np.any(u!=v) for u,v in zip(a[:2],retained)):raise ValueError("sparse-port domain required")
    x=env.x if x is None else np.asarray(x)
    if x.shape!=env.x.shape or not np.isfinite(x).all():raise ValueError("invalid boundary fields")
    t1=time.process_time()
    size=nr*nc
    raw=np.stack([b.tiles[idx].raw.reshape(16,16) for idx in np.ndindex(nr,nc)])
    inbox=np.stack([env.inbox[idx] for idx in np.ndindex(nr,nc)])
    fields=np.r_[x,0.][inbox]
    sides=(np.arange(16)[:,None]>>np.arange(4))&1
    weights=np.exp((sides[None,:,:]*fields[:,None,:])@BITS.T)
    T=(weights@raw).reshape(size,16,2,2,2,2)
    F=b.base+b.logH.sum()+b.logV.sum()
    ps=np.zeros((size,16));boundary=np.zeros((size,4))
    pair_env=defaultdict(lambda:np.zeros(64))
    groups=rectangles(nr,nc,k);t2=time.process_time()
    for (r,c),parts in groups.items():
        if max(c,r)>18:raise ValueError("rectangle frontier exceeds 18")
        chunk=max(1,min(128,1000000//(r*c*2**max(r,c))))
        ri,ci=np.indices((r,c))
        mask=(ri==0).astype(int)+2*(ri==r-1)+4*(ci==0)+8*(ci==c-1)
        for first in range(0,len(parts),chunk):
            starts=np.array(parts[first:first+chunk])
            N=len(starts);tile=(starts[:,0,None,None]+ri)*nc+starts[:,1,None,None]+ci
            tensors=T[tile,mask].reshape(N*r,c,2,2,2,2)
            ori=np.c_[np.arange(N)*r,np.zeros(N,int),starts[:,2]]
            single=np.zeros_like(tensors)
            horizontal=np.zeros((N*r,c,2,2,4,4));vertical=np.zeros((c,N*r,2,2,4,4))
            F+=oriented(tensors,None,ori,r,c,single,horizontal,None)
            if r>1:
                oriented(tensors.transpose(1,0,4,5,2,3),None,ori[:,[1,0,2]],c,r,None,vertical,None)
            e=single.reshape(N,r,c,16)
            mass=weights[tile,mask]*(raw[tile]@e[...,None])[...,0]
            np.add.at(ps,tile.ravel(),mass.reshape(-1,16))
            scores=(mass@BITS)*sides[mask]
            np.add.at(boundary,tile.ravel(),scores.reshape(-1,4))
            for axis,E,part,ma,mb in [
                (0,horizontal.reshape(N,r,c,64)[:,:,:-1],tile[:,:,:-1],mask[:,:-1],mask[:,1:]),
                (1,vertical.reshape(c,N,r,64).transpose(1,2,0,3)[:,:-1],tile[:,:-1],mask[:-1],mask[1:])]:
                for bidx in range(N):
                    for u,m,n,v in zip(part[bidx].flat,ma.flat,mb.flat,E[bidx].reshape(-1,64)):
                        pair_env[axis,u,m,n]+=v
    t3=time.process_time();h=a[2];out=dict(F=F,m=np.zeros_like(h),qH=np.zeros_like(a[0]),qV=np.zeros_like(a[1]))
    marks={}
    for (i,j),q in b.tiles.items():
        u=i*nc+j;r,s=b.rows[i:i+2];c,d=b.cols[j:j+2]
        for name,v,ix in [('m',q.m,np.s_[r:s,c:d]),('qH',q.hbond,np.s_[r:s,c:d-1]),('qV',q.vbond,np.s_[r:s-1,c:d])]:
            out[name][ix]=np.tensordot(ps[u],v,axes=1)
    def side(u,mask,side):
        key=(u,mask,side)
        if key not in marks:
            q=b.tiles[divmod(u,nc)]
            spins=(q.m[:,:,-1],q.m[:,:,0],q.m[:,-1,:],q.m[:,0,:])[side]
            y=((spins.T*weights[u,mask])@raw[u]).reshape(-1,2,2,2,2)
            marks[key]=y if side<2 else y.transpose(0,3,4,1,2)
        return marks[key]
    for (axis,u,m,n),e in pair_env.items():
        i,j=divmod(u,nc);r,s=b.rows[i:i+2];c,d=b.cols[j:j+2]
        v=u+(nc if axis else 1)
        z=joined(side(u,m,2*axis),side(v,n,2*axis+1))
        target=out['qV'][s-1,c:d] if axis else out['qH'][r:s,d-1]
        target+=z.reshape(len(target),64)@e
    source=np.zeros_like(x); valid=inbox>=0;source[inbox[valid]]=boundary[valid]
    t4=time.process_time()
    if adapt:env.adjoint(source,out)
    out.update(boundary_gradient=source,times=dict(calibration=t1-start,planning=t2-t1,
               sweeps_including_reverse=t3-t2,physical_marks=t4-t3,adjoint=time.process_time()-t4))
    return out
