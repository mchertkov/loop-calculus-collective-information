import math
import time
import numpy as np
import public_t16_syntax as ex


def _prepare(H,V,h,task,p):
    R,C=h.shape
    b=int(p.get('tile',4))
    if b<1: raise ValueError('tile must be positive')
    rr=ex._cuts(R,p.get('row_cuts'),b)
    cc=ex._cuts(C,p.get('col_cuts'),b)
    nr,nc=len(rr)-1,len(cc)-1
    br=[[np.flatnonzero(H[rr[i]:rr[i+1],cc[j+1]-1]) for j in range(nc-1)] for i in range(nr)]
    bd=[[np.flatnonzero(V[rr[i+1]-1,cc[j]:cc[j+1]]) for j in range(nc)] for i in range(nr-1)]
    specs=[]; dims=[]
    for i in range(nr):
        r,s=rr[i:i+2]; n=s-r
        line=[]; dl=[]
        for j in range(nc):
            c,d=cc[j:j+2]; w=d-c
            if n>int(p.get('local_height',8)) or w>int(p.get('local_width',6)):
                raise ex.Cap('local tile exceeds size cap')
            L=[(k,0,0.) for k in br[i][j-1]] if j else []
            A=[(k,w-1,H[r+k,d-1]) for k in br[i][j]] if j+1<nc else []
            U=[(0,k,0.) for k in bd[i-1][j]] if i else []
            D=[(n-1,k,V[s-1,c+k]) for k in bd[i][j]] if i+1<nr else []
            sides=(L,A,U,D); bits=tuple(map(len,sides))
            if max(bits)>int(p.get('side_cap',1)) or sum(bits)>int(p.get('leg_bits',8)):
                raise ex.Cap('too many active seam edges')
            line.append(sides); dl.append(tuple(1<<v for v in bits))
        specs.append(line); dims.append(dl)
    cap=int(p.get('max_states',4096))

    def make_plans(width):
        intervals=[(a,a+width,1) for a in range(nc-width+1)]
        intervals.extend((a,a+width-1,-1) for a in range(1,nc-width+1))
        plans=[]
        for a,b,s in intervals:
            ds=[[(1 if j==a else l,1 if j==b-1 else r,u,d)
                 for j,(l,r,u,d) in enumerate(row[a:b],a)] for row in dims]
            lays=[ex._layout(row,cap) for row in ds]
            pair={}
            if task=='full':
                for i in range(nr-1):
                    if any(len(bd[i][j])<cc[j+1]-cc[j] for j in range(a,b)):
                        pair[i]=ex._layout([(l*L,r*R,u,D) for (l,r,u,d),(L,R,U,D) in zip(ds[i],ds[i+1])],cap)
            plans.append((a,b,s,lays,pair))
        return plans

    requested=int(p.get('width',3))
    if requested<2 and nc>1: raise ValueError('width must be at least two')
    width=min(max(1,requested),nc)
    rejected=0
    while True:
        try:
            plans=make_plans(width)
            break
        except ex.Cap:
            if width<=2 or not p.get('shrink_to_fit',False): raise
            width-=1; rejected+=1
    return rr,cc,br,bd,specs,plans,width,rejected


def _project(A,left,right):
    if left: A=A.sum(axis=-4,keepdims=True)
    if right: A=A.sum(axis=-3,keepdims=True)
    return A


def _eval(H,V,h,task,p):
    rr,cc,br,bd,specs,plans,width,rejected=_prepare(H,V,h,task,p)
    nr,nc=len(rr)-1,len(cc)-1
    bases={}; variants={}; scales={}; builds=0
    cache=bool(p.get('cache',True))

    def get(i,j,left,right):
        nonlocal builds
        key=(i,j); vk=(i,j,left,right)
        if vk in variants: return variants[vk]
        if key in bases:
            t,m=bases[key]
        else:
            r,s=rr[i:i+2]; c,d=cc[j:j+2]
            t,z,m=ex._local(H[r:s,c:d-1],V[r:s-1,c:d],h[r:s,c:d],specs[i][j],task)
            scales[key]=float(z); builds+=1
            if cache: bases[key]=(t,m)
        if left or right:
            t=_project(t,left,right)
            if m is not None: m=tuple(_project(x,left,right) for x in m)
        if cache: variants[vk]=(t,m)
        return t,m

    out={}
    if task!='F': out['m']=np.zeros_like(h)
    if task=='full': out.update(qH=np.zeros_like(H),qV=np.zeros_like(V))
    logs=[]
    for a,b,sgn,lays,pairs in plans:
        T=[]; M=[]; aa=[np.ones(1)]
        for i in range(nr):
            cells=[get(i,j,j==a and a>0,j==b-1 and b<nc) for j in range(a,b)]
            tr,mr=map(list,zip(*cells)); T.append(tr); M.append(mr)
            x,z=ex._normalize(ex._push(tr,lays[i],aa[-1]),True)
            aa.append(x); logs.append(sgn*z)
        if task=='F': continue
        bb=[None]*nr+[np.ones(1)]
        for i in range(nr-1,-1,-1):
            r,s=rr[i:i+2]
            f=ex._push(T[i],lays[i],aa[i],True)
            g=ex._pull(T[i],lays[i],bb[i+1],True)
            bb[i],_=ex._normalize(g[0].ravel(),False)
            for k,j in enumerate(range(a,b)):
                c,d=cc[j:j+2]; t=T[i][k]; m=M[i][k]
                e=ex._env(f[k],g[k+1],t.shape); z=float(np.sum(e*t))
                out['m'][r:s,c:d]+=sgn*ex._moment(m[0],e,z)
                if task!='full': continue
                out['qH'][r:s,c:d-1]+=sgn*ex._moment(m[1],e,z)
                out['qV'][r:s-1,c:d]+=sgn*ex._moment(m[2],e,z)
                if i+1<nr:
                    out['qV'][s-1,c+bd[i][j]]+=sgn*ex._moment(m[4],e,z)
                if j+1<b:
                    out['qH'][r+br[i][j],d-1]+=sgn*ex._moment(m[3],e,z)
                    iz=np.flatnonzero(H[r:s,d-1]==0.)
                    if len(iz):
                        t2=ex._horizontal(t,T[i][k+1]); e2=ex._env(f[k],g[k+2],t2.shape)
                        x=ex._horizontal(m[0][iz,-1],M[i][k+1][0][iz,0])
                        out['qH'][r+iz,d-1]+=sgn*ex._moment(x,e2,float(np.sum(e2*t2)))
        for i,lay in pairs.items():
            t2=[ex._vertical(x,y) for x,y in zip(T[i],T[i+1])]
            f=ex._push(t2,lay,aa[i],True); g=ex._pull(t2,lay,bb[i+2],True)
            s=rr[i+1]
            for k,j in enumerate(range(a,b)):
                c,d=cc[j:j+2]; iz=np.flatnonzero(V[s-1,c:d]==0.)
                if len(iz):
                    e=ex._env(f[k],g[k+1],t2[k].shape)
                    x=ex._vertical(M[i][k][0][-1,iz],M[i+1][k][0][0,iz])
                    out['qV'][s-1,c+iz]+=sgn*ex._moment(x,e,float(np.sum(e*t2[k])))
    out['F']=math.fsum(list(scales.values())+logs)
    return out,{'local_builds':builds,'width':width,'rejected_widths':rejected,'windows':len(plans)}


def _run(H,V,h,task,p):
    axis=int(p.get('axis',0))
    if axis==0: return _eval(H,V,h,task,p)
    if axis!=1: raise ValueError('axis must be 0 or 1')
    pp=dict(p,row_cuts=p.get('col_cuts'),col_cuts=p.get('row_cuts'))
    out,info=_eval(V.T,H.T,h.T,task,pp)
    if 'm' in out: out['m']=out['m'].T
    if 'qH' in out: out['qH'],out['qV']=out['qV'].T,out['qH'].T
    return out,info


def _errors(out,ref,H,V,tag):
    z={'F_per_site_'+tag:abs(out['F']-ref['F'])/out['m'].size}
    z['m_mae_'+tag]=float(np.mean(np.abs(out['m']-ref['m'])))
    dH=np.abs(out['qH']-ref['qH']); dV=np.abs(out['qV']-ref['qV'])
    d=np.r_[dH.ravel(),dV.ravel()]; zero=np.r_[dH[H==0.],dV[V==0.]]
    if d.size: z.update({'q_mae_'+tag:float(d.mean()),'q_max_'+tag:float(d.max())})
    if zero.size: z['zero_q_mae_'+tag]=float(zero.mean())
    return z


def solve(H,V,h,task,policy):
    H,V,h=(np.asarray(x,dtype=np.float64) for x in (H,V,h))
    p={} if policy is None else dict(policy)
    if task in ('F','Fm','full'): return _run(H,V,h,task,p)[0]
    if task=='Cv':
        v=np.asarray(p['v'],dtype=np.float64)
        if v.shape!=h.shape: raise ValueError('v must match h')
        norm=float(np.max(np.abs(v)))
        if norm==0.: return {'Cv':np.zeros_like(h)}
        step=float(p.get('step',1e-4))/norm
        if step<=0.: raise ValueError('step must be positive')
        m1=_run(H,V,h+step*v,'Fm',p)[0]['m']
        m0=_run(H,V,h-step*v,'Fm',p)[0]['m']
        return {'Cv':(m1-m0)/(2*step)}
    if task!='probe': raise NotImplementedError(task)
    source=None
    if p.get('zero_source_control',False):
        H=H.copy()
        cc=ex._cuts(h.shape[1],p.get('col_cuts'),int(p.get('tile',4)))
        if len(cc)<3: raise ValueError('zero source control needs a horizontal seam')
        source=(0,cc[1]-1); H[source]=0.
    t=time.process_time(); out,z=_run(H,V,h,'full',dict(p,cache=True)); z['cached_cpu_s']=time.process_time()-t
    t=time.process_time(); other,k=_run(H,V,h,'full',dict(p,cache=False)); z['uncached_cpu_s']=time.process_time()-t
    z['uncached_local_builds']=k['local_builds']; z.update(_errors(out,other,H,V,'uncached'))
    if min(h.shape)<=8:
        from functional import transfer
        ref=dict(zip(('F','m','qH','qV'),transfer(H,V,h)))
        z.update(_errors(out,ref,H,V,'physical_exact'))
    elif p.get('exact_control',False):
        ep=dict(p,strict=True,max_states=int(p.get('exact_max_states',524288)))
        t=time.process_time(); ref=ex.solve(H,V,h,'full',ep); z['exact_cpu_s']=time.process_time()-t
        z.update(_errors(out,ref,H,V,'coarse_exact'))
    if source is not None:
        for n,eps in enumerate((1e-4,1e-5)):
            hp=H.copy(); hm=H.copy(); hp[source]+=eps; hm[source]-=eps
            deriv=(_run(hp,V,h,'F',p)[0]['F']-_run(hm,V,h,'F',p)[0]['F'])/(2*eps)
            z['zero_source_fd_error_'+str(n)]=abs(float(deriv-out['qH'][source]))
    return z
