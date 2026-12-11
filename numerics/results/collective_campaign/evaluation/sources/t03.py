import numpy as np
from scipy.special import logsumexp

def solve(H,V,h,task,policy):
    """Exact enumeration for small physical Ising grids; spins ordered +1 first."""
    H=np.asarray(H,dtype=float); V=np.asarray(V,dtype=float); h=np.asarray(h,dtype=float)
    if h.ndim!=2 or H.shape!=(h.shape[0],h.shape[1]-1) or V.shape!=(h.shape[0]-1,h.shape[1]):
        raise ValueError('incompatible H, V, h shapes')
    if not (np.all(np.isfinite(H)) and np.all(np.isfinite(V)) and np.all(np.isfinite(h))): raise ValueError('nonfinite input')
    R,C=h.shape; N=R*C
    if N>22: raise ValueError('exact enumeration limited to 22 spins; refusing rather than returning an uncontrolled approximation')
    if task not in ('MI','scalar','local','joint','probe'): raise ValueError('unsupported task')
    if task=='probe': return {'method':'exact physical-spin enumeration','spins':N,'max_spins':22,'trace':['enumerate physical configurations','normalize Boltzmann weights','contract requested observables'],'interval_kind':'float64 enumeration; not outward-rounded'}
    nconf=1<<N
    # Bit zero represents physical +1.
    states=np.arange(nconf,dtype=np.uint64)
    s=np.where(((states[:,None] >> np.arange(N,dtype=np.uint64))&1)==0,1.0,-1.0).reshape(nconf,R,C)
    E=np.einsum('rc,nrc->n',h,s)
    if C>1: E+=np.einsum('rc,nrc,nr(c+1)->n',H,s[:,:,:-1],s[:,:,1:])
    if R>1: E+=np.einsum('rc,nrc,n(r+1)c->n',V,s[:-1,:,:],s[1:,:,:])
    logw=E-logsumexp(E); p=np.exp(logw); F=float(logsumexp(E))
    mean=np.einsum('n,nrc->rc',p,s)
    local=np.stack(((1+mean)/2,(1-mean)/2),axis=-1)
    def pair(i,j):
        a=s[:,i[0],i[1]]; b=s[:,j[0],j[1]]
        q=np.zeros((2,2));
        for x in (1.,-1.):
            for y in (1.,-1.): q[int(x<0),int(y<0)]=p[(a==x)&(b==y)].sum()
        return q
    horizontal=np.empty((R,max(0,C-1),2,2)); vertical=np.empty((max(0,R-1),C,2,2))
    for r in range(R):
        for c in range(C-1): horizontal[r,c]=pair((r,c),(r,c+1))
    for r in range(R-1):
        for c in range(C): vertical[r,c]=pair((r,c),(r+1,c))
    out={'trace':['exact enumeration of all physical spin configurations','normalized weights in float64'],'interval':None,'interval_kind':'float64 exact enumeration; not outward-rounded','sampling_se':None}
    if task=='scalar': return {'F':F,**out}
    if task=='local': return {'local':local,'horizontal':horizontal,'vertical':vertical,'longer':[],'trace':out['trace'],'interval':None,'interval_kind':out['interval_kind'],'sampling_se':None}
    if task in ('MI','joint'):
        col=policy.get('cut_column')
        if col is None or not 0<=int(col)<=C: raise ValueError('MI requires cut_column in [0,C]')
        col=int(col); left=[r*C+c for r in range(R) for c in range(col)]; right=[r*C+c for r in range(R) for c in range(col,C)]
        def encode(ids):
            if not ids: return np.zeros(nconf,dtype=np.int64)
            return np.sum(((states[:,None]>>np.asarray(ids,dtype=np.uint64))&1).astype(np.int64) * (1<<np.arange(len(ids))),axis=1)
        if len(left)+len(right)>22: raise ValueError('MI table exceeds exact output limit')
        a=encode(left); b=encode(right); tab=np.zeros((1<<len(left),1<<len(right))); np.add.at(tab,(a,b),p)
        pa=tab.sum(1); pb=tab.sum(0); nz=tab>0
        I=float(np.sum(tab[nz]*np.log(tab[nz]/(pa[:,None]*pb[None,:])[nz])))
        out['I']=I
        if task=='MI': return {k:v for k,v in out.items() if k!='F'}
    if task=='joint':
        out.update({'F':F,'local':local,'horizontal':horizontal,'vertical':vertical,'longer':[]})
        for i,j in policy.get('pairs',[]):
            out['longer'].append({'i':list(i),'j':list(j),'probabilities':pair(tuple(i),tuple(j))})
        return out
    raise ValueError('unsupported task')
