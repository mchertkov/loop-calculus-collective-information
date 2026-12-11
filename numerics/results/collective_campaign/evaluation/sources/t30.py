import time
import numpy as np
from scipy.special import logsumexp
import boundary

S=np.array([1.,-1.])

def bits(c):
    return 1.-2.*((np.arange(1<<c)[:,None]>>np.arange(c))&1)

def strip(H,V,h,c,d,phase,pair):
    R,C=h.shape
    l,r=max(0,c-d+1),min(C,c+1+d)
    A,B,f=H[:,l:r-1],V[:,l:r].copy(),h[:,l:r].copy()
    for e,b in ((l-1,l),(r,r-1)):
        if not 0<=e<C: continue
        a=(h[:,e,None]+H[:,min(e,b),None]*S)*S[:,None,None]
        a=a.transpose(1,2,0)  # row, retained spin, exterior spin
        i=0
        while i<R:
            j=i+1
            if j==R or (i==0 and phase):
                f[i,b-l]+=np.mean(S*logsumexp(a[i],axis=1))
                i+=1
                continue
            L=logsumexp(a[i,:,None,:,None]+a[j,None,:,None,:]+V[i,e]*S[:,None]*S[None,:],axis=(2,3))
            f[i,b-l]+=np.mean(L*S[:,None]); f[j,b-l]+=np.mean(L*S[None,:])
            if pair: B[i,b-l]+=np.mean(L*S[:,None]*S[None,:])
            i+=2
    return chain(A,B,f),c-l

def chain(H,V,h):
    s=bits(h.shape[1]); R=len(h)
    z=h@s.T+H@(s[:,:-1]*s[:,1:]).T
    b=np.zeros(len(s)); T=np.empty((R-1,len(s),len(s)))
    for i in range(R-2,-1,-1):
        a=(s*V[i])@s.T+z[i+1]+b
        b=logsumexp(a,axis=1); T[i]=np.exp(a-b[:,None])
    a=z[0]+b; p=np.exp(a-logsumexp(a))
    if not (np.all(p>0) and np.all(T>0)): raise ValueError('strip probabilities underflowed')
    return s,p,T

def ll(model,cols,o):
    s,p,T=model; x=s[:,cols]; a=np.tile(p,(len(o),1)); q=np.zeros(len(o))
    for i in range(o.shape[1]):
        if i: a=a@T[i-1]
        a*=np.all(x[None,:,:]==o[:,i,None,:],axis=2)
        z=a.sum(axis=1); q+=np.log(z); a/=z[:,None]
    return q

def score(model,c,o):
    j=ll(model,[c,c+1],o)
    return j-ll(model,[c],o[:,:,:1])-ll(model,[c+1],o[:,:,1:]),j

def draw(model,c,u):
    s,p,T=model; n,R=u.shape; o=np.empty((n,R,2)); a=np.tile(p,(n,1))
    for i in range(R):
        z=a.cumsum(axis=1); z[:,-1]=1.
        k=(u[:,i,None]>=z).sum(axis=1); o[:,i]=s[k,c:c+2]
        if i+1<R: a=T[i,k]
    return score(model,c,o)[0]

def enum(H,V,h):
    if h.size>16: raise ValueError('physical marginal enumeration limited to 16 spins')
    s=bits(h.size).reshape(-1,*h.shape)
    z=(s*h).sum((1,2))+(s[:,:,:-1]*s[:,:,1:]*H).sum((1,2))+(s[:,:-1]*s[:,1:]*V).sum((1,2))
    return s,np.exp(z-logsumexp(z))

def local(H,V,h,pairs):
    s,p=enum(H,V,h); R,C=h.shape
    def tab(i,j):
        a,b=(s[:,x,y]<0 for x,y in (i,j))
        return np.bincount(2*a+b,weights=p,minlength=4).reshape(2,2)
    m=np.einsum('n,nij->ij',p,s)
    X=np.empty((R,C-1,2,2)); Y=np.empty((R-1,C,2,2))
    for i,j in np.ndindex(R,C-1): X[i,j]=tab((i,j),(i,j+1))
    for i,j in np.ndindex(R-1,C): Y[i,j]=tab((i,j),(i+1,j))
    P=[]
    for v in pairs:
        i,j=(v['i'],v['j']) if isinstance(v,dict) else v
        P.append(dict(i=list(i),j=list(j),probabilities=tab(i,j).tolist()))
    return dict(local=np.stack((1+m,1-m),axis=-1)/2,horizontal=X,vertical=Y,longer=P)

def exact(H,V,h,c,p):
    if len(h)<=16: return boundary.original_cut(H,V,h,c).solve()
    if 'row_cuts' in p and 'col_cuts' in p and len(p['row_cuts'])<=17 and np.count_nonzero(H[:,c])<=16:
        g={k:p[k] for k in ('row_cuts','col_cuts')}
        return boundary.sparse_cut(H,V,h,g,c,rank=None).solve()
    raise ValueError('no supported exact cut')

def toy():
    H=np.array([[1.,1.,0.]]*2); V=np.array([[-1.,.1,0.,0.]]); h=np.zeros((2,4))
    o=bits(4).reshape(-1,2,2); t=np.tanh(1.)
    def g(z): return ((1+z)*np.log1p(z)+(1-z)*np.log1p(-z))/2
    vals=[]
    for pair in (False,True):
        m,c=strip(H,V,h,1,1,0,pair); x,j=score(m,c,o); p=np.exp(j)
        K=np.arctanh(-t**3) if pair else 0.
        parity=np.tanh(.1+K); I=float(p@x); vals.append(I)
        np.testing.assert_allclose(I,2*g(t)-g(t*t*parity),atol=1e-12,rtol=0)
        np.testing.assert_allclose(p@(o[:,:,0]*o[:,:,1]),[t,t],atol=1e-12,rtol=0)
        np.testing.assert_allclose(p@o.reshape(-1,4),0,atol=1e-12,rtol=0)
    s,p=enum(H,V,h); a,b,u,v=s[:,0,1],s[:,1,1],s[:,0,0],s[:,1,0]
    np.testing.assert_allclose([p@(a*b),p@((a*u)*(u*v)*(v*b))],parity,atol=1e-12,rtol=0)
    np.testing.assert_allclose(vals[1],exact(H,V,h,1,{})['I'],atol=1e-12,rtol=0)
    return dict(unary_I=vals[0],cap_I=vals[1],physical_string=float(p@(a*b)))

def solve(H,V,h,task,policy=None):
    p={} if policy is None else policy
    H,V,h=map(lambda x:np.asarray(x,dtype=float),(H,V,h))
    R,C=h.shape
    if H.shape!=(R,C-1) or V.shape!=(R-1,C) or not all(np.isfinite(x).all() for x in (H,V,h)):
        raise ValueError('invalid physical arrays')
    if task not in ('MI','scalar','local','joint','probe'): raise ValueError('unsupported task')
    c=int(p.get('cut_column',C//2-1))
    if task!='local' and not 0<=c<C-1: raise ValueError('invalid cut_column')
    d=int(p.get('depth',1)); n=int(p.get('samples',4096))
    if task=='probe' or (task=='MI' and p.get('cap',False)):
        if d not in (1,2) or not 2<=n<=20000: raise ValueError('unsupported depth or sample count')
        u=np.random.default_rng(p.get('sample_seed',13030)).random((n,R))
        def run(phase,pair):
            start=time.process_time(); model,k=strip(H,V,h,c,d,phase,pair); x=draw(model,k,u)
            return x,dict(I=float(x.mean()),sampling_se=float(x.std(ddof=1)/np.sqrt(n)),cpu_s=time.process_time()-start,row_states=len(model[0]))
        x,out=run(0,True)
        out.update(trace=['phase-0 positive dimer cap; no seam vector'],interval_kind='point estimate; SE for represented law only')
        if task=='MI': return out
        z=dict(toy=toy(),cap=out,depth=d,samples=n)
        for name,phase,pair in [('unary',0,False),('shifted',1,True)]:
            y,a=run(phase,pair); v=y-x
            a.update(delta_vs_cap=float(v.mean()),paired_se=float(v.std(ddof=1)/np.sqrt(n))); z[name]=a
        try:
            start=time.process_time(); z['reference_I']=float(exact(H,V,h,c,p)['I']); z['reference_cpu_s']=time.process_time()-start
        except ValueError as e: z['reference_refusal']=str(e)
        return z
    out=local(H,V,h,p.get('pairs',[])) if task in ('local','joint') else {}
    if task!='local':
        a=exact(H,V,h,c,p)
        if task in ('MI','joint'): out['I']=float(a['I'])
        if task in ('scalar','joint'): out['F']=float(a['F'])
    out.update(trace=['exact physical inference within supported domain'],interval_kind='float64 point estimate')
    return out
