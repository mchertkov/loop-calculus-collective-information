"""One separately extensible suffix table per endpoint and per observed alphabet."""
from common_refine import *

class Suffix:
    def __init__(self,seq,left,right,i,positive):
        self.seq,self.left,self.i,self.positive=seq,left,i,positive
        self.q=seq[i].shape[1]
        self.t=right[i+1][None,:]
        self.k=0
        self.hi=self.lo=self.drop=0.
        self.grow()
    def grow(self):
        j=self.i-self.k
        c=self.seq[j]
        temp=(c.reshape(-1,c.shape[-1])@self.t.T).reshape(c.shape[0],-1).T
        self.t=temp/abs(temp).max()
        p=normalized(self.t@self.left[j]).reshape(-1,self.q)
        self.conditional=np.divide(p,p.sum(1,keepdims=True),out=np.zeros_like(p),where=p.sum(1,keepdims=True)>0)
        old=self.hi
        self.hi=cond_entropy(p)
        self.k+=1
        self.drop=max(0.,old-self.hi)
        if self.positive:
            ph=normalized(self.t*self.left[j]).reshape(-1,self.q,c.shape[0])
            self.lo=cond_entropy(ph.transpose(0,2,1).reshape(-1,self.q))
    def cost(self):
        c=self.seq[self.i-self.k]
        return self.q**self.k*c.shape[0]*c.shape[1]*c.shape[2]
    @property
    def gap(self):return max(0.,self.hi-self.lo) if self.positive else self.drop

class Windows:
    def __init__(self,seq,positive):
        if positive and any(c.min()<0 for c in seq):raise ValueError('signed latent indices')
        self.positive=positive;self.groups=[]
        for chain in obs(seq):
            left,right=ends(chain)
            self.groups.append([Suffix(chain,left,right,i,positive) for i in range(len(chain))])
    def fixed(self,k):
        for group in self.groups:
            for s in group:
                while s.k<min(k,s.i+1):s.grow()
    def adaptive(self,tol=.001,cap=8):
        self.fixed(2 if self.positive else 3)
        grow=0
        while True:
            active=[s for group in self.groups for s in group if s.k<=s.i and s.k<cap]
            if self.positive:
                residual=sum(s.gap for g in self.groups for s in g)
            else:
                residual=sum(s.gap for g in self.groups for s in g if s.k<=s.i)
            if not active or residual<=tol:break
            s=max(active,key=lambda s:s.gap/s.cost())
            s.grow();grow+=1
        return grow
    def result(self):
        high=np.array([sum(s.hi for s in group) for group in self.groups])
        low=np.array([sum(s.lo for s in group) for group in self.groups])
        iv=[max(0.,low[0]+low[1]-high[2]), min(high[0],high[1],high[0]+high[1]-low[2])] if self.positive else None
        return dict(I=high[0]+high[1]-high[2],upper=high,lower=low if self.positive else None,
                    interval=iv,orders=[[s.k for s in group] for group in self.groups],
                    live_table_entries=sum(s.t.size for g in self.groups for s in g))
    def scores(self):return dict(I=self.result()['I'],tables=[[s.conditional for s in group] for group in self.groups])

def draw(chain,n,seed,controls=(),candidate_halves=()):
    """Common observed paths, full history indices for variable windows, and optional half likelihoods."""
    rng=np.random.default_rng(seed)
    groups=obs(chain);right=[ends(s)[1] for s in groups]
    states=[np.ones((n,1)) for s in groups]
    codes=np.zeros((3,n),dtype=np.int64);logs=np.zeros((3,n))
    approx=np.zeros((len(controls),3,n));paths=[[],[]]
    for i in range(len(chain)):
        for j in [2,0,1]:
            c=groups[j][i];q=c.shape[1]
            p=states[j]@(c@right[j][i+1]);p/=p.sum(1,keepdims=True)
            if p.min()<0 or not np.isfinite(p).all():raise ValueError('invalid observed conditional')
            if j==2:
                z=(rng.random(n)[:,None]>p.cumsum(1)[:,:-1]).sum(1);choices=(z//2,z%2,z)
            v=choices[j];codes[j]=codes[j]*q+v
            logs[j]+=np.log(p[np.arange(n),v])
            for k,cv in enumerate(controls):
                tab=cv['tables'][j][i]
                approx[k,j]+=np.log(tab.ravel()[codes[j]%tab.size])
            if j<2:paths[j].append(v)
            new=np.zeros((n,c.shape[2]))
            for x in range(q):
                keep=v==x;new[keep]=states[j][keep]@c[:,x,:]
            states[j]=new/np.max(abs(new),axis=1,keepdims=True)
    score=logs[2]-logs[0]-logs[1];out=[]
    for cv,local in zip(controls,approx):
        v=score-local[2]+local[0]+local[1]
        out.append(dict(I=cv['I']+v.mean(),se=v.std(ddof=1)/np.sqrt(n),variance=v.var(ddof=1)))
    # The samplers get ordered physical endpoint observations, never dense physical truth.
    return dict(I=score.mean(),se=score.std(ddof=1)/np.sqrt(n),variance=score.var(ddof=1),cv=out),paths,score

def fixed_scores(chain,k,positive):
    tables=[];upper=[];lower=[];entries=0
    for seq in obs(chain):
        left,right=ends(seq);h=l=0.;cs=[]
        for i in range(len(seq)):
            s=Suffix(seq,left,right,i,positive)
            while s.k<min(k,i+1):s.grow()
            cs.append(s.conditional);h+=s.hi;l+=s.lo;entries=max(entries,s.t.size)
        tables.append(cs);upper.append(h);lower.append(l)
    a,b,x=upper
    return dict(I=a+b-x,interval=[max(0.,lower[0]+lower[1]-x),min(a,b,a+b-lower[2])] if positive else None,
                peak_single_suffix_entries=entries),dict(I=a+b-x,tables=tables)
