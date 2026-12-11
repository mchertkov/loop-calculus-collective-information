"""Exact open-boundary rectangular-grid transfer matrix for logZ, means, samples.
The algorithm is exact in real arithmetic and stable in log space; numeric roundoff is not interval-certified.
"""
from dataclasses import dataclass
from scipy.special import logsumexp
import numpy as np

@dataclass
class RowResult:
    logz: float
    means: np.ndarray
    forward: np.ndarray
    local: np.ndarray
    vertical: np.ndarray
    states: np.ndarray

class GridTransfer:
    def __init__(self, side, edges, fields, index_offset=0):
        self.side=side;self.offset=index_offset
        self.fields=np.asarray(fields,float)
        if self.fields.size!=side*side: raise ValueError('field length')
        z=np.arange(2**side,dtype=np.int64)
        self.states=2*((z[:,None]>>np.arange(side))&1)-1
        self.horiz=np.zeros((side,side-1));self.vert=np.zeros((side-1,side))
        for i,j,v in edges:
            i-=index_offset;j-=index_offset
            r,c=divmod(i,side);rr,cc=divmod(j,side)
            if r==rr and abs(c-cc)==1:self.horiz[r,min(c,cc)]=v
            elif c==cc and abs(r-rr)==1:self.vert[min(r,rr),c]=v
            else:raise ValueError('not a grid edge')
        self.base=(self.states @ self.fields.reshape(side,side).T).T
        self.base+=np.einsum('rc,ac,ac->ra',self.horiz,self.states[:,:-1],self.states[:,1:])
        self.trans=[(self.states*self.vert[r]) @ self.states.T for r in range(side-1)]
        self.calls=0
    def compute(self, fixed=None):
        self.calls+=1
        side=self.side;S=self.states.shape[0];ls=self.base.copy()
        if fixed:
            for node,s in fixed.items():
                r,c=divmod(node-self.offset,side)
                if r<0 or r>=side:raise ValueError('fixed node out of block')
                ls[r,self.states[:,c]!=s]=-np.inf
        F=np.empty((side,S));F[0]=ls[0]
        for r in range(1,side):F[r]=ls[r]+logsumexp(F[r-1,:,None]+self.trans[r-1],axis=0)
        logz=float(logsumexp(F[-1]))
        if not np.isfinite(logz):raise ValueError('impossible boundary')
        B=np.zeros_like(F)
        for r in range(side-2,-1,-1):
            B[r]=logsumexp(self.trans[r]+ls[r+1][None,:]+B[r+1][None,:],axis=1)
        probs=np.exp(F+B-logz)
        means=probs @ self.states
        return RowResult(logz,means.reshape(-1),F,ls,np.asarray(self.trans),self.states)
    def sample(self,result,rng):
        spins=np.empty(self.side,dtype=int)
        p=np.exp(result.forward[-1]-logsumexp(result.forward[-1]))
        spins[-1]=rng.choice(len(p),p=p)
        for r in range(self.side-2,-1,-1):
            lp=result.forward[r]+result.vertical[r,:,spins[r+1]]
            p=np.exp(lp-logsumexp(lp));spins[r]=rng.choice(len(p),p=p)
        return result.states[spins].reshape(-1).copy()
