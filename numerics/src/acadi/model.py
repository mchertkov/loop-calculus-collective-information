"""Ising model and modular 2x2 family. Couplings absorb inverse temperature beta.

log w(s)=sum_(i,j) J_ij s_i s_j + sum_i h_i s_i, s_i in {-1,+1}.
Four LxL blocks are joined by `ports_per_interface` sparse interblock edges.
"""
from dataclasses import dataclass
import numpy as np

@dataclass
class Ising:
    n: int
    edges: list[tuple[int,int,float]]
    fields: np.ndarray
    positions: np.ndarray | None = None
    block_id: np.ndarray | None = None
    interface: list[tuple[int,int,float]] | None = None
    side: int | None = None
    seed: int = 0
    def energy_logweight(self, spins):
        spins=np.asarray(spins)
        z=spins @ self.fields
        for i,j,v in self.edges: z=z+v*spins[...,i]*spins[...,j]
        return z
    def neighbors(self):
        nb=[[] for _ in range(self.n)]
        for i,j,v in self.edges:
            nb[i].append((j,v)); nb[j].append((i,v))
        return nb


def modular_ising(side=6, ports_per_interface=1, seed=1, regime='mixed', field_scale=.15,
                  interface_scale=.55, block_seed=None):
    """A family of related tasks: block_seed freezes internal blocks, seed changes interfaces.
    Ports are at distinct rows/columns near the center of each interface.
    Edges across boundaries are only at the designated ports.
    """
    if side<2 or ports_per_interface<1 or ports_per_interface>side:
        raise ValueError('invalid side or interface width')
    rng=np.random.default_rng(seed); local=np.random.default_rng(seed if block_seed is None else block_seed)
    n=4*side*side
    bid=np.zeros(n,int); positions=np.zeros((n,2),int)
    def idx(b,r,c): return b*side*side+r*side+c
    for b in range(4):
        by,bx=divmod(b,2)
        for r in range(side):
            for c in range(side):
                i=idx(b,r,c);bid[i]=b;positions[i]=(by*(side+2)+r,bx*(side+2)+c)
    fields=local.normal(0,field_scale,size=n)
    internal=[]
    for b in range(4):
        for r in range(side):
            for c in range(side):
                for rr,cc in ((r+1,c),(r,c+1)):
                    if rr>=side or cc>=side:continue
                    if regime=='ferro': j=float(local.uniform(.2,.8))
                    elif regime=='weak': j=float(local.normal(0,.12))
                    elif regime=='mixed': j=float(local.normal(.35,.36))
                    elif regime=='frustrated':j=float(local.choice([-1,1])*local.uniform(.25,.9))
                    else:raise ValueError(regime)
                    internal.append((idx(b,r,c),idx(b,rr,cc),j))
    pts=np.unique(np.round(np.linspace(0,side-1,ports_per_interface+2)[1:-1]).astype(int))
    if len(pts)!=ports_per_interface:
        pts=np.arange(ports_per_interface)
    interfaces=[]
    for b1,b2,direction in [(0,1,'h'),(2,3,'h'),(0,2,'v'),(1,3,'v')]:
        for t in pts:
            if direction=='h':i,j=idx(b1,int(t),side-1),idx(b2,int(t),0)
            else:i,j=idx(b1,side-1,int(t)),idx(b2,0,int(t))
            interfaces.append((i,j,float(rng.normal(0,interface_scale))))
    return Ising(n,internal+interfaces,fields,positions,bid,interfaces,side,seed)


def small_grid(side=3,seed=4,regime='mixed',zero_field=False):
    rng=np.random.default_rng(seed);n=side*side
    edges=[]
    for r in range(side):
        for c in range(side):
            for rr,cc in ((r+1,c),(r,c+1)):
                if rr>=side or cc>=side:continue
                j=float(rng.uniform(.2,.9) if regime=='ferro' else rng.normal(.15,.5))
                edges.append((r*side+c,rr*side+cc,j))
    h=np.zeros(n) if zero_field else rng.normal(0,.23,n)
    positions=np.array([(i//side,i%side) for i in range(n)])
    return Ising(n,edges,h,positions)
