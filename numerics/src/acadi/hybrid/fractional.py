"""Binary fractional BP on positive unary/pair log tables (Behjoo–Chertkov v4)."""
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.special import logsumexp

from ..factors import Factor
from .factors import Graph
from .inference import DEN, Reference

SPIN = np.array([-1., 1.])


def tree_appearances(n, edges, meter):
    """Exact integer appearances in an explicit equal mixture of spanning forests.

    Force each edge into one Kruskal tree by considering it first. A fixed
    permutation of the remaining edges avoids systematically starving late edges.
    """
    m = len(edges)
    meter.charge(max(1,m*(m+n+1)))
    counts = np.zeros(m,dtype=np.int64)
    rng = np.random.default_rng(0)
    for first in range(m):
        sets = nx.utils.UnionFind(range(n))
        for k in [first,*rng.permutation(m)]:
            i,j = edges[k]
            if sets[i] != sets[j]:
                sets.union(i,j)
                counts[k] += 1
    return counts, max(m,1)


def parameters(graph):
    """Walsh decomposition retains all constants and arbitrary axis orders."""
    nodes = graph.nodes
    index = {v:k for k,v in enumerate(nodes)}
    h = np.zeros(len(nodes))
    pairs = {}
    scalar = 0.
    for f in graph.factors:
        if len(f.vars)>2:
            raise ValueError("fractional BP requires unary/pair residual scopes")
        scalar += float(np.mean(f.logv))
        if f.vars:
            i = index[f.vars[0]]
            h[i] += float(np.mean(f.logv*(SPIN if len(f.vars)==1 else SPIN[:,None])))
        if len(f.vars)==2:
            j = index[f.vars[1]]
            h[j] += float(np.mean(f.logv*SPIN))
            key = tuple(sorted((i,j)))
            pairs[key] = pairs.get(key,0.)+float(np.mean(f.logv*np.outer(SPIN,SPIN)))
    edges = sorted(pairs)
    return scalar,h,edges,np.array([pairs[e] for e in edges])


@dataclass
class Fractional:
    graph: Graph
    lam: float
    leading: float
    log_nodes: np.ndarray
    log_edges: np.ndarray
    log_ratio: Graph
    proposal: Reference
    messages: np.ndarray
    metrics: dict


def solve(graph, lam, sweeps, tolerance, meter, initial=None, damping=.5):
    if not 0<=lam<=1 or not 0<=damping<1 or sweeps<0 or tolerance<0:
        raise ValueError("invalid fractional iteration controls")
    constant,h,edges,j = parameters(graph)
    n,m = len(h),len(edges)
    counts,den = tree_appearances(n,edges,meter)
    r = lam+(1-lam)*counts/den
    ends = np.asarray(edges,dtype=int).reshape(m,2)
    u,v = ends.T
    msg = np.zeros((m,2)) if initial is None else np.array(initial,copy=True)
    if msg.shape!=(m,2) or not np.isfinite(msg).all():
        raise ValueError("incompatible message initialization")
    def cavities():
        total = h.copy()
        np.add.at(total,u,r*msg[:,1])
        np.add.at(total,v,r*msg[:,0])
        return total, total[ends]-msg[:,::-1]
    def fixed_update(c):
        a = c+j[:,None]/r[:,None]
        b = c-j[:,None]/r[:,None]
        return .5*(np.logaddexp(a,-a)-np.logaddexp(b,-b))
    done = 0
    while True:
        meter.charge(12*(m+n+1),max(2,4*m))
        total,c = cavities()
        update = fixed_update(c)
        delta = float(np.max(np.abs(update-msg),initial=0))
        if delta<=tolerance or done==sweeps:
            break
        msg = damping*msg+(1-damping)*update
        done += 1
    ln = total[:,None]*SPIN
    ln -= logsumexp(ln,axis=1,keepdims=True)
    le = ((j/r)[:,None,None]*np.outer(SPIN,SPIN)+c[:,0,None,None]*SPIN[:,None]+
          c[:,1,None,None]*SPIN)
    le -= logsumexp(le,axis=(1,2),keepdims=True)
    bn,be = np.exp(ln),np.exp(le)
    discrepancy = max(np.max(abs(be.sum(axis=2)-bn[u]),initial=0.),
                      np.max(abs(be.sum(axis=1)-bn[v]),initial=0.))
    # General entropy form remains well-defined off stationarity.
    node_c = np.ones(n)
    np.add.at(node_c,u,-r)
    np.add.at(node_c,v,-r)
    entropy = -np.sum(node_c[:,None]*bn*ln)-np.sum(r[:,None,None]*be*le)
    energy = np.sum(h*(bn@SPIN))+np.sum(j*np.sum(be*np.outer(SPIN,SPIN),axis=(1,2)))
    leading = float(constant+energy+entropy)
    log_ratio = Graph([Factor((graph.nodes[i],graph.nodes[k]),r[t]*(
        le[t]-ln[i,:,None]-ln[k,None,:])) for t,(i,k) in enumerate(edges)]+
        [Factor((node,),np.zeros(2)) for node in graph.nodes])
    nums = np.clip(np.rint(bn[:,1]*DEN),1,DEN-1).astype(np.int64)
    q = Reference(graph.nodes,[(node,None,nums[t:t+1]) for t,node in enumerate(graph.nodes)],leading)
    # Multipliers cancel all nonconstant Walsh coefficients for these beliefs even
    # before convergence. The variational scale can still differ from the normalizer.
    zero = np.zeros((1,n),dtype=np.int8)
    defect = float(graph.evaluate(zero)[0]-leading-ln[:,0].sum()-log_ratio.evaluate(zero)[0])
    metrics = dict(lambda_value=lam,sweeps=done,stationarity=delta,overlap=float(discrepancy),
                   converged=bool(delta<=tolerance and discrepancy<=max(tolerance,1e-14)),
                   tree_counts=counts.tolist(),tree_denominator=den,edges=edges,
                   reconstruction_offset_float=defect)
    return Fractional(graph,lam,leading,ln,le,log_ratio,q,msg,metrics)
