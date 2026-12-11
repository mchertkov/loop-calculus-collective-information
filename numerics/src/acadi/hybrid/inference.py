"""Message-guided proposals and explicit positive residual corrections."""
from dataclasses import dataclass
import math

import networkx as nx
import numpy as np
from scipy.special import expit, logsumexp

from ..factors import Factor
from .factors import Graph, envelope

DEN = 1 << 32


def _axis(values, rank, axis):
    shape = [1]*rank
    shape[axis] = 2
    return np.asarray(values).reshape(shape)


def messages(graph, sweeps, meter, tolerance=0., initial=None):
    """Parallel factor-to-variable sweeps. Arbitrary finite factor scopes are supported."""
    fs = graph.factors
    msg = [np.zeros((len(f.vars),2)) for f in fs]
    if initial is not None:
        if len(initial)!=len(msg) or any(a.shape!=b.shape for a,b in zip(msg,initial)):
            raise ValueError("warm message topology mismatch")
        msg = [np.array(b,copy=True) for b in initial]
    def totals():
        t = {v:np.zeros(2) for v in graph.nodes}
        for f, row in zip(fs,msg):
            for i,v in enumerate(f.vars):
                t[v] += row[i]
        return t
    charge = sum((1+len(f.vars))*f.logv.size for f in fs)
    delta = None
    done = 0
    for _ in range(sweeps):
        meter.charge(charge)
        total = totals()
        new = []
        delta = 0.
        for f,old in zip(fs,msg):
            rank = len(f.vars)
            cavity = [total[v]-old[i] for i,v in enumerate(f.vars)]
            z = f.logv.copy()
            for i,val in enumerate(cavity):
                z += _axis(val,rank,i)
            nxt = old.copy()
            for i in range(rank):
                axes = tuple(j for j in range(rank) if i!=j)
                val = logsumexp(z,axis=axes) - cavity[i]
                val = val - val[0]
                nxt[i] = val
                delta = max(delta, abs(float(val[1]-old[i,1])))
            new.append(nxt)
        msg = new
        done += 1
        if tolerance and delta <= tolerance:
            break
    total = totals()
    degree = dict.fromkeys(graph.nodes,0)
    logz = 0.
    meter.charge(charge)
    for f,row in zip(fs,msg):
        z = f.logv.copy()
        for i,v in enumerate(f.vars):
            degree[v] += 1
            z += _axis(total[v]-row[i],len(f.vars),i)
        logz += float(logsumexp(z))
    logz += sum((1-degree[v])*float(logsumexp(t)) for v,t in total.items())
    return {"logz":logz, "fields":{v:float(t[1]-t[0])/2 for v,t in total.items()},
            "messages":msg, "sweeps":done,"message_change":delta,
            "converged":bool(tolerance and delta is not None and delta<=tolerance)}


def project(graph, pairs=True):
    """First and optionally second Walsh coefficients of each tabulated log factor."""
    h = dict.fromkeys(graph.nodes,0.)
    js = {}
    for f in graph.factors:
        signs = [_axis([-1.,1.],len(f.vars),i) for i in range(len(f.vars))]
        for i,v in enumerate(f.vars):
            h[v] += float(np.mean(f.logv*signs[i]))
            if pairs:
                for j in range(i):
                    edge = tuple(sorted((v,f.vars[j])))
                    js[edge] = js.get(edge,0.) + float(np.mean(f.logv*signs[i]*signs[j]))
    return h,js


@dataclass
class Reference:
    nodes: tuple
    # Topological order of (child, parent or None, integer P(+|parent) numerators)
    rows: list
    logz0: float

    def draw(self, count, rng):
        x = np.zeros((count,len(self.nodes)),dtype=np.int8)
        index = {v:i for i,v in enumerate(self.nodes)}
        for v,p,num in self.rows:
            prob = num[0] if p is None else num[x[:,index[p]]]
            x[:,index[v]] = rng.integers(DEN,size=count,dtype=np.int64) < prob
        return x

    def log_factors(self):
        factors = []
        for v,p,num in self.rows:
            prob = num / DEN
            logs = np.log(np.stack((1.-prob,prob),axis=-1))
            factors.append(Factor((v,) if p is None else (p,v), logs))
        return factors

    def residual(self, graph):
        if self.nodes!=graph.nodes:
            raise ValueError("proposal support differs from target")
        return Graph(graph.factors + [Factor(f.vars,-f.logv) for f in self.log_factors()]
                     + [Factor((),-self.logz0)]).merged()


def reference(graph, mode, fields=None):
    h, js = project(graph,pairs=mode=="forest")
    if fields is not None:
        if set(fields)!=set(h):
            raise ValueError("proposal fields do not match residual nodes")
        h = fields
    if mode=="uniform":
        h = dict.fromkeys(h,0.)
    elif mode not in ("product","forest"):
        raise ValueError("invalid reference family")
    network = nx.Graph()
    network.add_nodes_from(graph.nodes)
    network.add_weighted_edges_from((u,v,abs(j)) for (u,v),j in sorted(js.items()) if j)
    forest = nx.maximum_spanning_tree(network)
    rows = []
    logz0 = 0.
    signs = np.array([-1.,1.])
    for component in nx.connected_components(forest):
        root = min(component)
        tree = nx.bfs_tree(forest,root)
        logs = {v:h[v]*signs for v in tree}
        conditional = {}
        for v in reversed(list(tree)):
            parent = next(iter(tree.predecessors(v)),None)
            if parent is None:
                conditional[v] = (None,np.array([expit(logs[v][1]-logs[v][0])]))
                logz0 += float(logsumexp(logs[v]))
            else:
                j = js[tuple(sorted((v,parent)))]
                t = logs[v][None,:] + j*signs[:,None]*signs[None,:]
                conditional[v] = (parent,expit(t[:,1]-t[:,0]))
                logs[parent] = logs[parent] + logsumexp(t,axis=1)
        for v in tree:
            parent, prob = conditional[v]
            ints = np.clip(np.rint(prob*DEN),1,DEN-1).astype(np.int64)
            rows.append((v,parent,ints))
    return Reference(graph.nodes,rows,logz0)


def importance(ref, residual, count, seed, meter, alpha=.05):
    if not 0<alpha<1 or count<2:
        raise ValueError("invalid sample budget or alpha")
    meter.charge(count*(len(ref.rows)+len(residual.factors)),count*max(1,len(ref.nodes)))
    x = ref.draw(count,np.random.default_rng(seed))
    ratios = residual.evaluate(x)
    logmean = float(logsumexp(ratios)-math.log(count))
    rel = np.exp(ratios-logmean)
    low,high = envelope(residual)
    # Scale by the upper bound to avoid overflow. These endpoints assume exact
    # arithmetic on the effective factors. Verified replay is a separate operation.
    span = -math.expm1(min(0.,low-high))
    radius = span*math.sqrt(math.log(2/alpha)/(2*count))
    mean = math.exp(min(0.,logmean-high))
    lo_scaled = max(math.exp(low-high),mean-radius)
    hi_scaled = min(1.,mean+radius)
    return {"logz":ref.logz0+logmean, "draws":count, "ess":float(count/np.mean(rel**2)),
            "relative_se":float(np.std(rel,ddof=1)/math.sqrt(count)),
            "log_envelope_float":[ref.logz0+low,ref.logz0+high],
            "hoeffding_log_float":[ref.logz0+high+math.log(lo_scaled) if lo_scaled>0 else ref.logz0+low,
                                   ref.logz0+high+math.log(hi_scaled)],
            "alpha":alpha, "uncertainty":"iid Hoeffding evaluated in float64; upstream rounding unchecked"}


def ais(ref, residual, count, levels, seed, meter):
    """AIS on q*exp(beta*Delta), one invariant deterministic-scan Gibbs sweep per bridge."""
    rng = np.random.default_rng(seed)
    n = len(ref.nodes)
    index = {v:i for i,v in enumerate(ref.nodes)}
    base = Graph(ref.log_factors())
    meter.charge(count*max(1,n),count*max(1,n))
    incident = {v:[(f,False) for f in base.factors if v in f.vars]+
                  [(f,True) for f in residual.factors if v in f.vars] for v in ref.nodes}
    work = count*(len(residual.factors)*levels +
                  (levels-1)*sum(2*len(fs) for fs in incident.values()))
    meter.charge(work)
    x = ref.draw(count,rng)
    weights = np.zeros(count)
    for level in range(1,levels+1):
        weights += residual.evaluate(x)/levels
        if level == levels:
            break
        beta = level/levels
        for v, fs in incident.items():
            odds = np.zeros(count)
            for f,is_ratio in fs:
                args = [x[:,index[i]] for i in f.vars]
                pos = f.vars.index(v)
                args[pos] = 1
                hi = f.logv[tuple(args)]
                args[pos] = 0
                odds += (beta if is_ratio else 1.)*(hi-f.logv[tuple(args)])
            x[:,index[v]] = rng.random(count)<expit(odds)
    lm = float(logsumexp(weights)-math.log(count))
    rel = np.exp(weights-lm)
    return {"logz":ref.logz0+lm,"draws":count,"levels":levels,"ess":float(count/np.mean(rel**2)),
            "relative_se":float(np.std(rel,ddof=1)/math.sqrt(count)),
            "uncertainty":"independent AIS paths; floating Gibbs kernels, empirical SE"}


def prediction_features(graph):
    h,js = project(graph)
    neighbor = dict.fromkeys(h,0.)
    for (v,w),j in js.items():
        neighbor[v] += np.tanh(j)*np.tanh(h[w])
        neighbor[w] += np.tanh(j)*np.tanh(h[v])
    return np.array([[h[v],neighbor[v]] for v in graph.nodes]).reshape(-1,2)
