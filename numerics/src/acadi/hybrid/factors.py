"""Explicit finite positive log-factor graphs, bounded elimination and positive gauges."""
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from ..factors import Factor, combine, eliminate_one, order_minfill
from ..minibucket import model_factors
from ..workflow import digest
from ..workflow_factors import BudgetExceeded, Table


@dataclass
class Graph:
    factors: list

    def __post_init__(self):
        if any(len(set(f.vars)) != len(f.vars) or not np.isfinite(f.logv).all() for f in self.factors):
            raise ValueError("expected finite, positive tabulated factors on distinct binary axes")
        self.nodes = tuple(sorted({v for f in self.factors for v in f.vars}))

    @classmethod
    def from_model(cls, model):
        return cls(model_factors(model))

    def evaluate(self, bits):
        bits = np.asarray(bits)
        if bits.ndim != 2 or bits.shape[1] != len(self.nodes):
            raise ValueError("assignment columns must match sorted residual nodes")
        columns = {v: j for j,v in enumerate(self.nodes)}
        result = np.zeros(len(bits))
        for f in self.factors:
            result += f.logv[tuple(bits[:, columns[v]] for v in f.vars)]
        return result

    def merged(self):
        groups = {}
        for f in self.factors:
            groups.setdefault(tuple(sorted(f.vars)), []).append(f)
        return Graph([combine(group) for group in groups.values()])


def _numeric_key(v, factors):
    h = sha256(f"positive-bucket-v1/{v}".encode())
    for f in factors:
        h.update(json.dumps(f.vars).encode())
        h.update(f.logv.astype("<f8",copy=False).tobytes())
    return h.hexdigest()


def partial(graph, selected, meter, cache, reuse=True):
    selected = tuple(selected)
    if len(set(selected)) != len(selected) or not set(selected) <= set(graph.nodes):
        raise ValueError("invalid elimination subset")
    fs = list(graph.factors)
    pending = {}
    pending_size = 0
    order_key = digest(["partial-order-v1", [f.vars for f in fs], sorted(selected)])
    saved = cache.get(order_key) if reuse else None
    order = list(saved.values) if saved else order_minfill(fs, set(graph.nodes)-set(selected))
    if reuse and not saved:
        pending[order_key] = Table((),tuple(order))
        pending_size += len(order)
    numeric_cache = reuse is True
    hits = 0
    max_live = sum(f.logv.nbytes for f in fs)
    for v in order:
        bucket = [f for f in fs if v in f.vars]
        scope = set().union(*(f.vars for f in bucket))
        size = 1 << len(scope)
        key = _numeric_key(v,bucket) if numeric_cache else None
        table = cache.get(key) if numeric_cache else None
        meter.charge(size if table is None else len(table.values), size if table is None else len(table.values))
        live = sum(f.logv.nbytes for f in fs) + 4*size*8
        max_live = max(max_live, live)
        if live > 8*8*meter.budget.max_entries:
            raise BudgetExceeded("live log-factor array budget")
        if table is None:
            fs, _ = eliminate_one(fs, v)
            result = fs[-1]
            if numeric_cache:
                pending[key] = Table(result.vars,tuple(float(x) for x in result.logv.flat))
                pending_size += result.logv.size
        else:
            fs = [f for f in fs if v not in f.vars] + [table.factor()]
            hits += 1
        if cache.entries + pending_size > meter.budget.max_cache_entries:
            raise BudgetExceeded("partial-elimination cache capacity")
    cache.commit(pending)
    return Graph(fs).merged(), {"order":order, "order_hit": bool(saved), "numeric_hits":hits,
                                "computed_buckets":len(order)-hits, "peak_live_array_bytes_estimate":max_live}


def transfer(graph, source, dest, delta):
    """Subtract a table from one log factor and add it to another over their overlap."""
    if not 0 <= source < len(graph.factors) or not 0 <= dest < len(graph.factors) or source == dest:
        raise ValueError("invalid transfer endpoints")
    fs = list(graph.factors)
    if not set(delta.vars) <= set(fs[source].vars).intersection(fs[dest].vars):
        raise ValueError("transfer outside factor overlap")
    fs[source] = combine([fs[source],Factor(delta.vars,-delta.logv)])
    fs[dest] = combine([fs[dest],delta])
    return Graph(fs)


def directed_ising(model, shifts):
    graph = Graph.from_model(model)
    edges = {tuple(sorted((i,j))):model.n+k for k,(i,j,_) in enumerate(model.edges)}
    for (i,j),a in shifts.items():
        k = edges.get(tuple(sorted((i,j))))
        if k is None or not np.isfinite(a):
            raise ValueError("unknown edge or nonfinite shift")
        graph = transfer(graph,i,k,Factor((i,),np.array([-a,a])))
    return graph


def envelope(graph):
    return (sum(float(np.min(f.logv)) for f in graph.factors),
            sum(float(np.max(f.logv)) for f in graph.factors))


def tighten(graph, meter, active=None):
    """Minimize sum of local oscillations by zero-sum unary transfers, using a sparse LP."""
    fs = graph.factors
    active = set(graph.nodes if active is None else active)
    # For each spin one receiving factor balances all other incident transfers.
    terms = [[] for _ in fs]
    moves = []
    for v in sorted(active):
        inc = [i for i,f in enumerate(fs) if v in f.vars]
        for dest in inc[1:]:
            col = len(moves)
            moves.append((inc[0],dest,v))
            terms[inc[0]].append((col,v,-1))
            terms[dest].append((col,v,1))
    k, n = len(moves),len(fs)
    count = sum(f.logv.size for f in fs)
    nnz = 2*sum(f.logv.size*(1+len(t)) for f,t in zip(fs,terms))
    if count>10000 or nnz>250000:
        raise BudgetExceeded("envelope LP size limit")
    meter.charge(nnz)
    if not moves:
        return graph, {"moves":[], "before":envelope(graph),"after":envelope(graph)}
    rows,cols,vals,rhs = [],[],[],[]
    for i,(f,local) in enumerate(zip(fs,terms)):
        for ix in np.ndindex(f.logv.shape):
            for direction in (1,-1):
                row = len(rhs)
                rhs.append(-direction*float(f.logv[ix]))
                rows.append(row); cols.append(k+i if direction==1 else k+n+i); vals.append(-direction)
                for col,v,sign in local:
                    rows.append(row); cols.append(col); vals.append(direction*sign*(2*ix[f.vars.index(v)]-1))
    a = coo_matrix((vals,(rows,cols)),shape=(len(rhs),k+2*n)).tocsr()
    solution = linprog(np.r_[np.zeros(k),np.ones(n),-np.ones(n)],A_ub=a,b_ub=rhs,
                       bounds=[(-16,16)]*k+[(None,None)]*(2*n),method="highs",
                       options={"time_limit":2.0})
    if not solution.success:
        raise ValueError("residual envelope LP: "+solution.message)
    optimized = graph
    used = []
    for (src,dest,v),x in zip(moves,solution.x[:k]):
        if x:
            optimized = transfer(optimized,src,dest,Factor((v,),[-x,x]))
            used.append((src,dest,v,float(x)))
    return optimized, {"moves":used, "before":envelope(graph), "after":envelope(optimized),
                       "lp_rows":len(rhs), "lp_iterations":solution.nit}
