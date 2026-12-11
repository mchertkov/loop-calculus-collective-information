"""Bounded finite wire sectors, connected log cumulants and exact-zero sparse contraction."""
from itertools import combinations
import math
import numpy as np
from .tensor import Network,Tensor


def from_graph(graph,meter):
    """One incidence wire per nonunary factor input. Singleton weights live on copy tensors."""
    incidence={v:[] for v in graph.nodes}
    unary={v:np.zeros(2) for v in graph.nodes}
    tensors=[]; wire=0; scale=0.
    for f in graph.factors:
        if not f.vars:
            scale+=float(f.logv)
        elif len(f.vars)==1:
            unary[f.vars[0]]+=f.logv
        else:
            for v in f.vars:
                incidence[v].append(wire);wire+=1
            k=len(f.vars);meter.charge(2*f.logv.size,f.logv.size)
            c=float(f.logv.max());scale+=c
            arr=np.exp(f.logv-c)
            if np.any(arr==0):raise ArithmeticError("positive factor underflow during tensor conversion")
            tensors.append(Tensor(tuple(range(wire-k,wire)),arr))
    for v,wires in incidence.items():
        k=len(wires);meter.charge(1<<k,1<<k)
        c=float(unary[v].max());scale+=c
        w=np.exp(unary[v]-c)
        if np.any(w==0):raise ArithmeticError("positive unary underflow")
        t=np.zeros((2,)*k)
        if k:t[(0,)*k],t[(1,)*k]=w
        else:t=np.asarray(w.sum())
        tensors.append(Tensor(tuple(wires),t))
    if abs(scale)>690:raise ValueError("tensor scale outside bounded float64 conversion")
    tensors.append(Tensor((),np.asarray(math.exp(scale))))
    return Network(tuple(tensors))


def sectors(r,degree,meter,clusters=False):
    net=r.factors;wires=net.wires;k=min(degree,len(wires))
    count=sum(math.comb(len(wires),i) for i in range(k+1))
    meter.charge(count*(len(net.tensors)+len(wires)+1),count)
    if clusters:
        meter.charge(sum(math.comb(len(wires),i)*(1<<i) for i in range(k+1)))
    coeff={};cumulants={};by_degree=[];sum_abs=0.;nz=appreciable=0
    for size in range(k+1):
        level=[]
        for selected in combinations(wires,size):
            key=frozenset(selected)
            a=math.prod(float(t.values[tuple(int(w in key) for w in t.wires)]) for t in net.tensors)
            level.append(a)
            sum_abs+=abs(a);nz+=int(a!=0);appreciable+=int(abs(a)>1e-12)
            if clusters:
                coeff[key]=a
                subsets=[frozenset(t) for j in range(size) for t in combinations(selected,j)]
                subtotal=a+math.fsum(coeff[sub] for sub in subsets)
                if subtotal<=0:raise ValueError("nonpositive subset contraction has no real log cumulant")
                cumulants[key]=math.log(subtotal)-math.fsum(cumulants[sub] for sub in subsets)
        by_degree.append(math.fsum(level))
    summed=math.fsum(by_degree)
    if clusters:
        if r.vacuum<=0:raise ValueError("log cluster expansion requires a positive vacuum")
        logz=math.log(r.vacuum)+math.fsum(cumulants.values())
    else:
        if r.vacuum*summed<=0:raise ValueError("nonpositive truncated signed partition")
        logz=math.log(r.vacuum*summed)
    return logz,dict(degree=k,wires=len(wires),states=count,complete=k==len(wires),vacuum=r.vacuum,
                     degree_sums=by_degree,average_sign=summed/sum_abs,exact_nonzero=nz,
                     appreciable_terms=appreciable,cluster_count=len(cumulants),absolute_mass=sum_abs)


def sparse(r,meter):
    """Sparse sum-product. A stored entry disappears only when binary64 equals zero."""
    fs=[];input_nnz=0;joins=0;peak=0
    for t in r.factors.tensors:
        meter.charge(t.values.size,t.values.size)
        table={b:float(t.values[b]) for b in np.ndindex(t.values.shape) if t.values[b]!=0}
        input_nnz+=len(table);fs.append((t.wires,table))
    for w in r.factors.wires:
        bucket=[(s,t) for s,t in fs if w in s];fs=[(s,t) for s,t in fs if w not in s]
        scope,vals=bucket[0]
        for other,t in bucket[1:]:
            shared=[(scope.index(i),other.index(i)) for i in scope if i in other]
            extra=[i for i,v in enumerate(other) if v not in scope]
            index={}
            for bits,y in t.items():
                index.setdefault(tuple(bits[j] for _,j in shared),[]).append((bits,y))
            merged={}
            for bits,x in vals.items():
                partners=index.get(tuple(bits[i] for i,_ in shared),())
                meter.charge(1+len(partners),len(merged)+len(partners))
                for b,y in partners:
                    merged[bits+tuple(b[j] for j in extra)]=x*y
                joins+=len(partners)
            scope=scope+tuple(other[j] for j in extra);vals=merged
            peak=max(peak,len(vals))
        axis=scope.index(w);reduced={}
        for bits,x in vals.items():
            key=bits[:axis]+bits[axis+1:]
            reduced[key]=reduced.get(key,0.)+x
        fs.append((scope[:axis]+scope[axis+1:],{b:x for b,x in reduced.items() if x!=0}))
    z=r.vacuum*math.prod(t.get((),0.) for _,t in fs)
    if not z>0 or not math.isfinite(z):raise ArithmeticError("sparse signed contraction failed")
    return math.log(z),dict(table_nnz=input_nnz,dense_input_cells=sum(t.values.size for t in r.factors.tensors),
                            joined_entries=joins,peak_join_entries=peak)


class SeriesRemainder:
    """A frozen signed network, computed prefix, and explicit complement by excitation degree."""
    def __init__(self,residual,degree=0,prefix=1.):
        self.residual=residual
        self.degree=degree
        self.prefix=prefix

    def extend(self,degree,meter):
        net=self.residual.factors
        degree=min(degree,len(net.wires))
        if degree<self.degree:raise ValueError("sector hierarchy cannot revisit an absorbed degree")
        num=sum(math.comb(len(net.wires),j) for j in range(self.degree+1,degree+1))
        meter.charge(num*(len(net.wires)+len(net.tensors)+1),max(1,len(net.wires)))
        def terms():
            for j in range(self.degree+1,degree+1):
                for selected in combinations(net.wires,j):
                    exc=set(selected)
                    yield math.prod(float(t.values[tuple(int(w in exc) for w in t.wires)]) for t in net.tensors)
        added=math.fsum(terms())
        prefix=math.fsum((self.prefix,added))
        if prefix==0 or not math.isfinite(prefix):raise ArithmeticError("singular residual stage normalizer")
        detail=dict(old_degree=self.degree,degree=degree,added_signed_sum=added,
                    prefix=prefix,multiplier=prefix/self.prefix,evaluated=num,
                    remaining=(1<<len(net.wires))-sum(math.comb(len(net.wires),j) for j in range(degree+1)))
        return SeriesRemainder(self.residual,degree,prefix),detail
