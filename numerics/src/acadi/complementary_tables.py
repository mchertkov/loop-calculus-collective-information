"""Conditional factor tables issued by complementary certified mass algorithms."""
from decimal import Decimal
from itertools import product
from types import MappingProxyType

from .factors import order_minfill
from .hybrid.cut_forest import _contract
from .hybrid.verified import _eliminated_factors,_log_bounds
from .landscape_increments import _contexts
from .landscape_region_table import RegionalTable
from .local_oracle import Index,local_model
from .regional_evidence import boundary
from .workflow import digest
from .workflow_factors import BudgetExceeded


def dependencies(ix,sites):
    a=set(sites)
    fields=[("h",i,float(ix.fields[i]).hex()) for i in sites]
    edges=[("J",min(i,j),max(i,j),float(w).hex()) for i in sites for j,w in ix.adj[i].items()
           if j not in a or i<j]
    return tuple(fields+sorted(edges))


def regional_factor(model,sites,method,effort,meter,*,assignments=None):
    from .representation_workflow import mass
    ix=Index(model,meter);sites=tuple(sorted(sites))
    if not 1<=len(sites)<=16 or len(set(sites))!=len(sites) or any(type(i)!=int or not 0<=i<ix.n for i in sites):
        raise ValueError("invalid labeled regional interior")
    b=tuple(boundary(ix,sites));count=1<<len(b)
    if assignments is None and count>meter.budget.max_entries:
        raise BudgetExceeded("full boundary table exceeds entry limit")
    dep=dependencies(ix,sites);sig=digest(["complementary-table-v1",sites,b,dep])
    rows={};events=[]
    for bits in (product((0,1),repeat=len(b)) if assignments is None else assignments):
        bits=tuple(bits)
        if len(bits)!=len(b) or any(type(x) is not int or x not in (0,1) for x in bits) or bits in rows:
            raise ValueError("invalid or duplicate boundary row")
        meter.charge(len(dep)+len(b)+1,len(rows)+1)
        local,_=local_model(ix,sites,dict(zip(b,(2*x-1 for x in bits))))
        result=mass(local,method,effort,meter.budget.max_work-meter.work,meter.budget.max_entries)
        meter.charge(result["work"],result["peak_cells"])
        lower,upper=map(Decimal,result["z_interval"])
        # This folded Hamiltonian has zero uniform-spin mean and no scalar offset.
        # A positive-factor consumer must never receive a negative signed-roundoff endpoint.
        lower=max(Decimal(1 << local.n),lower)
        if not lower.is_finite() or not upper.is_finite() or lower>upper:
            raise ArithmeticError("inconsistent regional partition enclosure")
        rows[bits]=(lower,upper)
        events.append(dict(bits=bits,work=result["work"],status=result["status"]))
    table=RegionalTable(sites,b,dep,sig,MappingProxyType(rows),MappingProxyType({}),len(rows)==count)
    return table,dict(producer=method,effort=effort,signature=sig,boundary=b,rows=events,complete=table.complete)


def finish_partition(model,table,meter):
    """Replace precisely the owned factors; reject a changed interior or crossing factor."""
    ix=Index(model,meter)
    if any(i>=ix.n for i in table.interior) or dependencies(ix,table.interior)!=table.dependencies:
        raise ValueError("regional table's owned factors have changed")
    replacement=table.effective_factor()
    down,up=_contexts()
    fs=_eliminated_factors(model,(),meter,down,up)
    inside=set(table.interior)
    fs=[f for f in fs if inside.isdisjoint(f.vars)]
    fs.append(replacement)
    meter.charge(sum(len(f.vars)+1 for f in fs)**2)
    lo,hi=_contract(fs,order_minfill(fs),meter,down,up)
    bounds=_log_bounds(lo,hi,down,up)
    return dict(kind="interval",lower=bounds[0],upper=bounds[1],
                basis="outward_owned_regional_factor_contraction"),dict(signature=table.signature,
                partition_interval=[str(lo),str(hi)],logz_interval=bounds)
