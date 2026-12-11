"""Owned regional partitions, normalized marginal intervals and independent audits."""
from collections import Counter
from decimal import Decimal, Context, ROUND_FLOOR, ROUND_CEILING
from fractions import Fraction
from time import perf_counter

import numpy as np
from .hybrid.verified import _exp_interval
from .landscape_increments import _contexts
from .local_oracle import local_model
from .marginal_portfolio import clamped


def boundary(ix, labels):
    inside = set(labels)
    return sorted({j for i in labels for j in ix.adj[i] if j not in inside})


def extract(ix, labels, pins, root):
    if set(pins)!=set(boundary(ix,labels)) or any(s not in (-1,1) for s in pins.values()):
        raise ValueError("supply exactly the separating boundary and its signs")
    model, ids = local_model(ix,labels,pins)
    return model,ids[root]


def sectors(model, root):
    """Positive sector masses include exp(+/- h_root), kept as exact log offsets."""
    if model.n < 2:
        raise ValueError("regional sector backend needs at least two spins")
    return [(child,float(offset)) for child,offset in
            (clamped(model,root,sign) for sign in (-1,1))]


def decimal(x):
    return Decimal.from_float(x) if isinstance(x,float) else Decimal(x)


def prob(neg,pos):
    down,up=_contexts()
    a,b=map(decimal,neg)
    c,d=map(decimal,pos)
    if not (0<=a<=b and 0<=c<=d) or b+d==0:
        raise ArithmeticError("invalid positive sector masses")
    lo=down.divide(c,up.add(c,b)) if c or b else Decimal(0)
    hi=up.divide(d,down.add(d,a)) if d or a else Decimal(1)
    return [str(lo),str(hi)]


def combine_sector_rows(rows):
    """Each row encloses the unscaled Z and carries the removed root field offset."""
    down,up=_contexts()
    masses=[]
    for row in rows:
        left,right=map(decimal,row["z_interval"])
        a,b=_exp_interval(decimal(row["log_offset"]),down,up)
        masses.append((down.multiply(a,max(Decimal(0),left)),up.multiply(b,right)))
    return dict(interval=prob(*masses),z_interval=[str(down.add(masses[0][0],masses[1][0])),
                str(up.add(masses[0][1],masses[1][1]))],sector_masses=[[str(x) for x in pair] for pair in masses])


def audit_region(parent,labels,root,pins):
    """Independent integer-energy histogram built from original owned parent factors."""
    if len(labels)>16 or root not in labels:
        raise ValueError("enumeration audit cap or query")
    start=perf_counter()
    inside=set(labels)
    crossing={j if i in inside else i for i,j,_ in parent.edges if (i in inside)!=(j in inside)}
    if set(pins)!=crossing or any(v not in (-1,1) for v in pins.values()):
        raise ValueError("incomplete or extraneous boundary")
    ix={v:i for i,v in enumerate(labels)}
    owned=[(i,j,Fraction(float(w))) for i,j,w in parent.edges if i in inside or j in inside]
    fields=[Fraction(float(parent.fields[i])) for i in labels]
    den=max(x.denominator for x in fields+[w for _,_,w in owned])
    # Parent generator is dyadic. Restrict integer reductions to their exact int64 domain.
    if (sum(abs(h) for h in fields)+sum(abs(w) for _,_,w in owned))*den >= 2**62:
        raise ValueError("histogram integer capacity")
    ids=np.arange(1<<len(labels),dtype=np.int64)
    arr=2*((ids[:,None]>>np.arange(len(labels)))&1)-1
    energy=arr@np.array([int(f*den) for f in fields],dtype=np.int64)
    for i,j,w in owned:
        si=arr[:,ix[i]] if i in inside else pins[i]
        sj=arr[:,ix[j]] if j in inside else pins[j]
        energy+=int(w*den)*si*sj
    ds=(Context(prec=82,rounding=ROUND_FLOOR),Context(prec=82,rounding=ROUND_CEILING))
    masses=[]
    for sign in (-1,1):
        hist=Counter(map(int,energy[arr[:,ix[root]]==sign]))
        sums=[]
        for upper,ctx in enumerate(ds):
            total=Decimal(0)
            for e,count in hist.items():
                y=ctx.exp(ctx.divide(Decimal(e),den))
                y=ctx.next_plus(y) if upper else ctx.next_minus(y)
                total=ctx.add(total,ctx.multiply(count,y))
            sums.append(total)
        masses.append(sums)
    # Independently normalize rational endpoint masses via odds of the negative sign.
    # This oracle does not call the two-sector deployment normalizer.
    minus,plus=([Fraction(x) for x in row] for row in masses)
    ps=(1/(1+minus[1]/plus[0]),1/(1+minus[0]/plus[1]))
    enclosed=[str(ctx.divide(Decimal(q.numerator),q.denominator)) for ctx,q in zip(ds,ps)]
    return dict(interval=enclosed,z_interval=[str(ctx.add(masses[0][j],masses[1][j]))
            for j,ctx in enumerate(ds)],states=len(ids),owned_edges=len(owned),
            work=len(ids)*(len(labels)+len(owned)),wall_s=perf_counter()-start)


def mixed_sectors(model,root,backends):
    if len(backends)!=2:
        raise ValueError("one backend required for each root sign")
    t=perf_counter()
    parts=sectors(model,root)
    prep=perf_counter()-t
    rows=[]
    for (g,offset),f in zip(parts,backends):
        row=f(g)
        rows.append({**row,"log_offset":offset})
    values=combine_sector_rows(rows)
    return dict(**values,sectors=rows,sector_prep_s=prep,
                work=sum(r["work"] for r in rows)+model.n+2*len(model.edges),
                peak_cells=max(r["peak_cells"] for r in rows))
