"""Rectangular extension of ACADI's directed Kronecker grid transfer for protected joint cells."""
from itertools import product
import numpy as np
from .query_envelope import normalized_cells
from .trajectory_corrections import _Meter


def grid_joint(s,positions):
    if s.history or not s.query or positions is None:
        raise ValueError("grid transfer requires the original positioned positive regional state")
    coord=np.asarray(positions)
    if (coord.shape != (len(s.remaining), 2) or coord.dtype.kind not in "iuf"
            or not np.isfinite(coord).all()):
        raise ValueError("one finite real coordinate pair required per grid site")
    xs,ys=map(np.unique,coord.T)
    loc={tuple(point):i for i,point in enumerate(coord)}
    if len(xs)*len(ys)!=len(coord) or len(loc)!=len(coord):
        raise ValueError("open rectangular grid required")
    layout=([[loc[x,y] for y in ys] for x in xs] if len(ys)<=len(xs) else
            [[loc[x,y] for x in xs] for y in ys])
    pos={v:(r,c) for r,row in enumerate(layout) for c,v in enumerate(row)}
    fs={f.scope:f for f in s.factors}
    if any(len(a)>2 or (len(a)==2 and sum(abs(i-j) for i,j in zip(pos[a[0]],pos[a[1]]))!=1) for a in fs):
        raise ValueError("non-nearest-neighbor bond outside Kronecker grid contract")
    w=len(layout[0]);cells=1<<w
    meter=_Meter(s);meter.charge(len(fs),cells)
    mass=[[],[]]
    for j in (0,1):
        toward=np.inf if j else -np.inf
        def rnd(x):
            y=np.nextafter(x,toward)
            if not np.isfinite(y).all():raise ArithmeticError("grid transfer arithmetic overflow")
            return np.maximum(0.,y)
        base=[]
        for row in layout:
            a=np.ones((2,)*w)
            for i,v in enumerate(row):
                spans=[(v,)]
                if i and tuple(sorted((row[i-1],v))) in fs:spans.append(tuple(sorted((row[i-1],v))))
                for key in spans:
                    f=fs[key]; arr=f.hi if j else f.lo
                    ax=tuple(sorted(key,key=row.index))
                    shape=[2 if row[k] in ax else 1 for k in range(w)]
                    meter.charge(cells,cells);a=rnd(a*arr.transpose([key.index(x) for x in ax]).reshape(shape))
            base.append(a)
        for bits in product((0,1),repeat=len(s.query)):
            pins=dict(zip(s.query,bits));a=np.ones((2,)*w)
            for r,row in enumerate(layout):
                if r:
                    for i,v in enumerate(row):
                        previous=layout[r-1][i];axes=tuple(sorted((previous,v)));f=fs.get(axes)
                        mat=np.ones((2,2)) if f is None else (f.hi if j else f.lo)
                        if previous!=axes[0]:mat=mat.T
                        old=np.moveaxis(a,i,0)
                        meter.charge(cells*3,cells)
                        a=np.moveaxis(np.stack([rnd(rnd(old[0]*mat[0,b])+rnd(old[1]*mat[1,b])) for b in (0,1)]),0,i)
                meter.charge(cells,cells);a=rnd(a*base[r])
                for i,v in enumerate(row):
                    if v in pins:np.moveaxis(a,i,0)[1-pins[v]]=0.
            vec=a.ravel()
            while len(vec)>1:
                meter.charge(len(vec)//2);vec=rnd(vec[0::2]+vec[1::2])
            mass[j].append(float(vec[0]))
    meter.charge(8*len(mass[0])**2)
    l,h=map(list,zip(*normalized_cells(*mass)))
    return dict(kind='marginal',query=list(s.query),basis='directed_rectangular_kronecker_transfer',lower=l,upper=h,
                work=s.work+meter.work,peak_entries=max(s.peak_entries,meter.peak_entries),rows=len(layout),row_width=w,
                stored_row_weight_bytes=8*len(layout)*cells)
