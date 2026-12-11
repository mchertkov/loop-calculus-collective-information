"""Positive row envelopes, query-specific bounds and small auxiliary-variable factorizations.

Fits propose numerical tables. Directed checks on the original endpoints issue the proof.
"""
from dataclasses import replace
from decimal import Decimal, Context, ROUND_CEILING
from fractions import Fraction
import math

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .saw_counting import _float_interval
from .stage2.enclosure import outward_float
from .trajectory_corrections import _Meter, reference
from .trajectory_state import Box, _owners, _product, _variables, _widen


def select_factor(state, scope=None):
    """Largest current positive table, breaking ties by labeled scope and ownership."""
    candidates = [f for f in state.factors if len(f.scope) >= 3 and
                  (scope is None or f.scope == tuple(scope))]
    if not candidates:
        raise ValueError("split needs an eligible three-or-more-axis factor")
    return min(candidates, key=lambda f: (-len(f.scope), f.scope, f.owners))


def _partition(scope, rows):
    if rows is None:
        rows = scope[:len(scope)//2]
    rows = tuple(rows)
    if (not rows or len(rows)>=len(scope) or len(set(rows))!=len(rows)
            or not set(rows)<=set(scope)):
        raise ValueError("split rows must be a proper nonempty subset of the factor scope")
    return tuple(sorted(rows)), tuple(v for v in scope if v not in rows)


def _matrix(f, rows, cols):
    perm = [f.scope.index(v) for v in (*rows,*cols)]
    shape = (1<<len(rows), 1<<len(cols))
    return tuple(a.transpose(perm).reshape(shape) for a in (f.lo, f.hi))


def _ratio(lo, hi):
    if np.array_equal(lo,hi):
        return 1.
    return float(np.max(_widen(hi/lo,True)))


def _total(factors):
    # The product of individual maxima encloses max_x U(x)/L(x), also for
    # previously compacted or eliminated factors. Conservatism is safe.
    k = 1.
    for f in factors:
        r = _ratio(f.lo,f.hi)
        if r != 1.:
            k = float(_widen(k*r,True))
    return k


def total_ratio(state):
    return _total(state.factors)


def event_bounds(q_lower, q_upper, ratio):
    """q is an enclosing probability under the normalized lower measure."""
    l,h,k = map(Fraction,(q_lower,q_upper,ratio))
    if not 0<=l<=h<=1 or k<1:
        raise ValueError("invalid lower-model probability interval or likelihood ratio")
    return _float_interval(l/(l+k*(1-l)), k*h/(k*h+1-h))


def tolerance_gate(state, epsilon):
    if not state.query:
        raise ValueError("probability tolerance gate needs a protected event")
    e = Fraction(str(epsilon))
    if not 0<e<Fraction(1,2):
        raise ValueError("probability tolerance must be between 0 and 1/2")
    k = Fraction(total_ratio(state))
    threshold = (1+2*e)/(1-2*e)
    width = (k-1)/(k+1)
    c = Context(prec=42,rounding=ROUND_CEILING)
    logk = c.next_plus(c.ln(Decimal.from_float(float(k)))) if k>1 else Decimal(0)
    return dict(accepted=k<=threshold,total_ratio=float(k),threshold=float(threshold),
                threshold_fraction=str(threshold),width_upper=_float_interval(width,width)[1],
                log_budget_used=outward_float(logk,True),
                check_work=sum(4*f.lo.size+1 for f in state.factors))


def normalized_cells(lower, upper):
    """Sector-wise normalization with all other cells and joint simplex tightening."""
    lows,highs = [list(map(Fraction,row)) for row in (lower,upper)]
    if not lows or len(lows)!=len(highs) or any(not 0<lo<=hi for lo,hi in zip(lows,highs)):
        raise ValueError("positive sector masses and matching bounds required")
    lsum,hsum=sum(lows),sum(highs)
    l = [x/(x+hsum-y) for x,y in zip(lows,highs)]
    h = [y/(y+lsum-x) for x,y in zip(lows,highs)]
    return [_float_interval(max(a,1-sum(h)+b),min(b,1-sum(l)+a)) for a,b in zip(l,h)]


def _lp(loglo, loghi, meter):
    nr,nc = loglo.shape
    n = nr*nc
    # x = (beta, ell, U, t). Anchor beta[0] to remove constant freedom.
    nnz = 4*n+3*nr
    meter.charge(3*nnz+n,n)
    i,j = np.indices((nr,nc)).reshape(2,-1)
    ij = np.arange(n)
    us = np.arange(nr)
    t = nc+2*nr
    row = np.concatenate((ij,ij,n+ij,n+ij,2*n+us,2*n+us,2*n+us))
    col = np.concatenate((j,nc+i,j,nc+nr+i,nc+nr+us,nc+us,np.full(nr,t)))
    val = np.repeat([1.,1.,-1.,-1.,1.,-1.,-1.],[n,n,n,n,nr,nr,nr])
    iterations = (meter.state.max_work-meter.state.work-meter.work)//nnz
    if iterations<1:
        meter.charge(nnz)
    matrix=coo_matrix((val,(row,col)),shape=(2*n+nr,t+1)).tocsr()
    obj=np.zeros(t+1)
    obj[-1]=1.
    fit=linprog(obj,A_ub=matrix,b_ub=np.r_[loglo.ravel(),-loghi.ravel(),np.zeros(nr)],
                bounds=[(0.,0.)]+[(None,None)]*(t-1)+[(0.,None)],method="highs-ds",
                options={"maxiter":int(min(iterations,10000)), "time_limit":1.0})
    meter.charge(nnz*max(1,int(fit.nit)))
    if not fit.success:
        exc=ValueError("minimax LP: "+fit.message)
        exc.work=meter.state.work+meter.work
        exc.peak_entries=max(meter.peak_entries,meter.state.peak_entries)
        raise exc
    return fit.x[:nc],dict(solver_iterations=int(fit.nit),lp_objective=float(fit.fun),
                           lp_rows=matrix.shape[0],lp_columns=matrix.shape[1],lp_nnz=nnz,
                           lp_sparse_bytes=int(matrix.data.nbytes+matrix.indices.nbytes+matrix.indptr.nbytes))


def _warm(loglo,loghi,beta,update):
    beta=np.array(beta,dtype=float)
    if beta.shape!=(loglo.shape[1],) or not np.isfinite(beta).all():
        raise ValueError("warm column vector shape, order or values invalid")
    if not update:
        return beta
    spread=lambda b: np.max((loghi-b).max(axis=1)-(loglo-b).min(axis=1))
    hi=loghi-beta
    lo=loglo-beta
    i=np.argmax(hi.max(axis=1)-lo.min(axis=1))
    width=hi[i].max()-lo[i].min()
    nudge=np.zeros_like(beta)
    nudge[np.argmax(hi[i])]+=1.
    nudge[np.argmin(lo[i])]-=1.
    return min((beta,*(beta+scale*width*nudge for scale in (.125,.25,.5))),key=spread)


def _fit(state, method, lo, hi, rows, beta, meter):
    n=lo.size
    meter.charge(6*n,n)
    gl,gh=np.log(lo),np.log(hi)
    g=(gl+gh)*.5
    detail={}
    if method=="lp":
        b,detail=_lp(gl,gh,meter)
    elif method=="svd":
        meter.charge(8*n*min(lo.shape))
        _,_,vt=np.linalg.svd(.5*lo+.5*hi,full_matrices=False)
        b=np.log(abs(vt[0]))
    elif method=="row":
        b=g[0].copy()
    elif method=="mean":
        b=g.mean(axis=0)
    elif method in ("bp","fractional"):
        # Reserve the already-spent work when calling the existing fitter.
        limited=replace(state,max_work=state.max_work-meter.work)
        try:
            q=reference(limited,method,sweeps=2)
        except ValueError as exc:
            if hasattr(exc,"work"):
                exc.work+=meter.work
            raise
        meter.charge(q.work+3*n,q.peak_entries)
        weights=np.ones((2,)*len(rows))
        for scope,counts in q.restrict(rows):
            align=tuple(2 if v in scope else 1 for v in rows)
            weights*=counts.reshape(align)/float(counts.sum())
        b=weights.ravel()@g/weights.sum()
        detail.update(proposal=method,sweeps=2,reference_work=q.work)
    elif method in ("warm","warm_update"):
        meter.charge((12 if method=="warm_update" else 1)*n)
        b=_warm(gl,gh,beta,method=="warm_update")
    else:
        raise ValueError("unsupported positive column proposal")
    b=np.asarray(b)-b[0]
    if not np.isfinite(b).all():
        raise ArithmeticError("nonfinite proposed log-column weights")
    return b,detail


def _new_aux(state):
    original=[int(s) for f in state.factors for o in f.owners for s in o.split(":") if s.isdecimal()]
    prior=[e["detail"]["auxiliary"] for e in state.events if "auxiliary" in e["detail"]]
    return 1+max([*state.remaining,*original,*prior])


def _rank_two(state, f, lo, hi, rows, cols, meter):
    # Two positive observed row profiles; fit each normalized row to their segment.
    m=.5*lo+.5*hi
    nr,nc=m.shape
    meter.charge(37*m.size+8*(nr+nc),max(m.size,2*nr,2*nc))
    row_scale=m.max(axis=1)
    p=m/row_scale[:,None]
    rmass=p.sum(axis=1)
    p=p/rmass[:,None]
    anchor0=np.argmax(np.sum((p-p.mean(axis=0))**2,axis=1))
    anchor1=np.argmax(np.sum((p-p[anchor0])**2,axis=1))
    b=p[[anchor0,anchor1]].T
    direction=b[:,1]-b[:,0]
    norm=direction@direction
    t=np.clip((p-b[:,0])@direction/norm,2.**-30,1.-2.**-30) if norm else np.full(nr,.5)
    a=(row_scale*rmass)[:,None]*np.column_stack((1-t,t))
    pl=[];pu=[]
    for k in (0,1):
        val=a[:,k,None]*b[:,k]
        pl.append(_widen(val,False));pu.append(_widen(val,True))
    l=_widen(lo/_widen(pu[0]+pu[1],True),False).min(axis=1)
    u=_widen(hi/_widen(pl[0]+pl[1],False),True).max(axis=1)
    z=_new_aux(state)
    left_shape=(2,)*(len(rows)+1);right_shape=(2,)*(len(cols)+1)
    left=Box((*rows,z),_widen(a*l[:,None],False).reshape(left_shape),
             _widen(a*u[:,None],True).reshape(left_shape),f.owners)
    right=Box((*cols,z),b.reshape(right_shape),b.reshape(right_shape),())
    return [left,right],dict(auxiliary=z,anchors=[int(anchor0),int(anchor1)],
                            row_residual_lower=l.tolist(),row_residual_upper=u.tolist())


def split(state, method="lp", partition=None, *, scope=None, beta=None):
    """Certify a compact surrogate for one eligible factor and return its new state.

    partition contains the requested row sites. beta, when supplied, contains logarithms
    ordered by the column bit strings in lexicographic order of column labels.
    """
    f=select_factor(state,scope)
    rows,cols=_partition(f.scope,partition)
    lo,hi=_matrix(f,rows,cols)
    meter=_Meter(state)
    meter.charge(len(state.factors)+lo.size,lo.size)
    if method=="rank2":
        replacements,detail=_rank_two(state,f,lo,hi,rows,cols,meter)
        b=None
    else:
        b,detail=_fit(state,method,lo,hi,rows,beta,meter)
        column=np.exp(b)
        if np.any(column<=0) or not np.isfinite(column).all():
            raise ArithmeticError("unsupported proposed positive column weights")
        meter.charge(8*lo.size,lo.size)
        lower=_widen(lo/column,False).min(axis=1)
        upper=_widen(hi/column,True).max(axis=1)
        left_shape=(2,)*len(rows);right_shape=(2,)*len(cols)
        replacements=[Box(rows,lower.reshape(left_shape),upper.reshape(left_shape),f.owners),
                      Box(cols,column.reshape(right_shape),column.reshape(right_shape),())]
    boxes=[t for t in state.factors if t is not f]+replacements
    meter.charge(sum(4*x.lo.size+1 for x in boxes)+4*replacements[0].lo.size)
    local=_ratio(replacements[0].lo,replacements[0].hi)
    detail.update(method=method,scope=list(f.scope),rows=list(rows),columns=list(cols),
                  beta=None if b is None else b.tolist(),worst_row_ratio=local,total_ratio=_total(boxes),
                  setup_work=meter.work,
                  solver_iterations=detail.get("solver_iterations",0),input_entries=f.lo.size,
                  replacement_entries=sum(x.lo.size for x in replacements),
                  row_lower=replacements[0].lo.ravel().tolist(),row_upper=replacements[0].hi.ravel().tolist())
    if method=="rank2":
        if _owners(boxes)!=_owners(state.factors) or _variables(boxes)!=tuple(sorted((*state.remaining,detail["auxiliary"]))):
            raise ValueError("auxiliary lifted state ownership")
        return state._advance(boxes,"envelope_split",detail,meter.work,meter.peak_entries)
    return state.updated(boxes,op="envelope_split",detail=detail,work=meter.work,peak_entries=meter.peak_entries)


def _bucket(state,v,partition):
    if v in state.query or v not in state.remaining:
        raise ValueError("streaming elimination requires a free unprotected spin")
    touching=[f for f in state.factors if v in f.scope]
    rest=[f for f in state.factors if v not in f.scope]
    scope=tuple(w for w in _variables(touching) if w!=v)
    if len(scope)<2:
        raise ValueError("streaming split needs two nonempty surviving sides")
    rows,cols=_partition(scope,partition)
    return touching,rest,rows,cols


def stream_split(state, variable, partition=None, method="mean"):
    """Bound an eliminated-spin bucket by streaming rows; the full table is never formed.

    A first pass constructs a column reference and a second pass issues all row bounds.
    The maximum allocated binary table has nr or nc entries, plus the preexisting factors.
    """
    touching,rest,rows,cols=_bucket(state,variable,partition)
    if method not in ("row","mean"):
        raise ValueError("row-streamed proposals are row or mean")
    nr,nc=1<<len(rows),1<<len(cols)
    meter=_Meter(state)
    cells=nr*nc
    meter.charge(len(state.factors)+sum(len(f.scope) for f in touching),max(nr,nc))

    def eval_row(row_bits):
        meter.charge(nc*(5+4*len(touching)),nc)
        fixed=dict(zip(rows,row_bits))
        branches=[]
        for bit in (0,1):
            fixed[variable]=bit
            lo=hi=1.
            for f in touching:
                sl=tuple(fixed.get(i,slice(None)) for i in f.scope)
                shape=tuple(2 if i in f.scope else 1 for i in cols)
                lo=_widen(lo*f.lo[sl].reshape(shape),False)
                hi=_widen(hi*f.hi[sl].reshape(shape),True)
            branches.append((lo,hi))
        return tuple(np.broadcast_to(_widen(branches[0][k]+branches[1][k],bool(k)),(2,)*len(cols)).ravel()
                     for k in (0,1))

    logsum=np.zeros(nc)
    for bits in np.ndindex((2,)*len(rows)):
        l,h=eval_row(bits)
        meter.charge(4*nc)
        logsum+=(np.log(l)+np.log(h))*.5
        if method=="row":
            break
    b=logsum/(nr if method=="mean" else 1)
    b-=b[0]
    column=np.exp(b)
    if not np.isfinite(column).all() or np.min(column)<=0:
        raise ArithmeticError("nonfinite streamed column proposal")
    L,H=np.empty(nr),np.empty(nr)
    for i,bits in enumerate(np.ndindex((2,)*len(rows))):
        l,h=eval_row(bits)
        meter.charge(6*nc)
        L[i]=_widen(l/column,False).min()
        H[i]=_widen(h/column,True).max()
    left_shape=(2,)*len(rows)
    right_shape=(2,)*len(cols)
    boxes=rest+[Box(rows,L.reshape(left_shape),H.reshape(left_shape),tuple(_owners(touching))),
                Box(cols,column.reshape(right_shape),column.reshape(right_shape),())]
    meter.charge(sum(4*f.lo.size+1 for f in boxes)+4*nr)
    detail=dict(method=method,variable=variable,scope=sorted((*rows,*cols)),rows=list(rows),columns=list(cols),
                worst_row_ratio=_ratio(L,H),total_ratio=_total(boxes),beta=b.tolist(),
                row_lower=L.tolist(),row_upper=H.tolist(),avoided_dense_entries=cells,
                largest_new_table=max(nr,nc),visited_bucket_entries=cells+(cells if method=="mean" else nc),
                setup_work=meter.work)
    return state._advance(boxes,"stream_envelope",detail,meter.work,meter.peak_entries)


def pre_rank2(state, variable, partition=None):
    """Exact two-branch contraction when the bucket separates after fixing its spin.

    Each side stores its group product at the two binary values of an auxiliary label.
    Summing that label recovers the original marginalized bucket. This is a local
    contraction plan; it need not beat retaining the original spin.
    """
    touching,rest,rows,cols=_bucket(state,variable,partition)
    left,right=[],[]
    for f in touching:
        surviving=set(f.scope)-{variable}
        if surviving<=set(rows):
            left.append(f)
        elif surviving<=set(cols):
            right.append(f)
        else:
            raise ValueError("a crossing factor prevents exact two-branch precompression")
    aux=_new_aux(state)
    meter=_Meter(state)
    groups=[]
    for axes,group in [(rows,left),(cols,right)]:
        joint=tuple(sorted((variable,*axes)))
        n=1<<len(joint)
        meter.charge(n*(2*len(group)+1),n)
        l,h=_product(group,joint)
        perm=[joint.index(v) for v in (*axes,variable)]
        groups.append(Box((*axes,aux),np.broadcast_to(l,(2,)*len(joint)).transpose(perm),
                          np.broadcast_to(h,(2,)*len(joint)).transpose(perm),tuple(_owners(group))))
    boxes=rest+groups
    meter.charge(sum(4*f.lo.size+1 for f in boxes))
    detail=dict(variable=variable,auxiliary=aux,rows=list(rows),columns=list(cols),
                worst_row_ratio=_total(groups),total_ratio=_total(boxes),
                avoided_dense_entries=1<<(len(rows)+len(cols)),largest_new_table=max(f.lo.size for f in groups),
                setup_work=meter.work)
    if _owners(boxes)!=_owners(state.factors):
        raise ValueError("precompression factor ownership differs from original")
    return state._advance(boxes,"pre_rank2",detail,meter.work,meter.peak_entries)


def query_certificate(state):
    """Compute event-specific bounds from the normalized lower measure, independent of sector upper solves.

    Simultaneously return the actual marginal interval from both bracketing models and
    their intersection. Both solves and the global ratio scan are charged.
    """
    if not state.query:
        raise ValueError("query correction requires a marginal")
    meter=_Meter(state)
    costs=sum(4*f.lo.size+1 for f in state.factors)
    meter.charge(costs,max(f.lo.size for f in state.factors))
    K=total_ratio(state)
    actual=replace(state,max_work=state.max_work-meter.work).finish()
    meter.charge(actual["work"]-state.work,actual["peak_entries"])
    # This lower model is a separately normalized reference inside the certifier.
    lower_boxes=[Box(f.scope,f.lo,f.lo,f.owners) for f in state.factors]
    tmp=state.updated(lower_boxes,op="lower_measure",detail={"scope":"internal reference"},
                      work=meter.work,peak_entries=meter.peak_entries)
    ref=tmp.finish()
    meter.charge(ref["work"]-tmp.work,ref["peak_entries"])
    meter.charge(8*len(ref["lower"])**2)
    pairs=[event_bounds(l,h,K) for l,h in zip(ref["lower"],ref["upper"],strict=True)]
    lower=np.maximum(actual["lower"],[p[0] for p in pairs])
    upper=np.minimum(actual["upper"],[p[1] for p in pairs])
    # Intersect the common simplex with these marginal cell boxes.
    ls,hs=[list(map(Fraction,vals)) for vals in (lower,upper)]
    narrowed=[_float_interval(max(a,1-sum(hs)+b),min(b,1-sum(ls)+a)) for a,b in zip(ls,hs)]
    if any(a>b for a,b in narrowed):
        raise ArithmeticError("incompatible independent normalization bounds")
    return {**actual,"lower":[p[0] for p in narrowed],"upper":[p[1] for p in narrowed],
            "basis":"sector_mass_and_normalized_lower_reference","reference_lower":ref["lower"],
            "reference_upper":ref["upper"],"ratio_probability_bounds":pairs,"state_ratio":K,
            "sector_bounds":list(zip(actual["lower"],actual["upper"])),"work":state.work+meter.work,
            "peak_entries":max(actual["peak_entries"],ref["peak_entries"])}
