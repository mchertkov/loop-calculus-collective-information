"""Pilot 4B query-aware continuations on trusted positive checkpoints."""
from dataclasses import replace
from fractions import Fraction
from itertools import product
from time import perf_counter

import numpy as np

from .query_envelope import event_bounds,normalized_cells,select_factor,split,tolerance_gate
from .trajectory_program import planned
from .trajectory_state import Box,TrajectoryLimit,_product,_widen
from .saw_counting import _float_interval


def _positions(s,xy):
    if xy is None or max(s.remaining,default=-1)<len(xy):
        return xy
    # A lifted binary index has no physical location. Derive a planning coordinate
    # from the centroid of its incident physical labels, solely for ordering.
    coords=list(np.asarray(xy,dtype=float))
    for z in range(len(coords),max(s.remaining)+1):
        scope={v for f in s.factors if z in f.scope for v in f.scope if v<len(xy)}
        coords.append(np.mean([xy[v] for v in sorted(scope)],axis=0) if scope else [0.,0.])
    return np.asarray(coords)


def _charged(source,spent,peak,detail):
    return source._advance(source.factors,'query_attempt',detail,max(0,spent-source.work),peak)


def _resolve(state,xy):
    reduced=planned(state,_positions(state,xy))
    result=reduced.finish()
    decision=next(e['detail'] for e in reversed(reduced.events) if e['op']=='structural_planning')
    return result,decision


def _tight(row,epsilon):
    return all(Fraction(h)-Fraction(l)<=2*Fraction(str(epsilon)) for l,h in zip(row['lower'],row['upper']))


def _joint_intersect(out):
    l,h=map(lambda a:list(map(Fraction,a)),(out['lower'],out['upper']))
    pairs=[_float_interval(max(a,1-sum(h)+b),min(b,1-sum(l)+a)) for a,b in zip(l,h)]
    out['lower'],out['upper']=map(list,zip(*pairs))


def cutset_query(s,positions,geometry=False):
    """Contract disjoint clamped sectors, retaining constants; share a cumulative budget."""
    if not s.query:raise ValueError("positive protected marginal required")
    cut=s.query if geometry else s.query[:1]
    remaining_query=s.query[len(cut):]
    lows=[];highs=[];details=[];work=s.work;peak=s.peak_entries
    for values in product((0,1),repeat=len(cut)):
        pins=dict(zip(cut,values)); boxes=[]
        for f in s.factors:
            if any(v in pins for v in f.scope):
                ix=tuple(pins.get(v,slice(None)) for v in f.scope)
                boxes.append(Box(tuple(v for v in f.scope if v not in pins),f.lo[ix],f.hi[ix],f.owners))
            else:boxes.append(f)
        t=replace(s,work=work,peak_entries=peak,query=remaining_query)
        t=t._advance(boxes,'sector_clamp',dict(pins=list(pins.items())),sum(f.lo.size for f in boxes),0)
        if geometry:
            if positions is None:raise ValueError("geometric sweep needs labeled positions")
            xy=_positions(t,positions)
            primary=int(np.ptp(xy[:,1])>np.ptp(xy[:,0]))
            ordered=sorted(set(t.remaining)-set(t.query),key=lambda v:(xy[v,primary],xy[v,1-primary],v))
        else:ordered=t.minfill()
        t=t.eliminate_sliced(ordered)
        axes=tuple(sorted(remaining_query))
        n=1<<len(axes)
        joins=2*n*len(t.factors)+n
        t.check(joins,n)
        l,h=_product(t.factors,axes)
        lows.extend(map(float,l.ravel()));highs.extend(map(float,h.ravel()))
        work=t.work+joins;peak=max(peak,t.peak_entries,n)
        details.append(dict(pins=list(pins.items()),work=work,peak=peak))
    extra=8*len(lows)**2
    if work+extra>s.max_work:raise TrajectoryLimit(work,peak,extra,len(lows))
    lower,upper=map(list,zip(*normalized_cells(lows,highs)))
    return dict(kind='marginal',query=list(s.query),lower=lower,upper=upper,work=work+extra,
                peak_entries=peak,basis='positive_cutset_sector_masses',sectors=details)


def route(s,xy,method,axis,mode,epsilon,splits=1,*,initial_partition=None,initial_beta=None):
    """Try compact representations and debit each attempt, including discarded branches."""
    original=s;trials=[];timings={}
    def track(key,start):timings[key]=timings.get(key,0.)+perf_counter()-start
    if not s.query:raise ValueError("compact probability policy requires a protected marginal")
    for i in range(splits):
        start=perf_counter()
        try:f=select_factor(s)
        except ValueError:break
        before=s
        if i==0 and initial_partition is not None:
            rows=initial_partition
        elif axis=='balanced':rows=None
        else:
            from .query_partitions import choose_partition
            s,rows,_=choose_partition(s,axis,seed=119+i)
        track('partition',start);start=perf_counter()
        s=split(s,method,partition=rows,beta=initial_beta if i==0 else None)
        info=s.events[-1]['detail'];track('split',start);start=perf_counter()
        check=tolerance_gate(s,epsilon)
        s=s._advance(s.factors,'measure_envelope',check,check['check_work'],0)
        accept= (info['worst_row_ratio']<=1.04 if mode=='fixed' else check['accepted'] if mode=='derived' else True)
        trials.append(dict(method=method,axis=axis,source_scope=list(f.scope),rows=info['rows'],
             columns=info['columns'],local_ratio=info['worst_row_ratio'],**{k:check[k] for k in
             ('total_ratio','width_upper','log_budget_used','threshold')},accepted=accept,
             setup_work=info['setup_work'],solver_iterations=info['solver_iterations'],
             replacement_entries=info['replacement_entries'],input_entries=info['input_entries']))
        track('gate',start)
        if not accept:
            s=_charged(before,s.work,s.peak_entries,{'reason':'gate declined','index':i})
            break
    if mode=='event' and trials:
        # Contract the actual normalized lower model. Each starting lower endpoint
        # is an exact dyadic value. Positive propagation accounts for solver roundoff.
        boxes=[Box(f.scope,f.lo,f.lo,f.owners) for f in s.factors]
        q=s._advance(boxes,'lower_model',{},sum(f.lo.size for f in boxes),0)
        start=perf_counter();proposal,decision=_resolve(q,xy);track('lower_contraction',start)
        pairs=[event_bounds(a,b,trials[-1]['total_ratio']) for a,b in zip(proposal['lower'],proposal['upper'])]
        lo,hi=map(list,zip(*pairs))
        result={**proposal,'lower':lo,'upper':hi,'basis':'lower_model_event_ratio'}
        overhead=8*len(lo)**2
        s=_charged(s,result['work'],result['peak_entries'],dict(lower_model=True))
        s=s._advance(s.factors,'event_normalization',{},overhead,0);result['work']=s.work
        _joint_intersect(result)
        if _tight(result,epsilon):
            return dict(**result,attempts=trials,final_plan=decision,stage_seconds=timings,choice='event')
    start=perf_counter()
    try:
        result,decision=_resolve(s,xy)
        _joint_intersect(result)
        resolve_work=result['work'];resolve_peak=result['peak_entries']
        need_retry=not _tight(result,epsilon)
        reason='insufficient width' if need_retry else None
    except (TrajectoryLimit,ValueError,ArithmeticError) as e:
        if mode!='rollback':raise
        resolve_work=getattr(e,'work',s.work);resolve_peak=getattr(e,'peak_entries',s.peak_entries)
        reason=str(e);need_retry=True;result=None
    track('contraction',start)
    if mode=='rollback' and trials and need_retry:
        trials.append(dict(rejected=reason,spent=resolve_work,
                           width=None if result is None else max(np.subtract(result['upper'],result['lower']))))
        restored=_charged(original,resolve_work,resolve_peak,dict(rollback=True))
        start=perf_counter()
        try:refined,decision=_resolve(restored,xy)
        except (ValueError,ArithmeticError) as e:
            if result is None:raise
            # A previous valid wide interval is still useful after a failed exact retry.
            result['work']=max(resolve_work,getattr(e,'work',restored.work))
            result['peak_entries']=max(resolve_peak,getattr(e,'peak_entries',0))
            trials.append(dict(retry_failed=str(e)))
        else:result=refined
        track('rollback',start)
    if result is None:raise ValueError("no valid sector enclosure")
    return dict(**result,attempts=trials,stage_seconds=timings,final_plan=decision,choice=
        'rollback' if mode=='rollback' and need_retry else 'query_sector_contraction')
