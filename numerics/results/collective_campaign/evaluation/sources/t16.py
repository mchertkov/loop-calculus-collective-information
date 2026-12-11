import time
import numpy as np
import boundary


def _attempt(trace, route, fn, **meta):
    start = time.process_time()
    rec = dict(route=route, **meta)
    trace.append(rec)
    try:
        out = fn()
        rec['status'] = 'ok'
        return out
    except ValueError as exc:
        rec.update(status='unavailable', error=str(exc)[:250])
        raise
    finally:
        rec['cpu_s'] = time.process_time() - start


def _geometry(p):
    if ('row_cuts' in p) != ('col_cuts' in p):
        raise ValueError('both geometry arrays are required')
    return {k:p[k] for k in ('row_cuts','col_cuts') if k in p}


def _cut(H,V,h,g,col,rank=None):
    if rank is None and h.shape[0] <= 16:
        obj = boundary.original_cut(H,V,h,col)
    elif g:
        obj = boundary.sparse_cut(H,V,h,g,col,rank=rank)
    else:
        raise ValueError('sparse cut requires fixture geometry')
    d = obj.solve()
    out = {k:float(d[k]) for k in ('I','F')}
    if not all(np.isfinite(x) for x in out.values()):
        raise ValueError('nonfinite cut result')
    return out


def _plan(H,col,task,tol,ftol):
    seam = np.abs(H[:,col-1]); rows = np.flatnonzero(seam)
    rows = rows[np.argsort(seam[rows],kind='stable')]
    a = seam[rows]
    with np.errstate(over='ignore'):
        s = np.cumsum(a)
        suffix = np.r_[np.cumsum(a[::-1])[::-1],0.]
        r = suffix[1:]
        B = 4*(r*np.tanh(s/2)) + (s/2)*s
        T = float(suffix[0])
    U = min(len(rows)*np.log(2.),2*T,(T/2)*T)
    ok = np.isfinite(s)
    if task != 'scalar':
        ok &= B <= tol
    if task != 'MI':
        ok &= s <= ftol
    ii = np.flatnonzero(ok)
    j = int(ii[-1]) if len(ii) else -1
    return float(U), rows[:j+1], float(s[j]) if j>=0 else 0., float(B[j]) if j>=0 else 0.


def _adaptive(H,V,h,g,col,task,p,trace):
    tol = float(p.get('tol',0.01)); ftol = float(p.get('f_tol',tol if task=='joint' else 0.))
    if not (np.isfinite(tol) and np.isfinite(ftol) and min(tol,ftol)>=0):
        raise ValueError('invalid tolerance')
    U,rows,s,B = _attempt(trace,'plan',lambda:_plan(H,col,task,tol,ftol))
    trace[-1].update(upper=U,dropped=int(len(rows)),s=s,
                     mi_radius=B if np.isfinite(B) else None)
    if task=='MI' and U<=tol:
        trace.append(dict(route='coupling_stop',cpu_s=0.))
        return dict(I=0.,interval=[0.,U],interval_kind='analytic_bound_float')
    if len(rows):
        def nominal():
            A = H.copy(); A[rows,col-1] = 0.
            d = _cut(A,V,h,g,col)
            out = {}
            if task!='scalar':
                lo,hi = max(0.,d['I']-B),min(U,d['I']+B)
                if lo>hi:
                    raise ValueError('numerically inconsistent MI interval')
                out.update(I=min(hi,max(lo,d['I'])),interval=[lo,hi],interval_kind='analytic_bound_float')
            if task!='MI':
                out.update(F=d['F'],F_interval=[d['F']-s,d['F']+s],F_interval_kind='analytic_bound_float')
            return out
        try:
            return _attempt(trace,'pruned_exact',nominal,rows=rows.tolist())
        except ValueError:
            pass
    d = _attempt(trace,'target_exact',lambda:_cut(H,V,h,g,col))
    return d if task=='joint' else {('F' if task=='scalar' else 'I'):d['F' if task=='scalar' else 'I']}


def _local(H,V,h,g,p):
    from infer import infer
    d = infer(dict(H=H,V=V,h=h,geometry=g,method='physical',task='marginals',pairs=p.get('pairs',[])))
    return {k:d[k] for k in ('singleton','horizontal','vertical','longer')}


def _unit():
    H=np.array([[.4],[.001]]); V=np.array([[.3,-.2]]); h=np.array([[.13,-.21],[.07,.18]])
    trace=[]
    got=_adaptive(H,V,h,{},1,'joint',dict(tol=.002),trace)
    a,b=np.indices((4,4)); x=1-2*((a[...,None]>>np.arange(2))&1); y=1-2*((b[...,None]>>np.arange(2))&1)
    w=np.exp((x*y*H[:,0]+x*h[:,0]+y*h[:,1]).sum(-1)+V[0,0]*x.prod(-1)+V[0,1]*y.prod(-1))
    z=w.sum(); q=w/z
    ref=float(np.sum(q*np.log(q/(q.sum(1)[:,None]*q.sum(0)[None,:])))); fe=float(abs(got['F']-np.log(z)))
    lo,hi=got['interval']
    passed=trace[-1]['route']=='pruned_exact' and trace[-1]['rows']==[1] and lo-1e-12<=ref<=hi+1e-12 and fe<=.001+1e-12
    return dict(passed=passed,reference_I=ref,I_error=abs(got['I']-ref),F_error=fe,trace=trace)


def _probe(H,V,h,g,col,p):
    H=H.copy(); edit={}
    if p.get('weak_tail') is not None:
        ids=np.flatnonzero(H[:,col-1]); v=float(p['weak_tail'])
        if not len(ids) or not np.isfinite(v) or v<=0:
            raise ValueError('weak_tail requires a nonzero seam and positive finite strength')
        i=int(ids[np.argmin(abs(H[ids,col-1]))]); H[i,col-1]=np.copysign(v,H[i,col-1]); edit['weakened_row']=i
    if p.get('inject') is not None:
        ids=np.flatnonzero(H[:,col-1]==0); v=float(p['inject'])
        if not np.isfinite(v) or v<=0:
            raise ValueError('inject must be positive and finite')
        if len(ids):
            H[ids,col-1]=v/len(ids)
        edit.update(injected_rows=int(len(ids)),injected_total=v if len(ids) else 0.)
    local_check=bool(p.get('local_check')); task='joint' if local_check else 'MI'
    trace=[]; start=time.process_time()
    try:
        adaptive=_adaptive(H,V,h,g,col,task,p,trace)
    except ValueError as exc:
        adaptive=dict(status='unavailable',error=str(exc))
    adaptive.update(cpu_s=time.process_time()-start,trace=trace)
    def baseline(rank):
        tr=[]
        try:
            return dict(_attempt(tr,'static_cut',lambda:_cut(H,V,h,g,col,rank),rank=rank),**tr[0])
        except ValueError:
            return tr[0]
    exact=baseline(None)
    static=[baseline(r) for r in (1,2,8)] if g else []
    if 'I' in exact:
        for d in [adaptive]+static:
            for k in ('I','F'):
                if k in d:
                    d[k+'_error']=abs(d[k]-exact[k])
            if 'interval' in d:
                lo,hi=d['interval']; d['covered']=bool(lo-1e-12<=exact['I']<=hi+1e-12)
    out=dict(cut_column=col,edited_fixture=edit,adaptive=adaptive,exact=exact,static=static)
    if local_check:
        tr=[]
        try:
            d=_attempt(tr,'shared_target_physical_local',lambda:_local(H,V,h,g,p))
            tr[0]['longer_count']=len(d['longer'])
            for result in [adaptive,exact]+static:
                if 'I' in result and 'F' in result:
                    result['matched_joint_cpu_s']=result['cpu_s']+tr[0]['cpu_s']
        except ValueError:
            pass
        out['local']=tr[0]
    if p.get('unit'):
        out['unit']=_unit()
    return out


def solve(H,V,h,task,policy=None):
    H,V,h=(np.asarray(x,float) for x in (H,V,h)); p=dict(policy or {})
    if h.ndim!=2 or min(h.shape)<1:
        raise ValueError('invalid field shape')
    R,C=h.shape
    if H.shape!=(R,C-1) or V.shape!=(R-1,C) or not all(np.isfinite(x).all() for x in (H,V,h)):
        raise ValueError('invalid couplings or fields')
    if task not in ('MI','scalar','local','joint','probe'):
        raise ValueError('unknown task')
    g=_geometry(p); trace=[]
    if task=='local':
        d=_attempt(trace,'target_physical_local',lambda:_local(H,V,h,g,p))
    else:
        col=p.get('cut_column',C//2)
        if not isinstance(col,(int,np.integer)) or not 0<col<C:
            raise ValueError('cut_column must be the first column of the right half')
        col=int(col)
        if task=='probe':
            return _probe(H,V,h,g,col,p)
        d=_adaptive(H,V,h,g,col,task,p,trace)
        if task=='joint':
            d.update(_attempt(trace,'target_physical_local',lambda:_local(H,V,h,g,p)))
    d['trace']=trace
    return d
