import time
import numpy as np
from scipy.special import logsumexp as lse
import boundary

S = np.array([1., -1.])

def _cavity(field, bond, attach):
    n = len(field)
    site = field[:, None] * S
    T = bond[:, None, None] * S[:, None] * S[None, :]
    E = attach[:, None, None] * S[:, None] * S[None, :]
    E = E - lse(E, axis=2, keepdims=True)
    a, b = np.empty_like(site), np.zeros_like(site)
    a[0] = site[0]
    for i in range(n-1):
        a[i+1] = site[i+1] + lse(a[i, :, None] + T[i], axis=0)
    for i in range(n-2, -1, -1):
        b[i] = lse(T[i] + (site[i+1] + b[i+1])[None, :], axis=1)
    L = a+b
    one = lse((L-lse(L, axis=1, keepdims=True))[:, :, None]+E, axis=1)
    two = np.empty((n-1, 2, 2))
    for i in range(n-1):
        L = a[i, :, None] + T[i] + (site[i+1]+b[i+1])[None, :]
        two[i] = lse((L-lse(L))[:, :, None, None] + E[i, :, None, :, None] + E[i+1, None, :, None, :], axis=(0,1))
    return one, two

def _overlap(H,V,h,col,depth):
    l, r = max(0,col-depth), min(h.shape[1],col+depth)
    A, B, f = H[:,l:r-1], V[:,l:r].copy(), h[:,l:r].copy()
    for ext, ret in ((l-1,l),(r,r-1)):
        if not 0 <= ext < h.shape[1]:
            continue
        one, two = _cavity(h[:,ext], V[:,ext], H[:,min(ext,ret)])
        k = ret-l
        if len(one) == 1:
            f[0,k] += 0.5*(one[0] @ S)
        else:
            f[1:-1,k] -= 0.5*(one[1:-1] @ S)
            f[:-1,k] += 0.25*np.sum(two*S[:,None], axis=(1,2))
            f[1:,k] += 0.25*np.sum(two*S[None,:], axis=(1,2))
            B[:,k] += 0.25*np.sum(two*S[:,None]*S[None,:], axis=(1,2))
    return float(boundary.original_cut(A,B,f,col-l).solve()['I'])

def _toy():
    J = np.arctanh(0.5)
    one, two = _cavity(np.zeros(3), np.full(2,J), np.full(3,J))
    u = (np.arange(8)[:,None] >> np.arange(3)) & 1
    z = S[u]
    L = J*(z[:,0]*z[:,1]+z[:,1]*z[:,2])
    v = lse(L[None,:] + J*(z @ z.T), axis=1)
    P = np.exp(v-lse(v))
    Q = np.exp(two[0,u[:,0],u[:,1]] + two[1,u[:,1],u[:,2]] - one[1,u[:,1]])
    marks = np.column_stack((z[:,0]*z[:,1], z[:,1]*z[:,2], z[:,0]*z[:,2]))
    np.testing.assert_allclose(P @ marks, [1/8,1/8,1/16], atol=1e-12, rtol=0)
    np.testing.assert_allclose(Q @ marks, [1/8,1/8,1/64], atol=1e-12, rtol=0)
    np.testing.assert_allclose(Q.sum(), 1., atol=1e-12, rtol=0)
    rng = np.random.default_rng(3801)
    H,V,h = rng.normal(0,.7,(2,3)),rng.normal(0,.7,(1,4)),rng.normal(0,.3,(2,4))
    gap = abs(_overlap(H,V,h,2,1)-boundary.original_cut(H,V,h,2).solve()['I'])
    np.testing.assert_allclose(gap, 0., atol=1e-10, rtol=0)
    return {'cavity_marks':(P @ marks).tolist(),'overlap_marks':(Q @ marks).tolist(),'exact_2x4_MI_gap':float(gap)}

def _probe(H,V,h,col,depth):
    from parent_t34 import _strip
    if h.shape[0] > 16:
        raise ValueError('probe requires at most 16 physical rows')
    toy = _toy()
    methods = {'overlap':lambda:_overlap(H,V,h,col,depth),
               'unary':lambda:_strip(H,V,h,col,depth,'unary',0),
               'dimer0':lambda:_strip(H,V,h,col,depth,'pair',0),
               'dimer1':lambda:_strip(H,V,h,col,depth,'pair',1)}
    estimates = {}
    for name, fn in methods.items():
        t = time.process_time()
        value = fn()
        estimates[name] = {'I':float(value),'cpu_s':time.process_time()-t}
    t = time.process_time()
    ref = float(boundary.original_cut(H,V,h,col).solve()['I'])
    ref_cpu = time.process_time()-t
    for rec in estimates.values():
        rec['abs_error'] = abs(rec['I']-ref)
    i,j = np.indices(h.shape)
    g = np.where((3*i+5*j+i*j)%7<3,-1.,1.)
    gi = _overlap(H*g[:,:-1]*g[:,1:],V*g[:-1,:]*g[1:,:],h*g,col,depth)
    gap = abs(gi-estimates['overlap']['I'])
    np.testing.assert_allclose(gap,0.,atol=1e-9,rtol=0)
    return {'depth':depth,'estimates':estimates,'control_I':ref,'control_cpu_s':ref_cpu,'gauge_gap':gap,'toy':toy}

def _exact(H,V,h,col,p):
    if 'row_cuts' in p and 'col_cuts' in p:
        g = {'row_cuts':p['row_cuts'],'col_cuts':p['col_cuts']}
        return boundary.sparse_cut(H,V,h,g,col,rank=None).solve()
    return boundary.original_cut(H,V,h,col).solve()

def _baseline(H,V,h,task,p):
    import public_baselines
    bp = dict(p,method='MPS',rank=8)
    bp.pop('cap_method',None)
    bp.pop('cap_depth',None)
    return public_baselines.solve(H,V,h,task,bp)

def solve(H,V,h,task,policy):
    p = dict(policy or {})
    H,V,h = (np.asarray(x,dtype=float) for x in (H,V,h))
    if h.ndim != 2:
        raise ValueError('expected a rectangular spin grid')
    R,C = h.shape
    if min(R,C)<1 or H.shape!=(R,C-1) or V.shape!=(R-1,C) or not all(np.isfinite(x).all() for x in (H,V,h)):
        raise ValueError('invalid Ising arrays')
    if task in ('local','scalar'):
        return _baseline(H,V,h,task,p)
    if task not in ('MI','joint','probe'):
        raise ValueError('unknown task')
    col, depth = int(p.get('cut_column',C//2)), int(p.get('cap_depth',1))
    if not 0<col<C or depth<1:
        raise ValueError('invalid cut or cap depth')
    if task == 'probe':
        return _probe(H,V,h,col,depth)
    mode = p.get('cap_method','exact')
    if mode == 'overlap':
        if R>16:
            raise ValueError('overlap cap still requires explicit physical cut vectors; max 16 rows')
        out = {'I':_overlap(H,V,h,col,depth),'trace':[{'method':'positive overlap strip','depth':depth,'cut_column':col,'kind':'empirical point estimate'}]}
    elif mode == 'exact':
        q = _exact(H,V,h,col,p)
        out = {'I':float(q['I']),'trace':[{'method':'exact physical cut','cut_column':col}]}
    else:
        raise ValueError('unknown cap_method')
    if task == 'joint':
        loc = _baseline(H,V,h,'local',p)
        out.update({k:loc[k] for k in ('singleton','horizontal','vertical','longer')})
        if mode == 'exact':
            out['F'] = float(q['F'])
        else:
            out['F'] = float(loc['F'] if 'F' in loc else _baseline(H,V,h,'scalar',p)['F'])
        out['trace'].append({'method':'inherited public MPS rank 8','outputs':'local tables and, for overlap MI, logZ','common_model_with_overlap_MI':False})
    return out
