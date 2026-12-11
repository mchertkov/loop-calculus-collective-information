import time
import numpy as np
from scipy.special import logsumexp
import boundary

S = np.array([1.0, -1.0])


def _inputs(H, V, h, policy):
    H, V, h = np.asarray(H, float), np.asarray(V, float), np.asarray(h, float)
    if h.ndim != 2:
        raise ValueError('h must be two-dimensional')
    R, C = h.shape
    if R < 1 or C < 2 or H.shape != (R, C-1) or V.shape != (R-1, C):
        raise ValueError('incompatible grid shapes')
    if not all(np.all(np.isfinite(x)) for x in (H, V, h)):
        raise ValueError('non-finite input')
    col = int(policy.get('cut_column', C//2))
    if not 0 < col < C:
        raise ValueError('cut_column must be an interior column boundary')
    return H, V, h, col


def _cut(H, V, h, col, policy):
    if 'row_cuts' in policy and 'col_cuts' in policy:
        geometry = {'row_cuts': policy['row_cuts'], 'col_cuts': policy['col_cuts']}
        return boundary.sparse_cut(H, V, h, geometry, col, rank=None).solve()
    return boundary.original_cut(H, V, h, col).solve()


def _enumerate(H, V, h, pairs):
    R, C = h.shape
    N = R*C
    if N > 16:
        raise ValueError('physical marginal enumeration is limited to 16 spins')
    state = np.arange(1 << N, dtype=np.uint64)
    spins = 1.0 - 2.0*((state[:, None] >> np.arange(N, dtype=np.uint64)) & 1).astype(float)
    E = spins @ h.ravel()
    for i in range(R):
        for j in range(C-1):
            a = i*C+j
            E += H[i,j]*spins[:,a]*spins[:,a+1]
    for i in range(R-1):
        for j in range(C):
            a = i*C+j
            E += V[i,j]*spins[:,a]*spins[:,a+C]
    F = float(logsumexp(E))
    w = np.exp(E-F)
    one = np.empty((R,C,2))
    hp = np.empty((R,C-1,2,2))
    vp = np.empty((R-1,C,2,2))
    def table(a, b):
        out = np.empty((2,2))
        for x in range(2):
            for y in range(2):
                out[x,y] = np.sum(w[(spins[:,a] == S[x]) & (spins[:,b] == S[y])])
        return out
    for i in range(R):
        for j in range(C):
            a = i*C+j
            one[i,j,0] = np.sum(w[spins[:,a] == 1])
            one[i,j,1] = np.sum(w[spins[:,a] == -1])
            if j+1 < C:
                hp[i,j] = table(a,a+1)
            if i+1 < R:
                vp[i,j] = table(a,a+C)
    longer = []
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError('each requested pair needs two coordinates')
        a, b = tuple(pair[0]), tuple(pair[1])
        if len(a) != 2 or len(b) != 2 or not (0 <= a[0] < R and 0 <= a[1] < C and 0 <= b[0] < R and 0 <= b[1] < C):
            raise ValueError('pair coordinate outside grid')
        longer.append({'i': a, 'j': b, 'probabilities': table(a[0]*C+a[1], b[0]*C+b[1])})
    return {'F': F, 'singleton': one, 'horizontal': hp, 'vertical': vp, 'longer': longer}


def _strip(H, V, h, col, depth, mode, phase=0):
    # Original cut_column is the first right column. The cropped cut is col-l.
    R, C = h.shape
    l, r = max(0, col-depth), min(C, col+depth)
    A = H[:,l:r-1].copy()
    B = V[:,l:r].copy()
    f = h[:,l:r].copy()
    for exterior, retained in ((l-1,l), (r,r-1)):
        if not 0 <= exterior < C:
            continue
        edge = min(exterior, retained)
        i = 0
        while i < R:
            if mode == 'unary' or i+1 == R or (i == 0 and phase == 1):
                L = logsumexp(h[i,exterior]*S[None,:] + H[i,edge]*S[:,None]*S[None,:], axis=1)
                f[i,retained-l] += 0.5*np.sum(L*S)
                i += 1
                continue
            j = i+1
            L = logsumexp(
                h[i,exterior]*S[None,None,:,None]
                + h[j,exterior]*S[None,None,None,:]
                + H[i,edge]*S[:,None,None,None]*S[None,None,:,None]
                + H[j,edge]*S[None,:,None,None]*S[None,None,None,:]
                + V[i,exterior]*S[None,None,:,None]*S[None,None,None,:],
                axis=(2,3))
            f[i,retained-l] += 0.25*np.sum(L*S[:,None])
            f[j,retained-l] += 0.25*np.sum(L*S[None,:])
            B[i,retained-l] += 0.25*np.sum(L*S[:,None]*S[None,:])
            i += 2
    return float(boundary.original_cut(A, B, f, col-l).solve()['I'])


def _toy():
    rng = np.random.default_rng(3402)
    h = rng.normal(0, 0.3, (2,4))
    H = rng.normal(0, 0.7, (2,3))
    V = rng.normal(0, 0.7, (1,4))
    exact = float(boundary.original_cut(H,V,h,2).solve()['I'])
    pair = _strip(H,V,h,2,1,'pair',0)
    unary = _strip(H,V,h,2,1,'unary',0)
    return {'cut_column': 2, 'exact_I': exact, 'pair_I': pair, 'unary_I': unary,
            'pair_abs_error': abs(pair-exact), 'unary_abs_error': abs(unary-exact)}


def _probe(H, V, h, col):
    if h.shape[0] > 16:
        raise ValueError('strip probe requires at most 16 physical rows')
    out = {'toy_2x4': _toy(), 'cut_column': col, 'estimates': []}
    t = time.perf_counter()
    exact = float(boundary.original_cut(H,V,h,col).solve()['I'])
    out['control_I'] = exact
    out['control_seconds'] = time.perf_counter()-t
    for depth, mode, phase in ((1,'unary',0),(1,'pair',0),(1,'pair',1),(2,'unary',0),(2,'pair',0),(3,'pair',0)):
        t = time.perf_counter()
        val = _strip(H,V,h,col,depth,mode,phase)
        out['estimates'].append({'depth': depth, 'cap': mode, 'phase': phase, 'I': val,
                                 'abs_error': abs(val-exact), 'seconds': time.perf_counter()-t})
    # This gauge is fixed independently of the control and flips a heterogeneous set of spins.
    ii, jj = np.indices(h.shape)
    g = np.where(((ii*7 + jj*11 + ii*jj) % 5) < 2, -1.0, 1.0)
    t = time.perf_counter()
    gauge_I = _strip(H*g[:,:-1]*g[:,1:], V*g[:-1,:]*g[1:,:], h*g, col, 1, 'pair', 0)
    out['gauge_check'] = {'pair_depth_1_I': gauge_I,
                          'absolute_gap': abs(gauge_I-out['estimates'][1]['I']),
                          'seconds': time.perf_counter()-t}
    out['interpretation'] = 'Control is used only in this probe; cap and alignment differences are not error certificates.'
    return out


def solve(H, V, h, task, policy):
    policy = {} if policy is None else dict(policy)
    H, V, h, col = _inputs(H,V,h,policy)
    if task == 'probe':
        return _probe(H,V,h,col)
    if task not in ('MI','scalar','local','joint'):
        raise ValueError('unknown task')
    if task == 'local':
        out = _enumerate(H,V,h,policy.get('pairs', []))
        out.pop('F')
        out['trace'] = [{'method': 'physical enumeration', 'spins': int(h.size)}]
        return out
    if task == 'joint':
        out = _enumerate(H,V,h,policy.get('pairs', []))
        cut = _cut(H,V,h,col,policy)
        out['I'] = float(cut['I'])
        out['trace'] = [{'method': 'physical enumeration', 'spins': int(h.size)},
                        {'method': 'exact boundary contraction', 'cut_column': col}]
        return out
    cut = _cut(H,V,h,col,policy)
    trace = [{'method': 'exact boundary contraction', 'cut_column': col}]
    if task == 'MI':
        return {'I': float(cut['I']), 'trace': trace}
    return {'F': float(cut['F']), 'trace': trace}
