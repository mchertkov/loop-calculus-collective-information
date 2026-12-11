import time
from functools import lru_cache
import numpy as np


class Cap(ValueError):
    pass


@lru_cache(maxsize=16)
def _spins(n):
    return 2.0 * ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) - 1.0


def _cuts(n, x, b):
    if x is None:
        return list(range(0, n, b)) + [n]
    a = sorted(set([0, n] + [int(i) for i in x]))
    if a[0] != 0 or a[-1] != n:
        raise ValueError('cut outside grid')
    return a


def _local(H, V, h, sides, task):
    n, w = h.shape
    S = _spins(w)
    SH = S[:, :-1] * S[:, 1:]
    ports = sorted({(i, j) for side in sides for i, j, _ in side})
    pid = {x: k for k, x in enumerate(ports)}
    P = _spins(len(ports))
    W, K = [], []
    scale = 0.0
    for i in range(n):
        E = S @ h[i] + SH @ H[i]
        shift = E.max()
        scale += shift
        a = np.broadcast_to(np.exp(E-shift), (len(P), len(S))).copy()
        for (r, c), k in pid.items():
            if r == i:
                a *= P[:, k, None] == S[None, :, c]
        W.append(a)
        if i < n-1:
            E = (S * V[i]) @ S.T
            shift = E.max()
            scale += shift
            K.append(np.exp(E-shift))
    f = [W[0]]
    for i in range(1, n):
        f.append((f[-1] @ K[i-1]) * W[i])
    dims = tuple(1 << len(x) for x in sides)
    ix = np.indices(dims).reshape(4, -1)
    X = np.ones((len(P), ix.shape[1]))
    bridge = [[], []]
    for d, side in enumerate(sides):
        for k, (i, j, J) in enumerate(side):
            prod = P[:, pid[i, j], None] * _spins(len(side))[ix[d], k][None, :]
            if d in (0, 2):
                X *= prod == 1
            else:
                X *= np.exp(J*prod-abs(J))
                scale += abs(J)
                if task == 'full':
                    bridge[d == 3].append(prod)
    z = f[-1].sum(axis=1)
    T = (z @ X).reshape(dims)
    tmax = T.max()
    if not np.isfinite(tmax) or tmax <= 0:
        raise FloatingPointError('regional tensor normalization failed')
    T /= tmax
    scale += np.log(tmax)
    if task == 'F':
        return T, scale, None
    X /= tmax
    g = [None]*n
    g[-1] = np.ones_like(W[-1])
    for i in range(n-2, -1, -1):
        g[i] = (g[i+1]*W[i+1]) @ K[i].T
    p = np.stack([a*b for a, b in zip(f, g)])

    def pack(x, shape):
        return (x.swapaxes(1, 2) @ X).reshape(shape + dims)

    M = pack(p @ S, (n, w))
    if task == 'Fm':
        return T, scale, (M,)
    MH = pack(p @ SH, (n, w-1))
    SV = (S[:, None, :] * S[None, :, :]).reshape(len(S)**2, w)
    mv = []
    for i in range(n-1):
        y = f[i][:, :, None] * K[i][None, :, :] * (W[i+1]*g[i+1])[:, None, :]
        mv.append(y.reshape(len(P), -1) @ SV)
    MV = pack(np.stack(mv), (n-1, w)) if mv else np.zeros((0, w) + dims)
    B = [np.asarray([z @ (X*y) for y in marks]).reshape((len(marks),) + dims) for marks in bridge]
    return T, scale, (M, MH, MV, B[0], B[1])


def _layout(dims, cap):
    total_u = 1
    for l, r, u, d in dims:
        total_u *= u
    a, ub = 1, total_u
    out = []
    for l, r, u, d in dims:
        b = ub//u
        if max(a*ub*l, a*d*b*r) > cap:
            raise Cap('coarse frontier exceeds max_states')
        out.append((a, b))
        a, ub = a*d, b
    return out


def _push(T, layout, x, keep=False):
    x = x.reshape(1, -1, 1)
    out = [x] if keep else None
    for t, (a, b) in zip(T, layout):
        l, r, u, d = t.shape
        x = np.einsum('aubl,lrud->adbr', x.reshape(a, u, b, l), t, optimize=True).reshape(a*d, b, r)
        if keep:
            out.append(x)
    return out if keep else x.ravel()


def _pull(T, layout, x, keep=False):
    x = x.reshape(-1, 1, 1)
    out = [x] if keep else None
    for t, (a, b) in reversed(list(zip(T, layout))):
        l, r, u, d = t.shape
        x = np.einsum('adbr,lrud->aubl', x.reshape(a, d, b, r), t, optimize=True).reshape(a, u*b, l)
        if keep:
            out.append(x)
    return out[::-1] if keep else x.ravel()


def _env(x, y, shape):
    l, r, u, d = shape
    a, _, _ = x.shape
    _, b, _ = y.shape
    return np.einsum('aubl,adbr->lrud', x.reshape(a, u, b, l), y.reshape(a, d, b, r), optimize=True)


def _horizontal(A, B):
    l, _, u, d = A.shape[-4:]
    _, r, v, e = B.shape[-4:]
    s = np.einsum('...lmab,...mrcd->...lracbd', A, B)
    return s.reshape(s.shape[:-6] + (l, r, u*v, d*e))


def _vertical(A, B):
    l, r, u, _ = A.shape[-4:]
    L, R, _, d = B.shape[-4:]
    s = np.einsum('...lruw,...LRwd->...lLrRud', A, B)
    return s.reshape(s.shape[:-6] + (l*L, r*R, u, d))


def _moment(A, E, den):
    return (A.reshape(A.shape[:-4] + (E.size,)) @ E.ravel()) / den


def _normalize(x, forward):
    z = x.sum() if forward else x.max()
    if not np.isfinite(z) or z <= 0:
        raise FloatingPointError('coarse frontier normalization failed')
    return x/z, float(np.log(z))


def _grid(H, V, h, rr, cc, task, p):
    nr, nc = len(rr)-1, len(cc)-1
    br = [[np.flatnonzero(H[rr[i]:rr[i+1], cc[j+1]-1] != 0) for j in range(nc-1)] for i in range(nr)]
    bd = [[np.flatnonzero(V[rr[i+1]-1, cc[j]:cc[j+1]] != 0) for j in range(nc)] for i in range(nr-1)]
    miss_v = [any(len(bd[i][j]) < cc[j+1]-cc[j] for j in range(nc)) for i in range(nr-1)]
    sides, dims = [], []
    cap = int(p.get('max_states', 4096))
    for i in range(nr):
        r0, r1 = rr[i:i+2]
        aa, dd = [], []
        for j in range(nc):
            c0, c1 = cc[j:j+2]
            n, w = r1-r0, c1-c0
            if w > int(p.get('local_width', 6)) or n > int(p.get('local_height', 8)):
                raise Cap('local tile exceeds size cap')
            L = [(k, 0, 0.) for k in br[i][j-1]] if j else []
            R = [(k, w-1, H[r0+k, c1-1]) for k in br[i][j]] if j+1 < nc else []
            U = [(0, k, 0.) for k in bd[i-1][j]] if i else []
            D = [(n-1, k, V[r1-1, c0+k]) for k in bd[i][j]] if i+1 < nr else []
            s = (L, R, U, D)
            bits = [len(x) for x in s]
            if max(bits) > int(p.get('side_cap', 1)) or sum(bits) > int(p.get('leg_bits', 8)):
                raise Cap('too many active seam edges')
            aa.append(s)
            dd.append(tuple(1 << x for x in bits))
        sides.append(aa)
        dims.append(dd)
    lays = [_layout(d, cap) for d in dims]
    dl = {}
    if task == 'full':
        for i, need in enumerate(miss_v):
            if need:
                dl[i] = _layout([(a[0]*b[0], a[1]*b[1], a[2], b[3]) for a, b in zip(dims[i], dims[i+1])], cap)
    T, marks, F = [], [], 0.0
    aa = [np.ones(1)]
    for i in range(nr):
        r0, r1 = rr[i:i+2]
        tr, mr = [], []
        for j in range(nc):
            c0, c1 = cc[j:j+2]
            t, z, m = _local(H[r0:r1, c0:c1-1], V[r0:r1-1, c0:c1], h[r0:r1, c0:c1], sides[i][j], task)
            tr.append(t)
            mr.append(m)
            F += z
        alpha, z = _normalize(_push(tr, lays[i], aa[-1]), True)
        F += z
        aa.append(alpha)
        T.append(tr)
        marks.append(mr)
    out = {'F': float(F)}
    if task == 'F':
        return out
    out['m'] = m = np.empty_like(h)
    if task == 'full':
        out['qH'] = qH = np.empty_like(H)
        out['qV'] = qV = np.empty_like(V)
    bb = [None]*nr + [np.ones(1)]
    for i in range(nr-1, -1, -1):
        r0, r1 = rr[i:i+2]
        left = _push(T[i], lays[i], aa[i], True)
        right = _pull(T[i], lays[i], bb[i+1], True)
        bb[i], _ = _normalize(right[0].ravel(), False)
        for j in range(nc):
            c0, c1 = cc[j:j+2]
            t, mk = T[i][j], marks[i][j]
            E = _env(left[j], right[j+1], t.shape)
            den = float(np.sum(E*t))
            m[r0:r1, c0:c1] = _moment(mk[0], E, den)
            if task != 'full':
                continue
            qH[r0:r1, c0:c1-1] = _moment(mk[1], E, den)
            qV[r0:r1-1, c0:c1] = _moment(mk[2], E, den)
            if i+1 < nr:
                qV[r1-1, c0+bd[i][j]] = _moment(mk[4], E, den)
            if j+1 < nc:
                qH[r0+br[i][j], c1-1] = _moment(mk[3], E, den)
                iz = np.flatnonzero(H[r0:r1, c1-1] == 0)
                if iz.size:
                    t2 = _horizontal(t, T[i][j+1])
                    E2 = _env(left[j], right[j+2], t2.shape)
                    Y = _horizontal(mk[0][iz, -1], marks[i][j+1][0][iz, 0])
                    qH[r0+iz, c1-1] = _moment(Y, E2, np.sum(t2*E2))
    for i, lay in dl.items():
        row = [_vertical(a, b) for a, b in zip(T[i], T[i+1])]
        left = _push(row, lay, aa[i], True)
        right = _pull(row, lay, bb[i+2], True)
        r = rr[i+1]-1
        for j, t in enumerate(row):
            c0, c1 = cc[j:j+2]
            iz = np.flatnonzero(V[r, c0:c1] == 0)
            if iz.size:
                E = _env(left[j], right[j+1], t.shape)
                Y = _vertical(marks[i][j][0][-1, iz], marks[i+1][j][0][0, iz])
                qV[r, c0+iz] = _moment(Y, E, np.sum(t*E))
    return out


def _run(H, V, h, task, p):
    b = int(p.get('block', 4))
    if b < 1:
        raise ValueError('block must be positive')
    rr = _cuts(h.shape[0], p.get('row_cuts'), b)
    cc = _cuts(h.shape[1], p.get('col_cuts'), b)
    axis = int(p.get('axis', int(len(rr) < len(cc))))
    if axis not in (0, 1):
        raise ValueError('axis must be 0 or 1')
    try:
        if axis:
            out = _grid(V.T, H.T, h.T, cc, rr, task, p)
            if task != 'F':
                out['m'] = out['m'].T.copy()
            if task == 'full':
                out['qH'], out['qV'] = out['qV'].T.copy(), out['qH'].T.copy()
        else:
            out = _grid(H, V, h, rr, cc, task, p)
        return out, True
    except Cap:
        if p.get('strict', False):
            raise
    from screen import mps_obs
    F, m, qH, qV = mps_obs(H, V, h, int(p.get('rank', 8)), axis=0, whole=True)
    out = {'F': float(F)}
    if task != 'F':
        out['m'] = m
    if task == 'full':
        out.update(qH=qH, qV=qV)
    return out, False


def _ref(H, V, h):
    from functional import transfer
    if h.shape[1] > h.shape[0]:
        f, m, a, b = transfer(V.T.copy(), H.T.copy(), h.T.copy())
        return f, m.T, b.T, a.T
    return transfer(H, V, h)


def _probe(H, V, h, p):
    t = time.process_time()
    x, exact = _run(H, V, h, 'full', p)
    out = {'strip_s': float(time.process_time()-t), 'strip_exact': int(exact)}
    if h.size <= 256:
        from screen import mps_obs
        t = time.process_time()
        mps = mps_obs(H, V, h, int(p.get('rank', 8)), axis=0, whole=True)
        out['mps_full_s'] = float(time.process_time()-t)
    if min(h.shape) <= 8:
        t = time.process_time()
        ref = _ref(H, V, h)
        out['transfer_full_s'] = float(time.process_time()-t)
        for name, a, z in zip(('F','m','qH','qV'), ref, mps):
            out[name+'_max'] = float(np.max(np.abs(x[name]-a), initial=0.0))
            out['mps_'+name+'_max'] = float(np.max(np.abs(z-a), initial=0.0))
        if exact:
            try:
                q, _ = _run(H, V, h, 'full', dict(p, axis=1-int(p.get('axis', int(len(_cuts(h.shape[0],p.get('row_cuts'),int(p.get('block',4)))) < len(_cuts(h.shape[1],p.get('col_cuts'),int(p.get('block',4))))))), strict=True))
                out['orientation_max'] = max(float(np.max(np.abs(q[k]-x[k]), initial=0.0)) for k in x)
            except Cap:
                out['reverse_capped'] = 1
    # Open 2x2 three-edge path: zero seam observable and finite original source.
    J, K, L = .61, .83, -.47
    HH = np.array([[0.], [J]])
    VV = np.array([[K, L]])
    hh = np.zeros((2, 2))
    pp = {'row_cuts': [0, 2], 'col_cuts': [0, 1, 2], 'axis': 0, 'side_cap': 2, 'strict': True}
    z, _ = _run(HH, VV, hh, 'full', pp)
    out['path_zero_q'] = float(z['qH'][0, 0])
    out['path_product_of_means'] = float(np.prod(z['m'][0]))
    out['path_closed_form_err'] = float(abs(z['qH'][0, 0]-np.tanh(J)*np.tanh(K)*np.tanh(L)))
    d = 1e-5
    A, B = HH.copy(), HH.copy()
    A[0, 0], B[0, 0] = d, -d
    out['path_source_err'] = float(abs((_ref(A,VV,hh)[0]-_ref(B,VV,hh)[0])/(2*d)-z['qH'][0,0]))
    za = _run(A,VV,hh,'F',pp)[0]['F']
    zb = _run(B,VV,hh,'F',pp)[0]['F']
    out['path_strip_source_err'] = float(abs((za-zb)/(2*d)-z['qH'][0,0]))
    if exact and min(h.shape) <= 8:
        v = np.zeros_like(h)
        v[0,0] = 1.
        y = solve(H,V,h,'Cv',dict(p,v=v,eps=d))['Cv']
        yy = solve(H,V,h,'Cv',dict(p,v=v,eps=d/2))['Cv']
        refcv = (_ref(H,V,h+d*v)[1]-_ref(H,V,h-d*v)[1])/(2*d)
        out['Cv_step_halving_max'] = float(np.max(np.abs(y-yy)))
        out['Cv_ref_max'] = float(np.max(np.abs(y-refcv)))
        out['Cv_Ising_diag_err'] = float(abs(y[0,0]-(1-x['m'][0,0]**2)))
    return out


def solve(H, V, h, task, policy):
    H, V, h = [np.asarray(x, dtype=np.float64) for x in (H,V,h)]
    p = {} if policy is None else policy
    if h.ndim != 2 or not h.size:
        raise ValueError('h must be a nonempty matrix')
    r, c = h.shape
    if H.shape != (r,c-1) or V.shape != (r-1,c) or not all(np.isfinite(x).all() for x in (H,V,h)):
        raise ValueError('invalid bond shapes or nonfinite coefficients')
    if task == 'probe':
        return _probe(H,V,h,p)
    if task == 'Cv':
        v = np.asarray(p['v'], dtype=np.float64)
        d = float(p.get('eps', 1e-5))
        if v.shape != h.shape or not np.isfinite(v).all() or not np.isfinite(d) or d <= 0:
            raise ValueError('invalid field direction or step')
        a = _run(H,V,h+d*v,'Fm',p)[0]['m']
        b = _run(H,V,h-d*v,'Fm',p)[0]['m']
        return {'Cv': (a-b)/(2*d)}
    if task not in ('F', 'Fm', 'full'):
        raise NotImplementedError(task)
    return _run(H,V,h,task,p)[0]
