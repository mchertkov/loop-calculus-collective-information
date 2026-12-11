import time
import numpy as np
from functional import transfer
import public_t16_syntax as port


def _validate(H, V, h):
    H, V, h = (np.asarray(x, dtype=np.float64) for x in (H, V, h))
    if h.ndim != 2 or min(h.shape) < 1:
        raise ValueError('h must be a nonempty matrix')
    R, C = h.shape
    if H.shape != (R, C-1) or V.shape != (R-1, C):
        raise ValueError('incorrect bond shapes')
    if not all(np.isfinite(x).all() for x in (H, V, h)):
        raise ValueError('inputs must be finite')
    return H, V, h


def _physical_transfer(H, V, h, task, cap):
    if min(h.shape) > cap:
        raise ValueError('transfer width exceeds max_transfer_width')
    if h.shape[0] < h.shape[1]:
        f, m, qv, qh = transfer(V.T.copy(), H.T.copy(), h.T.copy())
        m, qh, qv = m.T, qh.T, qv.T
    else:
        f, m, qh, qv = transfer(H, V, h)
    out = {'F': float(f)}
    if task in ('Fm', 'full'):
        out['m'] = np.asarray(m, dtype=np.float64)
    if task == 'full':
        out['qH'] = np.asarray(qh, dtype=np.float64)
        out['qV'] = np.asarray(qv, dtype=np.float64)
    return out


def _reference(H, V, h, task, p):
    backend = p.get('reference_backend', 'port')
    if backend == 'transfer':
        return _physical_transfer(H, V, h, task, int(p.get('max_transfer_width', 10)))
    if backend != 'port':
        raise ValueError('reference_backend must be port or transfer')
    pp = dict(p)
    for key in ('reference_backend', 'max_transfer_width', 'edges', 'shift',
                'max_cancellation', 'cv_step', 'v'):
        pp.pop(key, None)
    # No approximate baseline fallback is permitted in the scientific branch.
    pp['strict'] = True
    return port.solve(H, V, h, task, pp)


def _edge_list(H, V, p):
    R, C = H.shape[0], V.shape[1]
    if 'edges' not in p:
        candidates = []
        for kind, a in (('H', H), ('V', V)):
            for i, j in np.ndindex(a.shape):
                if a[i, j] != 0:
                    candidates.append((-abs(float(a[i, j])), kind, i, j))
        candidates.sort()
        edges = [(x[1], x[2], x[3]) for x in candidates[:2]]
    else:
        edges = []
        for item in p['edges']:
            if len(item) != 3:
                raise ValueError('each edge must be [H or V, row, col]')
            kind, i, j = item[0], int(item[1]), int(item[2])
            if kind not in ('H', 'V'):
                raise ValueError('edge kind must be H or V')
            a = H if kind == 'H' else V
            if not (0 <= i < a.shape[0] and 0 <= j < a.shape[1]):
                raise ValueError('edge index out of bounds')
            edges.append((kind, i, j))
    if len(edges) > 2 or len(set(edges)) != len(edges):
        raise ValueError('choose at most two distinct edges')
    # A zero edge needs no restoration, but its physical q remains in the reference output.
    return [e for e in edges if (H if e[0] == 'H' else V)[e[1], e[2]] != 0]


def _restore(H, V, h, task, p):
    edges = _edge_list(H, V, p)
    if not edges:
        return _reference(H, V, h, task, p)
    H0, V0 = H.copy(), V.copy()
    sites, terms = [], []
    for kind, i, j in edges:
        a = H if kind == 'H' else V
        (H0 if kind == 'H' else V0)[i, j] = 0.0
        u = (i, j)
        v = (i, j+1) if kind == 'H' else (i+1, j)
        for site in (u, v):
            if site not in sites:
                sites.append(site)
        terms.append((float(a[i, j]), u, v))
    n = len(sites)
    spins = np.array([[1.0 if (mask >> k) & 1 else -1.0
                       for k in range(n)] for mask in range(1 << n)])
    shift = float(p.get('shift', 1.0))
    if not np.isfinite(shift) or not 0.25 <= shift <= 3.0:
        raise ValueError('shift must be between 0.25 and 3')
    # A[s,t] = exp(shift * s.t); solve A w = exp(sum J ss - c).
    # Scaling by c prevents overflow in the restoration factor.
    A = np.exp(shift * (spins @ spins.T))
    c = sum(abs(J) for J, _, _ in terms)
    exponents = np.zeros(len(spins))
    for J, u, v in terms:
        exponents += J * spins[:, sites.index(u)] * spins[:, sites.index(v)]
    weights = np.linalg.solve(A, np.exp(exponents - c))
    results = []
    for tau in spins:
        hs = h.copy()
        for k, site in enumerate(sites):
            hs[site] += shift * tau[k]
        results.append(_reference(H0, V0, hs, task, p))
    fs = np.array([float(x['F']) for x in results])
    fmax = float(np.max(fs))
    scaled = weights.astype(np.longdouble) * np.exp((fs - fmax).astype(np.longdouble))
    denominator = np.sum(scaled, dtype=np.longdouble)
    if not np.isfinite(denominator) or denominator <= 0:
        raise FloatingPointError('nonpositive restored partition estimate')
    cancellation = float(np.sum(np.abs(scaled), dtype=np.longdouble) / denominator)
    if cancellation > float(p.get('max_cancellation', 1e10)):
        raise FloatingPointError('signed restoration is too ill-conditioned')
    out = {'F': float(c + fmax + np.log(denominator))}
    keys = [] if task == 'F' else (['m'] if task == 'Fm' else ['m', 'qH', 'qV'])
    for key in keys:
        stack = np.stack([np.asarray(x[key], dtype=np.longdouble) for x in results])
        shape = (len(scaled),) + (1,) * (stack.ndim - 1)
        value = np.sum(stack * scaled.reshape(shape), axis=0, dtype=np.longdouble) / denominator
        out[key] = np.asarray(value, dtype=np.float64)
    return out


def _probe():
    # Tiny all-output smoke, including a zero physical edge and overlapping restored edges.
    h = np.array([[0.17, -0.08], [0.04, 0.11]])
    H = np.array([[0.31], [0.0]])
    V = np.array([[-0.27, 0.19]])
    p = {'reference_backend': 'transfer', 'edges': [['H', 0, 0], ['V', 0, 0]]}
    t0 = time.perf_counter()
    f = solve(H, V, h, 'F', p)
    fm = solve(H, V, h, 'Fm', p)
    full = solve(H, V, h, 'full', p)
    v = np.array([[0.3, -0.4], [0.2, 0.1]])
    cv = solve(H, V, h, 'Cv', dict(p, v=v))
    elapsed = time.perf_counter() - t0
    exact = _physical_transfer(H, V, h, 'full', 10)
    eps = 1e-5
    plus = _physical_transfer(H, V, h + eps*v, 'Fm', 10)['m']
    minus = _physical_transfer(H, V, h - eps*v, 'Fm', 10)['m']
    cvref = (plus-minus)/(2*eps)
    Hp, Hm = H.copy(), H.copy()
    Hp[1, 0] += eps
    Hm[1, 0] -= eps
    zero_fd = (_restore(Hp, V, h, 'F', p)['F'] - _restore(Hm, V, h, 'F', p)['F'])/(2*eps)
    Hp, Hm = H.copy(), H.copy()
    Hp[0, 0] += eps
    Hm[0, 0] -= eps
    selected_fd = (_restore(Hp, V, h, 'F', p)['F'] - _restore(Hm, V, h, 'F', p)['F'])/(2*eps)
    result = {
        'smoke_F_error': float(abs(f['F']-exact['F'])),
        'smoke_Fm_error': float(np.max(np.abs(fm['m']-exact['m']))),
        'smoke_full_m_error': float(np.max(np.abs(full['m']-exact['m']))),
        'smoke_full_q_error': float(max(np.max(np.abs(full['qH']-exact['qH'])), np.max(np.abs(full['qV']-exact['qV'])))),
        'smoke_Cv_error': float(np.max(np.abs(cv['Cv']-cvref))),
        'zero_edge_fd_error': float(abs(zero_fd-full['qH'][1, 0])),
        'selected_edge_fd_error': float(abs(selected_fd-full['qH'][0, 0])),
        'smoke_seconds': float(elapsed),
        'port_probe_ok': 0.0
    }
    # A failed or infeasible strict port calculation is recorded, never substituted.
    try:
        pp = {'edges': p['edges'], 'strict': True, 'max_states': 524288}
        t0 = time.perf_counter()
        direct = _reference(H, V, h, 'full', pp)
        direct_s = time.perf_counter()-t0
        t0 = time.perf_counter()
        restored = _restore(H, V, h, 'full', pp)
        result['port_restored_seconds'] = float(time.perf_counter()-t0)
        result['port_direct_seconds'] = float(direct_s)
        result['port_probe_ok'] = 1.0
        result['port_direct_q_error'] = float(max(np.max(np.abs(direct['qH']-exact['qH'])), np.max(np.abs(direct['qV']-exact['qV']))))
        result['port_restored_q_error'] = float(max(np.max(np.abs(restored['qH']-exact['qH'])), np.max(np.abs(restored['qV']-exact['qV']))))
        result['port_restored_F_error'] = float(abs(restored['F']-exact['F']))
    except (ValueError, RuntimeError, FloatingPointError, MemoryError, KeyError, NotImplementedError):
        pass
    return result


def solve(H, V, h, task, policy):
    if task == 'probe':
        return _probe()
    H, V, h = _validate(H, V, h)
    p = {} if policy is None else dict(policy)
    if task in ('F', 'Fm', 'full'):
        return _restore(H, V, h, task, p)
    if task == 'Cv':
        if 'v' not in p:
            raise ValueError('Cv requires policy[v]')
        v = np.asarray(p['v'], dtype=np.float64)
        if v.shape != h.shape or not np.isfinite(v).all():
            raise ValueError('v must be finite and have h.shape')
        step = float(p.get('cv_step', 1e-5))
        if not np.isfinite(step) or step <= 0:
            raise ValueError('cv_step must be positive')
        delta = step / max(1.0, float(np.max(np.abs(v))))
        mp = _restore(H, V, h + delta*v, 'Fm', p)['m']
        mm = _restore(H, V, h - delta*v, 'Fm', p)['m']
        return {'Cv': (mp-mm)/(2*delta)}
    raise NotImplementedError('unsupported task: ' + str(task))
