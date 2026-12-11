import time
import numpy as np
import boundary
import parent_t12 as parent


def _fit(p, rank):
    w = p.size.bit_length() - 1
    x = p.reshape((2,) * w, order='F').copy()
    cores, d = [], 1
    for _ in range(w - 1):
        u, s, v = np.linalg.svd(x.reshape(2*d, -1), full_matrices=False)
        k = min(rank, len(s))
        cores.append(u[:, :k].reshape(d, 2, k))
        x, d = s[:k, None] * v[:k], k
    return cores + [x.reshape(d, 2, 1)]


def _expand(cores):  # exact-width audit only
    x = np.ones((1, 1))
    for g in cores:
        l, _, r = g.shape
        x = (x @ g.reshape(l, 2*r)).reshape(-1, r)
    return x.reshape((2,) * len(cores)).ravel(order='F') ** 2


def _gates(j):
    k = np.exp(j[:, None, None] * np.array([[1., -1.], [-1., 1.]]) - np.abs(j)[:, None, None])
    if not np.isfinite(k).all() or np.any(k <= 0):
        raise ValueError('invalid or underflowed seam gate')
    return k


def _double(g):
    l, _, r = g.shape
    return np.einsum('asb,csd->sacbd', g, g).reshape(2, l*l, r*r)


def _scores(A, B, K, n, seed, forced=None):
    D, T = list(map(_double, A)), list(map(_double, B))
    w = len(K)
    E = [None] * w + [np.ones((1, 1))]
    for i in reversed(range(w)):
        E[i] = sum(K[i,s,t] * (D[i][s] @ E[i+1] @ T[i][t].T)
                   for s in range(2) for t in range(2))
    z = float(E[0][0,0])
    if not np.isfinite(z) or z <= 0:
        raise ValueError('invalid joined normalization')
    p, q, a, b = (np.ones((n, 1)) for _ in range(4))
    ell, logp = np.full(n, np.log(z)), np.zeros(n)
    rng, rows = np.random.default_rng(seed), np.arange(n)
    for i, k in enumerate(K):
        P = np.einsum('na,asb->nsb', p, A[i])
        Q = np.einsum('na,asb->nsb', q, B[i])
        X = (P[..., :, None] * P[..., None, :]).reshape(n, 2, -1)
        Y = (Q[..., :, None] * Q[..., None, :]).reshape(n, 2, -1)
        mass = ((X @ E[i+1] @ Y.transpose(0,2,1)) * k).reshape(n, 4)
        cdf = mass.cumsum(axis=1)
        total = cdf[:, -1]
        if not np.isfinite(cdf).all() or np.any(mass < 0) or np.any(total <= 0):
            raise ValueError('invalid conditional mass; no clipping')
        draw = ((rng.random(n)*total)[:,None] >= cdf[:,:3]).sum(axis=1) if forced is None else forced[:,i]
        chosen = mass[rows, draw]
        if np.any(chosen <= 0):
            raise ValueError('zero selected conditional mass')
        s, t = draw // 2, draw % 2
        logp += np.log(chosen) - np.log(total)
        p, q = P[rows,s], Q[rows,t]
        p /= np.max(np.abs(p), axis=1, keepdims=True)
        q /= np.max(np.abs(q), axis=1, keepdims=True)
        a = (a @ D[i][0])*k[0,t,None] + (a @ D[i][1])*k[1,t,None]
        b = (b @ T[i][0])*k[s,0,None] + (b @ T[i][1])*k[s,1,None]
        ell += np.log(k[s,t])
    tails = np.column_stack((a[:,0], b[:,0]))
    if not np.isfinite(tails).all() or np.any(tails <= 0):
        raise ValueError('invalid marginal contraction')
    return ell - np.log(tails).sum(axis=1), logp


def _audit():
    u, v = np.array([3.,1.,1.,3.])/8, np.arange(1.,5.)/10
    A, B = _fit(np.sqrt(u)*[1,1,-1,1], 2), _fit(np.sqrt(v), 2)
    K = _gates(np.array([.4, -.65]))
    x, y = np.repeat(np.arange(4), 4), np.tile(np.arange(4), 4)
    s, t = [(z[:,None] >> np.arange(2)) & 1 for z in (x,y)]
    p = (u[x]*v[y]*K[np.arange(2),s,t].prod(axis=1)).reshape(4,4)
    p /= p.sum()
    ref = np.log(p / (p.sum(axis=1)[:,None]*p.sum(axis=0)))
    ell, logp = _scores(A, B, K, 16, 0, 2*s+t)
    err = float(max(np.max(abs(ell-ref.ravel())), np.max(abs(np.exp(logp)-p.ravel()))))
    if err > 1e-12:
        raise ValueError('two-bridge conditional audit failed')
    return err


def _gate(x, k, i):
    return (k @ x.reshape(-1,2,1<<i)).reshape(-1)


def _table_mi(u, v, K):  # explicit half vectors, never an explicit joint table
    f = [v]
    for i, k in enumerate(K):
        f.append(_gate(f[-1], k, i))
    z = u @ f[-1]
    g, e = u, 0.
    for i in reversed(range(len(K))):
        k = K[i]
        e += g @ _gate(f[i], k*np.log(k), i)
        g = _gate(g, k.T, i)
    return float(np.log(z) + (e-(u*f[-1]) @ np.log(f[-1])-(v*g) @ np.log(g))/z)


def _halves(cut):
    out = []
    for raw in (cut.U, cut.V):
        x = np.asarray(raw, dtype=float).reshape(-1)
        if not np.isfinite(x).all() or np.any(x < 0) or x.max() <= 0:
            raise ValueError('invalid exact half weights')
        x = x / x.max()
        out.append(x / x.sum())
    return out


def solve(H, V, h, task, policy):
    if task != 'probe':
        return parent.solve(H, V, h, task, policy)
    audit = _audit()
    if policy.get('audit_only', False):
        return {'two_bridge_max_error': audit}
    col = int(policy.get('cut_column', h.shape[1]//2))
    if not 0 < col < h.shape[1] or not all(k in policy for k in ('row_cuts','col_cuts')):
        raise ValueError('paired probe needs a valid cut column and both geometry arrays')
    geometry = {k: policy[k] for k in ('row_cuts','col_cuts')}
    seam = H[:,col-1]
    j = seam[seam != 0]
    w = len(j)
    if not 2 <= w <= 16:
        raise ValueError('paired exact-width probe requires 2 to 16 active ports')
    n = int(policy.get('samples', 2048))
    if not 2 <= n <= 8192:
        raise ValueError('samples must be in [2,8192]')
    rows, fits = [], {}
    for scale in (.4, 1.75):
        start = time.process_time()
        Hs = H.copy()
        Hs[:,col-1] = scale * seam
        cut = boundary.sparse_cut(Hs, V, h, geometry, col, rank=None)
        halves = _halves(cut)
        if any(p.size != 1<<w for p in halves):
            raise ValueError('active seam and half-vector sizes disagree')
        if not rows:
            saved = halves
        delta = float(max(np.max(abs(x-y)) for x,y in zip(saved,halves)))
        K = _gates(scale*j)
        ref = float(cut.solve()['I'])
        check = abs(_table_mi(*halves, K)-ref)
        if delta > 1e-12 or not np.isfinite(check) or check > 1e-9:
            raise ValueError('half-law invariance or port-order/MI audit failed')
        row = {'scale_relative_to_input':scale, 'physical_I':ref, 'exact_control_cpu_s':time.process_time()-start,
               'half_max_change':delta, 'gate_audit_error':check, 'ranks':[]}
        for rank in (2,8):
            item = {'rank':rank}
            if not rows:
                start = time.process_time()
                fits[rank] = tuple(_fit(np.sqrt(p),rank) for p in saved)
                item['oracle_fit_cpu_s'] = time.process_time()-start
            A,B = fits[rank]
            represented = _table_mi(_expand(A),_expand(B),K)
            start = time.process_time()
            scores,_ = _scores(A,B,K,n,123456)
            mi = float(scores.mean())
            item.update(I=mi, represented_I=represented, sampling_SE=float(scores.std(ddof=1)/np.sqrt(n)),
                        sampling_error=mi-represented, compression_bias=represented-ref,
                        sampler_cpu_s=time.process_time()-start)
            start = time.process_time()
            try:
                base = float(boundary.sparse_cut(Hs,V,h,geometry,col,rank=rank).solve()['I'])
                if not np.isfinite(base):
                    raise ValueError('nonfinite baseline MI')
                item['coarse_MPS_signed_error'] = base-ref
            except (ValueError, ArithmeticError) as exc:
                item['coarse_MPS_failure'] = str(exc)[:220]
            item['coarse_MPS_cpu_s'] = time.process_time()-start
            row['ranks'].append(item)
        rows.append(row)
    shift = rows[1]['ranks'][0]['compression_bias']-rows[0]['ranks'][0]['compression_bias']
    return {'two_bridge_max_error':audit, 'ports':w, 'samples_per_strength':n, 'paired':rows,
            'rank2_bias_shift':shift, 'rank2_mechanism_hit':abs(shift)>1e-4,
            'interval_kind':'none; sampling SE is for the represented law only'}
