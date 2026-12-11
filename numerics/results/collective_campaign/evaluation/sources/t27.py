import time
import numpy as np
import boundary
import parent_t12 as parent


def _apply(v, mats):
    x = np.asarray(v, dtype=float).copy()
    for i, g in enumerate(mats):
        d = 1 << i
        z = x.reshape(-1, 2*d)
        a, b = z[:, :d].copy(), z[:, d:].copy()
        z[:, :d] = g[0, 0]*a + g[0, 1]*b
        z[:, d:] = g[1, 0]*a + g[1, 1]*b
    return x


def _exact_law(u, v, j):
    sign = np.array([[1., -1.], [-1., 1.]])
    gs = [np.exp(x*sign-abs(x)) for x in j]
    if any(np.min(g) == 0 for g in gs):
        raise ValueError('seam gates underflow')
    gv, gu = _apply(v, gs), _apply(u, gs)
    z = np.dot(u, gv)
    if z <= 0 or not np.isfinite(z):
        raise ValueError('invalid joining normalizer')
    energy = 0.
    for i, x in enumerate(j):
        if x:
            dg = gs.copy()
            dg[i] = dg[i]*sign
            energy += x*np.dot(u, _apply(v, dg))/z
    px, py = u*gv/z, v*gu/z
    value = energy + np.log(z) - np.dot(px, np.log(gv)) - np.dot(py, np.log(gu))
    return float(value)


def _fit_markov(p, w, k):
    size = 1 << k
    mask = size-1
    idx = np.arange(p.size, dtype=np.int64)
    state = np.zeros(p.size, dtype=np.int64)
    out = np.empty((w, size, 2))
    for i in range(w):
        bit = (idx >> i) & 1
        count = np.bincount(2*state+bit, weights=p, minlength=2*size).reshape(size, 2)
        den = count.sum(axis=1)
        out[i] = np.divide(count, den[:, None], out=np.full_like(count, .5), where=den[:, None] > 0)
        state = ((state << 1) | bit) & mask
    return out


def _model(a, b, j, k):
    w, nstate, _ = a.shape
    ns = nstate*nstate
    mask = nstate-1
    sign = np.array([[1., -1.], [-1., 1.]])
    gates = np.exp(j[:, None, None]*sign[None, :, :] - np.abs(j)[:, None, None])
    nxt = np.empty((ns, 4), dtype=np.int64)
    weight = np.empty((w, ns, 4))
    for s in range(ns):
        sa, sb = divmod(s, nstate)
        for x in range(2):
            for y in range(2):
                branch = 2*x+y
                nxt[s, branch] = (((sa << 1) | x) & mask)*nstate + (((sb << 1) | y) & mask)
                weight[:, s, branch] = a[:, sa, x]*b[:, sb, y]*gates[:, x, y]
    back = np.empty((w+1, ns))
    back[w] = 1.
    logscale = 0.
    for i in range(w-1, -1, -1):
        raw = np.sum(weight[i]*back[i+1, nxt], axis=1)
        scale = float(np.max(raw))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('invalid compressed normalizer')
        back[i] = raw/scale
        logscale += np.log(scale)
    return gates, nxt, weight, back, float(logscale + np.log(back[0, 0]))


def _log_marginal(bits, own, hidden, gates, k):
    n, w = bits.shape
    size = 1 << k
    mask = size-1
    alpha = np.zeros((n, size))
    alpha[:, 0] = 1.
    own_state = np.zeros(n, dtype=np.int64)
    logs = np.zeros(n)
    for i in range(w):
        bit = bits[:, i]
        fac = own[i, own_state, bit]
        new = np.zeros_like(alpha)
        for s in range(size):
            for z in range(2):
                ns = ((s << 1) | z) & mask
                new[:, ns] += alpha[:, s]*fac*hidden[i, s, z]*gates[i, bit, z]
        norm = new.sum(axis=1)
        if np.any(norm <= 0) or not np.isfinite(norm).all():
            raise ValueError('zero compressed marginal')
        logs += np.log(norm)
        alpha = new/norm[:, None]
        own_state = ((own_state << 1) | bit) & mask
    return logs


def _sample_mi(a, b, j, k, n, seed):
    gates, nxt, weight, back, logz = _model(a, b, j, k)
    w = len(j)
    rng = np.random.default_rng(seed)
    state = np.zeros(n, dtype=np.int64)
    xb = np.empty((n, w), dtype=np.int8)
    yb = np.empty((n, w), dtype=np.int8)
    logq = np.zeros(n)
    rows = np.arange(n)
    for i in range(w):
        probs = weight[i, state, :]*back[i+1, nxt[state, :]]
        cdf = np.cumsum(probs, axis=1)
        branch = np.sum(cdf < rng.random(n)[:, None]*cdf[:, -1, None], axis=1)
        branch = np.minimum(branch, 3)
        wb = weight[i, state, branch]
        if np.any(wb <= 0):
            raise ValueError('sampled zero branch')
        logq += np.log(wb)
        xb[:, i], yb[:, i] = branch//2, branch % 2
        state = nxt[state, branch]
    lx = _log_marginal(xb, a, b, gates, k)
    ly = _log_marginal(yb, b, a, gates.transpose(0, 2, 1), k)
    scores = logq + logz - lx - ly
    return float(np.mean(scores)), float(np.std(scores, ddof=1)/np.sqrt(n))


def _probe(H, V, h, policy):
    started = time.perf_counter()
    if 'row_cuts' not in policy or 'col_cuts' not in policy:
        raise ValueError('probe requires fixture row_cuts and col_cuts')
    geometry = {'row_cuts': policy['row_cuts'], 'col_cuts': policy['col_cuts']}
    col = int(policy.get('cut_column', H.shape[1]//2))
    cut = boundary.sparse_cut(H, V, h, geometry, col, rank=None)
    ref = cut.solve()
    u, v = np.asarray(cut.U, dtype=float).ravel(), np.asarray(cut.V, dtype=float).ravel()
    if u.size != v.size or u.size == 0 or u.size & (u.size-1) or u.size > 65536:
        raise ValueError('requires explicit exact halves of at most 16 ports')
    if not np.isfinite(u).all() or not np.isfinite(v).all() or np.min(u) < 0 or np.min(v) < 0 or u.sum() <= 0 or v.sum() <= 0:
        raise ValueError('half laws must be finite and nonnegative')
    u, v = u/u.sum(), v/v.sum()
    w = u.size.bit_length()-1
    candidates = []
    for c in (col-1, col):
        if 0 <= c < H.shape[1]:
            j = np.asarray(H[:, c], dtype=float)
            j = j[j != 0]
            if j.size == w:
                val = _exact_law(u, v, j)
                candidates.append((abs(val-float(ref['I'])), c, j, val))
    if not candidates:
        raise ValueError('cannot align seam endpoints with half-law bits')
    # Oracle alignment is exclusively a probe audit, not a deployment decision.
    error, c, j, reconstructed = min(candidates, key=lambda z: z[0])
    if error > 1e-7:
        raise ValueError('half-law bit or seam convention failed exact audit')
    n = int(policy.get('samples', 4000))
    if n < 2 or n > 200000:
        raise ValueError('samples must be between 2 and 200000')
    seed = int(policy.get('seed', 2718))
    results = []
    for k in (0, 1, 2):
        t = time.perf_counter()
        a, b = _fit_markov(u, w, k), _fit_markov(v, w, k)
        estimate, se = _sample_mi(a, b, j, k, n, seed)
        results.append({'order': k, 'I': estimate, 'sampling_se': se, 'sampling_se_kind': 'iid scores under fitted law', 'seconds_fit_and_sample': time.perf_counter()-t})
    ranks = []
    for r in (2, 8):
        t = time.perf_counter()
        try:
            z = boundary.sparse_cut(H, V, h, geometry, col, rank=r).solve()
            ranks.append({'rank': r, 'I': float(z['I']), 'seconds': time.perf_counter()-t})
        except Exception as e:
            ranks.append({'rank': r, 'error': str(e), 'seconds': time.perf_counter()-t})
    return {'ports': w, 'seam_column_audited': c, 'reference_I_probe_only': float(ref['I']), 'reconstructed_exact_I': reconstructed, 'exact_audit_error': error, 'sample_count': n, 'compressed_law': 'positive finite-memory Markov halves with exact seam and conditional sampling', 'fit_limitation': 'fitted from explicit exact 2**w half vectors; not a scalable physical-half constructor', 'estimates': results, 'rank_controls': ranks, 'trace': ['exact half-vector construction', 'oracle seam-convention audit in probe only', 'fit orders 0, 1, 2', 'iid conditional samples', 'rank 2 and 8 controls'], 'total_seconds': time.perf_counter()-started}


def solve(H, V, h, task, policy):
    H, V, h = np.asarray(H, dtype=float), np.asarray(V, dtype=float), np.asarray(h, dtype=float)
    if h.ndim != 2 or H.shape != (h.shape[0], h.shape[1]-1) or V.shape != (h.shape[0]-1, h.shape[1]):
        raise ValueError('incompatible physical grid shapes')
    if not all(np.isfinite(x).all() for x in (H, V, h)):
        raise ValueError('nonfinite physical parameter')
    policy = {} if policy is None else dict(policy)
    if task == 'probe':
        return _probe(H, V, h, policy)
    return parent.solve(H, V, h, task, policy)
