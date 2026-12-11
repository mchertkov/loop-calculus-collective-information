import numpy as np


def _states(n):
    ids = np.arange(1 << n, dtype=np.uint64)
    return (1 - 2 * ((ids[:, None] >> np.arange(n, dtype=np.uint64)) & 1).astype(np.int8))


def _energy(S, H, V, h):
    R, C = h.shape
    T = S.reshape(-1, R, C)
    e = T.reshape(len(S), -1) @ h.ravel()
    e += np.sum(T[:, :, :-1] * T[:, :, 1:] * H, axis=(1, 2))
    e += np.sum(T[:, :-1, :] * T[:, 1:, :] * V, axis=(1, 2))
    return e


def _normalize(logw):
    z = float(np.max(logw))
    w = np.exp(logw - z)
    total = float(w.sum())
    return w / total, z + np.log(total)


def _mi(p, R, C, cut):
    n = R * C
    left = [r*C+c for r in range(R) for c in range(cut)]
    right = [r*C+c for r in range(R) for c in range(cut, C)]
    ids = np.arange(1 << n, dtype=np.uint64)
    a = np.zeros(len(ids), dtype=np.int64)
    b = np.zeros(len(ids), dtype=np.int64)
    for k, j in enumerate(left):
        a |= (((ids >> np.uint64(j)) & 1).astype(np.int64) << k)
    for k, j in enumerate(right):
        b |= (((ids >> np.uint64(j)) & 1).astype(np.int64) << k)
    nb = 1 << len(right)
    table = np.bincount(a * nb + b, weights=p, minlength=(1 << n)).reshape(1 << len(left), nb)
    denom = table.sum(axis=1)[:, None] * table.sum(axis=0)[None, :]
    ok = table > 0
    return float(np.sum(table[ok] * np.log(table[ok] / denom[ok])))


def _pair(m1, m2, q):
    s = np.array([1.0, -1.0])
    return (1 + s[:, None]*m1 + s[None, :]*m2 + s[:, None]*s[None, :]*q) / 4


def _coords(pair, R, C):
    if isinstance(pair, dict):
        a, b = pair['i'], pair['j']
    else:
        a, b = pair
    a, b = tuple(map(int, a)), tuple(map(int, b))
    if len(a) != 2 or len(b) != 2 or not (0 <= a[0] < R and 0 <= a[1] < C and 0 <= b[0] < R and 0 <= b[1] < C):
        raise ValueError('invalid physical pair')
    return a, b


def _probe(S, p, F, H, V, h, cut):
    R, C = h.shape
    n = R*C
    T = S[::2].reshape(-1, R, C).astype(float)
    B = np.sum(T[:, :, :-1]*T[:, :, 1:]*H, axis=(1, 2))
    B += np.sum(T[:, :-1, :]*T[:, 1:, :]*V, axis=(1, 2))
    field = T.reshape(len(T), n) @ h.ravel()
    # The anchor is summed exactly, not dropped: its two weights are exp(B +/- field).
    anchor_weights, Fdual = _normalize(np.r_[B + field, B - field])
    half = len(T)
    pd = np.empty_like(p)
    pd[::2] = anchor_weights[:half]
    pd[::-2] = anchor_weights[half:]
    zero_weights, Fzero = _normalize(np.r_[B, B])
    pzero = np.empty_like(p)
    pzero[::2] = zero_weights[:half]
    pzero[::-2] = zero_weights[half:]

    # Two physical bond-parity paths from the anchor to every site.
    bh = T[:, :, :-1]*T[:, :, 1:]
    bv = T[:, :-1, :]*T[:, 1:, :]
    max_path_error = 0.0
    max_reconstruction_error = 0.0
    for r in range(R):
        for c in range(C):
            path_hv = np.prod(bh[:, 0, :c], axis=1) * np.prod(bv[:, :r, c], axis=1)
            path_vh = np.prod(bv[:, :r, 0], axis=1) * np.prod(bh[:, r, :c], axis=1)
            max_path_error = max(max_path_error, float(np.max(np.abs(path_hv-path_vh))))
            max_reconstruction_error = max(max_reconstruction_error, float(np.max(np.abs(path_hv-T[:, r, c]))))

    m = p @ S
    m0 = pzero @ S
    flatT = T.reshape(half, n)
    parity_w = anchor_weights[:half] + anchor_weights[half:]
    anchor_m = np.tanh(field)
    mdual = (parity_w * anchor_m) @ flatT
    cov0 = (S.astype(float).T * pzero) @ S.astype(float)
    linear = cov0 @ h.ravel()
    q = np.sum(p * S[:, 0] * S[:, -1])
    q0 = np.sum(pzero * S[:, 0] * S[:, -1])

    # An arbitrary site gauge changes labels, but not physical MI or the law after relabeling.
    rng = np.random.default_rng(73129)
    g = rng.choice(np.array([-1, 1]), size=(R, C))
    pg, Fg = _normalize(_energy(S, H*g[:, :-1]*g[:, 1:], V*g[:-1, :]*g[1:, :], h*g))
    flip = sum((1 << j) for j, x in enumerate(g.ravel()) if x < 0)
    relabeled = p[np.arange(len(p), dtype=np.int64) ^ flip]
    mi = _mi(p, R, C, cut)
    return {
        'method': 'exact anchor-plus-bond-parity reconstruction; exhaustive control',
        'states': int(len(p)),
        'physical_I': mi,
        'dual_reconstructed_I': _mi(pd, R, C, cut),
        'field_dropped_physical_I': _mi(pzero, R, C, cut),
        'dual_logZ_error': float(abs(Fdual-F)),
        'dual_law_max_error': float(np.max(np.abs(pd-p))),
        'dual_magnetization_max_error': float(np.max(np.abs(mdual-m))),
        'path_disagreement_max': max_path_error,
        'path_vs_physical_spin_max': max_reconstruction_error,
        'field_dropped_magnetization_max_error': float(np.max(np.abs(m0-m))),
        'field_dropped_corner_pair_error': float(abs(q0-q)),
        'linear_response_magnetization_max_error': float(np.max(np.abs(linear-m))),
        'gauge_law_max_error': float(np.max(np.abs(pg-relabeled))),
        'gauge_logZ_error': float(abs(Fg-F)),
        'gauge_I_error': float(abs(_mi(pg, R, C, cut)-mi)),
        'field_dropped_logZ_difference': float(Fzero-F),
        'trace': ['enumerate physical spins', 'sum anchor conditional on physical bond parities', 'compare two parity paths', 'test deterministic site gauge', 'compare discarded-field and zero-field linear-response controls'],
        'interval_kind': 'diagnostics in float64; not certified'
    }


def solve(H, V, h, task, policy):
    H = np.asarray(H, dtype=float)
    V = np.asarray(V, dtype=float)
    h = np.asarray(h, dtype=float)
    policy = {} if policy is None else policy
    if h.ndim != 2:
        raise ValueError('h must be a matrix')
    R, C = h.shape
    if R < 1 or C < 2 or H.shape != (R, C-1) or V.shape != (R-1, C):
        raise ValueError('incompatible lattice shapes')
    if not (np.isfinite(H).all() and np.isfinite(V).all() and np.isfinite(h).all()):
        raise ValueError('nonfinite parameters')
    if R*C > 16:
        raise ValueError('exhaustive physical/parity control is limited to 16 spins')
    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unknown task')
    cut = int(policy.get('cut_column', C//2))
    if not 1 <= cut < C:
        raise ValueError('cut_column must separate columns cut-1 and cut')
    S = _states(R*C)
    p, F = _normalize(_energy(S, H, V, h))
    if task == 'probe':
        return _probe(S, p, F, H, V, h, cut)
    out = {'trace': ['exact enumeration of physical spins; float64']}
    if task in ('scalar', 'joint'):
        out['F'] = float(F)
    if task in ('MI', 'joint'):
        out['I'] = _mi(p, R, C, cut)
        out['interval'] = [0.0, float(min(R*np.log(2.0), 2*np.sum(np.abs(H[:, cut-1]))))]
        out['interval_kind'] = 'analytic coupling and area bounds, evaluated in float64; not outward-rounded'
    if task in ('local', 'joint'):
        m = (p @ S).reshape(R, C)
        T = S.reshape(-1, R, C)
        qh = np.sum(p[:, None, None]*T[:, :, :-1]*T[:, :, 1:], axis=0)
        qv = np.sum(p[:, None, None]*T[:, :-1, :]*T[:, 1:, :], axis=0)
        out['singleton'] = np.stack(((1+m)/2, (1-m)/2), axis=-1)
        out['horizontal'] = _pair(m[:, :-1, None, None], m[:, 1:, None, None], qh[:, :, None, None]) if False else np.empty((R, C-1, 2, 2))
        out['vertical'] = np.empty((R-1, C, 2, 2))
        for r in range(R):
            for c in range(C-1):
                out['horizontal'][r, c] = _pair(m[r, c], m[r, c+1], qh[r, c])
        for r in range(R-1):
            for c in range(C):
                out['vertical'][r, c] = _pair(m[r, c], m[r+1, c], qv[r, c])
        out['longer'] = []
        for pair in policy.get('pairs', []):
            a, b = _coords(pair, R, C)
            q = float(np.sum(p*T[:, a[0], a[1]]*T[:, b[0], b[1]]))
            out['longer'].append({'i': list(a), 'j': list(b), 'probabilities': _pair(m[a], m[b], q)})
    return out
