import numpy as np
import parent_t08 as parent


def _gate(x, j, bit, derivative=False):
    a = np.exp(j - abs(j))
    b = np.exp(-j - abs(j))
    y = np.asarray(x).reshape(-1, 2, 1 << bit)
    out = np.empty_like(y)
    s = -1.0 if derivative else 1.0
    out[:, 0, :] = a*y[:, 0, :] + s*b*y[:, 1, :]
    out[:, 1, :] = s*b*y[:, 0, :] + a*y[:, 1, :]
    return out.reshape(-1)


def _half(H, V, h, columns, spins):
    r = h.shape[0]
    p = None
    previous = None
    for col in columns:
        if previous is not None:
            edge = min(previous, col)
            for i in range(r):
                p = _gate(p, H[i, edge], i)
        energy = h[:, col] @ spins
        if r > 1:
            energy = energy + (V[:, col, None] * spins[:-1] * spins[1:]).sum(axis=0)
        weight = np.exp(energy - np.max(energy))
        p = weight if p is None else p*weight
        total = p.sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError('boundary normalization failed')
        p /= total
        previous = col
    return p


def _information(m, n, J):
    w = len(J)
    suffix = [None]*(w+1)
    suffix[w] = n
    for i in range(w-1, -1, -1):
        suffix[i] = _gate(suffix[i+1], J[i], i)
    t = suffix[0]
    z = float(np.dot(m, t))
    if not np.isfinite(z) or z <= 0:
        raise ValueError('joining normalization failed')
    left = m
    bridge_energy = 0.0
    for i in range(w):
        bridge_energy += J[i]*float(np.dot(left, _gate(suffix[i+1], J[i], i, True)))/z
        left = _gate(left, J[i], i)
    u = left
    pa = m*t/z
    pb = n*u/z
    if np.any((pa > 0) & (t <= 0)) or np.any((pb > 0) & (u <= 0)):
        raise ValueError('underflow in boundary entropy')
    ia = pa > 0
    ib = pb > 0
    value = bridge_energy - np.abs(J).sum() + np.log(z)
    value -= np.dot(pa[ia], np.log(t[ia]))
    value -= np.dot(pb[ib], np.log(u[ib]))
    return float(value), (t, u, z, pa)


def _round_tt(p, w, rank):
    # C-order tensor axes are physical bits w-1,...,0.
    x = p.reshape((2,)*w)
    cores = []
    left = 1
    for k in range(w-1):
        x = x.reshape(left*2, -1)
        U, s, vh = np.linalg.svd(x, full_matrices=False)
        keep = min(rank, len(s))
        cores.append(U[:, :keep].reshape(left, 2, keep))
        x = s[:keep, None]*vh[:keep]
        left = keep
    cores.append(x.reshape(left, 2, 1))
    y = cores[0]
    for core in cores[1:]:
        y = np.tensordot(y, core, axes=(-1, 0))
    y = y.reshape(-1)
    negative_mass = float(-y[y < 0].sum())
    y = np.maximum(y, 0)
    z = y.sum()
    if not np.isfinite(z) or z <= 0:
        raise ValueError('clipped TT normalization failed')
    return y/z, negative_mass


def _middle_spectrum(p, w):
    k = w//2
    s = np.linalg.svd(p.reshape(1 << k, 1 << (w-k)), compute_uv=False)
    q = s*s
    q /= q.sum()
    q = q[q > 0]
    return float(np.exp(-np.dot(q, np.log(q))))


def _sample_information(n, J, aux, spins, samples, seed):
    t, u, z, pa = aux
    rng = np.random.default_rng(seed)
    cum_a = np.cumsum(pa)
    cum_a[-1] = 1.0
    aa = np.searchsorted(cum_a, rng.random(samples), side='right')
    values = np.empty(samples)
    for k, a in enumerate(aa):
        weights = n.copy()
        for i, j in enumerate(J):
            weights *= np.exp(j*spins[i, a]*spins[i] - abs(j))
        total = weights.sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError('conditional normalization failed')
        cdf = np.cumsum(weights/total)
        cdf[-1] = 1.0
        b = int(np.searchsorted(cdf, rng.random(), side='right'))
        e = float(np.dot(J, spins[:, a]*spins[:, b]) - np.abs(J).sum())
        if t[a] <= 0 or u[b] <= 0:
            raise ValueError('sampled underflowed probability')
        values[k] = e + np.log(z) - np.log(t[a]) - np.log(u[b])
    return float(values.mean()), float(values.std(ddof=1)/np.sqrt(samples))


def _probe(H, V, h, policy):
    H, V, h = (np.asarray(x, dtype=float) for x in (H, V, h))
    if h.ndim != 2 or min(h.shape) < 1:
        raise ValueError('invalid grid')
    r, c = h.shape
    if H.shape != (r, c-1) or V.shape != (r-1, c):
        raise ValueError('incompatible shapes')
    if not all(np.isfinite(x).all() for x in (H, V, h)):
        raise ValueError('nonfinite input')
    if r > 16 or c < 2:
        raise ValueError('probe expands physical boundaries and requires 1 <= rows <= 16')
    col = policy.get('cut_column', c//2)
    if isinstance(col, bool) or not isinstance(col, (int, np.integer)) or not 1 <= col < c:
        raise ValueError('cut_column must count columns on the left')
    samples = policy.get('samples', 32)
    if isinstance(samples, bool) or not isinstance(samples, (int, np.integer)) or not 2 <= samples <= 256:
        raise ValueError('samples must be between 2 and 256')
    ranks = policy.get('ranks', [1, 2, 4, 8])
    if not isinstance(ranks, (list, tuple)) or len(ranks) > 6 or any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) or not 1 <= x <= 32 for x in ranks):
        raise ValueError('invalid ranks')
    ids = np.arange(1 << r, dtype=np.uint64)
    spins = np.stack([1.0 - 2.0*((ids >> np.uint64(i)) & 1).astype(float) for i in range(r)])
    m = _half(H, V, h, range(col), spins)
    n = _half(H, V, h, range(c-1, col-1, -1), spins)
    J = H[:, col-1]
    exact, aux = _information(m, n, J)
    estimate, se = _sample_information(n, J, aux, spins, int(samples), int(policy.get('seed', 0)))
    records = []
    for rank in ranks:
        mm, neg_m = _round_tt(m, r, int(rank))
        nn, neg_n = _round_tt(n, r, int(rank))
        approx, _ = _information(mm, nn, J)
        records.append({'rank': int(rank), 'I': approx, 'I_error_vs_full_boundary': approx-exact,
                        'left_l1': float(np.abs(mm-m).sum()), 'right_l1': float(np.abs(nn-n).sum()),
                        'left_negative_mass_before_clipping': neg_m, 'right_negative_mass_before_clipping': neg_n})
    return {'trace': ['exact physical half-boundary transfer', 'conditional boundary sampling', 'signed TT-SVD, full expansion, clipping, renormalization'],
            'boundary_width': r, 'cut_column': int(col), 'active_bridges': int(np.count_nonzero(J)),
            'I_full_boundary': exact, 'sample_I': estimate, 'sampling_se': se, 'samples': int(samples),
            'sample_error_vs_full_boundary': estimate-exact,
            'left_middle_effective_schmidt_rank': _middle_spectrum(m, r),
            'right_middle_effective_schmidt_rank': _middle_spectrum(n, r),
            'compressed_controls': records,
            'representation': 'L2 Schmidt spectra of normalized half-boundary weight tensors; TT estimates are expanded and clipped',
            'interval_kind': 'none; sampling SE excludes model and floating-point error'}


def solve(H, V, h, task, policy):
    if not isinstance(policy, dict):
        raise ValueError('policy must be a dictionary')
    if task == 'probe':
        return _probe(H, V, h, policy)
    return parent.solve(H, V, h, task, policy)
