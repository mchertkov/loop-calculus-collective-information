import time
import numpy as np


def _inputs(H, V, h, policy):
    H, V, h = (np.asarray(x, dtype=float) for x in (H, V, h))
    if h.ndim != 2 or min(h.shape) < 1:
        raise ValueError('h must be a nonempty matrix')
    R, C = h.shape
    if H.shape != (R, C-1) or V.shape != (R-1, C):
        raise ValueError('incompatible array shapes')
    if not all(np.all(np.isfinite(x)) for x in (H, V, h)):
        raise ValueError('nonfinite input')
    if not isinstance(policy, dict):
        raise ValueError('policy must be a dictionary')
    col = policy.get('cut_column', C//2)
    if isinstance(col, bool) or not isinstance(col, (int, np.integer)) or not 0 <= col <= C:
        raise ValueError('cut_column must be an integer in [0,C]')
    return H, V, h, int(col)


def _bound(H, col):
    if col == 0 or col == H.shape[1] + 1:
        return 0.0
    x = H[:, col-1]
    # I + D(P_left P_right || P) = sum J_i Cov(s_i,t_i).
    return float(min(np.count_nonzero(x)*np.log(2.0), np.sum(np.abs(x))))


def _sparse_check(H, V, h, col, geometry):
    R, C = h.shape
    if geometry not in ('regular', 'irregular'):
        raise ValueError('sparse engine requires policy.geometry')
    if R % 4 or C % 4 or col % 4 or not 0 < col < C or R//4 > 16:
        raise ValueError('sparse engine requires tile-aligned cut and at most 16 tile rows')
    # Each inter-tile face must have at most one physical crossing bond.
    for c in range(4, C, 4):
        for r in range(0, R, 4):
            if np.count_nonzero(H[r:r+4, c-1]) > 1:
                raise ValueError('multiple horizontal bonds on an inter-tile face')
    for r in range(4, R, 4):
        for c in range(0, C, 4):
            if np.count_nonzero(V[r-1, c:c+4]) > 1:
                raise ValueError('multiple vertical bonds on an inter-tile face')


def _cut(H, V, h, col, policy, rank=None):
    import boundary
    R, C = h.shape
    engine = policy.get('engine', 'original' if R <= 16 else 'sparse')
    if not 0 < col < C:
        raise ValueError('cut contraction requires an interior cut')
    if engine == 'original':
        if R > 16:
            raise ValueError('original boundary exceeds 16 physical rows')
        if rank is not None:
            raise ValueError('rank comparison requires sparse engine')
        return boundary.original_cut(H, V, h, col)
    if engine == 'sparse':
        geometry = policy.get('geometry')
        _sparse_check(H, V, h, col, geometry)
        return boundary.sparse_cut(H, V, h, geometry, col, rank=rank)
    raise ValueError('unknown engine')


def _enumerate(H, V, h, col, task, policy):
    R, C = h.shape
    N = R*C
    if N > 16:
        raise ValueError('physical marginals supported only for at most 16 spins')
    from scipy.special import logsumexp
    n = 1 << N
    ids = np.arange(n, dtype=np.uint64)
    bits = ((ids[:, None] >> np.arange(N, dtype=np.uint64)) & 1).astype(np.int8)
    s = (1 - 2*bits).reshape(n, R, C).astype(float)
    energy = np.einsum('nrc,rc->n', s, h)
    if C > 1:
        energy += np.einsum('nrc,rc->n', s[:, :, :-1]*s[:, :, 1:], H)
    if R > 1:
        energy += np.einsum('nrc,rc->n', s[:, :-1, :]*s[:, 1:, :], V)
    if not np.all(np.isfinite(energy)):
        raise ValueError('energy overflow')
    F = float(logsumexp(energy))
    logp = energy-F
    p = np.exp(logp)
    def coord(x):
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError('invalid pair coordinate')
        r, c = x
        if not isinstance(r, (int, np.integer)) or not isinstance(c, (int, np.integer)) or not (0 <= r < R and 0 <= c < C):
            raise ValueError('pair coordinate out of bounds')
        return int(r), int(c)
    def pair(i, j):
        a = bits[:, i[0]*C+i[1]].astype(int)
        b = bits[:, j[0]*C+j[1]].astype(int)
        return np.bincount(2*a+b, weights=p, minlength=4).reshape(2, 2)
    mean = np.einsum('n,nrc->rc', p, s)
    singleton = np.stack(((1+mean)/2, (1-mean)/2), axis=-1)
    horizontal = np.empty((R, C-1, 2, 2))
    vertical = np.empty((R-1, C, 2, 2))
    for r in range(R):
        for c in range(C-1):
            horizontal[r, c] = pair((r, c), (r, c+1))
    for r in range(R-1):
        for c in range(C):
            vertical[r, c] = pair((r, c), (r+1, c))
    longer = []
    for item in policy.get('pairs', []):
        if len(item) != 2:
            raise ValueError('each requested pair needs two coordinates')
        i, j = coord(item[0]), coord(item[1])
        longer.append({'i': list(i), 'j': list(j), 'probabilities': pair(i, j)})
    out = {'singleton': singleton, 'local': singleton, 'horizontal': horizontal,
           'vertical': vertical, 'longer': longer,
           'trace': ['enumerate original physical spins'],
           'interval_kind': 'float64 enumeration; not outward-rounded'}
    if task == 'joint':
        left = [r*C+c for r in range(R) for c in range(col)]
        right = [r*C+c for r in range(R) for c in range(col, C)]
        def encode(indices):
            if not indices:
                return np.zeros(n, dtype=np.int64)
            return bits[:, indices].astype(np.int64) @ (1 << np.arange(len(indices), dtype=np.int64))
        a, b = encode(left), encode(right)
        pa = np.bincount(a, weights=p, minlength=1 << len(left))
        pb = np.bincount(b, weights=p, minlength=1 << len(right))
        nz = p > 0
        I = float(np.sum(p[nz]*(logp[nz]-np.log(pa[a[nz]])-np.log(pb[b[nz]]))))
        out.update(F=F, I=I, interval=[0.0, _bound(H, col)])
    return out


def _probe(H, V, h, col, policy):
    # Exact controls and compression comparisons are strictly diagnostic.
    if policy.get('engine', 'sparse') != 'sparse':
        raise ValueError('compression probe requires sparse engine')
    t = time.perf_counter()
    exact = _cut(H, V, h, col, policy, None).solve()
    if len(exact) != 5:
        raise ValueError('unexpected boundary result')
    F0, I0, m0, n0, q0 = exact
    exact_time = time.perf_counter()-t
    rows = []
    values = {}
    for rank in (1, 2, 4, 8):
        t = time.perf_counter()
        try:
            F, I, m, n, q = _cut(H, V, h, col, policy, rank).solve()
            row = {'rank': rank, 'status': 'ok', 'I': float(I),
                   'I_abs_error': float(abs(I-I0)), 'F_abs_error': float(abs(F-F0))}
            for name, a, b in (('left_endpoint_max_abs', m, m0),
                               ('right_endpoint_max_abs', n, n0),
                               ('crossing_max_abs', q, q0)):
                try:
                    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
                    if a.shape == b.shape and a.size and np.all(np.isfinite(a)) and np.all(np.isfinite(b)):
                        row[name] = float(np.max(np.abs(a-b)))
                except (TypeError, ValueError):
                    pass
            values[rank] = float(I)
        except (ArithmeticError, ValueError, RuntimeError, FloatingPointError) as e:
            row = {'rank': rank, 'status': 'refused', 'reason': str(e)[:300]}
        row['elapsed_s'] = time.perf_counter()-t
        rows.append(row)
    gaps = []
    for a, b in ((1, 2), (2, 4), (4, 8)):
        if a in values and b in values:
            gap = abs(values[b]-values[a])
            error = abs(values[b]-float(I0))
            gaps.append({'ranks': [a, b], 'gap_nats': gap,
                         'higher_rank_error_nats': error,
                         'error_over_gap': float(error/gap) if gap > 1e-15 else None})
    return {'method': 'exact 16-port control and rank-truncated sparse boundaries',
            'exact_I': float(I0), 'exact_F': float(F0), 'exact_elapsed_s': exact_time,
            'analytic_interval': [0.0, _bound(H, col)],
            'ranks': rows, 'successive_rank_gaps': gaps,
            'caveat': 'Diagnostic exact answer is never used for deployment decisions. Rank results can expand full boundary vectors and are not certified; a small rank gap need not bound error.',
            'trace': ['exact sparse cut', 'rank 1, 2, 4, 8; record rejected signed boundaries']}


def solve(H, V, h, task, policy):
    H, V, h, col = _inputs(H, V, h, policy)
    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unsupported task')
    if task == 'probe':
        return _probe(H, V, h, col, policy)
    if task in ('local', 'joint'):
        return _enumerate(H, V, h, col, task, policy)
    upper = _bound(H, col)
    if task == 'MI' and upper == 0:
        return {'I': 0.0, 'interval': [0.0, 0.0],
                'interval_kind': 'zero cross-coupling identity',
                'trace': ['no nonzero couplings cross cut']}
    if not 0 < col < h.shape[1]:
        raise ValueError('scalar contraction requires an interior cut')
    try:
        F, I, m, n, q = _cut(H, V, h, col, policy).solve()
    except (ArithmeticError, RuntimeError) as e:
        raise ValueError('boundary contraction refused: '+str(e)) from e
    if not np.isfinite(F) or not np.isfinite(I):
        raise ValueError('nonfinite boundary result')
    out = {'trace': ['exact positive boundary contraction'],
           'interval_kind': 'analytic MI bound in real arithmetic; float64 is not outward-rounded'}
    if task == 'MI':
        out.update(I=float(I), interval=[0.0, upper])
    else:
        out['F'] = float(F)
    return out
