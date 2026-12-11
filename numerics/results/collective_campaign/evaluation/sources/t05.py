import numpy as np
import parent_t01 as base


def _law(x, w):
    x = np.asarray(x, dtype=float).reshape(-1)
    if x.size != 1 << w or not np.isfinite(x).all():
        raise ValueError('invalid boundary weights')
    if x.min() < -1e-14:
        raise ValueError('negative boundary weights')
    x = np.maximum(x, 0.0)
    z = x.sum()
    if not np.isfinite(z) or z <= 0:
        raise ValueError('boundary normalization failed')
    return x / z


def _entropy(p):
    p = np.asarray(p).reshape(-1)
    p = p[p > 0]
    return float(-np.dot(p, np.log(p)))


def _gates(x, J):
    w = len(J)
    x = np.asarray(x).reshape((2,) * w)
    for i, j in enumerate(J):
        g = np.exp(np.array([[j, -j], [-j, j]]) - abs(j))
        axis = w - 1 - i
        x = np.moveaxis(x, axis, 0)
        x = np.tensordot(g, x, axes=(1, 0))
        x = np.moveaxis(x, 0, axis)
    return x.reshape(-1)


def _coupled(cut, J):
    w = len(J)
    u, v = _law(cut.U, w), _law(cut.V, w)
    a, b = u * _gates(v, J), v * _gates(u, J)
    z = float(a.sum())
    if z <= 0 or not np.isfinite(z):
        raise ValueError('coupled normalization failed')
    return u, v, a / z, b / z, z


def _cross_entropy(q, p):
    mask = q > 0
    if np.any(p[mask] <= 0):
        raise ValueError('inconsistent boundary support')
    return float(np.dot(q[mask], np.log(p[mask])))


def _participation(p, w):
    # Schmidt participation ratio of the half-law weight vector itself,
    # across the middle split of its bridge indices, not sqrt(p).
    k = w // 2
    m = p.reshape((1 << k, 1 << (w - k)))
    gram = m @ m.T
    n2 = float(np.sum(m * m))
    return float(n2 * n2 / np.sum(gram * gram))


def _covariance(p, w):
    ids = np.arange(p.size, dtype=np.uint64)
    s = np.empty((p.size, w), dtype=float)
    for i in range(w):
        s[:, i] = 1.0 - 2.0 * ((ids >> np.uint64(i)) & np.uint64(1))
    mean = p @ s
    return (s.T * p) @ s - np.outer(mean, mean)


def _decomposition(cut, J, I):
    u, v, a, b, z = _coupled(cut, J)
    tables, i1, i2, c2, lower = base._intervals(cut, J)
    ha = sum(_entropy(p.sum(axis=1)) for p in tables)
    hb = sum(_entropy(p.sum(axis=0)) for p in tables)
    hx = sum(_entropy(p) for p in tables)
    interaction = sum(float(j) * (p[0, 0] + p[1, 1] - p[0, 1] - p[1, 0]) - abs(float(j)) for p, j in zip(tables, J))
    Hjoint = np.log(z) - _cross_entropy(a, u) - _cross_entropy(b, v) - interaction
    ta, tb, tx = ha - _entropy(a), hb - _entropy(b), hx - Hjoint
    reconstructed = sum(i1) + tx - ta - tb
    return {'u': u, 'v': v, 'a': a, 'b': b, 'tables': tables,
            'sum_single_I': float(sum(i1)), 'T_joint_channels': float(tx),
            'T_left': float(ta), 'T_right': float(tb),
            'decomposition_residual': float(reconstructed - I),
            'C2': float(c2), 'C2_residual': float(I - c2),
            'feature_lower': float(lower)}


def solve(H, V, h, task, policy):
    H, V, h = np.asarray(H, float), np.asarray(V, float), np.asarray(h, float)
    policy = {} if policy is None else dict(policy)
    if h.ndim != 2:
        raise ValueError('h must be a matrix')
    r, c = h.shape
    if H.shape != (r, c - 1) or V.shape != (r - 1, c):
        raise ValueError('inconsistent grid shapes')
    if not all(np.isfinite(x).all() for x in (H, V, h)):
        raise ValueError('nonfinite input')
    if task not in ('MI', 'scalar', 'probe'):
        raise ValueError('partial-domain solver supports MI, scalar and probe')
    col = int(policy.get('cut_column', c // 2))
    if not 0 < col < c:
        raise ValueError('cut must be internal')
    geo = base._geometry(policy, h.shape)
    if geo is None:
        if r > 16:
            raise ValueError('original transfer limited to 16 physical rows')
        # Original cut tensors contain every row, including zero bonds.
        active = np.arange(r)
    else:
        if col not in geo['col_cuts']:
            raise ValueError('regional cut must be tile aligned')
        rows = geo['row_cuts']
        active = np.array([(a + b) // 2 for a, b in zip(rows, rows[1:])], dtype=int)
        if len(active) > 16:
            raise ValueError('regional boundary limited to 16 ports')
        outside = np.ones(r, dtype=bool)
        outside[active] = False
        if np.any(H[outside, col - 1] != 0):
            raise ValueError('not a sparse regional seam')
    J = H[active, col - 1]
    exact = base._make_cut(H, V, h, geo, col)
    F, I = base._values(exact)
    if not np.isfinite(F) or not np.isfinite(I):
        raise ValueError('nonfinite contraction')
    if task == 'scalar':
        return {'F': F, 'trace': ['explicit boundary contraction; float64']}
    if task == 'MI':
        upper = min(float(np.count_nonzero(H[:, col - 1])) * np.log(2.0),
                    2.0 * float(np.abs(H[:, col - 1]).sum()))
        return {'I': I, 'interval': [0.0, float(upper)],
                'interval_kind': 'analytic physical bounds in real arithmetic; float64 is not outward-rounded',
                'trace': ['explicit boundary contraction; float64']}
    rank = int(policy.get('rank', 1))
    if rank < 1:
        raise ValueError('rank must be positive')
    approx = base._make_cut(H, V, h, geo, col, rank=rank)
    _, Ia = base._values(approx)
    e = _decomposition(exact, J, I)
    a = _decomposition(approx, J, Ia)
    w = len(J)
    cov_u, cov_v = _covariance(e['u'], w), _covariance(e['v'], w)
    coefficient = 0.5 * float(np.sum(np.outer(J, J) * cov_u * cov_v))
    responses = []
    for eps in (0.05, 0.2):
        He = H.copy()
        He[:, col - 1] *= eps
        _, ie = base._values(base._make_cut(He, V, h, geo, col))
        responses.append({'multiplier': eps, 'exact_I': ie,
                          'quadratic_prediction': coefficient * eps * eps})
    table_error = max((float(np.max(np.abs(x-y))) for x, y in zip(e['tables'], a['tables'])), default=0.0)
    endpoint_error = max((float(np.max(np.abs(x.sum(axis=ax)-y.sum(axis=ax))))
                          for x, y in zip(e['tables'], a['tables']) for ax in (0, 1)), default=0.0)
    hybrid = Ia + e['C2'] - a['C2']
    keys = ('sum_single_I', 'T_joint_channels', 'T_left', 'T_right',
            'decomposition_residual', 'C2', 'C2_residual', 'feature_lower')
    return {'ports': w, 'rank': rank, 'exact_I': I, 'rank_I': Ia,
            'rank_abs_error': abs(Ia-I),
            'max_bridge_table_error': table_error,
            'max_endpoint_singleton_error': endpoint_error,
            'left_boundary_TV': float(0.5*np.abs(e['a']-a['a']).sum()),
            'right_boundary_TV': float(0.5*np.abs(e['b']-a['b']).sum()),
            'exact_half_weight_schmidt_participation': [_participation(e['u'], w), _participation(e['v'], w)],
            'exact_decomposition': {k: e[k] for k in keys},
            'rank_decomposition': {k: a[k] for k in keys},
            'oracle_C2_hybrid': float(hybrid), 'oracle_hybrid_abs_error': float(abs(hybrid-I)),
            'weak_response_coefficient': coefficient, 'weak_response': responses,
            'interval_kind': 'probe diagnostics only; float64, not certified',
            'trace': ['exact and rank-truncated full-model boundary contractions',
                      'channel entropy and adjacent interval diagnostics',
                      'oracle C2 correction is diagnostic, not a deployment decision',
                      'exact weak-seam response at two multipliers']}
