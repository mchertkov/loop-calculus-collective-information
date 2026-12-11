import numpy as np


def _geometry(policy, shape):
    r, c = shape
    if 'row_cuts' not in policy and 'col_cuts' not in policy:
        return None
    if 'row_cuts' not in policy or 'col_cuts' not in policy:
        raise ValueError('both row_cuts and col_cuts are required')
    rows = [int(x) for x in policy['row_cuts']]
    cols = [int(x) for x in policy['col_cuts']]
    if not rows or not cols or rows[0] != 0 or rows[-1] != r or cols[0] != 0 or cols[-1] != c:
        raise ValueError('geometry must span the physical grid')
    if any(a >= b for a, b in zip(rows, rows[1:])) or any(a >= b for a, b in zip(cols, cols[1:])):
        raise ValueError('geometry cuts must be strictly increasing')
    return {'row_cuts': rows, 'col_cuts': cols}


def _make_cut(H, V, h, geo, col, rank=None):
    import boundary
    if geo is None:
        if rank is None:
            return boundary.original_cut(H, V, h, col)
        return boundary.physical_mps_cut(H, V, h, col, rank)
    if col not in geo['col_cuts']:
        raise ValueError('regional cut must be tile aligned')
    return boundary.sparse_cut(H, V, h, geo, col, rank=rank)


def _values(cut):
    x = cut.solve()
    if isinstance(x, dict):
        return float(x['F']), float(x['I'])
    return float(x[0]), float(x[1])


def _selected(cut, J, selected):
    # Full-model marginal of selected endpoint pairs, not a cut-out submodel.
    U = np.asarray(cut.U, dtype=float).reshape(-1)
    V = np.asarray(cut.V, dtype=float).reshape(-1)
    w = len(J)
    if len(U) != 1 << w or len(V) != 1 << w:
        raise ValueError('boundary size does not match active bridges')
    if min(float(U.min()), float(V.min())) < -1e-14:
        raise ValueError('negative approximate boundary weight')
    U = np.maximum(U, 0).reshape((2,) * w)
    V = np.maximum(V, 0).reshape((2,) * w)
    selected = tuple(selected)
    remaining = [i for i in range(w - 1, -1, -1) if i not in selected]
    gates = []
    for i in remaining:
        j = float(J[i])
        gates.append(np.exp(np.array([[j, -j], [-j, j]]) - abs(j)))
    n = 1 << len(selected)
    out = np.zeros((n, n))
    for a in range(n):
        ia = [slice(None)] * w
        for t, i in enumerate(selected):
            ia[w - 1 - i] = (a >> t) & 1
        u = U[tuple(ia)]
        for b in range(n):
            ib = [slice(None)] * w
            factor = 1.0
            for t, i in enumerate(selected):
                ba, bb = (a >> t) & 1, (b >> t) & 1
                ib[w - 1 - i] = bb
                j = float(J[i])
                factor *= np.exp((j if ba == bb else -j) - abs(j))
            v = V[tuple(ib)]
            for axis, gate in enumerate(gates):
                v = np.moveaxis(v, axis, 0)
                v = np.tensordot(gate, v, axes=(1, 0))
                v = np.moveaxis(v, 0, axis)
            out[a, b] = factor * np.sum(u * v)
    z = float(out.sum())
    if not np.isfinite(z) or z <= 0:
        raise ValueError('boundary marginal normalization failed')
    return out / z


def _mi(p):
    pa, pb = p.sum(axis=1), p.sum(axis=0)
    denominator = pa[:, None] * pb[None, :]
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / denominator[mask])))


def _intervals(cut, J):
    w = len(J)
    single = [_selected(cut, J, [i]) for i in range(w)]
    mi1 = [_mi(p) for p in single]
    mi2 = [_mi(_selected(cut, J, [i, i + 1])) for i in range(w - 1)]
    # Adjacent-interval inclusion-exclusion, not a lower bound.
    cce2 = sum(mi2) - sum(mi1[1:-1]) if w >= 2 else sum(mi1)
    lower = max(mi1 + mi2, default=0.0)
    return single, mi1, mi2, float(cce2), float(lower)


def solve(H, V, h, task, policy):
    H, V, h = np.asarray(H, float), np.asarray(V, float), np.asarray(h, float)
    policy = {} if policy is None else dict(policy)
    if h.ndim != 2:
        raise ValueError('h must be a matrix')
    r, c = h.shape
    if H.shape != (r, c - 1) or V.shape != (r - 1, c):
        raise ValueError('coupling shapes do not match h')
    if not all(np.isfinite(x).all() for x in (H, V, h)):
        raise ValueError('nonfinite input')
    col = int(policy.get('cut_column', c // 2))
    if not 0 < col < c:
        raise ValueError('cut_column must be internal')
    geo = _geometry(policy, h.shape)
    if geo is None:
        active = np.flatnonzero(H[:, col - 1])
    else:
        rows = geo['row_cuts']
        active = np.array([(a + b) // 2 for a, b in zip(rows, rows[1:])], dtype=int)
        outside = np.ones(r, dtype=bool)
        outside[active] = False
        if np.any(H[outside, col - 1] != 0):
            raise ValueError('regional geometry does not describe a sparse seam')
    if len(active) > 16:
        raise ValueError('explicit boundary limit is 16 ports')
    J = H[active, col - 1]
    if task not in ('MI', 'scalar', 'probe'):
        raise ValueError('this partial-domain implementation supports MI, scalar and probe only')
    exact = _make_cut(H, V, h, geo, col)
    F, I = _values(exact)
    if task == 'MI':
        return {'I': I, 'interval': None, 'interval_kind': 'float64 contraction; not a certified interval', 'trace': ['exact explicit boundary contraction']}
    if task == 'scalar':
        return {'F': F, 'interval': None, 'interval_kind': 'float64 contraction; not a certified interval', 'trace': ['exact explicit boundary contraction']}
    rank = int(policy.get('rank', 1))
    if rank < 1:
        raise ValueError('rank must be positive')
    approx = _make_cut(H, V, h, geo, col, rank=rank)
    _, ia = _values(approx)
    se, e1, e2, ce, lower = _intervals(exact, J)
    sa, a1, a2, ca, _ = _intervals(approx, J)
    pair_error = max((float(np.max(np.abs(x - y))) for x, y in zip(se, sa)), default=0.0)
    singleton_error = max((float(np.max(np.abs(x.sum(axis=ax) - y.sum(axis=ax)))) for x, y in zip(se, sa) for ax in (0, 1)), default=0.0)
    hybrid = ia + ce - ca
    return {'ports': int(len(J)), 'rank': rank, 'exact_I': I, 'rank_I': ia, 'rank_abs_error': abs(ia - I), 'max_endpoint_singleton_error': singleton_error, 'max_bridge_table_error': pair_error, 'single_bridge_I_exact': e1, 'single_bridge_I_rank': a1, 'interval2_I_exact': e2, 'interval2_I_rank': a2, 'data_processing_lower': lower, 'signed_interval2_exact': ce, 'signed_interval2_rank': ca, 'oracle_interval2_hybrid': hybrid, 'oracle_hybrid_abs_error': abs(hybrid - I), 'interval_kind': 'diagnostic only; lower bound is exact in real arithmetic, float64 is uncertified', 'trace': ['probe only: exact and rank-truncated boundary contractions', 'full-model one- and two-bridge marginals', 'oracle interval correction; not a deployment policy']}
