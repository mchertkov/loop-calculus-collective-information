import time
import numpy as np
import boundary
import parent_t25


def _validate(H, V, h, policy):
    H = np.asarray(H, dtype=float)
    V = np.asarray(V, dtype=float)
    h = np.asarray(h, dtype=float)
    if h.ndim != 2 or min(h.shape) < 1:
        raise ValueError('h must be a nonempty matrix')
    r, c = h.shape
    if H.shape != (r, c - 1) or V.shape != (r - 1, c):
        raise ValueError('incompatible grid shapes')
    if not all(np.isfinite(a).all() for a in (H, V, h)):
        raise ValueError('nonfinite model parameter')
    col = int(policy.get('cut_column', c // 2))
    if not 1 <= col < c:
        raise ValueError('invalid cut_column')
    rows, cols = policy.get('row_cuts'), policy.get('col_cuts')
    if (rows is None) != (cols is None):
        raise ValueError('row_cuts and col_cuts must be supplied together')
    geometry = None if rows is None else {'row_cuts': rows, 'col_cuts': cols}
    return H, V, h, col, geometry


def _cut(H, V, h, col, geometry, rank=None):
    if geometry is None:
        if h.shape[0] > 16:
            raise ValueError('original physical cut exceeds 16 rows; supply sparse geometry')
        if rank is not None:
            raise ValueError('rank controls require sparse geometry')
        return boundary.original_cut(H, V, h, col)
    return boundary.sparse_cut(H, V, h, geometry, col, rank=rank)


def _run(H, V, h, col, geometry, rank, trace, label):
    cpu, wall = time.process_time(), time.perf_counter()
    record = {'action': label, 'rank': rank}
    try:
        result = _cut(H, V, h, col, geometry, rank).solve()
        if not np.isfinite(float(result['I'])) or not np.isfinite(float(result['F'])):
            raise ValueError('nonfinite cut result')
        record['status'] = 'ok'
        return result
    except Exception as exc:
        record['status'] = 'failed'
        record['error'] = str(exc)[:400]
        raise
    finally:
        record['cpu_s'] = time.process_time() - cpu
        record['wall_s'] = time.perf_counter() - wall
        trace.append(record)


def _tables(result):
    # Interpret m,n,q as endpoint and crossing-product moments only when
    # their shapes and resulting probability tables are consistent.
    try:
        m = np.asarray(result['m'], dtype=float)
        n = np.asarray(result['n'], dtype=float)
        q = np.asarray(result['q'], dtype=float)
        if m.ndim != 1 or m.shape != n.shape or m.shape != q.shape:
            return None
        s = np.array([1., -1.])
        p = (1 + m[:, None, None] * s[None, :, None]
             + n[:, None, None] * s[None, None, :]
             + q[:, None, None] * s[None, :, None] * s[None, None, :]) / 4
        if not np.isfinite(p).all() or p.min(initial=0.) < -1e-9:
            return None
        if np.max(np.abs(p.sum(axis=(1, 2)) - 1), initial=0.) > 1e-9:
            return None
        return p
    except (KeyError, ValueError, TypeError):
        return None


def _pair_information(p):
    if p is None:
        return None
    pa, pb = p.sum(axis=2), p.sum(axis=1)
    denom = pa[:, :, None] * pb[:, None, :]
    positive = p > 0
    if np.any(positive & (denom <= 0)):
        return None
    term = np.zeros_like(p)
    term[positive] = p[positive] * np.log(p[positive] / denom[positive])
    return term.sum(axis=(1, 2))


def _probe(H, V, h, policy):
    H, V, h, col, geometry = _validate(H, V, h, policy)
    eps = float(policy.get('response_step', 0.04))
    if not np.isfinite(eps) or not 0.001 <= eps <= 0.2:
        raise ValueError('response_step must lie in [0.001, 0.2]')
    trace, points, raw = [], {}, {}
    for name, scale in [('zero', 0.), ('minus', -eps), ('plus', eps),
                        ('half', 0.5), ('full', 1.)]:
        hs = H.copy()
        hs[:, col - 1] *= scale
        result = _run(hs, V, h, col, geometry, None, trace,
                      'exact_response_' + name)
        raw[name] = result
        points[name] = {'scale': scale, 'I': float(result['I']),
                        'F': float(result['F'])}
        one = _pair_information(_tables(result))
        if one is not None:
            points[name]['sum_crossing_pair_MI'] = float(one.sum())
            points[name]['max_crossing_pair_MI'] = float(one.max(initial=0.))
            points[name]['collective_minus_pair_sum'] = float(result['I'] - one.sum())
    alpha = (points['plus']['I'] + points['minus']['I']
             - 2 * points['zero']['I']) / (2 * eps * eps)
    response = {
        'step': eps,
        'points': points,
        'quadratic_mi_coefficient': float(alpha),
        'half_quadratic_residual': float(points['half']['I'] - alpha / 4),
        'full_quadratic_residual': float(points['full']['I'] - alpha),
        'zero_seam_energy_mean_fd': float((points['plus']['F'] - points['minus']['F']) / (2 * eps)),
        'zero_seam_energy_variance_fd': float((points['plus']['F'] + points['minus']['F'] - 2 * points['zero']['F']) / (eps * eps)),
        'coupling_upper_exact_arithmetic': float(2 * np.abs(H[:, col - 1]).sum()),
        'interpretation': 'Finite-difference response and floating-point bounds are diagnostics, not certified intervals.'
    }
    if all('sum_crossing_pair_MI' in points[k] for k in ('plus', 'minus', 'zero')):
        local_alpha = (points['plus']['sum_crossing_pair_MI']
                       + points['minus']['sum_crossing_pair_MI']
                       - 2 * points['zero']['sum_crossing_pair_MI']) / (2 * eps * eps)
        response['pair_sum_quadratic_coefficient'] = float(local_alpha)
        response['collective_minus_pair_quadratic_coefficient'] = float(alpha - local_alpha)
    ranks = []
    if geometry is not None:
        exact_p = _tables(raw['full'])
        for rank in (1, 2, 4, 8):
            entry = {'rank': rank}
            try:
                approx = _run(H, V, h, col, geometry, rank, trace, 'rank_control')
                entry['I'] = float(approx['I'])
                entry['MI_error_nats'] = float(approx['I'] - raw['full']['I'])
                entry['F_error'] = float(approx['F'] - raw['full']['F'])
                p = _tables(approx)
                if p is not None and exact_p is not None and p.shape == exact_p.shape:
                    entry['max_crossing_table_abs_error'] = float(np.max(np.abs(p - exact_p), initial=0.))
                    ip, ie = _pair_information(p), _pair_information(exact_p)
                    if ip is not None and ie is not None:
                        entry['max_crossing_pair_MI_abs_error'] = float(np.max(np.abs(ip - ie), initial=0.))
                        entry['sum_crossing_pair_MI_error'] = float(ip.sum() - ie.sum())
                entry['status'] = 'ok'
            except Exception as exc:
                entry['status'] = 'failed'
                entry['error'] = str(exc)[:400]
            ranks.append(entry)
    return {'response': response, 'rank_controls': ranks, 'trace': trace,
            'note': 'Exact controls are probe-only. Rank and response comparisons do not select a production route. Pair tables are omitted if cut outputs do not pass shape and probability checks.'}


def solve(H, V, h, task, policy=None):
    policy = {} if policy is None else dict(policy)
    if task == 'probe':
        return _probe(H, V, h, policy)
    if task not in ('MI', 'scalar', 'local', 'joint'):
        raise ValueError('unsupported task')
    # Retain the tested physical-output wrapper for deployment; no probe
    # reference or rank-control result enters its decisions.
    _validate(H, V, h, policy)
    return parent_t25.solve(H, V, h, task, policy)
