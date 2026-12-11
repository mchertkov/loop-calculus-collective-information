import time
import numpy as np
import boundary
import parent_t25


def _exact_cut(H, V, h, policy):
    r, c = h.shape
    col = int(policy.get('cut_column', c // 2))
    if not 1 <= col < c:
        raise ValueError('invalid cut_column')
    rows = policy.get('row_cuts')
    cols = policy.get('col_cuts')
    if (rows is None) != (cols is None):
        raise ValueError('row_cuts and col_cuts must be supplied together')
    if rows is None:
        if r > 16:
            raise ValueError('original cut exceeds 16 rows')
        return boundary.original_cut(H, V, h, col)
    return boundary.sparse_cut(H, V, h, {'row_cuts': rows, 'col_cuts': cols}, col, rank=None)


def solve(H, V, h, task, policy=None):
    policy = {} if policy is None else dict(policy)
    H = np.asarray(H, dtype=float)
    V = np.asarray(V, dtype=float)
    h = np.asarray(h, dtype=float)
    if task != 'probe':
        return parent_t25.solve(H, V, h, task, policy)

    # The inherited probe compares physical crossing tables and collective MI.
    # Its exact controls, and the controls below, are probe-only.
    base = parent_t25.solve(H, V, h, 'probe', policy)
    if h.ndim != 2 or H.shape != (h.shape[0], h.shape[1] - 1) or V.shape != (h.shape[0] - 1, h.shape[1]):
        raise ValueError('incompatible grid shapes')
    if not all(np.isfinite(x).all() for x in (H, V, h)):
        raise ValueError('nonfinite parameters')
    col = int(policy.get('cut_column', h.shape[1] // 2))
    eps = float(policy.get('response_step', 0.04))
    if not np.isfinite(eps) or not 0.001 <= eps <= 0.2:
        raise ValueError('response_step must lie in [0.001, 0.2]')
    trace = []
    values = {}
    for label, scale in [('zero', 0.0), ('minus', -eps), ('plus', eps), ('half', 0.5), ('full', 1.0)]:
        hs = H.copy()
        hs[:, col - 1] *= scale
        start = time.perf_counter()
        ans = _exact_cut(hs, V, h, policy).solve()
        elapsed = time.perf_counter() - start
        mi, f = float(ans['I']), float(ans['F'])
        if not np.isfinite(mi) or not np.isfinite(f):
            raise ValueError('nonfinite exact-cut diagnostic')
        values[label] = {'scale': scale, 'I': mi, 'F': f}
        trace.append({'action': 'exact_cut_probe', 'scale': scale, 'seconds': elapsed})
    alpha = (values['plus']['I'] + values['minus']['I'] - 2.0 * values['zero']['I']) / (2.0 * eps * eps)
    seam_variance = (values['plus']['F'] + values['minus']['F'] - 2.0 * values['zero']['F']) / (eps * eps)
    seam_mean = (values['plus']['F'] - values['minus']['F']) / (2.0 * eps)
    diagnostic = {
        'step': eps,
        'points': values,
        'quadratic_mi_coefficient': alpha,
        'half_quadratic_prediction': 0.25 * alpha,
        'full_quadratic_prediction': alpha,
        'half_quadratic_residual': values['half']['I'] - 0.25 * alpha,
        'full_quadratic_residual': values['full']['I'] - alpha,
        'zero_seam_mi': values['zero']['I'],
        'zero_seam_energy_mean_fd': seam_mean,
        'zero_seam_energy_variance_fd': seam_variance,
        'coupling_upper_bound': float(2.0 * np.abs(H[:, col - 1]).sum()),
        'interpretation': 'Symmetric finite differences are numerical diagnostics, not certified intervals. Predictions use the original physical seam scaled uniformly.',
        'trace': trace,
    }
    return {'crossing_and_rank_probe': base, 'weak_seam_response': diagnostic}
