import time
import numpy as np
import boundary
import parent_t21


def _cut(H, V, h, policy, rank=None):
    R, C = h.shape
    col = int(policy.get('cut_column', C // 2))
    if not 1 <= col < C:
        raise ValueError('cut_column must be the first column of the right half')
    rows, cols = policy.get('row_cuts'), policy.get('col_cuts')
    if (rows is None) != (cols is None):
        raise ValueError('row_cuts and col_cuts must be supplied together')
    if rows is not None:
        geometry = {'row_cuts': rows, 'col_cuts': cols}
        return boundary.sparse_cut(H, V, h, geometry, col, rank=rank), col, True
    if R > 16:
        raise ValueError('original cut exceeds 16 rows; supply sparse geometry')
    if rank is not None:
        raise ValueError('rank comparisons require sparse geometry')
    return boundary.original_cut(H, V, h, col), col, False


def _tables(result):
    m = np.asarray(result['m'], dtype=float).reshape(-1)
    n = np.asarray(result['n'], dtype=float).reshape(-1)
    q = np.asarray(result['q'], dtype=float).reshape(-1)
    if m.shape != n.shape or m.shape != q.shape:
        raise ValueError('incompatible endpoint moment arrays')
    if not all(np.isfinite(x).all() for x in (m, n, q)):
        raise ValueError('nonfinite endpoint moments')
    s = np.array([1.0, -1.0])
    p = (1.0 + m[:, None, None] * s[None, :, None]
         + n[:, None, None] * s[None, None, :]
         + q[:, None, None] * s[None, :, None] * s[None, None, :]) / 4.0
    if np.min(p, initial=0.0) < -1e-10:
        raise ValueError('endpoint moments do not define probability tables')
    return p, m, n


def _single_pair_information(p):
    # Tiny negative roundoff is suppressed only for this diagnostic.
    p = np.maximum(p, 0.0)
    p = p / p.sum(axis=(1, 2), keepdims=True)
    den = p.sum(axis=2, keepdims=True) * p.sum(axis=1, keepdims=True)
    term = np.zeros_like(p)
    mask = p > 0
    term[mask] = p[mask] * np.log(p[mask] / den[mask])
    return term.sum(axis=(1, 2))


def _run_cut(H, V, h, policy, rank=None):
    start = time.process_time()
    cut, _, _ = _cut(H, V, h, policy, rank)
    result = cut.solve()
    return result, float(time.process_time() - start)


def _probe(H, V, h, policy):
    R, C = h.shape
    _, col, sparse = _cut(H, V, h, policy)
    seam = H[:, col - 1]
    A = float(np.abs(seam).sum())
    active = int(np.count_nonzero(seam))
    # This is a mathematical bound in exact arithmetic, not an
    # outward-rounded floating-point certificate.
    upper = float(min(active * np.log(2.0), 2.0 * A, 0.5 * A * A))
    exact, exact_cpu = _run_cut(H, V, h, policy)
    I = float(exact['I'])
    out = {'I': I, 'F': float(exact['F']), 'active_physical_bridges': active,
           'coupling_upper_exact_arithmetic': upper,
           'upper_note': 'Not outward rounded; no certified floating-point interval.',
           'exact_cpu_s': exact_cpu,
           'trace': ['exact cut control', 'rank comparisons', 'weak-seam response']}
    tables = None
    try:
        tables, m, n = _tables(exact)
        pair_mi = _single_pair_information(tables)
        out['largest_bridge_MI'] = float(np.max(pair_mi, initial=0.0))
        out['sum_bridge_MI'] = float(pair_mi.sum())
        out['collective_minus_sum_bridge_MI'] = float(I - pair_mi.sum())
        out['endpoint_count'] = int(len(m))
        out['lower_note'] = 'Largest bridge MI is a data-processing lower bound in exact arithmetic; sum is not a bound.'
    except Exception as exc:
        out['endpoint_diagnostic_failure'] = str(exc)

    comparisons = []
    if sparse:
        for rank in (1, 2, 4, 8):
            start = time.process_time()
            row = {'rank': rank}
            try:
                approx, _ = _run_cut(H, V, h, policy, rank)
                estimate = float(approx['I'])
                if not np.isfinite(estimate):
                    raise ValueError('nonfinite rank MI')
                row.update(I=estimate, signed_MI_error=float(estimate - I))
                if tables is not None:
                    try:
                        pt, pm, pn = _tables(approx)
                        if pt.shape != tables.shape:
                            raise ValueError('different port counts')
                        row['max_crossing_table_error'] = float(np.max(np.abs(pt - tables), initial=0.0))
                        row['max_endpoint_mean_error'] = float(max(np.max(np.abs(pm - m), initial=0.0), np.max(np.abs(pn - n), initial=0.0)))
                    except Exception as exc:
                        row['endpoint_failure'] = str(exc)
            except Exception as exc:
                row['failure'] = str(exc)
            row['cpu_s'] = float(time.process_time() - start)
            comparisons.append(row)
    out['rank_controls'] = comparisons
    response = []
    for scale in (0.04, 0.08):
        start = time.process_time()
        row = {'seam_scale': scale}
        try:
            Hs = H.copy()
            Hs[:, col - 1] *= scale
            weak, _ = _run_cut(Hs, V, h, policy)
            wi = float(weak['I'])
            row.update(I=wi, quadratic_extrapolation=float(wi / (scale * scale)),
                       extrapolation_error=float(wi / (scale * scale) - I))
        except Exception as exc:
            row['failure'] = str(exc)
        row['cpu_s'] = float(time.process_time() - start)
        response.append(row)
    out['weak_response_controls'] = response
    return out


def solve(H, V, h, task, policy=None):
    policy = {} if policy is None else dict(policy)
    H, V, h = (np.asarray(x, dtype=float) for x in (H, V, h))
    if h.ndim != 2:
        raise ValueError('h must be a matrix')
    R, C = h.shape
    if R < 1 or C < 2 or H.shape != (R, C - 1) or V.shape != (R - 1, C):
        raise ValueError('incompatible grid shapes')
    if not all(np.isfinite(x).all() for x in (H, V, h)):
        raise ValueError('nonfinite parameters')
    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unsupported task')
    if task == 'probe':
        return _probe(H, V, h, policy)
    result = dict(parent_t21.solve(H, V, h, task, policy))
    # An exact contraction in real arithmetic is not a certified float64 interval.
    result.pop('interval', None)
    result.pop('interval_kind', None)
    return result
