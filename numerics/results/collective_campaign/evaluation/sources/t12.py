import time
import numpy as np


def _inputs(H, V, h, policy):
    H, V, h = (np.asarray(x, dtype=float) for x in (H, V, h))
    if h.ndim != 2 or min(h.shape) < 1:
        raise ValueError('h must be a nonempty matrix')
    r, c = h.shape
    if H.shape != (r, c - 1) or V.shape != (r - 1, c):
        raise ValueError('incompatible coupling shapes')
    if not all(np.isfinite(x).all() for x in (H, V, h)):
        raise ValueError('nonfinite input')
    p = dict(policy or {})
    col = int(p.get('cut_column', c // 2))
    if not 0 < col < c:
        raise ValueError('cut_column must separate two nonempty sides')
    geometry = None
    if 'row_cuts' in p or 'col_cuts' in p:
        if 'row_cuts' not in p or 'col_cuts' not in p:
            raise ValueError('both row_cuts and col_cuts are required')
        rows = list(map(int, p['row_cuts']))
        cols = list(map(int, p['col_cuts']))
        if not rows or not cols or rows[0] != 0 or rows[-1] != r or cols[0] != 0 or cols[-1] != c:
            raise ValueError('geometry must span the grid')
        if any(a >= b for a, b in zip(rows, rows[1:])) or any(a >= b for a, b in zip(cols, cols[1:])):
            raise ValueError('cuts must be strictly increasing')
        geometry = {'row_cuts': rows, 'col_cuts': cols}
    return H, V, h, p, col, geometry


def _cut(H, V, h, col, geometry, rank=None):
    import boundary
    if rank is not None:
        if geometry is None:
            raise ValueError('rank comparison requires explicit island geometry')
        obj = boundary.sparse_cut(H, V, h, geometry, col, rank=rank)
    elif h.shape[0] <= 16:
        obj = boundary.original_cut(H, V, h, col)
    elif geometry is not None:
        obj = boundary.sparse_cut(H, V, h, geometry, col, rank=None)
    else:
        raise ValueError('exact cut requires at most 16 rows or explicit sparse geometry')
    result = obj.solve()
    if not isinstance(result, dict) or 'I' not in result or 'F' not in result:
        raise ValueError('unexpected boundary solver result')
    I, F = float(result['I']), float(result['F'])
    if not np.isfinite(I) or not np.isfinite(F):
        raise ValueError('nonfinite boundary result')
    return {'I': I, 'F': F}


def _local(H, V, h, p, geometry, method):
    import infer
    if method not in ('physical', 'regional'):
        raise ValueError('unsupported marginal method')
    packet = {'H': H, 'V': V, 'h': h, 'geometry': geometry or {},
              'method': method, 'task': 'marginals', 'pairs': p.get('pairs', [])}
    out = infer.infer(packet)
    if not isinstance(out, dict):
        raise ValueError('unexpected inference result')
    local = out.get('local', out)
    if not isinstance(local, dict) or not all(k in local for k in ('singleton', 'horizontal', 'vertical', 'longer')):
        raise ValueError('inference did not return the physical marginal contract')
    return local, out.get('F')


def _tv_comparison(a, b):
    result = {}
    for key in ('singleton', 'horizontal', 'vertical'):
        x, y = np.asarray(a[key], float), np.asarray(b[key], float)
        if x.shape != y.shape:
            raise ValueError('unmatched physical outputs')
        axes = (-1,) if key == 'singleton' else (-2, -1)
        d = 0.5 * np.abs(x - y).sum(axis=axes)
        result[key + '_max_tv'] = float(np.max(d)) if d.size else 0.0
    aa, bb = a['longer'], b['longer']
    if len(aa) != len(bb):
        raise ValueError('unmatched requested pairs')
    d = []
    for x, y in zip(aa, bb):
        if tuple(x['i']) != tuple(y['i']) or tuple(x['j']) != tuple(y['j']):
            raise ValueError('pair ordering differs')
        d.append(float(0.5 * np.abs(np.asarray(x['probabilities']) - np.asarray(y['probabilities'])).sum()))
    result['longer_max_tv'] = max(d, default=0.0)
    return result


def _probe(H, V, h, p, col, geometry):
    # Static runs are timed separately. The adaptive choice uses only rank
    # differences, and is frozen before the exact control is evaluated.
    tol = float(p.get('rank_tolerance', 1e-3))
    if not np.isfinite(tol) or tol < 0:
        raise ValueError('invalid rank tolerance')
    runs, costs, errors = {}, {}, {}
    for rank in (1, 2, 8):
        start = time.process_time()
        try:
            runs[rank] = _cut(H, V, h, col, geometry, rank)
        except Exception as exc:
            errors[str(rank)] = str(exc)[:250]
        costs[rank] = time.process_time() - start
    if 1 in runs and 2 in runs and abs(runs[1]['I'] - runs[2]['I']) <= tol:
        selected, used = 'rank2', [1, 2]
    elif 2 in runs and 8 in runs and abs(runs[2]['I'] - runs[8]['I']) <= tol:
        selected, used = 'rank8', [1, 2, 8]
    else:
        selected, used = 'exact', [1, 2, 8]
    frozen = {'selection': selected, 'tolerance': tol,
              'decision_basis': 'successive rank MI differences only',
              'charged_rank_cpu_s': float(sum(costs[k] for k in used))}
    start = time.process_time()
    exact = None
    exact_error = None
    try:
        exact = _cut(H, V, h, col, geometry)
    except Exception as exc:
        exact_error = str(exc)[:250]
    exact_cost = time.process_time() - start
    static = {}
    for rank in (1, 2, 8):
        entry = {'cpu_s': float(costs[rank])}
        if rank in runs:
            entry.update(runs[rank])
            if exact is not None:
                entry['abs_I_error'] = abs(runs[rank]['I'] - exact['I'])
                entry['abs_F_error'] = abs(runs[rank]['F'] - exact['F'])
        else:
            entry['error'] = errors.get(str(rank), 'unavailable')
        static['rank' + str(rank)] = entry
    frozen['total_cpu_s'] = frozen['charged_rank_cpu_s'] + (exact_cost if selected == 'exact' else 0.0)
    if selected == 'exact' and exact is not None:
        frozen['I'] = exact['I']
        frozen['abs_I_error'] = 0.0
    elif selected != 'exact':
        val = runs[int(selected[4:])]['I']
        frozen['I'] = val
        if exact is not None:
            frozen['abs_I_error'] = abs(val - exact['I'])
    else:
        frozen['error'] = exact_error
    result = {'trace': ['static rank contractions', 'freeze adaptive decision', 'exact control', 'optional matched physical outputs'],
              'interval_kind': 'no certificate for rank-difference stopping rule',
              'adaptive': frozen, 'static': static,
              'exact': {'cpu_s': float(exact_cost), 'result': exact, 'error': exact_error}}
    if p.get('probe_locals', False):
        local_runs, local_costs, local_errors = {}, {}, {}
        for method in ('physical', 'regional'):
            start = time.process_time()
            try:
                loc, f = _local(H, V, h, p, geometry, method)
                local_runs[method] = (loc, f)
            except Exception as exc:
                local_errors[method] = str(exc)[:250]
            local_costs[method] = float(time.process_time() - start)
        result['matched_locals'] = {'cpu_s': local_costs, 'errors': local_errors,
                                    'interpretation': 'physical-versus-regional disagreement, not an exact error'}
        if len(local_runs) == 2:
            try:
                result['matched_locals'].update(_tv_comparison(local_runs['physical'][0], local_runs['regional'][0]))
            except Exception as exc:
                result['matched_locals']['comparison_error'] = str(exc)[:250]
    return result


def solve(H, V, h, task, policy):
    H, V, h, p, col, geometry = _inputs(H, V, h, policy)
    if task == 'probe':
        return _probe(H, V, h, p, col, geometry)
    if task not in ('MI', 'scalar', 'local', 'joint'):
        raise ValueError('unsupported task')
    trace = []
    out = {}
    if task in ('MI', 'scalar', 'joint'):
        start = time.process_time()
        cut = _cut(H, V, h, col, geometry)
        trace.append({'method': 'exact boundary contraction', 'cpu_s': float(time.process_time() - start)})
        if task in ('MI', 'joint'):
            out['I'] = cut['I']
            out['interval'] = [cut['I'], cut['I']]
            out['interval_kind'] = 'floating-point point value; not an outward-rounded certificate'
        if task in ('scalar', 'joint'):
            out['F'] = cut['F']
    if task in ('local', 'joint'):
        method = p.get('marginal_method', 'physical')
        start = time.process_time()
        local, _ = _local(H, V, h, p, geometry, method)
        out.update(local)
        trace.append({'method': method + ' physical marginals', 'cpu_s': float(time.process_time() - start)})
    out['trace'] = trace
    return out
