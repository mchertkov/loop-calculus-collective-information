import time
import numpy as np
import boundary
import marginals
import parent_t20 as exact_peer


def _geometry(policy):
    r, c = policy.get('row_cuts'), policy.get('col_cuts')
    if (r is None) != (c is None):
        raise ValueError('row_cuts and col_cuts must be supplied together')
    return None if r is None else {'row_cuts': r, 'col_cuts': c}


def _timed(trace, route, fn, **metadata):
    rec = {'route': route, **metadata}
    trace.append(rec)
    start = time.process_time()
    try:
        result = fn()
        rec['status'] = 'ok'
        return result
    except Exception as exc:
        rec['status'] = 'failed'
        rec['error'] = (type(exc).__name__ + ': ' + str(exc))[:300]
        raise ValueError(rec['error']) from exc
    finally:
        rec['cpu_s'] = float(time.process_time() - start)


def _cut(H, V, h, geom, col, rank):
    if geom is None:
        if rank is not None:
            raise ValueError('rank approximation requires supplied sparse geometry')
        obj = boundary.original_cut(H, V, h, col)
    else:
        obj = boundary.sparse_cut(H, V, h, geom, col, rank=rank)
    ans = obj.solve()
    F, I = float(ans['F']), float(ans['I'])
    if not np.isfinite(F) or not np.isfinite(I):
        raise ValueError('nonfinite cut result')
    return {'F': F, 'I': I}


def _regional_local(H, V, h, geom, policy):
    if geom is None:
        raise ValueError('regional local inference requires supplied sparse geometry')
    k = int(policy.get('local_k', 8))
    if k < 1:
        raise ValueError('local_k must be positive')
    pairs = policy.get('pairs', [])
    out = marginals.marginals((H, V, h, geom), pairs, k=k)
    longer = out.get('longer', [])
    if isinstance(longer, dict):
        longer = [{'i': list(i), 'j': list(j), 'probabilities': p}
                  for (i, j), p in longer.items()]
    return {'singleton': out['singleton'], 'horizontal': out['horizontal'],
            'vertical': out['vertical'], 'longer': longer}


def _local(H, V, h, geom, policy):
    if policy.get('regional_local', False):
        return _regional_local(H, V, h, geom, policy)
    return exact_peer.solve(H, V, h, 'local', policy)


def _choose(H, V, h, geom, col, mode, trace):
    if mode == 'exact':
        return _timed(trace, 'exact_cut', lambda: _cut(H, V, h, geom, col, None)), None
    if mode in ('static2', 'static8'):
        rank = 2 if mode == 'static2' else 8
        ans = _timed(trace, 'rank_cut', lambda: _cut(H, V, h, geom, col, rank), rank=rank)
        return ans, rank
    if mode != 'adaptive':
        raise ValueError('mode must be exact, static2, static8 or adaptive')
    a = _timed(trace, 'rank_cut', lambda: _cut(H, V, h, geom, col, 2), rank=2)
    b = _timed(trace, 'rank_cut', lambda: _cut(H, V, h, geom, col, 4), rank=4)
    gap24 = abs(a['I'] - b['I'])
    trace.append({'route': 'rank_decision', 'gap_2_4': gap24, 'threshold_nats': 0.001})
    if gap24 <= 0.001:
        return a, 2
    c = _timed(trace, 'rank_cut', lambda: _cut(H, V, h, geom, col, 8), rank=8)
    gap48 = abs(b['I'] - c['I'])
    trace.append({'route': 'rank_decision', 'gap_4_8': gap48, 'threshold_nats': 0.001})
    return (b, 4) if gap48 <= 0.001 else (c, 8)


def _probe(H, V, h, geom, col, policy):
    if geom is None:
        raise ValueError('matched rank probe requires supplied sparse geometry')
    trace, values, costs = [], {}, {}
    def rank(r, phase):
        if r not in values:
            start = time.process_time()
            values[r] = _timed(trace, 'rank_cut', lambda: _cut(H, V, h, geom, col, r), rank=r, phase=phase)
            costs[r] = float(time.process_time() - start)
        return values[r]
    a, b = rank(2, 'adaptive'), rank(4, 'adaptive')
    gap24 = abs(a['I'] - b['I'])
    if gap24 <= 0.001:
        selected, adaptive_ranks = 2, [2, 4]
        gap48 = None
    else:
        c = rank(8, 'adaptive')
        gap48 = abs(b['I'] - c['I'])
        selected, adaptive_ranks = ((4 if gap48 <= 0.001 else 8), [2, 4, 8])
    trace.append({'route': 'adaptive_decision', 'selected_rank': selected,
                  'gap_2_4': gap24, 'gap_4_8': gap48, 'threshold_nats': 0.001})
    rank(8, 'static_baseline')
    local_cost = 0.0
    local_summary = None
    if policy.get('compare_joint', False):
        start = time.process_time()
        loc = _timed(trace, 'shared_physical_local', lambda: _local(H, V, h, geom, policy),
                     regional_local=bool(policy.get('regional_local', False)))
        local_cost = float(time.process_time() - start)
        local_summary = {'singleton_shape': list(np.shape(loc['singleton'])),
                         'horizontal_shape': list(np.shape(loc['horizontal'])),
                         'vertical_shape': list(np.shape(loc['vertical'])),
                         'longer_count': len(loc['longer']),
                         'shared_by_all_methods': True}
    methods = {}
    for name, r, used in [('static2', 2, [2]), ('static8', 8, [8]),
                          ('adaptive', selected, adaptive_ranks)]:
        methods[name] = {'I': values[r]['I'], 'F': values[r]['F'], 'selected_rank': r,
                         'cut_cpu_s': float(sum(costs[x] for x in used)),
                         'matched_output_cpu_s': float(sum(costs[x] for x in used) + local_cost)}
    # Exact controls are deliberately computed after the adaptive decision.
    reference = None
    reference_error = None
    try:
        reference = _timed(trace, 'exact_control_after_decision',
                           lambda: _cut(H, V, h, geom, col, None))
    except ValueError as exc:
        reference_error = str(exc)
    if reference is not None:
        for item in methods.values():
            item['abs_I_error'] = abs(item['I'] - reference['I'])
            item['abs_F_error'] = abs(item['F'] - reference['F'])
    return {'methods': methods, 'reference': reference, 'reference_error': reference_error,
            'physical_outputs': local_summary, 'physical_cpu_s': local_cost,
            'cost_note': 'Matched costs sum individually timed cut calls and one shared physical-local call; no repeated end-to-end timing or peak-memory measurement.',
            'interval_kind': 'empirical_point_estimates', 'trace': trace}


def solve(H, V, h, task, policy):
    H, V, h = np.asarray(H, dtype=float), np.asarray(V, dtype=float), np.asarray(h, dtype=float)
    if h.ndim != 2:
        raise ValueError('h must be two-dimensional')
    R, C = h.shape
    if H.shape != (R, C - 1) or V.shape != (R - 1, C):
        raise ValueError('inconsistent grid shapes')
    if not all(np.all(np.isfinite(x)) for x in (H, V, h)):
        raise ValueError('inputs must be finite')
    policy = dict(policy or {})
    geom = _geometry(policy)
    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unknown task')
    if task == 'local':
        trace = []
        out = dict(_timed(trace, 'physical_local', lambda: _local(H, V, h, geom, policy)))
        out['trace'] = trace
        out['interval_kind'] = 'empirical' if policy.get('regional_local', False) else 'numerical_backend'
        return out
    col = int(policy.get('cut_column', C // 2))
    if not 1 <= col < C:
        raise ValueError('cut_column must identify an interior seam')
    if task == 'probe':
        return _probe(H, V, h, geom, col, policy)
    mode = policy.get('mode', 'exact')
    if task == 'scalar' and mode == 'adaptive':
        raise ValueError('MI rank-gap stopping rule is not a scalar-F accuracy criterion')
    trace = []
    ans, rank = _choose(H, V, h, geom, col, mode, trace)
    if task == 'MI':
        out = {'I': ans['I']}
    elif task == 'scalar':
        out = {'F': ans['F']}
    else:
        out = dict(_timed(trace, 'physical_local', lambda: _local(H, V, h, geom, policy),
                          regional_local=bool(policy.get('regional_local', False))))
        out.update(ans)
    out['trace'] = trace
    out['interval_kind'] = 'numerical_backend' if mode == 'exact' else 'empirical_point_estimate'
    out['selected_rank'] = rank
    if task == 'joint' and policy.get('regional_local', False):
        out['physical_local_kind'] = 'regional_k_truncation; not certified exact'
    if task == 'joint' and mode == 'adaptive':
        out['selection_note'] = 'Selected using MI rank gaps only; no F or physical-marginal accuracy certificate.'
    return out
