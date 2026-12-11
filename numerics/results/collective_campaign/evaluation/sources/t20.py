import time
import numpy as np
import parent_t16 as peer


def _timed(trace, name, fn, **metadata):
    record = dict(route=name, **metadata)
    trace.append(record)
    start = time.process_time()
    try:
        value = fn()
        record['status'] = 'ok'
        return value
    except ValueError as exc:
        record.update(status='unavailable', error=str(exc)[:300])
        raise
    finally:
        record['cpu_s'] = float(time.process_time() - start)


def _geometry(policy):
    has_r = 'row_cuts' in policy
    has_c = 'col_cuts' in policy
    if has_r != has_c:
        raise ValueError('row_cuts and col_cuts must be supplied together')
    return {'row_cuts': policy['row_cuts'], 'col_cuts': policy['col_cuts']} if has_r else {}


def _cut(H, V, h, geometry, col, rank=None):
    return peer._cut(H, V, h, geometry, col, rank)


def _physical_local(H, V, h, geometry, policy):
    return peer._local(H, V, h, geometry, policy)


def _select(H, V, h, geometry, col, task, policy, trace):
    mode = policy.get('mode', 'certified')
    if mode not in ('certified', 'rank_gap'):
        raise ValueError('mode must be certified or rank_gap')
    if mode == 'certified':
        return peer._adaptive(H, V, h, geometry, col, task, policy, trace)

    tol = float(policy.get('tol', 0.01))
    ftol = float(policy.get('f_tol', tol if task == 'joint' else 0.0))
    if not np.isfinite(tol) or not np.isfinite(ftol) or min(tol, ftol) < 0:
        raise ValueError('invalid tolerance')
    upper, rows, s, radius = _timed(
        trace, 'coupling_plan', lambda: peer._plan(H, col, task, tol, ftol))
    trace[-1].update(upper=float(upper), dropped=int(len(rows)),
                     seam_l1=float(s), mi_radius=float(radius))
    if (task == 'MI' and upper <= tol) or len(rows):
        return peer._adaptive(H, V, h, geometry, col, task, policy, trace)
    if not geometry:
        trace.append(dict(route='rank_unavailable', status='fallback', cpu_s=0.0))
        return peer._adaptive(H, V, h, geometry, col, task, policy, trace)

    results = []
    for rank in (1, 2):
        try:
            results.append(_timed(trace, 'rank_cut',
                                  lambda rank=rank: _cut(H, V, h, geometry, col, rank),
                                  rank=rank))
        except ValueError:
            trace.append(dict(route='rank_failure_fallback', status='fallback', cpu_s=0.0))
            return peer._adaptive(H, V, h, geometry, col, task, policy, trace)
    gap_i = abs(results[1]['I'] - results[0]['I'])
    gap_f = abs(results[1]['F'] - results[0]['F'])
    accepted = (task == 'scalar' or gap_i <= tol) and (task == 'MI' or gap_f <= ftol)
    trace.append(dict(route='rank_gap_decision', status='ok', cpu_s=0.0,
                      gap_I=float(gap_i), gap_F=float(gap_f),
                      selected_rank=2 if accepted else 8,
                      interpretation='heuristic, not an error bound'))
    if accepted:
        result = results[1]
    else:
        try:
            result = _timed(trace, 'rank_cut',
                            lambda: _cut(H, V, h, geometry, col, 8), rank=8)
        except ValueError:
            trace.append(dict(route='rank_failure_fallback', status='fallback', cpu_s=0.0))
            return peer._adaptive(H, V, h, geometry, col, task, policy, trace)
    if task == 'MI':
        return {'I': result['I']}
    if task == 'scalar':
        return {'F': result['F']}
    return result


def _probe(H, V, h, geometry, col, policy):
    H = H.copy()
    edited = {}
    if 'inject' in policy:
        amount = float(policy['inject'])
        if not np.isfinite(amount) or amount <= 0:
            raise ValueError('inject must be positive and finite')
        zero = np.flatnonzero(H[:, col - 1] == 0)
        if len(zero) == 0:
            raise ValueError('inject requires zero seam bonds')
        H[zero, col - 1] = amount / len(zero)
        edited = {'injected_rows': int(len(zero)), 'injected_l1': amount}
    use_local = bool(policy.get('local_check', False))
    target_task = 'joint' if use_local else 'MI'

    # Freeze the adaptive answer before calculating any static or exact control.
    trace = []
    start = time.process_time()
    try:
        adaptive = _select(H, V, h, geometry, col, target_task, policy, trace)
        adaptive['status'] = 'ok'
    except ValueError as exc:
        adaptive = {'status': 'unavailable', 'error': str(exc)[:300]}
    adaptive['cpu_s'] = float(time.process_time() - start)
    adaptive['trace'] = trace

    def baseline(rank):
        tr = []
        start = time.process_time()
        try:
            d = _timed(tr, 'static_cut', lambda: _cut(H, V, h, geometry, col, rank), rank=rank)
            d['status'] = 'ok'
        except ValueError as exc:
            d = {'status': 'unavailable', 'error': str(exc)[:300]}
        d.update(rank=rank, cpu_s=float(time.process_time() - start), trace=tr)
        return d

    static = [baseline(rank) for rank in (1, 2, 8)] if geometry else []
    exact = baseline(None)
    if exact['status'] == 'ok':
        for d in [adaptive] + static:
            if d.get('status') != 'ok':
                continue
            for key in ('I', 'F'):
                if key in d:
                    d[key + '_abs_error'] = float(abs(d[key] - exact[key]))
            if 'interval' in d:
                lo, hi = d['interval']
                d['interval_covers_exact_float'] = bool(lo - 1e-12 <= exact['I'] <= hi + 1e-12)

    out = {'cut_column': int(col), 'edited_fixture': edited, 'adaptive': adaptive,
           'static': static, 'exact_control': exact,
           'decision_uses_control': False}
    if use_local:
        tr = []
        start = time.process_time()
        try:
            local = _timed(tr, 'target_physical_local',
                           lambda: _physical_local(H, V, h, geometry, policy))
            local_report = {'status': 'ok', 'longer_count': len(local['longer']),
                            'singleton_shape': list(np.shape(local['singleton'])),
                            'horizontal_shape': list(np.shape(local['horizontal'])),
                            'vertical_shape': list(np.shape(local['vertical']))}
        except ValueError as exc:
            local_report = {'status': 'unavailable', 'error': str(exc)[:300]}
        local_report['cpu_s'] = float(time.process_time() - start)
        local_report['trace'] = tr
        out['local'] = local_report
        if local_report['status'] == 'ok':
            for d in [adaptive, exact] + static:
                if d.get('status') == 'ok' and 'I' in d and 'F' in d:
                    d['matched_joint_cpu_s'] = float(d['cpu_s'] + local_report['cpu_s'])
        out['matched_joint_note'] = 'Each cut result is paired with the same original-target physical local inference; approximate cut and local outputs need not define one consistent joint law.'
    return out


def solve(H, V, h, task, policy):
    H = np.asarray(H, dtype=float)
    V = np.asarray(V, dtype=float)
    h = np.asarray(h, dtype=float)
    policy = {} if policy is None else dict(policy)
    if h.ndim != 2:
        raise ValueError('h must be a matrix')
    r, c = h.shape
    if H.shape != (r, c - 1) or V.shape != (r - 1, c):
        raise ValueError('inconsistent array shapes')
    if not (np.isfinite(H).all() and np.isfinite(V).all() and np.isfinite(h).all()):
        raise ValueError('nonfinite inputs')
    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unsupported task')
    geometry = _geometry(policy)
    col = int(policy.get('cut_column', c // 2))
    if task != 'local' and not (0 < col < c):
        raise ValueError('cut_column must be the first column of the right half')
    if task == 'probe':
        return _probe(H, V, h, geometry, col, policy)
    trace = []
    out = {}
    if task in ('MI', 'scalar', 'joint'):
        out.update(_select(H, V, h, geometry, col, task, policy, trace))
    if task in ('local', 'joint'):
        out.update(_timed(trace, 'target_physical_local',
                          lambda: _physical_local(H, V, h, geometry, policy)))
    out['trace'] = trace
    return out
