import time
import numpy as np
import parent_t24 as peer
import parent_t20 as physical


def _timed(trace, name, fn, **fields):
    rec = {'route': name, **fields}
    trace.append(rec)
    start = time.process_time()
    try:
        result = fn()
        rec['status'] = 'ok'
        return result
    except (ValueError, ArithmeticError, FloatingPointError) as exc:
        rec.update(status='failed', error=str(exc)[:240])
        raise ValueError(str(exc)) from exc
    finally:
        rec['cpu_s'] = float(time.process_time() - start)


def _geometry(policy):
    r, c = policy.get('row_cuts'), policy.get('col_cuts')
    if (r is None) != (c is None):
        raise ValueError('row_cuts and col_cuts must be supplied together')
    return None if r is None else {'row_cuts': r, 'col_cuts': c}


def _select(H, V, h, geom, col, task, policy, trace):
    mode = policy.get('mode', 'exact')
    if mode not in ('exact', 'ladder'):
        raise ValueError('mode must be exact or ladder')
    tol = float(policy.get('tol', 0.001))
    ftol = float(policy.get('f_tol', tol))
    if not np.isfinite(tol) or not np.isfinite(ftol) or min(tol, ftol) < 0:
        raise ValueError('invalid tolerance')

    def cut(rank):
        return peer._cut(H, V, h, geom, col, rank)

    def exact(reason):
        trace.append({'route': 'fallback', 'reason': reason, 'cpu_s': 0.0})
        return _timed(trace, 'exact_cut', lambda: cut(None))

    if mode == 'exact' or not geom:
        return exact('requested' if mode == 'exact' else 'no regional geometry')

    previous = None
    previous_rank = None
    for rank in (2, 4, 8):
        try:
            current = _timed(trace, 'rank_cut', lambda rank=rank: cut(rank), rank=rank)
        except ValueError:
            previous, previous_rank = None, None
            continue
        if previous is not None:
            accepted, di, df = peer._relevant_gap(previous, current, task, tol, ftol)
            trace.append({'route': 'rank_decision', 'lower_rank': previous_rank,
                          'higher_rank': rank, 'gap_I': di, 'gap_F': df,
                          'accepted_lower': accepted, 'cpu_s': 0.0,
                          'interpretation': 'heuristic; correlated rank errors can agree'})
            if accepted:
                return previous
        previous, previous_rank = current, rank
    if previous_rank == 8:
        trace.append({'route': 'rank_decision', 'rank': 8,
                      'reason': 'no earlier agreement', 'cpu_s': 0.0})
        return previous
    return exact('no successful final-rank contraction')


def _attempt(fn):
    start = time.process_time()
    try:
        d = fn()
        return {'status': 'ok', 'I': float(d['I']), 'F': float(d['F']),
                'cpu_s': float(time.process_time() - start)}
    except (ValueError, ArithmeticError, FloatingPointError) as exc:
        return {'status': 'failed', 'error': str(exc)[:240],
                'cpu_s': float(time.process_time() - start)}


def _probe(H, V, h, geom, col, policy):
    task = 'joint' if policy.get('local_check', False) else 'MI'
    trace = []
    adaptive = _attempt(lambda: _select(H, V, h, geom, col, task,
                                        dict(policy, mode='ladder'), trace))
    adaptive['trace'] = trace
    gauge_trace = []
    gauge = _attempt(lambda: peer._select(H, V, h, geom, col, task,
                                         dict(policy, mode='gauge_gap'), gauge_trace))
    gauge['trace'] = gauge_trace
    static = []
    if geom:
        for rank in (2, 4, 8):
            d = _attempt(lambda rank=rank: peer._cut(H, V, h, geom, col, rank))
            d['rank'] = rank
            static.append(d)
    # Control is evaluated after both decisions; it is never fed back into them.
    exact = _attempt(lambda: peer._cut(H, V, h, geom, col, None))
    candidates = [adaptive, gauge] + static
    if exact['status'] == 'ok':
        for d in candidates:
            if d['status'] == 'ok':
                d['I_abs_error'] = abs(d['I'] - exact['I'])
                d['F_abs_error'] = abs(d['F'] - exact['F'])
    out = {'cut_column': int(col), 'adaptive_ladder': adaptive,
           'peer_gauge_gap': gauge, 'static': static, 'exact_control': exact,
           'decision_uses_control': False,
           'note': 'Rank agreement is heuristic; failed signed-boundary contractions are not repaired.'}
    if policy.get('local_check', False):
        start = time.process_time()
        try:
            local = physical._physical_local(H, V, h, geom, policy)
            report = {'status': 'ok', 'singleton_shape': list(np.shape(local['singleton'])),
                      'horizontal_shape': list(np.shape(local['horizontal'])),
                      'vertical_shape': list(np.shape(local['vertical'])),
                      'longer_count': len(local['longer'])}
        except (ValueError, ArithmeticError, FloatingPointError) as exc:
            report = {'status': 'failed', 'error': str(exc)[:240]}
        report['cpu_s'] = float(time.process_time() - start)
        out['local'] = report
        if report['status'] == 'ok':
            for d in candidates + [exact]:
                if d['status'] == 'ok':
                    d['matched_joint_cpu_s'] = d['cpu_s'] + report['cpu_s']
    return out


def solve(H, V, h, task, policy):
    H, V, h = (np.asarray(a, dtype=float) for a in (H, V, h))
    policy = {} if policy is None else dict(policy)
    if h.ndim != 2 or min(h.shape) < 1:
        raise ValueError('h must be a nonempty matrix')
    r, c = h.shape
    if H.shape != (r, c - 1) or V.shape != (r - 1, c):
        raise ValueError('inconsistent coupling shapes')
    if not all(np.isfinite(a).all() for a in (H, V, h)):
        raise ValueError('nonfinite inputs')
    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unknown task')
    geom = _geometry(policy)
    col = int(policy.get('cut_column', c // 2))
    if task != 'local' and not (0 < col < c):
        raise ValueError('cut_column must be interior')
    if task == 'probe':
        return _probe(H, V, h, geom, col, policy)
    if task == 'local':
        return peer.solve(H, V, h, task, policy)
    trace = []
    d = _select(H, V, h, geom, col, task, policy, trace)
    if task == 'MI':
        return {'I': d['I'], 'trace': trace, 'interval_kind': 'point estimate; no error certificate'}
    if task == 'scalar':
        return {'F': d['F'], 'trace': trace}
    local = _timed(trace, 'physical_local',
                   lambda: physical._physical_local(H, V, h, geom, policy))
    out = dict(local)
    out.update(F=d['F'], I=d['I'], trace=trace,
               interval_kind='point estimate; no error certificate')
    return out
