import time
import numpy as np
import parent_t20 as peer


def _call(trace, name, fn, **extra):
    rec = {'route': name, **extra}
    trace.append(rec)
    start = time.process_time()
    try:
        value = fn()
        rec['status'] = 'ok'
        return value
    except (ValueError, ArithmeticError, FloatingPointError) as exc:
        rec.update(status='failed', error=str(exc)[:240])
        raise ValueError(str(exc)) from exc
    finally:
        rec['cpu_s'] = float(time.process_time() - start)


def _cut(H, V, h, geom, col, rank):
    d = peer._cut(H, V, h, geom, col, rank)
    ans = {k: float(d[k]) for k in ('I', 'F')}
    if not all(np.isfinite(v) for v in ans.values()):
        raise ValueError('nonfinite cut result')
    return ans


def _gauge(H, V, h, seed):
    rng = np.random.default_rng(seed)
    g = 2 * rng.integers(0, 2, size=h.shape, dtype=np.int8) - 1
    return H * g[:, :-1] * g[:, 1:], V * g[:-1, :] * g[1:, :], h * g


def _relevant_gap(a, b, task, tol, ftol):
    di = abs(a['I'] - b['I'])
    df = abs(a['F'] - b['F'])
    ok = (task == 'scalar' or di <= tol) and (task == 'MI' or df <= ftol)
    return bool(ok), float(di), float(df)


def _select(H, V, h, geom, col, task, policy, trace):
    mode = policy.get('mode', 'exact')
    if mode not in ('exact', 'gauge_gap'):
        raise ValueError('mode must be exact or gauge_gap')
    tol = float(policy.get('tol', 0.01))
    ftol = float(policy.get('f_tol', tol))
    if not np.isfinite(tol) or not np.isfinite(ftol) or min(tol, ftol) < 0:
        raise ValueError('invalid tolerance')
    def exact(reason):
        trace.append({'route': 'exact_fallback', 'reason': reason, 'cpu_s': 0.0})
        return _call(trace, 'exact_cut', lambda: _cut(H, V, h, geom, col, None))
    if mode == 'exact' or not geom:
        return exact('requested' if mode == 'exact' else 'no regional geometry')
    try:
        low = _call(trace, 'rank_cut', lambda: _cut(H, V, h, geom, col, 2), rank=2)
    except ValueError:
        low = None
    try:
        high = _call(trace, 'rank_cut', lambda: _cut(H, V, h, geom, col, 8), rank=8)
    except ValueError:
        return exact('rank 8 failed')
    if low is None:
        selected, rank = high, 8
        trace.append({'route': 'rank_decision', 'rank': 8, 'reason': 'rank 2 failed', 'cpu_s': 0.0})
    else:
        agree, di, df = _relevant_gap(low, high, task, tol, ftol)
        selected, rank = (low, 2) if agree else (high, 8)
        trace.append({'route': 'rank_decision', 'rank': rank, 'gap_I': di,
                      'gap_F': df, 'reason': 'heuristic rank comparison', 'cpu_s': 0.0})
    gh, gv, gf = _gauge(H, V, h, int(policy.get('gauge_seed', 1937)))
    try:
        other = _call(trace, 'gauge_rank_cut', lambda: _cut(gh, gv, gf, geom, col, rank), rank=rank)
    except ValueError:
        return exact('gauge contraction failed')
    agree, di, df = _relevant_gap(selected, other, task, tol, ftol)
    trace.append({'route': 'gauge_decision', 'gap_I': di, 'gap_F': df,
                  'accepted': agree, 'interpretation': 'heuristic, not an error certificate', 'cpu_s': 0.0})
    return selected if agree else exact('gauge discrepancy')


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
    tr = []
    adaptive = _attempt(lambda: _select(H, V, h, geom, col, task, policy, tr))
    adaptive['trace'] = tr
    # The peer policy is also frozen before the exact benchmark is evaluated.
    peer_trace = []
    peer_policy = dict(policy, mode='rank_gap')
    def peer_run():
        d = peer._select(H, V, h, geom, col, task, peer_policy, peer_trace)
        # MI-only peer decisions intentionally return no F.
        return {'I': d['I'], 'F': d.get('F', 0.0)}
    comparison = _attempt(peer_run)
    if task == 'MI' and comparison['status'] == 'ok':
        comparison.pop('F')
    comparison['trace'] = peer_trace
    static = []
    if geom:
        for rank in (1, 2, 8):
            d = _attempt(lambda rank=rank: _cut(H, V, h, geom, col, rank))
            d['rank'] = rank
            static.append(d)
    exact = _attempt(lambda: _cut(H, V, h, geom, col, None))
    if exact['status'] == 'ok':
        for d in [adaptive, comparison] + static:
            if d['status'] == 'ok':
                for k in ('I', 'F'):
                    if k in d:
                        d[k + '_abs_error'] = abs(d[k] - exact[k])
    out = {'cut_column': int(col), 'adaptive': adaptive, 'peer_rank_gap': comparison,
           'static': static, 'exact_control': exact, 'decision_uses_control': False,
           'note': 'Rank and gauge gaps are heuristics. Static and adaptive routes return the same cut observables.'}
    if policy.get('local_check', False):
        start = time.process_time()
        try:
            local = peer._physical_local(H, V, h, geom, policy)
            report = {'status': 'ok', 'singleton_shape': list(np.shape(local['singleton'])),
                      'horizontal_shape': list(np.shape(local['horizontal'])),
                      'vertical_shape': list(np.shape(local['vertical'])),
                      'longer_count': len(local['longer'])}
        except (ValueError, ArithmeticError, FloatingPointError) as exc:
            report = {'status': 'failed', 'error': str(exc)[:240]}
        report['cpu_s'] = float(time.process_time() - start)
        out['local'] = report
        for d in [adaptive, comparison] + static + [exact]:
            if d['status'] == 'ok' and report['status'] == 'ok':
                d['matched_joint_cpu_s'] = d['cpu_s'] + report['cpu_s']
    return out


def solve(H, V, h, task, policy):
    H = np.asarray(H, dtype=float)
    V = np.asarray(V, dtype=float)
    h = np.asarray(h, dtype=float)
    policy = {} if policy is None else dict(policy)
    if h.ndim != 2 or min(h.shape) < 1:
        raise ValueError('h must be a nonempty matrix')
    r, c = h.shape
    if H.shape != (r, c - 1) or V.shape != (r - 1, c):
        raise ValueError('inconsistent coupling shapes')
    if not all(np.all(np.isfinite(a)) for a in (H, V, h)):
        raise ValueError('nonfinite inputs')
    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unknown task')
    geom = peer._geometry(policy)
    col = int(policy.get('cut_column', c // 2))
    if task != 'local' and not 0 < col < c:
        raise ValueError('cut_column must be an interior column')
    if task == 'probe':
        return _probe(H, V, h, geom, col, policy)
    trace = []
    result = {}
    if task != 'local':
        cut = _select(H, V, h, geom, col, task, policy, trace)
        if task in ('MI', 'joint'):
            result['I'] = cut['I']
        if task in ('scalar', 'joint'):
            result['F'] = cut['F']
    if task in ('local', 'joint'):
        local = _call(trace, 'physical_local', lambda: peer._physical_local(H, V, h, geom, policy))
        for key in ('singleton', 'horizontal', 'vertical', 'longer'):
            result[key] = local[key]
    result['trace'] = trace
    return result
