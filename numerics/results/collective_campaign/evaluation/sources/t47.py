import time
import numpy as np
import boundary


def _geometry(policy):
    if 'row_cuts' in policy and 'col_cuts' in policy:
        return {'row_cuts': policy['row_cuts'], 'col_cuts': policy['col_cuts']}
    return None


def _cut(H, V, h, col, geometry, rank=None):
    if rank is not None:
        if geometry is None:
            raise ValueError('ranked sparse cut requires row_cuts and col_cuts')
        cut = boundary.sparse_cut(H, V, h, geometry, col, rank=rank)
    elif h.shape[0] <= 16:
        cut = boundary.original_cut(H, V, h, col)
    elif geometry is not None:
        cut = boundary.sparse_cut(H, V, h, geometry, col, rank=None)
    else:
        raise ValueError('exact cut unavailable without sparse geometry')
    result = cut.solve()
    F, I = float(result['F']), float(result['I'])
    if not np.isfinite(F) or not np.isfinite(I):
        raise ValueError('non-finite cut result')
    return F, I


def _baseline_local(H, V, h, policy):
    import public_baselines
    p = dict(policy)
    p['method'] = 'MPS'
    p['rank'] = 8
    return public_baselines.solve(H, V, h, 'local', p)


def _attempt(H, V, h, col, geometry, rank):
    start = time.process_time()
    try:
        F, I = _cut(H, V, h, col, geometry, rank)
        return {'status': 'ok', 'F': F, 'I': I,
                'cpu_s': time.process_time() - start}
    except Exception as exc:
        return {'status': 'refused_or_failed',
                'error': (type(exc).__name__ + ': ' + str(exc))[:400],
                'cpu_s': time.process_time() - start}


def solve(H, V, h, task, policy=None):
    policy = {} if policy is None else dict(policy)
    H, V, h = (np.asarray(x, dtype=float) for x in (H, V, h))
    if h.ndim != 2 or min(h.shape) < 1:
        raise ValueError('h must be a nonempty two-dimensional array')
    R, C = h.shape
    if H.shape != (R, C - 1) or V.shape != (R - 1, C):
        raise ValueError('incompatible coupling shapes')
    if not all(np.all(np.isfinite(x)) for x in (H, V, h)):
        raise ValueError('non-finite inputs')
    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unknown task')
    if task == 'local':
        result = dict(_baseline_local(H, V, h, policy))
        result['trace'] = [{'method': 'inherited public MPS rank 8', 'task': 'local'}]
        return result
    col = int(policy.get('cut_column', C // 2))
    if not 0 < col < C:
        raise ValueError('cut_column must separate two nonempty column sets')
    geometry = _geometry(policy)

    if task == 'probe':
        # Fixed ranks are attempted before the exact control. The control never
        # participates in a deployment decision. Failures are retained.
        trials = {}
        for rank in (2, 8):
            trials['rank_%d' % rank] = _attempt(H, V, h, col, geometry, rank)
        trials['exact_control'] = _attempt(H, V, h, col, geometry, None)
        a, b, e = trials['rank_2'], trials['rank_8'], trials['exact_control']
        comparisons = {}
        if a['status'] == 'ok' and b['status'] == 'ok':
            comparisons['rank_gap'] = abs(a['I'] - b['I'])
        if e['status'] == 'ok':
            for name in ('rank_2', 'rank_8'):
                if trials[name]['status'] == 'ok':
                    comparisons[name + '_absolute_MI_error'] = abs(trials[name]['I'] - e['I'])
        out = {'method': 'inherited sparse rank feasibility audit',
               'trials': trials, 'comparisons': comparisons,
               'trace': ['fixed rank 2', 'fixed rank 8', 'exact control after candidates'],
               'note': 'Rank gap is not an error bound. Wide-cut refusal is applicability evidence, not an accuracy measurement.'}
        if policy.get('peer_t27_probe', False):
            start = time.process_time()
            try:
                import parent_t27
                peer = parent_t27.solve(H, V, h, 'probe', dict(policy))
                # Preserve compact scalar diagnostics without assuming a peer schema.
                scalars = {}
                if isinstance(peer, dict):
                    for k, v in peer.items():
                        if isinstance(v, (str, bool, int, float)) and (not isinstance(v, float) or np.isfinite(v)):
                            scalars[str(k)] = v
                out['peer_t27'] = {'status': 'ok', 'scalar_fields': scalars,
                                   'returned_keys': list(peer.keys())[:30] if isinstance(peer, dict) else [],
                                   'cpu_s': time.process_time() - start}
            except Exception as exc:
                out['peer_t27'] = {'status': 'refused_or_failed',
                                   'error': (type(exc).__name__ + ': ' + str(exc))[:400],
                                   'cpu_s': time.process_time() - start}
        return out

    rank = policy.get('cut_rank')
    if rank is not None:
        rank = int(rank)
        if rank < 1:
            raise ValueError('cut_rank must be positive')
    try:
        F, I = _cut(H, V, h, col, geometry, rank)
    except Exception as exc:
        raise ValueError('cut unavailable: ' + str(exc)) from exc
    trace = [{'method': 'exact cut' if rank is None else 'inherited sparse rank cut',
              'rank': rank, 'cut_column': col}]
    if task == 'MI':
        return {'I': I, 'trace': trace}
    if task == 'scalar':
        return {'F': F, 'trace': trace}
    result = dict(_baseline_local(H, V, h, policy))
    result.update({'F': F, 'I': I})
    trace.append({'method': 'inherited public MPS rank 8', 'task': 'local'})
    result['trace'] = trace
    return result
