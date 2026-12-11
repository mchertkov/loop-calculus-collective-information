import numpy as np
import boundary
import infer


def solve(H, V, h, task, policy=None):
    """Conservative physical-Ising solver.

    MI and scalar use the exact physical cut backend, subject to that backend's
    supported geometry and width. Marginals use the physical inference backend.
    No compressed approximation is silently presented as exact.
    """
    policy = {} if policy is None else dict(policy)
    H, V, h = (np.asarray(x, dtype=float) for x in (H, V, h))
    if H.ndim != 2 or V.shape != (H.shape[0] - 1, H.shape[1] + 1) or h.shape != (H.shape[0], H.shape[1] + 1):
        raise ValueError('incompatible H, V, h shapes')
    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unsupported task')

    if task == 'probe':
        return {'method': 'exact physical cut plus physical inference',
                'geometry': policy.get('geometry', 'regular'),
                'cut_column': policy.get('cut_column'),
                'exact_cut_width_limited': True,
                'trace': ['probe reports applicability only; no reference answers used']}

    need_cut = task in ('MI', 'scalar', 'joint')
    cut_result = None
    if need_cut:
        col = policy.get('cut_column', H.shape[1] // 2)
        try:
            cut = boundary.original_cut(H, V, h, col)
            cut_result = cut.solve()
        except Exception as exc:
            raise ValueError('exact physical cut unavailable: ' + str(exc)) from exc
        if not isinstance(cut_result, dict):
            raise ValueError('cut backend returned an unsupported result')

    if task == 'MI':
        if 'I' not in cut_result:
            raise ValueError('cut backend did not return I')
        return {'I': float(cut_result['I']), 'trace': ['exact physical cut contraction'],
                'interval': [float(cut_result['I']), float(cut_result['I'])],
                'interval_kind': 'exact-arithmetic target; floating-point evaluation'}
    if task == 'scalar':
        if 'F' not in cut_result:
            raise ValueError('cut backend did not return F')
        return {'F': float(cut_result['F']), 'trace': ['exact physical cut contraction'],
                'interval': [float(cut_result['F']), float(cut_result['F'])],
                'interval_kind': 'exact-arithmetic target; floating-point evaluation'}

    try:
        out = infer.infer(dict(H=H, V=V, h=h,
                               geometry=policy.get('geometry', 'regular'),
                               method=policy.get('method', 'physical'),
                               task='marginals', pairs=policy.get('pairs', [])))
    except Exception as exc:
        raise ValueError('physical marginal inference unavailable: ' + str(exc)) from exc
    if task == 'local':
        return out
    result = dict(out)
    result.update({k: cut_result[k] for k in ('F', 'I') if k in cut_result})
    result['trace'] = ['physical marginal inference', 'exact physical cut contraction']
    return result
