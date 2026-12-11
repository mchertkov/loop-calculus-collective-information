import numpy as np
import boundary
import infer


def solve(H, V, h, task, policy=None):
    """Exact physical-cut MI with public physical inference for marginals.

    The MI path intentionally refuses unsupported cuts rather than silently
    substituting an approximation. MI intervals are point estimates, not
    rigorous floating-point certificates.
    """
    policy = {} if policy is None else dict(policy)
    H, V, h = np.asarray(H, float), np.asarray(V, float), np.asarray(h, float)
    if H.ndim != 2 or V.shape != (H.shape[0] - 1, H.shape[1] + 1) or h.shape != (H.shape[0], H.shape[1] + 1):
        raise ValueError('incompatible H, V, h shapes')
    if not (np.isfinite(H).all() and np.isfinite(V).all() and np.isfinite(h).all()):
        raise ValueError('non-finite model parameters')
    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unsupported task')
    if task == 'probe':
        return {'method': 'exact physical-cut contraction', 'supported_width': 16,
                'marginal_method': 'public physical inference',
                'interval_kind': 'point estimate (not outward-rounded)',
                'refusal_policy': 'raises ValueError outside exact cut domain'}

    col = policy.get('cut_column', H.shape[1] // 2)
    if not isinstance(col, (int, np.integer)) or col < 0 or col >= H.shape[1]:
        raise ValueError('invalid cut_column')

    want_mi = task in ('MI', 'joint')
    want_f = task in ('scalar', 'joint')
    cut_result = None
    if want_mi or want_f:
        engine = boundary.original_cut(H, V, h, int(col))
        cut_result = engine.solve()
        if not isinstance(cut_result, (tuple, list)) or len(cut_result) < 2:
            raise ValueError('unexpected boundary solver result')
        F, I = float(cut_result[0]), float(cut_result[1])

    if task == 'MI':
        return {'I': I, 'trace': ['exact physical-cut contraction'],
                'interval': [I, I], 'interval_kind': 'numerical point estimate', 'sampling_se': 0.0}
    if task == 'scalar':
        return {'F': F, 'trace': ['exact physical-cut contraction'],
                'interval': [F, F], 'interval_kind': 'numerical point estimate', 'sampling_se': 0.0}

    geometry = policy.get('geometry', 'regular')
    if geometry not in ('regular', 'irregular'):
        raise ValueError('geometry must be regular or irregular')
    request = dict(H=H, V=V, h=h, geometry=geometry,
                   method=policy.get('method', 'physical'), task='marginals')
    if 'pairs' in policy:
        request['pairs'] = policy['pairs']
    marg = infer.infer(request)
    if not isinstance(marg, dict):
        raise ValueError('unexpected inference result')
    if task == 'local':
        marg['trace'] = ['public physical inference']
        marg['interval_kind'] = 'not certified by this solver'
        marg['sampling_se'] = 0.0
        return marg
    if task == 'joint':
        marg.update(F=F, I=I, trace=['exact physical-cut contraction', 'public physical inference'],
                    interval={'F': [F, F], 'I': [I, I]},
                    interval_kind='numerical point estimates; not outward-rounded', sampling_se=0.0)
        return marg
    raise ValueError('unsupported task')
