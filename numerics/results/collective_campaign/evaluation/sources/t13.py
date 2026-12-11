import numpy as np
import boundary
import infer


def solve(H, V, h, task, policy=None):
    """Exact physical-cut information where supported; delegate physical marginals.

    Exact-cut results are point estimates, not certified floating-point intervals.
    """
    policy = {} if policy is None else dict(policy)
    H, V, h = np.asarray(H, dtype=float), np.asarray(V, dtype=float), np.asarray(h, dtype=float)
    if H.ndim != 2 or V.shape != (H.shape[0] - 1, H.shape[1] + 1) or h.shape != (H.shape[0], H.shape[1] + 1):
        raise ValueError('incompatible H, V, h shapes')
    if not (np.isfinite(H).all() and np.isfinite(V).all() and np.isfinite(h).all()):
        raise ValueError('nonfinite model parameters')
    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unsupported task')
    col = int(policy.get('cut_column', H.shape[1] // 2))
    if not 0 <= col < H.shape[1]:
        raise ValueError('cut_column out of range')

    # Probe deliberately requests a fresh, discriminating physical-cut test;
    # it does not substitute an approximation or inspect reference answers.
    if task == 'probe':
        return {'proposal': 'Compare exact physical-cut MI and selected physical marginals against sparse-cut ranks 1, 2, 4, 8 on a fresh irregular filled island.',
                'cut_column': col, 'exact_cut_limit': 16,
                'measure': ['MI absolute error', 'singleton maximum TV', 'distant-pair maximum TV', 'runtime and peak memory'],
                'warning': 'Rank convergence is not an error certificate; use exact cut only when supported.'}

    need_cut = task in ('MI', 'scalar', 'joint')
    cut_result = None
    if need_cut:
        try:
            if 'row_cuts' in policy or 'col_cuts' in policy:
                geom = {'row_cuts': policy.get('row_cuts'), 'col_cuts': policy.get('col_cuts')}
                cut = boundary.sparse_cut(H, V, h, geom, col)
            else:
                cut = boundary.original_cut(H, V, h, col)
            cut_result = cut.solve()
        except Exception as exc:
            raise ValueError('exact physical cut unavailable: ' + str(exc)) from exc
        if not isinstance(cut_result, dict):
            raise ValueError('unexpected boundary solver result')

    if task == 'MI':
        return {'I': float(cut_result['I']), 'trace': ['exact physical-cut contraction'],
                'interval_kind': 'point estimate'}
    if task == 'scalar':
        return {'F': float(cut_result['F']), 'trace': ['exact physical-cut contraction'],
                'interval_kind': 'point estimate'}

    pairs = policy.get('pairs', [])
    try:
        marg = infer.infer(dict(H=H, V=V, h=h, geometry=policy.get('geometry', 'irregular'),
                                method=policy.get('method', 'physical'), task='marginals', pairs=pairs))
    except Exception as exc:
        raise ValueError('physical marginal inference unavailable: ' + str(exc)) from exc
    if task == 'local':
        return marg
    out = dict(marg)
    out['F'] = float(cut_result['F'])
    out['I'] = float(cut_result['I'])
    out['trace'] = ['exact physical-cut contraction', 'physical marginal inference']
    out['interval_kind'] = 'point estimate'
    return out
