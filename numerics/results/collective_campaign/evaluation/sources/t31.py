import numpy as np
import boundary
import infer


def solve(H, V, h, task, policy=None):
    """Physical-Ising inference using exact cut contraction for scalar/MI and
    the physical inference backend for marginal outputs.

    Couplings and fields follow exp(+J ss + h s). Exactness is limited by the
    cut backend's supported geometry and width; refusals are propagated.
    """
    policy = {} if policy is None else dict(policy)
    H = np.asarray(H, dtype=float)
    V = np.asarray(V, dtype=float)
    h = np.asarray(h, dtype=float)
    if H.ndim != 2 or V.ndim != 2 or h.ndim != 2:
        raise ValueError('H, V, and h must be two-dimensional arrays')
    if H.shape != (h.shape[0], h.shape[1] - 1) or V.shape != (h.shape[0] - 1, h.shape[1]):
        raise ValueError('incompatible H, V, h shapes')
    if task not in ('MI', 'scalar', 'local', 'joint'):
        raise ValueError('unsupported task')
    col = int(policy.get('cut_column', h.shape[1] // 2 - 1))
    if col < 0 or col >= H.shape[1]:
        raise ValueError('cut_column is outside the horizontal coupling array')

    trace = []
    cut = boundary.original_cut(H, V, h, col)
    trace.append({'method': 'exact_original_cut', 'cut_column': col})
    cut_result = cut.solve()
    F = float(cut_result['F'])
    I = float(cut_result['I'])

    if task == 'scalar':
        result = {'F': F}
    elif task == 'MI':
        result = {'I': I}
    else:
        geometry = {k: policy[k] for k in ('row_cuts', 'col_cuts') if k in policy}
        pairs = policy.get('pairs', [])
        marginal_result = infer.infer(
            dict(H=H, V=V, h=h, geometry=geometry,
                 method=policy.get('method', 'physical'),
                 task='marginals', pairs=pairs)
        )
        result = dict(marginal_result)
        if task == 'joint':
            result['F'] = F
            result['I'] = I

    result['trace'] = trace
    result['interval'] = None
    result['interval_kind'] = 'exact contraction; floating-point error not certified'
    result['sampling_se'] = None
    return result


def probe(H, V, h, policy=None):
    """Small diagnostic: exact cut information and its active width."""
    policy = {} if policy is None else dict(policy)
    col = int(policy.get('cut_column', np.asarray(h).shape[1] // 2 - 1))
    out = boundary.original_cut(np.asarray(H), np.asarray(V), np.asarray(h), col).solve()
    return {'I': float(out['I']), 'F': float(out['F']), 'cut_column': col}
