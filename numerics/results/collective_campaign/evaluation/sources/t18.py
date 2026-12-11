import numpy as np
import boundary
import infer


def solve(H, V, h, task, policy=None):
    """Exact physical cut calculation for sparse islands; delegate physical marginals."""
    policy = {} if policy is None else dict(policy)
    H, V, h = np.asarray(H, float), np.asarray(V, float), np.asarray(h, float)
    R, C = h.shape
    trace = []

    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unsupported task')

    # A physical cut is exact only when its original seam is represented and
    # within the library's explicit boundary-width limit.
    col = int(policy.get('cut_column', C // 2))
    if not 1 <= col < C:
        raise ValueError('cut_column must lie between columns')
    width = R
    if width > 16:
        raise ValueError('exact physical cut limited to at most 16 original rows')

    try:
        cut = boundary.original_cut(H, V, h, col)
        result = cut.solve()
    except Exception as e:
        raise ValueError('physical cut unavailable: ' + str(e))
    trace.append({'method': 'original_physical_cut', 'column': col, 'width': width,
                  'exact_for_requested_cut': True})
    F, I = float(result['F']), float(result['I'])

    if task == 'scalar':
        out = {'F': F}
    elif task == 'MI':
        out = {'I': I}
    elif task == 'probe':
        out = {'I': I, 'F': F, 'cut_column': col, 'width': width,
               'exact': True, 'trace': trace}
    else:
        pairs = policy.get('pairs', [])
        try:
            physical = infer.infer(dict(H=H, V=V, h=h,
                                        geometry=policy.get('geometry', 'regular'),
                                        method='physical', task='marginals', pairs=pairs))
        except Exception as e:
            raise ValueError('physical marginals unavailable: ' + str(e))
        out = dict(physical)
        if task == 'joint':
            out['F'], out['I'] = F, I
    out['trace'] = trace
    return out
