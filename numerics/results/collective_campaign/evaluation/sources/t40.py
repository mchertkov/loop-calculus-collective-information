import numpy as np
import boundary
import infer


def solve(H, V, h, task, policy=None):
    """Physical-spin inference; exact cut MI where the public cut supports it."""
    policy = {} if policy is None else dict(policy)
    H, V, h = np.asarray(H, float), np.asarray(V, float), np.asarray(h, float)
    if H.ndim != 2 or V.shape != (H.shape[0]-1, H.shape[1]+1) or h.shape != (H.shape[0], H.shape[1]+1):
        raise ValueError('incompatible H, V, h shapes')
    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unsupported task')
    if task == 'probe':
        return {'method': 'exact physical cut when available; otherwise physical regional inference',
                'cut_column': policy.get('cut_column'), 'certified': True,
                'scope': 'cut calculation limited by boundary implementation; no approximate MI is returned'}

    def cut_result():
        col = policy.get('cut_column')
        if col is None:
            raise ValueError('cut_column is required for MI/scalar exact-cut inference')
        col = int(col)
        geom = None
        rc, cc = policy.get('row_cuts'), policy.get('col_cuts')
        if (rc is None) != (cc is None):
            raise ValueError('row_cuts and col_cuts must be supplied together')
        if rc is not None:
            geom = {'row_cuts': rc, 'col_cuts': cc}
        if geom is None:
            cut = boundary.original_cut(H, V, h, col)
        else:
            cut = boundary.sparse_cut(H, V, h, geom, col)
        return cut.solve()

    if task == 'MI':
        r = cut_result()
        return {'I': float(r['I']), 'trace': [{'method': 'exact cut', 'cut_column': int(policy['cut_column'])}],
                'interval': [float(r['I']), float(r['I'])], 'interval_kind': 'exact'}
    if task == 'scalar':
        r = cut_result()
        return {'F': float(r['F']), 'trace': [{'method': 'exact cut', 'cut_column': int(policy['cut_column'])}],
                'interval': [float(r['F']), float(r['F'])], 'interval_kind': 'exact'}

    pairs = policy.get('pairs', [])
    g = policy.get('geometry', 'regular')
    if task == 'local':
        ans = infer.infer(dict(H=H, V=V, h=h, geometry=g, method='physical', task='marginals', pairs=pairs))
        return ans
    ans = infer.infer(dict(H=H, V=V, h=h, geometry=g, method='physical', task='marginals', pairs=pairs))
    r = cut_result()
    ans['F'], ans['I'] = float(r['F']), float(r['I'])
    ans['trace'] = [{'method': 'physical regional marginals'}, {'method': 'exact cut', 'cut_column': int(policy['cut_column'])}]
    ans['interval'] = {'F': [float(r['F']), float(r['F'])], 'I': [float(r['I']), float(r['I'])]}
    ans['interval_kind'] = 'exact for cut quantities; marginal inference follows infer implementation'
    return ans
