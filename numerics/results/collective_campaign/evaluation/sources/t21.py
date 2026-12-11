import numpy as np
import boundary
import infer


def solve(H, V, h, task, policy=None):
    policy = {} if policy is None else dict(policy)
    H, V, h = (np.asarray(x, dtype=float) for x in (H, V, h))
    if h.ndim != 2:
        raise ValueError('h must be a matrix')
    R, C = h.shape
    if R < 1 or C < 2 or H.shape != (R, C - 1) or V.shape != (R - 1, C):
        raise ValueError('incompatible grid shapes')
    if not all(np.isfinite(x).all() for x in (H, V, h)):
        raise ValueError('nonfinite parameters')
    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unsupported task')
    col = int(policy.get('cut_column', C // 2))
    if not 1 <= col < C:
        raise ValueError('cut_column must be the first column of the right half')

    # Exact cut contractions are deliberately limited to the supplied public
    # physical-port domain; never silently substitute a compressed estimate.
    row_cuts = policy.get('row_cuts')
    col_cuts = policy.get('col_cuts')
    if row_cuts is not None or col_cuts is not None:
        if row_cuts is None or col_cuts is None:
            raise ValueError('row_cuts and col_cuts must be supplied together')
        geometry = {'row_cuts': row_cuts, 'col_cuts': col_cuts}
        cut = boundary.sparse_cut(H, V, h, geometry, col)
        cut_kind = 'exact_sparse_cut'
    else:
        if R > 16:
            raise ValueError('exact original physical cut limited to at most 16 rows; supply row_cuts and col_cuts for a sparse cut')
        cut = boundary.original_cut(H, V, h, col)
        cut_kind = 'exact_original_physical_cut'

    if task in ('MI', 'scalar', 'probe'):
        ans = cut.solve()
        F, I = float(ans['F']), float(ans['I'])
        if task == 'MI':
            return {'I': I, 'trace': [cut_kind], 'interval': [I, I],
                    'interval_kind': 'exact_cut_contraction'}
        if task == 'scalar':
            return {'F': F, 'trace': [cut_kind], 'interval': [F, F],
                    'interval_kind': 'exact_cut_contraction'}
        return {'F': F, 'I': I, 'cut_kind': cut_kind,
                'ports': int(np.asarray(ans['m']).size),
                'trace': [cut_kind], 'interval': [I, I],
                'interval_kind': 'exact_cut_contraction',
                'scope': 'exact for this represented cut; not a width-compressed estimator'}

    pairs = policy.get('pairs', [])
    kw = dict(H=H, V=V, h=h, geometry=policy.get('geometry', 'irregular'),
              method=policy.get('method', 'physical'), task='marginals', pairs=pairs)
    marg = infer.infer(kw)
    if task == 'local':
        return marg
    ans = cut.solve()
    return {'F': float(ans['F']), 'I': float(ans['I']), **marg,
            'trace': [cut_kind, 'physical_marginals'],
            'interval': [float(ans['I']), float(ans['I'])],
            'interval_kind': 'exact_cut_contraction'}
