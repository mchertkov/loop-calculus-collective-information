import numpy as np


def solve(H, V, h, task, policy):
    """Physical-spin solver wrapper around the public inference and cut engines."""
    import infer
    import boundary

    H, V, h = np.asarray(H, dtype=float), np.asarray(V, dtype=float), np.asarray(h, dtype=float)
    if h.ndim != 2 or H.shape != (h.shape[0], max(0, h.shape[1] - 1)) or V.shape != (max(0, h.shape[0] - 1), h.shape[1]):
        raise ValueError('incompatible H, V, h shapes')
    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unsupported task')
    policy = dict(policy or {})
    geometry = policy.get('geometry', 'irregular')
    if task == 'probe':
        return {'method': policy.get('method', 'physical'), 'geometry': geometry,
                'shape': list(h.shape), 'active_bridges': int(np.count_nonzero(H[:, int(policy.get('cut_column', h.shape[1]//2 - 1))])) if h.shape[1] > 1 else 0,
                'trace': ['physical-spin inference wrapper; no reference values used']}

    cut = int(policy.get('cut_column', h.shape[1] // 2 - 1)) if h.shape[1] > 1 else 0
    trace = []
    interval = [0.0, float(2 * min(h.shape)) * np.log(2.0)]
    interval_kind = 'analytic area bound; float64, not outward-rounded'
    if task in ('MI', 'joint'):
        if h.shape[1] < 2 or cut < 0 or cut >= h.shape[1] - 1:
            raise ValueError('MI requires a valid vertical cut')
        if np.count_nonzero(H[:, cut]) > 16:
            raise ValueError('exact physical cut solver supports at most 16 bridges; use a regional method explicitly')
        obj = boundary.original_cut(H, V, h, cut)
        res = obj.solve()
        I = float(res['I'] if isinstance(res, dict) else res.I)
        F = float(res['F'] if isinstance(res, dict) else res.F)
        trace.append('exact positive physical boundary contraction via original_cut')
        if task == 'MI':
            return {'I': I, 'trace': trace, 'interval': [I, I], 'interval_kind': 'exact contraction; not outward-rounded', 'sampling_se': 0.0}
    if task in ('scalar', 'local', 'joint'):
        req = dict(H=H, V=V, h=h, geometry=geometry,
                   method=policy.get('method', 'physical'), task='marginals', pairs=policy.get('pairs', []))
        out = infer.infer(req)
        trace.append('physical/regional inference: ' + str(req['method']))
        if task == 'scalar':
            return {'F': float(out['F']), 'trace': trace, 'interval': None, 'interval_kind': 'point estimate; uncertified', 'sampling_se': None}
        ans = {k: out[k] for k in ('local', 'horizontal', 'vertical', 'longer') if k in out}
        if task == 'joint':
            ans.update(F=float(out['F']), I=I)
            ans.update(trace=trace, interval=[I, I], interval_kind='exact cut contraction for I; marginal inference for physical outputs', sampling_se=0.0)
        return ans
    raise ValueError('unreachable task')
