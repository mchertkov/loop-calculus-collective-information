import time
import numpy as np
import boundary
import infer


def _geometry(policy):
    if 'row_cuts' in policy and 'col_cuts' in policy:
        return {'row_cuts': policy['row_cuts'], 'col_cuts': policy['col_cuts']}
    g = policy.get('geometry')
    if isinstance(g, dict) and 'row_cuts' in g and 'col_cuts' in g:
        return {'row_cuts': g['row_cuts'], 'col_cuts': g['col_cuts']}
    return None


def _cut(H, V, h, col, geom, rank=None):
    R = h.shape[0]
    if geom is None:
        if rank is not None:
            raise ValueError('ranked regional contraction requires geometry')
        if R > 16:
            raise ValueError('original physical boundary exceeds 16 rows')
        return boundary.original_cut(H, V, h, col), 'original'
    if len(geom['row_cuts']) - 1 > 16:
        raise ValueError('regional boundary exceeds 16 ports')
    return boundary.sparse_cut(H, V, h, geom, col, rank=rank), 'regional'


def _attempt(H, V, h, col, geom, rank):
    start = time.process_time()
    out = {'rank': rank}
    try:
        cut, kind = _cut(H, V, h, col, geom, rank)
        out['method'] = kind
        for name in ('U', 'V'):
            if hasattr(cut, name):
                a = np.asarray(getattr(cut, name), dtype=float)
                if a.size:
                    if not np.all(np.isfinite(a)):
                        raise ValueError('nonfinite half-law')
                    out[name + '_min'] = float(np.min(a))
                    out[name + '_negative_count'] = int(np.count_nonzero(a < 0))
                    if np.any(a < 0):
                        raise ValueError('signed half-law; no probability clipping performed')
        result = cut.solve()
        out['I'] = float(result['I'])
        out['F'] = float(result['F'])
        if not np.isfinite(out['I']) or not np.isfinite(out['F']):
            raise ValueError('nonfinite contraction output')
        out['status'] = 'ok'
    except Exception as exc:
        out['status'] = 'failed'
        out['error'] = str(exc)
    out['cpu_s'] = float(time.process_time() - start)
    return out


def _gauge(H, V, h):
    r, c = np.indices(h.shape)
    # An involutive, inhomogeneous spin relabeling, including field signs.
    g = np.where((r + c + r // 2 + c // 3) % 2 == 0, 1.0, -1.0)
    return H * g[:, :-1] * g[:, 1:], V * g[:-1, :] * g[1:, :], h * g, g


def _string_control(H, V, h, g):
    R, C = h.shape
    n = R * C
    if n > 16 or R < 2 or C < 2:
        return None
    labels = np.arange(1 << n, dtype=np.uint64)[:, None]
    bits = (labels >> np.arange(n, dtype=np.uint64)) & 1
    s = (1.0 - 2.0 * bits.astype(float)).reshape(-1, R, C)
    E = (np.einsum('kij,ij->k', s, h)
         + np.einsum('kij,kij,ij->k', s[:, :, :-1], s[:, :, 1:], H)
         + np.einsum('kij,kij,ij->k', s[:, :-1, :], s[:, 1:, :], V))
    w = np.exp(E - np.max(E))
    w /= w.sum()
    # Two physical paths from opposite corners. The product of bond parities
    # reconstructs the endpoint-spin product, including in a nonzero field.
    def paths(x):
        top_right = np.prod(x[:, 0, :-1] * x[:, 0, 1:], axis=1)
        right_down = np.prod(x[:, :-1, -1] * x[:, 1:, -1], axis=1)
        left_down = np.prod(x[:, :-1, 0] * x[:, 1:, 0], axis=1)
        bottom_right = np.prod(x[:, -1, :-1] * x[:, -1, 1:], axis=1)
        return top_right * right_down, left_down * bottom_right
    p1, p2 = paths(s)
    gp1, gp2 = paths(s * g)
    sign = float(g[0, 0] * g[-1, -1])
    direct = s[:, 0, 0] * s[:, -1, -1]
    return {'endpoint_correlation': float(w @ direct),
            'path1_correlation': float(w @ p1),
            'path2_correlation': float(w @ p2),
            'gauge_reconstructed_path1': float(sign * (w @ gp1)),
            'gauge_reconstructed_path2': float(sign * (w @ gp2)),
            'max_configuration_path_disagreement': float(np.max(np.abs(p1 - p2)))}


def solve(H, V, h, task, policy=None):
    policy = {} if policy is None else dict(policy)
    H, V, h = np.asarray(H, float), np.asarray(V, float), np.asarray(h, float)
    if h.ndim != 2:
        raise ValueError('h must be a matrix')
    R, C = h.shape
    if H.shape != (R, C - 1) or V.shape != (R - 1, C):
        raise ValueError('inconsistent physical grid shapes')
    if not all(np.all(np.isfinite(x)) for x in (H, V, h)):
        raise ValueError('nonfinite input')
    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unsupported task')
    col = int(policy.get('cut_column', C // 2))
    if not 1 <= col < C:
        raise ValueError('cut_column must lie between physical columns')
    geom = _geometry(policy)

    if task == 'probe':
        Hg, Vg, hg, g = _gauge(H, V, h)
        # Freeze the candidate ranks and gauge before evaluating exact controls.
        attempts = []
        if geom is not None:
            for rank in (2, 8):
                a = _attempt(H, V, h, col, geom, rank)
                b = _attempt(Hg, Vg, hg, col, geom, rank)
                attempts.append({'rank': rank, 'original': a, 'gauged': b})
        a = _attempt(H, V, h, col, geom, None)
        b = _attempt(Hg, Vg, hg, col, geom, None)
        if a['status'] != 'ok' or b['status'] != 'ok':
            raise ValueError('exact physical control unavailable: %s; %s' % (a.get('error', ''), b.get('error', '')))
        for x in attempts:
            u, v = x['original'], x['gauged']
            if u['status'] == 'ok':
                x['original_signed_I_error'] = u['I'] - a['I']
                x['original_F_error'] = u['F'] - a['F']
            if v['status'] == 'ok':
                x['gauged_signed_I_error'] = v['I'] - b['I']
                x['gauged_F_error'] = v['F'] - b['F']
            if u['status'] == 'ok' and v['status'] == 'ok':
                x['gauge_I_difference'] = v['I'] - u['I']
                x['gauge_F_difference'] = v['F'] - u['F']
        return {'I': a['I'], 'F': a['F'], 'exact_original': a,
                'exact_gauged': b, 'exact_gauge_I_difference': b['I'] - a['I'],
                'exact_gauge_F_difference': b['F'] - a['F'],
                'rank_controls': attempts, 'parity_string_control': _string_control(H, V, h, g),
                'trace': [{'method': 'gauge_relabeling_probe', 'column': col,
                           'selection': 'fixed ranks before exact controls',
                           'expanded_boundary_vectors': True}]}

    out = {}
    trace = []
    if task in ('MI', 'scalar', 'joint'):
        # Exact original transfer is preferred on narrow physical grids.
        chosen_geom = None if R <= 16 else geom
        if R > 16 and chosen_geom is None:
            raise ValueError('regional geometry required beyond 16 physical rows')
        result = _attempt(H, V, h, col, chosen_geom, None)
        if result['status'] != 'ok':
            raise ValueError('exact physical cut unavailable: ' + result.get('error', ''))
        if task in ('MI', 'joint'):
            out['I'] = result['I']
        if task in ('scalar', 'joint'):
            out['F'] = result['F']
        trace.append({'method': 'exact_' + result['method'] + '_cut', 'column': col,
                      'cpu_s': result['cpu_s'], 'expanded_boundary_vectors': True})
    if task in ('local', 'joint'):
        method = 'physical' if R <= 16 else 'regional'
        if method == 'regional' and geom is None:
            raise ValueError('regional geometry required for wide physical marginals')
        start = time.process_time()
        try:
            physical = infer.infer({'H': H, 'V': V, 'h': h, 'geometry': geom,
                                    'method': method, 'task': 'marginals',
                                    'pairs': policy.get('pairs', [])})
        except Exception as exc:
            raise ValueError('physical marginals unavailable: ' + str(exc))
        if not isinstance(physical, dict):
            raise ValueError('unexpected marginal output')
        for key in ('singleton', 'horizontal', 'vertical', 'longer'):
            if key not in physical:
                raise ValueError('marginal output missing ' + key)
            out[key] = physical[key]
        trace.append({'method': method + '_physical_marginals',
                      'cpu_s': float(time.process_time() - start)})
    out['trace'] = trace
    return out
