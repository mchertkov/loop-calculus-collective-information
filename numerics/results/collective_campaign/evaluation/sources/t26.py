import numpy as np
import boundary
import infer


def solve(H, V, h, task, policy=None):
    """Exact physical-cut MI/scalar inference where the cut fits; delegate marginals."""
    policy = {} if policy is None else dict(policy)
    H, V, h = (np.asarray(x, dtype=float) for x in (H, V, h))
    if h.ndim != 2 or H.shape != (h.shape[0], h.shape[1] - 1) or V.shape != (h.shape[0] - 1, h.shape[1]):
        raise ValueError('Expected H[R,C-1], V[R-1,C], h[R,C].')
    if task not in ('MI', 'scalar', 'local', 'joint'):
        raise ValueError('Unsupported task.')

    trace = ['physical-spin inference; no reference answers used for selection']
    if task in ('MI', 'scalar'):
        col = int(policy.get('cut_column', h.shape[1] // 2 - 1))
        if col < 0 or col >= h.shape[1] - 1:
            raise ValueError('cut_column must identify a horizontal bond column.')
        try:
            cut = boundary.original_cut(H, V, h, col)
        except Exception as exc:
            raise ValueError('Exact original cut unavailable for this instance: ' + str(exc))
        ans = cut.solve()
        trace.append('exact original physical cut contraction')
        if task == 'MI':
            out = {'I': float(ans['I'])}
        else:
            out = {'F': float(ans['F'])}
        out.update(trace=trace, interval=None, interval_kind='point estimate; floating-point exact contraction')
        return out

    pairs = policy.get('pairs', [])
    packet = {'H': H, 'V': V, 'h': h, 'geometry': {}, 'method': 'physical', 'task': 'marginals', 'pairs': pairs}
    try:
        result = infer.infer(packet)
    except Exception as exc:
        raise ValueError('Physical marginal inference failed: ' + str(exc))
    trace.append('physical-spin marginal inference')
    if task == 'local':
        out = {k: result[k] for k in ('local', 'horizontal', 'vertical', 'longer') if k in result}
    else:
        out = {k: result[k] for k in ('local', 'horizontal', 'vertical', 'longer', 'F', 'I') if k in result}
    out.update(trace=trace, interval=None, interval_kind='point estimate; no certified interval')
    return out


def probe():
    return {'method': 'exact original physical cut for MI/scalar; physical marginal delegate for local/joint',
            'cut_limit': 'subject to original_cut feasibility',
            'uncertainty': 'no sampling; floating-point point estimates, not outward-rounded certificates',
            'known_limit': 'does not implement compressed wide-cut MI or adaptive rank selection'}
