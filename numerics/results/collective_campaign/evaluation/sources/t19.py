import time
import numpy as np
import boundary
import parent_t12 as parent


def _entropy(p):
    p = np.asarray(p, dtype=float).reshape(-1)
    q = p[p > 0]
    return float(-np.dot(q, np.log(q)))


def _half_diagnostics(vector):
    a = np.asarray(vector, dtype=float)
    if a.ndim != 1 or a.size < 2 or (a.size & (a.size - 1)):
        raise ValueError('half-boundary weight must be a binary-indexed vector')
    w = int(a.size.bit_length() - 1)
    if w > 16 or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError('half-boundary vector is too wide or not nonnegative finite')
    scale = float(np.max(a))
    if scale <= 0:
        raise ValueError('zero half-boundary vector')
    p = a / scale
    p = p / p.sum()
    entropy = _entropy(p)
    one_entropies = []
    for bit in range(w):
        # The low-order bit labels the first open channel.
        q = p.reshape(-1, 2, 2 ** bit).sum(axis=(0, 2))
        one_entropies.append(_entropy(q))
    splits = []
    for k in sorted(set([max(1, w // 4), max(1, w // 2), max(1, 3 * w // 4)])):
        if k >= w:
            continue
        mat = p.reshape(2 ** (w - k), 2 ** k)
        group_mi = _entropy(mat.sum(axis=0)) + _entropy(mat.sum(axis=1)) - entropy
        s = np.linalg.svd(mat, compute_uv=False)
        power = s * s
        power /= power.sum()
        splits.append({'low_bits': k, 'group_MI_nats': float(group_mi),
                       'schmidt_power_first_8': power[:8].tolist(),
                       'relative_frobenius_rank1_tail': float(np.sqrt(power[1:].sum())),
                       'relative_frobenius_rank2_tail': float(np.sqrt(power[2:].sum())),
                       'relative_frobenius_rank4_tail': float(np.sqrt(power[4:].sum()))})
    return {'bits': w, 'vector_bytes': int(a.nbytes), 'entropy_nats': entropy,
            'total_correlation_nats': float(sum(one_entropies) - entropy),
            'splits': splits}


def _probe(H, V, h, policy):
    H, V, h = (np.asarray(x, dtype=float) for x in (H, V, h))
    if h.ndim != 2 or min(h.shape) < 1:
        raise ValueError('h must be a nonempty matrix')
    r, c = h.shape
    if H.shape != (r, c - 1) or V.shape != (r - 1, c):
        raise ValueError('incompatible coupling shapes')
    if not all(np.isfinite(x).all() for x in (H, V, h)):
        raise ValueError('nonfinite input')
    p = dict(policy or {})
    col = int(p.get('cut_column', c // 2))
    if not 0 < col < c:
        raise ValueError('invalid cut_column')
    has_rows, has_cols = 'row_cuts' in p, 'col_cuts' in p
    if has_rows != has_cols:
        raise ValueError('both row_cuts and col_cuts are required')
    geometry = None if not has_rows else {'row_cuts': p['row_cuts'], 'col_cuts': p['col_cuts']}
    if geometry is None and r > 16:
        raise ValueError('original physical cut exceeds the 16-row control domain')
    # Bound the public probe before constructing an exponential open boundary.
    if geometry is not None and r > 64:
        raise ValueError('probe is limited to the exact 16-port control fixtures')
    trace = []
    def attempt(label, fn):
        t = time.process_time()
        try:
            value = fn()
            trace.append({'step': label, 'status': 'ok', 'cpu_seconds': float(time.process_time() - t)})
            return value
        except Exception as exc:
            trace.append({'step': label, 'status': 'failed', 'cpu_seconds': float(time.process_time() - t),
                          'error': str(exc)[:300]})
            return None
    def make_cut(rank):
        if geometry is not None:
            return boundary.sparse_cut(H, V, h, geometry, col, rank=rank)
        if rank is not None:
            raise ValueError('rank comparison requires sparse geometry')
        return boundary.original_cut(H, V, h, col)
    def exact_run():
        cut = make_cut(None)
        return cut, cut.solve()
    exact = attempt('exact_cut_construction_and_solve', exact_run)
    if exact is None:
        raise ValueError('exact probe cut failed: ' + trace[-1].get('error', 'unknown'))
    cut, answer = exact
    ref_I = float(answer['I'])
    if not np.isfinite(ref_I):
        raise ValueError('nonfinite exact cut MI')
    out = {'control': {'I': ref_I, 'F': float(answer['F'])},
           'representation': 'U and V are nonnegative open-half boundary weights; their normalized vectors are diagnosed before joining the seam. Schmidt powers are for the probability-weight tensor, not wavefunctions or physical MI.',
           'exponential_materialization': True,
           'ranks': [], 'trace': trace}
    for side in ('U', 'V'):
        result = attempt('diagnose_half_' + side, lambda side=side: _half_diagnostics(getattr(cut, side)))
        out['half_' + side] = result
    if geometry is not None:
        for rank in (1, 2, 4, 8):
            def rank_run(rank=rank):
                return make_cut(rank).solve()
            ans = attempt('sparse_rank_%d_construction_and_solve' % rank, rank_run)
            item = {'rank': rank, 'status': 'failed' if ans is None else 'ok'}
            if ans is not None:
                val = float(ans['I'])
                if np.isfinite(val):
                    item.update({'I': val, 'signed_error_vs_exact': val - ref_I,
                                 'absolute_error_vs_exact': abs(val - ref_I)})
                else:
                    item.update({'status': 'failed', 'error': 'nonfinite MI'})
            out['ranks'].append(item)
    out['interval_kind'] = 'none: empirical rank comparisons against an exact control'
    return out


def solve(H, V, h, task, policy):
    if task == 'probe':
        return _probe(H, V, h, policy)
    if task not in ('MI', 'scalar', 'local', 'joint'):
        raise ValueError('unsupported task')
    return parent.solve(H, V, h, task, policy)
