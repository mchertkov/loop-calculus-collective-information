import time
import numpy as np
import boundary
import infer


def solve(H, V, h, task, policy=None):
    policy = {} if policy is None else dict(policy)
    H = np.asarray(H, dtype=float)
    V = np.asarray(V, dtype=float)
    h = np.asarray(h, dtype=float)
    if h.ndim != 2:
        raise ValueError('h must be a matrix')
    R, C = h.shape
    if R < 1 or C < 2 or H.shape != (R, C-1) or V.shape != (R-1, C):
        raise ValueError('incompatible grid shapes')
    if not all(np.isfinite(a).all() for a in (H, V, h)):
        raise ValueError('nonfinite parameters')
    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unsupported task')
    col = int(policy.get('cut_column', C // 2))
    if not 1 <= col < C:
        raise ValueError('cut_column must be the first column of the right half')
    has_row = 'row_cuts' in policy
    has_col = 'col_cuts' in policy
    if has_row != has_col:
        raise ValueError('row_cuts and col_cuts must be supplied together')
    geometry = ({'row_cuts': policy['row_cuts'], 'col_cuts': policy['col_cuts']}
                if has_row else None)

    def contraction(H0, h0, rank=None):
        if geometry is not None:
            obj = boundary.sparse_cut(H0, V, h0, geometry, col, rank=rank)
        else:
            if rank is not None:
                raise ValueError('rank controls require sparse geometry')
            if R > 16:
                raise ValueError('original physical cut exceeds 16 rows')
            obj = boundary.original_cut(H0, V, h0, col)
        result = obj.solve()
        if not isinstance(result, dict):
            raise ValueError('unexpected cut result')
        return result

    if task == 'probe':
        trace = []
        def run(label, H0, h0, rank=None):
            start = time.process_time()
            try:
                z = contraction(H0, h0, rank)
                trace.append({'step': label, 'rank': rank, 'status': 'ok',
                              'cpu_s': time.process_time()-start})
                return z
            except Exception as exc:
                trace.append({'step': label, 'rank': rank, 'status': 'failed',
                              'cpu_s': time.process_time()-start,
                              'error': str(exc)[:200]})
                return None

        seam = H[:, col-1].copy()
        selected = np.flatnonzero(seam != 0)
        selected = sorted(selected.tolist(), key=lambda k: (-abs(seam[k]), k))[:3]
        base = run('exact_target', H, h)
        if base is None:
            return {'status': 'exact control unavailable', 'cut_column': col,
                    'trace': trace,
                    'warning': 'No reference or rank comparison is asserted for an unsupported seam.'}

        # These are finite-difference derivatives of each approximation's log Z.
        # They need not be moments of any normalized approximate Gibbs law.
        step = float(policy.get('response_step', 1e-4))
        if not np.isfinite(step) or not 1e-6 <= step <= 0.01:
            raise ValueError('response_step must be in [1e-6, 0.01]')
        def response(rank, row):
            vals = []
            for which in ('left', 'right', 'bond'):
                fp = []
                for sign in (1.0, -1.0):
                    HH, hh = H.copy(), h.copy()
                    if which == 'left':
                        hh[row, col-1] += sign*step
                    elif which == 'right':
                        hh[row, col] += sign*step
                    else:
                        HH[row, col-1] += sign*step
                    res = run('response_%d_%s_%s' % (row, which, '+' if sign > 0 else '-'),
                              HH, hh, rank)
                    if res is None:
                        return None
                    fp.append(float(res['F']))
                vals.append((fp[0]-fp[1])/(2*step))
            a, b, c = vals
            p = np.array([[1+a+b+c, 1+a-b-c],
                          [1-a+b-c, 1-a-b+c]], dtype=float)/4
            mi = None
            if np.min(p) >= 0 and np.isfinite(p).all():
                pa, pb = p.sum(axis=1), p.sum(axis=0)
                denom = pa[:, None]*pb[None, :]
                good = (p > 0) & (denom > 0)
                mi = float(np.sum(p[good]*np.log(p[good]/denom[good])))
            return {'p': p, 'pair_I': mi, 'minimum_probability': float(np.min(p))}

        reference = {r: response(None, r) for r in selected}
        ranks = []
        if geometry is not None:
            for rank in (1, 2, 4, 8):
                z = run('rank_target', H, h, rank)
                if z is None:
                    ranks.append({'rank': rank, 'status': 'failed'})
                    continue
                entries = []
                for row in selected:
                    x = response(rank, row)
                    ref = reference[row]
                    if x is None or ref is None:
                        entries.append({'row': row, 'status': 'failed'})
                        continue
                    entries.append({'row': row, 'table_tv': float(0.5*np.abs(x['p']-ref['p']).sum()),
                                    'pair_I': x['pair_I'], 'reference_pair_I': ref['pair_I'],
                                    'minimum_probability': x['minimum_probability']})
                ranks.append({'rank': rank, 'I': float(z['I']),
                              'I_abs_error': abs(float(z['I'])-float(base['I'])),
                              'F_abs_error': abs(float(z['F'])-float(base['F'])),
                              'endpoint_responses': entries})

        curve = []
        for scale in (0.01, 0.02, 0.25, 0.5):
            HH = H.copy()
            HH[:, col-1] = scale*seam
            z = run('seam_scale_%g' % scale, HH, h)
            curve.append({'scale': scale, 'I': None if z is None else float(z['I'])})
        coeff = None
        if curve[0]['I'] is not None and curve[1]['I'] is not None:
            coeff = 2*curve[0]['I']/0.01**2 - curve[1]['I']/0.02**2
        ref_entries = []
        for row in selected:
            x = reference[row]
            if x is not None:
                ref_entries.append({'row': row, 'pair_I': x['pair_I'],
                                    'minimum_probability': x['minimum_probability']})
        return {'status': 'ok', 'cut_column': col, 'reference_I': float(base['I']),
                'reference_endpoint_responses': ref_entries, 'rank_comparisons': ranks,
                'weak_seam_curve': curve, 'quadratic_coefficient_extrapolated': coeff,
                'quadratic_prediction_at_target': coeff,
                'response_step': step, 'trace': trace,
                'warning': 'Rank and exact comparisons are probe-only. Response tables use finite differences of log Z; compressed responses need not be valid marginals. The quadratic extrapolation is empirical, not a certificate.'}

    cut_result = None
    if task in ('MI', 'scalar', 'joint'):
        try:
            cut_result = contraction(H, h)
        except Exception as exc:
            raise ValueError('exact cut unavailable: ' + str(exc)) from exc
    if task == 'MI':
        return {'I': float(cut_result['I']), 'trace': ['exact cut contraction'],
                'interval_kind': 'point estimate'}
    if task == 'scalar':
        return {'F': float(cut_result['F']), 'trace': ['exact cut contraction'],
                'interval_kind': 'point estimate'}
    try:
        out = infer.infer(dict(H=H, V=V, h=h,
                               geometry=policy.get('geometry', 'irregular'),
                               method=policy.get('method', 'physical'),
                               task='marginals', pairs=policy.get('pairs', [])))
    except Exception as exc:
        raise ValueError('physical marginals unavailable: ' + str(exc)) from exc
    if not isinstance(out, dict):
        raise ValueError('unexpected marginal result')
    out = dict(out)
    if task == 'joint':
        out['F'] = float(cut_result['F'])
        out['I'] = float(cut_result['I'])
        out['trace'] = ['exact cut contraction', 'physical marginal inference']
        out['interval_kind'] = 'point estimate'
    return out
