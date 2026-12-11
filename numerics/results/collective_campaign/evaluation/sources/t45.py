import time
import numpy as np
import parent_t30


def _inputs(H, V, h, policy):
    H = np.asarray(H, dtype=float)
    V = np.asarray(V, dtype=float)
    h = np.asarray(h, dtype=float)
    if h.ndim != 2:
        raise ValueError('h must be a matrix')
    R, C = h.shape
    if R < 1 or C < 2 or H.shape != (R, C-1) or V.shape != (R-1, C):
        raise ValueError('incompatible physical array shapes')
    if not all(np.isfinite(x).all() for x in (H, V, h)):
        raise ValueError('nonfinite coupling or field')
    p = {} if policy is None else dict(policy)
    col = int(p.get('cut_column', C//2))
    if not 1 <= col < C:
        raise ValueError('cut_column must be the first column on the right')
    return H, V, h, p, col


def _site_controls(model, k):
    states, p, T = model
    R = T.shape[0] + 1
    codes = 2*(states[:, k] < 0).astype(int) + (states[:, k+1] < 0).astype(int)
    weights = np.empty((R, 4))
    logratio = np.empty((R, 4))
    for i in range(R):
        q = np.bincount(codes, weights=p, minlength=4).reshape(2, 2)
        if not np.all(q > 0) or not np.isfinite(q).all():
            raise ValueError('invalid or underflowed strip marginal')
        z = np.log(q) - np.log(q.sum(axis=1))[:, None] - np.log(q.sum(axis=0))[None, :]
        weights[i] = q.ravel()
        logratio[i] = z.ravel()
        if i+1 < R:
            p = p @ T[i]
    return codes, logratio, float(np.sum(weights*logratio))


def _strip_mi(H, V, h, p, col):
    R, C = h.shape
    depth = int(p.get('strip_depth', 2))
    phase = int(p.get('strip_phase', 0))
    pair = bool(p.get('strip_pair', True))
    n = int(p.get('samples', 2048))
    batch = int(p.get('sample_batch', 128))
    seed = int(p.get('sampling_seed', 13001))
    if depth not in (1, 2) or phase not in (0, 1):
        raise ValueError('supported strip depths are 1 and 2; phase is 0 or 1')
    if n < 2 or n > 100000 or batch < 1 or batch > 2048:
        raise ValueError('invalid sampling budget')
    t0 = time.process_time()
    # T30 strip expects the zero-based index of the left cut column.
    model, k = parent_t30.strip(H, V, h, col-1, depth, phase, pair)
    states, initial, T = model
    codes, site_logratio, exact_site_sum = _site_controls(model, k)
    built = time.process_time()
    rng = np.random.default_rng(seed)
    residuals = []
    done = 0
    while done < n:
        m = min(batch, n-done)
        u = rng.random((m, R))
        observations = np.empty((m, R, 2))
        control = np.zeros(m)
        a = np.broadcast_to(initial, (m, len(initial)))
        for i in range(R):
            cumulative = np.cumsum(a, axis=1)
            cumulative[:, -1] = 1.0
            ix = np.sum(u[:, i, None] >= cumulative, axis=1)
            observations[:, i, :] = states[ix, k:k+2]
            control += site_logratio[i, codes[ix]]
            if i+1 < R:
                a = T[i, ix]
        scores, _ = parent_t30.score(model, k, observations)
        residual = scores-control
        if not np.isfinite(residual).all():
            raise ValueError('nonfinite strip log-likelihood ratio')
        residuals.append(residual)
        done += m
    residuals = np.concatenate(residuals)
    estimate = exact_site_sum + float(np.mean(residuals))
    se = float(np.std(residuals, ddof=1)/np.sqrt(n))
    end = time.process_time()
    return {
        'I': estimate,
        'sampling_se': se,
        'interval': [estimate-1.96*se, estimate+1.96*se],
        'interval_kind': 'approximate 95% sampling interval for the represented strip law only; not an interval for physical MI',
        'environmental_bias': 'Uncertified: exterior columns are replaced by the T30 one-column dimer/unary cap. Sampling uncertainty excludes this bias.',
        'trace': [
            {'step': 'positive physical strip and exterior cap', 'depth': depth, 'phase': phase, 'pair_cap': pair, 'left_cut_index': col-1, 'strip_columns': int(states.shape[1]), 'states_per_row': int(len(initial)), 'cpu_s': built-t0},
            {'step': 'iid conditional row sampling with exact single-row information control variate', 'samples': n, 'batch': batch, 'seed': seed, 'site_information_sum': exact_site_sum, 'residual_mean': float(np.mean(residuals)), 'sampling_se': se, 'cpu_s': end-built},
            {'step': 'interpretation', 'physical_cut': col, 'active_crossing_bonds': int(np.count_nonzero(H[:, col-1])), 'reference_used_in_route': False, 'environment_bias_certified': False}
        ]
    }


def _baseline(H, V, h, task, policy):
    try:
        import public_baselines
        p = dict(policy)
        p['method'] = 'MPS'
        p['rank'] = 8
        return public_baselines.solve(H, V, h, task, p)
    except Exception as exc:
        raise ValueError('public MPS8 baseline refused %s: %s' % (task, exc)) from exc


def solve(H, V, h, task, policy):
    H, V, h, p, col = _inputs(H, V, h, policy)
    if task == 'MI':
        return _strip_mi(H, V, h, p, col)
    if task in ('scalar', 'local'):
        return _baseline(H, V, h, task, p)
    if task == 'joint':
        mi = _strip_mi(H, V, h, p, col)
        loc = _baseline(H, V, h, 'local', p)
        scalar = _baseline(H, V, h, 'scalar', p)
        if 'F' not in scalar:
            raise ValueError('baseline scalar result lacks F')
        out = dict(loc)
        out['F'] = scalar['F']
        out.update(mi)
        out['trace'].append({'step': 'joint physical locals and scalar', 'method': 'public_baselines MPS rank 8', 'note': 'separate baseline calls; their approximation errors are not included in the MI sampling interval'})
        return out
    if task == 'probe':
        result = _strip_mi(H, V, h, p, col)
        return {'I': result['I'], 'sampling_se': result['sampling_se'], 'interval_kind': result['interval_kind'], 'trace': result['trace']}
    raise ValueError('unsupported task')
