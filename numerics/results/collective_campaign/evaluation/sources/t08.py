import time
import numpy as np
import parent_t04
import parent_t06


def _policy(policy):
    return {} if policy is None else dict(policy)


def _arrays(H, V, h):
    H, V, h = (np.asarray(x, dtype=float) for x in (H, V, h))
    if h.ndim != 2 or min(h.shape) < 1:
        raise ValueError('h must be a nonempty matrix')
    r, c = h.shape
    if H.shape != (r, c - 1) or V.shape != (r - 1, c):
        raise ValueError('incompatible coupling shapes')
    if not all(np.all(np.isfinite(x)) for x in (H, V, h)):
        raise ValueError('inputs must be finite')
    return H, V, h


def _cut_bound(H, h, policy):
    c = policy.get('cut_column', h.shape[1] // 2)
    if not isinstance(c, (int, np.integer)) or not 0 < int(c) < h.shape[1]:
        raise ValueError('cut_column must be an interior column')
    seam = H[:, int(c) - 1]
    return min(float(np.sum(np.abs(seam))), int(np.count_nonzero(seam)) * float(np.log(2.0)))


def _trace(out, entry):
    out = dict(out)
    old = out.get('trace', [])
    if isinstance(old, str):
        old = [old]
    elif not isinstance(old, (list, tuple)):
        old = [str(old)]
    out['trace'] = [entry] + list(old)
    return out


def _parent_policy(policy):
    p = dict(policy)
    for k in ('mode', 'mi_abs_tol', 'probe_task'):
        p.pop(k, None)
    return p


def _run(H, V, h, task, policy):
    mode = policy.get('mode', 'auto')
    if mode not in ('auto', 'exact', 'strip'):
        raise ValueError('mode must be auto, exact, or strip')
    if task not in ('MI', 'scalar', 'local', 'joint'):
        raise ValueError('unknown task')
    if task in ('MI', 'joint'):
        bound = _cut_bound(H, h, policy)
    else:
        bound = None
    tol = float(policy.get('mi_abs_tol', 0.0))
    if not np.isfinite(tol) or tol < 0:
        raise ValueError('mi_abs_tol must be finite and nonnegative')
    if mode == 'auto' and task == 'MI' and bound <= tol:
        return {'I': 0.0, 'interval': [0.0, bound],
                'interval_kind': 'analytic_bound_not_outward_rounded',
                'trace': ['coupling/bridge entropy bound accepted before contraction']}
    p = _parent_policy(policy)
    if mode == 'strip':
        out = parent_t04.solve(H, V, h, task, p)
        return _trace(out, 'explicit opt-in: positive-strip approximation; environment bias is not sampling SE')
    try:
        out = parent_t06.solve(H, V, h, task, p)
    except ValueError as exc:
        raise ValueError('exact adapter refused; strip requires explicit opt-in: ' + str(exc)) from exc
    out = _trace(out, 'exact-domain adapter selected; no reference-driven decision')
    if task in ('MI', 'joint') and 'I' in out and 'interval' not in out:
        out['interval'] = [float(out['I']), float(out['I'])]
        out['interval_kind'] = 'numerical_point_not_certified'
    return out


def _timed(fn):
    t = time.process_time()
    try:
        x = fn()
        return x, {'status': 'ok', 'cpu_s': time.process_time() - t}
    except Exception as exc:
        return None, {'status': 'failed', 'cpu_s': time.process_time() - t,
                      'error': type(exc).__name__ + ': ' + str(exc)[:240]}


def _tvmax(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim < 1 or a.size == 0:
        return None
    # Flatten only the spin-state axes, keeping the physical-site axes.
    state_dims = 1 if a.shape[-1] == 2 and (a.ndim == 3) else 2
    if a.ndim < state_dims:
        return None
    return float(np.max(0.5 * np.sum(np.abs(a - b), axis=tuple(range(a.ndim - state_dims, a.ndim)))))


def _compare(ref, approx):
    d = {}
    for key in ('I', 'F'):
        if key in ref and key in approx:
            d[key + '_signed_error'] = float(approx[key]) - float(ref[key])
    for key in ('singleton', 'horizontal', 'vertical'):
        if key in ref and key in approx:
            x = _tvmax(ref[key], approx[key])
            if x is not None:
                d[key + '_max_TV'] = x
    if 'longer' in ref and 'longer' in approx:
        def indexed(x):
            return {(tuple(v['i']), tuple(v['j'])): np.asarray(v['probabilities'], dtype=float) for v in x}
        try:
            a, b = indexed(ref['longer']), indexed(approx['longer'])
            common = a.keys() & b.keys()
            d['longer_common'] = len(common)
            if common:
                d['longer_max_TV'] = float(max(0.5 * np.abs(a[k] - b[k]).sum() for k in common))
            d['longer_missing'] = len(a.keys() - b.keys())
        except (KeyError, TypeError, ValueError):
            d['longer_comparison'] = 'incompatible output'
    for k in ('sampling_se', 'se', 'interval', 'interval_kind'):
        if k in approx:
            x = approx[k]
            if isinstance(x, (str, int, float, list, tuple)):
                d['strip_' + k] = x
    return d


def _probe(H, V, h, policy):
    task = policy.get('probe_task', 'joint')
    if task not in ('MI', 'joint', 'local', 'scalar'):
        raise ValueError('invalid probe_task')
    p_auto = dict(policy, mode='auto')
    p_strip = dict(policy, mode='strip')
    # The adaptive decision is completed before inspecting the comparison.
    auto, ameta = _timed(lambda: _run(H, V, h, task, p_auto))
    strip, smeta = _timed(lambda: _run(H, V, h, task, p_strip))
    result = {'adaptive': ameta, 'static_strip': smeta,
              'trace': ['probe: frozen adaptive and strip policies',
                        'reference comparison only after adaptive decision',
                        'CPU times include each complete requested output']}
    if auto is not None:
        result['adaptive']['trace'] = auto.get('trace', [])
    if strip is not None:
        result['static_strip']['trace'] = strip.get('trace', [])
    # For joint/local/scalar the auto path is the exact adapter. For a
    # tolerance-only MI result obtain a separate reference only in this probe.
    ref = auto
    if task == 'MI' and auto is not None and auto.get('interval_kind') == 'analytic_bound_not_outward_rounded':
        ref, rmeta = _timed(lambda: _run(H, V, h, 'MI', dict(policy, mode='exact')))
        result['reference'] = rmeta
    if ref is not None and strip is not None:
        result['strip_vs_exact'] = _compare(ref, strip)
    return result


def solve(H, V, h, task, policy):
    H, V, h = _arrays(H, V, h)
    policy = _policy(policy)
    if task == 'probe':
        return _probe(H, V, h, policy)
    return _run(H, V, h, task, policy)
