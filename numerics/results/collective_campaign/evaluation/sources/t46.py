import time
import numpy as np
import parent_t34
import parent_t39
import parent_t45


def _validate(H, V, h, policy):
    H = np.asarray(H, dtype=float)
    V = np.asarray(V, dtype=float)
    h = np.asarray(h, dtype=float)
    if h.ndim != 2:
        raise ValueError('h must be two-dimensional')
    R, C = h.shape
    if R < 1 or C < 2 or H.shape != (R, C - 1) or V.shape != (R - 1, C):
        raise ValueError('incompatible grid shapes')
    if not all(np.isfinite(a).all() for a in (H, V, h)):
        raise ValueError('non-finite input')
    col = int(policy.get('cut_column', C // 2))
    if col <= 0 or col >= C:
        raise ValueError('cut_column must be interior')
    return H, V, h, col


def _strong_dense(H, V, h, policy):
    R, C = h.shape
    if R != C or not 8 <= R <= 16:
        return False
    if 'row_cuts' in policy or 'col_cuts' in policy:
        return False
    bonds = np.concatenate((H.ravel(), V.ravel()))
    return (np.mean(np.abs(bonds) > 1e-10) > 0.98
            and np.median(np.abs(bonds)) >= 1.2
            and 0.05 <= np.mean(bonds < 0) <= 0.65)


def _extract_I(result):
    if hasattr(result, 'solve'):
        result = result.solve()
    if isinstance(result, dict):
        if 'I' not in result:
            raise ValueError('method did not return I')
        result = result['I']
    elif isinstance(result, (tuple, list)):
        dictionaries = [x for x in result if isinstance(x, dict) and 'I' in x]
        if dictionaries:
            result = dictionaries[0]['I']
        else:
            raise ValueError('ambiguous strip result; refusing to guess its MI')
    value = np.asarray(result)
    if value.ndim != 0 or not np.isfinite(value):
        raise ValueError('invalid MI result')
    return float(value)


def _strip_I(H, V, h, col, mode):
    return _extract_I(parent_t34._strip(H, V, h, col, 1, mode, 0))


def _append_trace(result, record):
    result = dict(result)
    previous = result.get('trace', [])
    if not isinstance(previous, list):
        previous = [previous]
    result['trace'] = previous + [record]
    return result


def _comparisons(H, V, h, col, policy, pair_value=None):
    # These calculations are optional measurements, never selection criteria.
    comparisons = {}
    def run(name, fn):
        start = time.process_time()
        try:
            value = _extract_I(fn())
            comparisons[name] = {'I': value, 'kernel_cpu_s': time.process_time() - start}
        except Exception as exc:
            comparisons[name] = {'error': str(exc), 'kernel_cpu_s': time.process_time() - start}
    if pair_value is None:
        run('pair_depth1', lambda: parent_t34._strip(H, V, h, col, 1, 'pair', 0))
    else:
        comparisons['pair_depth1'] = {'I': float(pair_value), 'note': 'already computed by main route'}
    run('unary_depth1', lambda: parent_t34._strip(H, V, h, col, 1, 'unary', 0))
    for rank in (2, 8):
        def mps(rank=rank):
            import public_baselines
            p = dict(policy)
            p.update({'cut_column': col, 'method': 'MPS', 'rank': rank})
            return public_baselines.solve(H, V, h, 'MI', p)
        run('mps_rank%d' % rank, mps)
    return comparisons


def solve(H, V, h, task, policy):
    policy = {} if policy is None else dict(policy)
    H, V, h, col = _validate(H, V, h, policy)
    if task not in ('MI', 'scalar', 'local', 'joint', 'probe'):
        raise ValueError('unsupported task')
    if task == 'probe':
        if h.shape[0] > 16:
            raise ValueError('matched strip comparison requires at most 16 original rows')
        return {'comparison': _comparisons(H, V, h, col, policy),
                'trace': [{'method': 'matched original-input cap and MPS comparison',
                           'reference_used_for_selection': False}]}

    eligible = _strong_dense(H, V, h, policy)
    if eligible and task in ('MI', 'joint'):
        start = time.process_time()
        value = _strip_I(H, V, h, col, 'pair')
        elapsed = time.process_time() - start
        record = {'method': 'positive paired exterior cap', 'depth': 1,
                  'phase': 0, 'kernel_cpu_s': elapsed,
                  'physical_error': 'uncontrolled environmental bias',
                  'selection': 'dense frustrated strong square grid, 8 to 16 rows'}
        if policy.get('compare', False):
            record['comparison'] = _comparisons(H, V, h, col, policy, value)
        if task == 'MI':
            return {'I': value, 'trace': [record]}
        # The inherited joint route supplies original-model F and physical tables;
        # only I is replaced by the capped-strip approximation.
        output = parent_t39.solve(H, V, h, 'joint', policy)
        output = dict(output)
        output['I'] = value
        output.pop('interval', None)
        output.pop('interval_kind', None)
        return _append_trace(output, record)

    try:
        output = parent_t39.solve(H, V, h, task, policy)
        return _append_trace(output, {'method': 'parent_t39 exact-feasible fallback',
                                      'note': 'physical local tables use inherited MPS8 route'})
    except ValueError:
        if task != 'MI' or h.shape[0] <= 16:
            raise
        # This is an empirical positive-strip estimate, not exact wide-cut MI.
        output = parent_t45.solve(H, V, h, 'MI', policy)
        output = dict(output)
        if 'interval' in output:
            output['interval_kind'] = 'sampling uncertainty for capped strip only; excludes physical environmental bias'
        return _append_trace(output, {'method': 'parent_t45 wide positive-strip fallback',
                                      'physical_error': 'uncontrolled environmental bias'})
