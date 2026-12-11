import time
import numpy as np
import boundary
import parent_t08 as parent


def _vector_diagnostics(value):
    """Diagnose the returned vector itself; do not assume its physical meaning."""
    try:
        x = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return {'available': False, 'reason': 'not a numeric array'}
    if x.ndim != 1 or x.size < 2 or (x.size & (x.size - 1)):
        return {'available': False, 'shape': list(x.shape), 'reason': 'not a nontrivial binary vector'}
    w = int(x.size.bit_length() - 1)
    if w > 16 or not np.all(np.isfinite(x)) or np.any(x < 0) or x.sum() <= 0:
        return {'available': False, 'shape': list(x.shape), 'reason': 'unsupported or nonpositive vector'}
    p = x / x.sum()
    tensor = p.reshape((2,) * w)
    result = {'available': True, 'bits': w, 'vector_bytes': int(x.nbytes), 'partitions': {}}
    for name, group in [('contiguous', list(range(w // 2))), ('alternating', list(range(0, w, 2)))]:
        rest = [i for i in range(w) if i not in group]
        if not group or not rest:
            continue
        table = np.transpose(tensor, group + rest).reshape(1 << len(group), 1 << len(rest))
        pa, pb = table.sum(axis=1), table.sum(axis=0)
        denominator = pa[:, None] * pb[None, :]
        mask = table > 0
        group_mi = float(np.sum(table[mask] * np.log(table[mask] / denominator[mask])))
        singular = np.linalg.svd(table, compute_uv=False)
        squared = singular * singular
        squared /= squared.sum()
        positive = squared[squared > 0]
        entropy = float(-np.sum(positive * np.log(positive)))
        tails = {str(k): float(np.sqrt(np.sum(squared[k:]))) for k in (1, 2, 4, 8)}
        result['partitions'][name] = {
            'group_information_nats': group_mi,
            'linear_vector_schmidt_effective_rank': float(np.exp(entropy)),
            'linear_vector_relative_l2_best_matrix_rank_tails': tails
        }
    return result


def _probe(H, V, h, policy):
    H, V, h = (np.asarray(a, dtype=float) for a in (H, V, h))
    if h.ndim != 2 or not h.size:
        raise ValueError('h must be a nonempty matrix')
    rows, cols = h.shape
    if H.shape != (rows, cols - 1) or V.shape != (rows - 1, cols):
        raise ValueError('incompatible shapes')
    if not all(np.all(np.isfinite(a)) for a in (H, V, h)):
        raise ValueError('nonfinite input')
    row_cuts, col_cuts = policy.get('row_cuts'), policy.get('col_cuts')
    sparse = row_cuts is not None and col_cuts is not None
    if sparse:
        geometry = {'row_cuts': row_cuts, 'col_cuts': col_cuts}
        default_cut = int(col_cuts[len(col_cuts) // 2])
    else:
        geometry = None
        default_cut = cols // 2
    col = int(policy.get('cut_column', default_cut))
    if not 0 < col < cols:
        raise ValueError('cut must be interior')
    if not sparse and rows > 16:
        raise ValueError('wide sparse probes require supplied row_cuts and col_cuts')

    def exact_cut():
        if sparse:
            return boundary.sparse_cut(H, V, h, geometry, col, rank=None)
        return boundary.original_cut(H, V, h, col)

    start = time.perf_counter()
    exact = exact_cut().solve()
    exact_seconds = time.perf_counter() - start
    ref_i, ref_f = float(exact['I']), float(exact['F'])
    report = {
        'mode': 'diagnostic_exact_reference_probe_only',
        'cut_column': col,
        'exact': {'I': ref_i, 'F': ref_f, 'seconds': exact_seconds},
        'trace': [{'method': 'exact_sparse_cut' if sparse else 'exact_original_cut', 'seconds': exact_seconds}],
        'rank_comparisons': [],
        'note': 'm and n diagnostics describe returned vectors, not necessarily normalized half weights or physical endpoint marginals. Rank errors use the exact reference only inside this probe.'
    }
    start = time.perf_counter()
    report['returned_vector_diagnostics'] = {key: _vector_diagnostics(exact.get(key)) for key in ('m', 'n')}
    report['diagnostic_seconds'] = time.perf_counter() - start
    if sparse:
        for rank in (1, 2, 4, 8):
            start = time.perf_counter()
            try:
                result = boundary.sparse_cut(H, V, h, geometry, col, rank=rank).solve()
                seconds = time.perf_counter() - start
                value_i, value_f = float(result['I']), float(result['F'])
                if not np.isfinite(value_i) or not np.isfinite(value_f):
                    raise ValueError('nonfinite rank output')
                entry = {'rank': rank, 'I': value_i, 'F': value_f, 'I_error': value_i - ref_i, 'F_error': value_f - ref_f, 'seconds': seconds}
                report['rank_comparisons'].append(entry)
                report['trace'].append({'method': 'sparse_cut', 'rank': rank, 'seconds': seconds, 'status': 'ok'})
            except (ValueError, FloatingPointError, ArithmeticError, np.linalg.LinAlgError) as exc:
                seconds = time.perf_counter() - start
                report['rank_comparisons'].append({'rank': rank, 'error': str(exc), 'seconds': seconds})
                report['trace'].append({'method': 'sparse_cut', 'rank': rank, 'seconds': seconds, 'status': 'failed'})
    report['total_seconds'] = float(exact_seconds + report['diagnostic_seconds'] + sum(e['seconds'] for e in report['rank_comparisons']))
    return report


def solve(H, V, h, task, policy=None):
    policy = {} if policy is None else dict(policy)
    if task == 'probe':
        return _probe(H, V, h, policy)
    return parent.solve(H, V, h, task, policy)
