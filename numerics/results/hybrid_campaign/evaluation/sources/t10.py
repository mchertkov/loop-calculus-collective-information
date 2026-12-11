import time
import numpy as np
import functional
import parent_t02


def _cuts(n, x, b):
    if x is None:
        return list(range(0, n, b)) + [n]
    a = [int(i) for i in x]
    if not a or a[0] != 0:
        a = [0] + a
    if a[-1] != n:
        a.append(n)
    if a[0] != 0 or a[-1] != n or any(a[i] >= a[i+1] for i in range(len(a)-1)):
        raise ValueError('cuts must be strictly increasing within the array')
    return a


def _run(H, V, h, task, policy):
    R, C = h.shape
    b = int(policy.get('b', 4))
    if b < 1:
        raise ValueError('b must be positive')
    rc = _cuts(R, policy.get('row_cuts'), b)
    cc = _cuts(C, policy.get('col_cuts'), b)
    p = dict(policy)
    p['row_cuts'], p['col_cuts'] = rc, cc
    base = parent_t02.solve(H, V, h, task, p)
    out = {'F': float(base['F'])}
    if task in ('Fm', 'full'):
        out['m'] = np.array(base['m'], dtype=np.float64, copy=True)
    if task == 'full':
        out['qH'] = np.array(base['qH'], dtype=np.float64, copy=True)
        out['qV'] = np.array(base['qV'], dtype=np.float64, copy=True)
    if not policy.get('correction', True):
        return out
    for i in range(len(rc)-2):
        r0, r1, r2 = rc[i:i+3]
        for j in range(len(cc)-2):
            c0, c1, c2 = cc[j:j+3]
            hp = h[r0:r2, c0:c2]
            Hp = H[r0:r2, c0:c2-1]
            Vp = V[r0:r2-1, c0:c2]
            if min(hp.shape) > int(policy.get('max_patch_width', 8)):
                raise ValueError('exact patch exceeds max_patch_width')
            lp = dict(p)
            lp['row_cuts'] = [0, r1-r0, r2-r0]
            lp['col_cuts'] = [0, c1-c0, c2-c0]
            bp = parent_t02.solve(Hp, Vp, hp, task, lp)
            # Orient transfer to the smaller width and undo the transpose.
            if hp.shape[1] <= hp.shape[0]:
                F, m, qH, qV = functional.transfer(Hp, Vp, hp)
            else:
                F, mt, qHt, qVt = functional.transfer(Vp.T, Hp.T, hp.T)
                m, qH, qV = mt.T, qVt.T, qHt.T
            out['F'] += float(F) - float(bp['F'])
            if task in ('Fm', 'full'):
                out['m'][r0:r2, c0:c2] += m - bp['m']
            if task == 'full':
                out['qH'][r0:r2, c0:c2-1] += qH - bp['qH']
                out['qV'][r0:r2-1, c0:c2] += qV - bp['qV']
    return out


def _smoke():
    h = np.array([[0.12, -0.21], [0.08, 0.17]])
    H = np.array([[0.0], [0.23]])
    V = np.array([[0.19, -0.11]])
    p = {'row_cuts': [0, 1, 2], 'col_cuts': [0, 1, 2]}
    F, m, qH, qV = functional.transfer(H, V, h)
    a = solve(H, V, h, 'F', p)
    b = solve(H, V, h, 'Fm', p)
    c = solve(H, V, h, 'full', p)
    errors = [abs(a['F']-F), abs(b['F']-F), abs(c['F']-F),
              np.max(abs(b['m']-m)), np.max(abs(c['m']-m)),
              np.max(abs(c['qH']-qH)), np.max(abs(c['qV']-qV))]
    try:
        solve(H, V, h, 'Cv', {'v': np.ones_like(h)})
    except NotImplementedError:
        pass
    else:
        raise AssertionError('Cv must be explicit')
    return float(max(errors))


def solve(H, V, h, task, policy):
    H = np.asarray(H, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    p = {} if policy is None else dict(policy)
    if h.ndim != 2 or min(h.shape) < 1:
        raise ValueError('h must be a nonempty matrix')
    R, C = h.shape
    if H.shape != (R, C-1) or V.shape != (R-1, C):
        raise ValueError('incompatible shapes')
    if not all(np.isfinite(x).all() for x in (H, V, h)):
        raise ValueError('nonfinite input')
    if task == 'Cv':
        if 'v' not in p:
            raise ValueError('Cv requires policy[v]')
        raise NotImplementedError('Cv for the corrected functional is not implemented')
    if task in ('F', 'Fm', 'full'):
        return _run(H, V, h, task, p)
    if task != 'probe':
        raise ValueError('unknown task')
    result = {'smoke_max_error': _smoke()}
    t = time.perf_counter()
    corrected = _run(H, V, h, 'full', p)
    result['corrected_s'] = float(time.perf_counter()-t)
    pb = dict(p); pb['correction'] = False
    t = time.perf_counter()
    base = _run(H, V, h, 'full', pb)
    result['bp_s'] = float(time.perf_counter()-t)
    result['F'] = corrected['F']
    result['delta_F'] = corrected['F']-base['F']
    if min(R, C) <= int(p.get('probe_reference_width', 8)):
        t = time.perf_counter()
        if C <= R:
            F, m, qH, qV = functional.transfer(H, V, h)
        else:
            F, mt, qHt, qVt = functional.transfer(V.T, H.T, h.T)
            m, qH, qV = mt.T, qVt.T, qHt.T
        result['reference_s'] = float(time.perf_counter()-t)
        result['corrected_F_abs'] = float(abs(corrected['F']-F))
        result['bp_F_abs'] = float(abs(base['F']-F))
        for key, ref in (('m', m), ('qH', qH), ('qV', qV)):
            if ref.size:
                result['corrected_'+key+'_mae'] = float(np.mean(abs(corrected[key]-ref)))
                result['bp_'+key+'_mae'] = float(np.mean(abs(base[key]-ref)))
    return result
