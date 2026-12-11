import numpy as np


def solve(H, V, h, task, policy):
    H = np.asarray(H, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    policy = {} if policy is None else policy
    if h.ndim != 2:
        raise ValueError('h must be rectangular')
    R, C = h.shape
    if not R or not C or H.shape != (R, C-1) or V.shape != (R-1, C):
        raise ValueError('incompatible shapes')
    if not all(np.isfinite(x).all() for x in (H, V, h)):
        raise ValueError('nonfinite input')
    if task == 'Cv':
        if 'v' not in policy:
            raise ValueError('Cv requires policy[v]')
        raise NotImplementedError('Cv is not implemented')
    if task == 'probe':
        p = dict(policy)
        out = solve(H, V, h, 'full', p)
        result = {'F': float(out['F'])}
        eps = float(p.get('probe_eps', 1e-5))
        hp, hm = h.copy(), h.copy()
        hp[0, 0] += eps
        hm[0, 0] -= eps
        fd = (solve(H, V, hp, 'F', p)['F'] - solve(H, V, hm, 'F', p)['F']) / (2*eps)
        result['field_fd_abs'] = float(abs(fd-out['m'][0, 0]))
        if C > 1:
            a, b = H.copy(), H.copy()
            a[0, 0] += eps
            b[0, 0] -= eps
            fd = (solve(a, V, h, 'F', p)['F'] - solve(b, V, h, 'F', p)['F']) / (2*eps)
            result['bond_fd_abs'] = float(abs(fd-out['qH'][0, 0]))
        if max(R, C) <= 8:
            from functional import transfer
            F0, m0, qH0, qV0 = transfer(H, V, h)
            result['exact_F_abs'] = float(abs(out['F']-F0))
            result['exact_m_max'] = float(np.max(np.abs(out['m']-m0)))
            errs = [np.max(np.abs(x-y)) for x, y in ((out['qH'], qH0), (out['qV'], qV0)) if x.size]
            result['exact_q_max'] = float(max(errs, default=0.0))
        return result
    if task not in ('F', 'Fm', 'full'):
        raise ValueError('unsupported task')

    block = int(policy.get('block', 2))
    if block < 1:
        raise ValueError('block must be positive')
    def cuts(n, key):
        raw = policy.get(key)
        if raw is None:
            return list(range(0, n, block)) + [n]
        vals = [int(x) for x in raw]
        if any(x < 0 or x > n for x in vals) or len(set(vals)) != len(vals):
            raise ValueError('invalid cuts')
        return sorted(set([0, n] + vals))
    rc, cc = cuts(R, 'row_cuts'), cuts(C, 'col_cuts')
    owner = np.empty((R, C), dtype=int)
    loc = np.empty((R, C), dtype=int)
    blocks = []
    for r0, r1 in zip(rc[:-1], rc[1:]):
        for c0, c1 in zip(cc[:-1], cc[1:]):
            coords = [(i, j) for i in range(r0, r1) for j in range(c0, c1)]
            n = len(coords)
            if n > int(policy.get('max_block_sites', 16)) or n > 20:
                raise ValueError('block enumeration cap exceeded')
            z = np.arange(1 << n, dtype=np.uint64)[:, None]
            s = (2*((z >> np.arange(n, dtype=np.uint64)) & 1).astype(np.float64)-1)
            a = len(blocks)
            for k, (i, j) in enumerate(coords):
                owner[i, j], loc[i, j] = a, k
            blocks.append({'coords': coords, 's': s, 'incident': []})
    grouped = {}
    internal = [[] for _ in blocks]
    for typ, arr in (('H', H), ('V', V)):
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                x = (i, j)
                y = (i, j+1) if typ == 'H' else (i+1, j)
                a, b = int(owner[x]), int(owner[y])
                item = (int(loc[x]), int(loc[y]), float(arr[i, j]), typ, i, j)
                if a == b:
                    internal[a].append(item)
                else:
                    if a > b:
                        a, b = b, a
                        item = (item[1], item[0], *item[2:])
                    grouped.setdefault((a, b), []).append(item)
    for a, B in enumerate(blocks):
        s = B['s']
        E = s @ np.array([h[x] for x in B['coords']])
        for ia, ib, J, _, _, _ in internal[a]:
            E += J*s[:, ia]*s[:, ib]
        B['shift'] = float(np.max(E))
        B['weight'] = np.exp(E-B['shift'])
    edges = []
    for (a, b), items in grouped.items():
        k = len(items)
        if k > int(policy.get('max_seam', 8)) or k > 10:
            raise ValueError('seam enumeration cap exceeded')
        states = 2*((np.arange(1 << k)[:, None] >> np.arange(k)) & 1)-1
        J = np.array([it[2] for it in items])
        E = (states*J) @ states.T
        shift = float(np.max(E))
        K = np.exp(E-shift)
        codes = []
        for node, side in ((a, 0), (b, 1)):
            spins = blocks[node]['s'][:, [it[side] for it in items]]
            codes.append(((spins+1)/2).astype(np.int64) @ (1 << np.arange(k)))
        e = len(edges)
        edges.append({'a': a, 'b': b, 'items': items, 'K': K, 'shift': shift, 'codes': codes, 'states': states})
        blocks[a]['incident'].append((e, 0))
        blocks[b]['incident'].append((e, 1))
    # msg[e][side] is sent by that side and indexed by the other side's seam.
    msg = [[np.full(len(e['K']), 1.0/len(e['K'])) for _ in range(2)] for e in edges]
    def cavity(eid, side):
        e = edges[eid]
        node = e['a'] if side == 0 else e['b']
        B = blocks[node]
        w = B['weight'].copy()
        for f, fs in B['incident']:
            if f != eid:
                w *= msg[f][1-fs][edges[f]['codes'][fs]]
        return np.bincount(e['codes'][side], weights=w, minlength=len(e['K']))
    damping = float(policy.get('damping', 0.5))
    tol = float(policy.get('tol', 1e-11))
    if not 0 < damping <= 1 or tol <= 0:
        raise ValueError('invalid BP controls')
    converged = not edges
    for _ in range(int(policy.get('max_iter', 1000)) if edges else 0):
        new = []
        residual = 0.0
        for ei, e in enumerate(edges):
            ca, cb = cavity(ei, 0), cavity(ei, 1)
            v = [ca @ e['K'], e['K'] @ cb]
            pair = []
            for side in range(2):
                total = float(np.sum(v[side]))
                if not total > 0 or not np.isfinite(total):
                    raise ArithmeticError('BP message underflow')
                x = (1-damping)*msg[ei][side] + damping*v[side]/total
                residual = max(residual, float(np.max(np.abs(x-msg[ei][side]))))
                pair.append(x)
            new.append(pair)
        msg = new
        if residual < tol:
            converged = True
            break
    if not converged:
        raise RuntimeError('block BP did not converge')
    F = 0.0
    m = np.empty_like(h)
    qH, qV = np.empty_like(H), np.empty_like(V)
    for a, B in enumerate(blocks):
        w = B['weight'].copy()
        for ei, side in B['incident']:
            w *= msg[ei][1-side][edges[ei]['codes'][side]]
        z = float(w.sum())
        if not z > 0:
            raise ArithmeticError('zero block belief')
        F += B['shift'] + np.log(z)
        prob = w/z
        for k, x in enumerate(B['coords']):
            m[x] = prob @ B['s'][:, k]
        for ia, ib, _, typ, i, j in internal[a]:
            (qH if typ == 'H' else qV)[i, j] = prob @ (B['s'][:, ia]*B['s'][:, ib])
    for ei, e in enumerate(edges):
        ca, cb = cavity(ei, 0), cavity(ei, 1)
        joint = ca[:, None]*e['K']*cb[None, :]
        z = float(joint.sum())
        ta, tb = float((ca @ e['K']).sum()), float((e['K'] @ cb).sum())
        if min(z, ta, tb) <= 0:
            raise ArithmeticError('zero seam belief')
        F -= np.log(z)-np.log(ta)-np.log(tb)-e['shift']
        joint /= z
        for k, (_, _, _, typ, i, j) in enumerate(e['items']):
            s = e['states'][:, k]
            (qH if typ == 'H' else qV)[i, j] = s @ joint @ s
    out = {'F': float(F)}
    if task in ('Fm', 'full'):
        out['m'] = m
    if task == 'full':
        out.update(qH=qH, qV=qV)
    return out


if __name__ == '__main__':
    from functional import transfer
    H = np.array([[0.0], [0.2]])
    V = np.array([[0.1, -0.3]])
    h = np.array([[0.1, -0.2], [0.05, 0.0]])
    p = {'block': 2}
    ref = transfer(H, V, h)
    a = solve(H, V, h, 'full', p)
    assert abs(a['F']-ref[0]) < 1e-10
    assert all(np.allclose(a[k], x, atol=1e-10) for k, x in zip(('m', 'qH', 'qV'), ref[1:]))
    assert abs(solve(H, V, h, 'F', p)['F']-a['F']) < 1e-10
    assert np.allclose(solve(H, V, h, 'Fm', p)['m'], a['m'])
    assert solve(H, V, h, 'probe', p)['field_fd_abs'] < 1e-7
    try:
        solve(H, V, h, 'Cv', {'v': np.ones_like(h)})
        raise AssertionError('Cv should be unsupported')
    except NotImplementedError:
        pass
