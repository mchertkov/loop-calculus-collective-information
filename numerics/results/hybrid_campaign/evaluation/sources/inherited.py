import numpy as np

def solve(L, J, h, variant='full'):
    if not isinstance(L, (int, np.integer)) or L < 1:
        raise ValueError('invalid L')
    if variant not in ('full', 'drop_a', 'drop_b'):
        raise ValueError('unknown variant')
    J = np.asarray(J, dtype=float)
    h = np.asarray(h, dtype=float)
    ne = L * (L - 1)
    if J.shape != (2 * ne,) or h.shape != (L * L,):
        raise ValueError('invalid dimensions')
    if not np.isfinite(J).all() or not np.isfinite(h).all():
        raise ValueError('nonfinite input')

    # Exact strip distributions by positive, normalized transfer. The
    # exponential floor is a numerical safeguard, not an exact identity.
    def ex(x):
        return np.exp(np.maximum(x, -350.0))

    strips = []
    base = 0.0
    for r in range(0, L, 2):
        height = min(2, L-r)
        ns = 1 << height
        states = np.arange(ns)
        s = np.array([2*((states >> k) & 1)-1 for k in range(height)], dtype=float).T
        f, mats, norms = [], [], []
        for c in range(L):
            e = np.zeros(ns)
            for k in range(height):
                e += h[(r+k)*L+c] * s[:, k]
            if height == 2:
                e += J[ne+r*L+c] * s[:, 0] * s[:, 1]
            shift = float(np.max(e))
            w = ex(e-shift)
            base += shift
            if c == 0:
                v = w
            else:
                t = np.zeros((ns, ns))
                for k in range(height):
                    t += J[(r+k)*(L-1)+c-1] * np.outer(s[:, k], s[:, k])
                ts = float(np.max(t))
                mtx = ex(t-ts) * w[None, :]
                base += ts
                mats.append(mtx)
                v = f[-1] @ mtx
            z = float(v.sum())
            if not z > 0 or not np.isfinite(z):
                raise OverflowError('strip normalization failed')
            base += np.log(z)
            norms.append(z)
            f.append(v/z)
        b = [None]*L
        b[-1] = np.ones(ns)
        for c in range(L-2, -1, -1):
            v = mats[c] @ b[c+1]
            b[c] = v / v.max()
        nsite = height*L
        mag = np.empty(nsite)
        corr = np.empty((nsite, nsite))
        for c in range(L):
            den = float(f[c] @ b[c])
            for k in range(height):
                i = k*L+c
                mag[i] = (f[c]*s[:, k]) @ b[c] / den
                g = f[c]*s[:, k]
                for d in range(c, L):
                    if d > c:
                        g = (g @ mats[d-1]) / norms[d]
                    dd = float(f[d] @ b[d])
                    for q in range(height):
                        j = q*L+d
                        val = (g*s[:, q]) @ b[d] / dd
                        corr[i, j] = val
                        corr[j, i] = val
        strips.append((mag, corr))

    # Boundary edge endpoints are (strip, local site).
    edges = []
    bystrip = [[] for _ in strips]
    for r in range(1, L-1, 2):
        up, down = r//2, r//2+1
        for c in range(L):
            a, b = (up, L+c), (down, c)
            k = float(J[ne+r*L+c])
            eid = len(edges)
            edges.append((a, b, k))
            bystrip[up].append(eid)
            bystrip[down].append(eid)

    signs = np.array([-1.0, 1.0])
    bits = ((np.arange(16)[:, None] >> np.array([3, 2, 1, 0])) & 1)
    tiny = np.finfo(float).tiny
    singles = []
    qs = []
    for a, b, k in edges:
        ma = np.clip(strips[a[0]][0][a[1]], -1, 1)
        mb = np.clip(strips[b[0]][0][b[1]], -1, 1)
        pa = (1+signs*ma)/2
        pb = (1+signs*mb)/2
        q = ex(k*np.outer(signs, signs)-abs(k))
        p = float(pa @ q @ pb)
        singles.append(np.log(max(p, tiny)))
        qs.append(q)
        base += abs(k) + singles[-1]
    if variant == 'drop_a':
        if not np.isfinite(base):
            raise OverflowError('result not representable')
        return float(base)

    pairs = set()
    for ids in bystrip:
        for i in range(len(ids)):
            for j in range(i+1, len(ids)):
                pairs.add((ids[i], ids[j]))
    for ei, ej in sorted(pairs):
        a, b, _ = edges[ei]
        c, d, _ = edges[ej]
        endpoints = (a, b, c, d)
        groups = {}
        for pos, (block, site) in enumerate(endpoints):
            groups.setdefault(block, []).append((pos, site))
        prob = np.ones(16)
        for block, sites in groups.items():
            mag, corr = strips[block]
            if len(sites) == 1:
                pos, site = sites[0]
                m = np.clip(mag[site], -1, 1)
                p = (1+signs*m)/2
                prob *= p[bits[:, pos]]
            else:
                (p0, x), (p1, y) = sites
                mx, my = np.clip(mag[[x, y]], -1, 1)
                if x == y:
                    cc = 1.0
                elif variant == 'drop_b':
                    cc = mx*my
                else:
                    cc = corr[x, y]
                joint = (1 + signs[:, None]*mx + signs[None, :]*my
                         + np.outer(signs, signs)*cc)/4
                # Repair roundoff in probabilities; significant repair would
                # invalidate the intended exact-moment interpretation.
                joint = np.maximum(joint, 0.0)
                joint /= joint.sum()
                prob *= joint[bits[:, p0], bits[:, p1]]
        v = (prob * qs[ei][bits[:, 0], bits[:, 1]]
                  * qs[ej][bits[:, 2], bits[:, 3]]).sum()
        base += np.log(max(float(v), tiny)) - singles[ei] - singles[ej]
    if not np.isfinite(base):
        raise OverflowError('result not representable')
    return float(base)
_oldsolve=solve
def solve(H,V,h,task,policy):
    if task!='F': raise ValueError('archived scalar output')
    return dict(F=float(_oldsolve(len(h),np.r_[H.ravel(),V.ravel()].tolist(),h.ravel().tolist())))
