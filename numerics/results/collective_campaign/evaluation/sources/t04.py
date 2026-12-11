import math
import time
import numpy as np


def norm(x):
    z = x.sum(axis=-1, keepdims=True)
    if np.any(z <= 0) or not np.all(np.isfinite(z)):
        raise ValueError('numerically singular transfer')
    return x / z


class Strip:
    # Transfer state = one physical row of this strip. Bit 0 means +1.
    def __init__(self, H, V, h):
        self.R, self.W = h.shape
        W = self.W
        self.S = 1 << W
        self.bits = (np.arange(self.S)[:, None] >> np.arange(W)) & 1
        self.spin = 1.0 - 2.0*self.bits
        E = h @ self.spin.T
        if W > 1:
            E += H @ (self.spin[:, :-1]*self.spin[:, 1:]).T
        shift = E.max(axis=1)
        self.weight = np.exp(E - shift[:, None])
        self.V = V
        self.gates = np.exp(-2*np.abs(V))
        self.swaps = (V < 0)
        a = self.weight[0]
        self.alpha = [norm(a)]
        self.F = float(shift.sum() + np.abs(V).sum() + np.log(a.sum()))
        for r in range(self.R-1):
            a = self.gate(self.alpha[-1], r) * self.weight[r+1]
            self.alpha.append(norm(a))
            self.F += float(np.log(a.sum()))
        self.f = [None]*(self.R-1)
        self.d = [None]*(self.R-1)
        self.gamma = [None]*self.R
        b = np.ones(self.S)
        self.gamma[-1] = self.alpha[-1]
        for r in range(self.R-2, -1, -1):
            self.f[r] = self.weight[r+1]*b
            self.d[r] = self.gate(self.f[r], r)
            b = norm(self.d[r])
            self.gamma[r] = norm(self.alpha[r]*b)

    def gate(self, p, r):
        shape = p.shape
        for i in range(self.W):
            x = p.reshape(-1, self.S >> (i+1), 2, 1 << i)
            a, b = x[:, :, 0, :], x[:, :, 1, :]
            g = self.gates[r, i]
            u, v = a + g*b, b + g*a
            if self.swaps[r, i]:
                u, v = v, u
            p = np.stack((u, v), axis=2).reshape(shape)
        return p

    def advance(self, p, r):
        return self.gate(p/self.d[r], r)*self.f[r]

    def paths(self, n, rng):
        out = np.empty((self.R, n), dtype=int)
        out[0] = rng.choice(self.S, n, p=self.gamma[0])
        for r in range(self.R-1):
            x = self.spin[out[r]]
            e = np.zeros((n, self.S))
            for i in range(self.W):
                e += (self.V[r, i]*x[:, i])[:, None]*self.spin[:, i]
            c = np.cumsum(np.exp(e-np.abs(self.V[r]).sum())*self.f[r], axis=1)
            out[r+1] = (c <= (rng.random(n)*c[:, -1])[:, None]).sum(axis=1)
        return out

    def pair(self, i, j):
        r, a = i
        s, b = j
        if r > s:
            return self.pair(j, i).T
        mask = self.bits[:, a] == np.arange(2)[:, None]
        p = self.gamma[r]*mask
        for t in range(r, s):
            p = self.advance(p, t)
        return p @ (self.bits[:, b, None] == np.arange(2))

    def filter_lr(self, paths, active, code):
        n = paths.shape[1]
        rows = dict((int(r), j) for j, r in enumerate(active))
        observed = code[paths[active]]
        state_obs = np.stack((code >> 1, code & 1, code))
        p = np.broadcast_to(self.gamma[0], (3, n, self.S))
        ell = np.zeros(n)
        for r in range(int(active[-1])+1):
            if r in rows:
                o = observed[rows[r]]
                obs = np.stack((o >> 1, o & 1, o))
                p = p*(state_obs[:, None, :] == obs[:, :, None])
                z = p.sum(axis=-1)
                if np.any(z <= 0):
                    raise ValueError('zero probability for a sampled emission')
                ell += np.log(z[2])-np.log(z[0])-np.log(z[1])
                p /= z[:, :, None]
            if r < active[-1]:
                p = self.advance(p, r)
        return ell, observed


def g_table(table):
    d = table.ndim
    z = np.asarray(table, dtype=float).reshape(-1)
    z = z/z.sum()
    idx = np.indices((4,)*d).reshape(d, -1)
    pw = 2**np.arange(d-1, -1, -1)
    a = pw @ (idx >> 1)
    b = pw @ (idx & 1)
    pa = np.bincount(a, z, minlength=2**d)
    pb = np.bincount(b, z, minlength=2**d)
    if np.any(z <= 0):
        raise ValueError('underflow in exact slab emission tables')
    g = np.log(z)-np.log(pa[a])-np.log(pb[b])
    return float(z @ g), g.reshape(table.shape)


def windows_of(s, active, code, order):
    mask = np.arange(4)[:, None] == code
    q = np.array([mask @ s.gamma[r] for r in active]).reshape(-1, 4)
    if order == 0:
        return q, None, None, 0.0, (0.0, 0.0)
    one = [g_table(x) for x in q]
    g1 = np.array([x[1] for x in one])
    if order == 1:
        return q, g1, None, sum(x[0] for x in one), (float(g1.min(axis=1).sum()), float(g1.max(axis=1).sum()))
    two = []
    for l, r in zip(active[:-1], active[1:]):
        p = mask * s.gamma[l]
        for t in range(l, r):
            p = s.advance(p, t)
        two.append(g_table(p @ mask.T))
    g2 = np.array([x[1] for x in two]).reshape(-1, 4, 4)
    term = g2-g1[:-1, :, None]
    center = one[0][0]+sum(x[0] for x in two)-sum(x[0] for x in one[:-1])
    lo = float(g1[0].min()+term.min(axis=(1, 2)).sum())
    hi = float(g1[0].max()+term.max(axis=(1, 2)).sum())
    return q, g1, g2, center, (lo, hi)


def sample(s, active, code, tables, n, rng):
    _, g1, g2, center, _ = tables
    raw, cv = [], []
    for j in range(0, n, 32):
        lr, o = s.filter_lr(s.paths(min(32, n-j), rng), active, code)
        point = 0.0
        if g1 is not None and g2 is None:
            point = g1[np.arange(len(active))[:, None], o].sum(axis=0)
        if g2 is not None:
            point = g1[0, o[0]] + (g2[np.arange(len(active)-1)[:, None], o[:-1], o[1:]]-g1[np.arange(len(active)-1)[:, None], o[:-1]]).sum(axis=0)
        raw.append(lr)
        cv.append(lr-point+center)
    return np.concatenate(raw), np.concatenate(cv)


def mse_stats(x):
    return float(x.mean()), float(x.std(ddof=1)/np.sqrt(len(x)))


def entropy_modulus(delta, bits):
    if bits == 0 or delta == 0:
        return 0.0
    cap = bits*np.log(2.)
    if delta >= 0.5:
        return cap
    h = -delta*np.log(delta)-(1-delta)*np.log1p(-delta)
    return min(cap, h+delta*cap)


def tv_bounds(H, V, l, r, c, active, iters):
    # Bound disagreement against any fixed exterior; averaging keeps the bound.
    R, C = H.shape[0], H.shape[1]+1
    b = np.zeros((R, r-l))
    if l:
        b[:, 0] += np.abs(H[:, l-1])
    if r < C:
        b[:, -1] += np.abs(H[:, r-1])
    tilt = np.tanh(b.sum()/2)
    if tilt == 0:
        return 0.0, np.zeros(len(active))
    b = np.tanh(b)
    ch = np.tanh(np.abs(H[:, l:r-1]))
    cv = np.tanh(np.abs(V[:, l:r]))
    u = np.ones_like(b)
    for _ in range(iters):
        a = b.copy()
        a[:, 1:] += ch*u[:, :-1]
        a[:, :-1] += ch*u[:, 1:]
        a[1:] += cv*u[:-1]
        a[:-1] += cv*u[1:]
        u = np.minimum(u, a)
    per = u[active, c-l-1]+u[active, c-l]
    return float(min(tilt, per.sum())), np.minimum(tilt, per)


def local_outputs(H, V, h, block, lo, hi, width, pairs):
    R, C = h.shape
    specs = [(l, min(l+width, lo)) for l in range(0, lo, width)] + [(lo, hi)] + [(l,min(l+width,C)) for l in range(hi,C,width)]
    owner = [None]*C
    p = np.empty((R,C,2))
    horiz = np.empty((R,C-1,2,2))
    vert = np.empty((R-1,C,2,2))
    F = 0.0
    for l,r in specs:
        s = block if (l,r) == (lo,hi) else Strip(H[:,l:r-1],V[:,l:r],h[:,l:r])
        F += s.F
        owner[l:r] = [(l,s)]*(r-l)
        m = (s.bits.T[:,None,:] == np.arange(2)[None,:,None])
        gm = np.asarray(s.gamma)
        p[:,l:r] = np.einsum('rs,was->rwa',gm,m)
        horiz[:,l:r-1] = np.einsum('rs,was,wbs->rwab',gm,m[:-1],m[1:])
        for j in range(R-1):
            x = s.advance((m*gm[j]).reshape(-1,s.S),j).reshape(m.shape)
            vert[j,l:r] = np.einsum('was,wbs->wab',x,m)
    for c in range(C-1):
        if owner[c][0] != owner[c+1][0]:
            horiz[:,c] = p[:,c,:,None]*p[:,c+1,None,:]
    longer = []
    for i,j in pairs:
        i,j = tuple(map(int,i)),tuple(map(int,j))
        if any(len(k)!=2 or not (0<=k[0]<R and 0<=k[1]<C) for k in (i,j)):
            raise ValueError('pair coordinate outside the grid')
        l, s = owner[i[1]]
        if l == owner[j[1]][0]:
            q = s.pair((i[0],i[1]-l),(j[0],j[1]-l))
        else:
            q = np.outer(p[i],p[j])
        longer.append(dict(i=list(i),j=list(j),probabilities=q.tolist()))
    return dict(F=F,singleton=p.tolist(),horizontal=horiz.tolist(),vertical=vert.tolist(),longer=longer)


def solve(H,V,h,task,policy):
    H,V,h = (np.asarray(a,dtype=float) for a in (H,V,h))
    R,C = h.shape
    if min(R,C)<1 or H.shape!=(R,C-1) or V.shape!=(R-1,C) or not all(np.isfinite(a).all() for a in (H,V,h)):
        raise ValueError('invalid Ising arrays')
    if task not in ('MI','joint','local','scalar','probe'):
        raise ValueError('unknown task')
    mode = policy.get('mode','adaptive')
    if mode not in ('adaptive','raw','cv1','cv2','physical','physical-MPS','regional','coarse-MPS'):
        raise ValueError('unknown mode')
    c = int(policy.get('cut_column',C//2))
    c = 0 if C==1 and task in ('scalar','local') else c
    if (task in ('MI','joint','probe') or C>1) and not (0<c<C):
        raise ValueError('cut_column must separate two nonempty halves')
    want = task in ('MI','joint','probe')
    active = np.flatnonzero(H[:,c-1]) if want else np.array([],dtype=int)
    w = len(active)
    S = float(np.abs(H[active,c-1]).sum()) if w else 0.0
    upper = float(min(w*np.log(2.), S, S*S/2))
    analytic_kind = 'analytic physical bounds in real arithmetic; float64 is not outward-rounded'
    tol = float(policy.get('tol',0.001))
    trace = []
    t = time.process_time()
    if mode == 'adaptive' and task=='MI' and upper<=tol:
        return dict(I=upper/2,interval=[0.0,upper],interval_kind=analytic_kind,sampling_se=0.0,trace=[dict(action='coupling-only stop',cpu_s=time.process_time()-t,upper=upper)])
    baseline = mode in ('regional','coarse-MPS','physical-MPS','physical')
    if baseline or (mode=='adaptive' and task=='MI' and R<=int(policy.get('exact_rows',8))):
        if task!='MI':
            raise ValueError('use strip modes for the matched local and joint contract')
        from boundary import original_cut, sparse_cut, physical_mps_cut
        if mode in ('physical','adaptive'):
            if R>16:
                raise ValueError('original reference limited to sixteen rows')
            cut = original_cut(H,V,h,c)
        elif mode=='physical-MPS':
            if R>16:
                raise ValueError('public physical-MPS expands an explicit boundary vector')
            cut = physical_mps_cut(H,V,h,c,int(policy.get('rank',8)))
        else:
            g = policy.get('geometry')
            g = dict(g) if isinstance(g,dict) else {}
            g.update({k:policy[k] for k in ('row_cuts','col_cuts') if k in policy})
            if w>16:
                raise ValueError('public coarse baseline expands an explicit boundary vector')
            cut = sparse_cut(H,V,h,g,c,rank=None if mode=='regional' else int(policy.get('rank',8)))
        ans = cut.solve(1.0)
        return dict(I=float(ans['I']),F=float(ans['F']),interval=[0.0,upper],interval_kind=analytic_kind,sampling_se=0.0,trace=[dict(action=mode if baseline else 'original-transfer fallback',cpu_s=time.process_time()-t)])
    cap = min(C,int(policy.get('max_width',8)))
    if cap<min(C,2) or cap>12:
        raise ValueError('require strip width between 2 and 12 (1 for one column)')
    start = min(cap,max(2,int(policy.get('start_width',4))))
    widths = sorted(set([start,cap])) if mode=='adaptive' and want and w else [cap]
    n = int(policy.get('samples',128))
    pn = int(policy.get('pilot_samples',24))
    if min(n,pn)<2 or n>4096 or pn>512:
        raise ValueError('sampling budget outside supported range')
    ss = np.random.SeedSequence(int(policy.get('seed',913))).spawn(len(widths)+1)
    prev = None
    for k,d in enumerate(widths):
        t = time.process_time()
        lo = max(0,min(c-d//2,C-d)); hi = lo+d
        s = Strip(H[:,lo:hi-1],V[:,lo:hi],h[:,lo:hi])
        build = time.process_time()-t
        if not want or not w:
            trace.append(dict(action='strip build',span=[lo,hi],cpu_s=build))
            break
        code = 2*s.bits[:,c-lo-1]+s.bits[:,c-lo]
        order = 0 if mode=='raw' else (1 if mode=='cv1' else 2)
        if task=='probe' and order==0:
            order = 2  # paired diagnostics only
        t = time.process_time()
        tables = windows_of(s,active,code,order)
        table_s = time.process_time()-t
        delta, per = tv_bounds(H,V,lo,hi,c,active,min(128,max(0,int(policy.get('tv_steps',24)))))
        bias = 2*entropy_modulus(delta,w)+entropy_modulus(delta,2*w)
        q = tables[0]
        lower = max(0.0,max(g_table(z)[0]-2*entropy_modulus(e,1)-entropy_modulus(e,2) for z,e in zip(q,per)))
        lower = min(lower,upper)
        pick_cv = mode in ('cv1','cv2')
        detail = dict(action='positive strip candidate',span=[lo,hi],build_cpu_s=build,table_cpu_s=table_s,tv_upper=delta,bias_nats_upper=float(bias),physical_bridge_lower=float(lower))
        if mode=='adaptive':
            t0 = time.process_time()
            pr,pc = sample(s,active,code,tables,pn,np.random.default_rng(ss[k]))
            a,ea = mse_stats(pr); z,ez = mse_stats(pc)
            pick_cv = ez < ea
            est,se = (z,ez) if pick_cv else (a,ea)
            ds = abs(est-prev[0])+2*(se+prev[1]) if prev is not None else None
            dq = float(np.max(np.abs(q-prev[2]))) if prev is not None else None
            detail.update(pilot_cpu_s=time.process_time()-t0,pilot_raw_se=ea,pilot_cv_se=ez,choose_cv=bool(pick_cv),width_delta_plus_noise=ds,max_bridge_delta=dq)
            if bias<=tol/2:
                detail['decision']='small analytic model-bias bound'
            elif prev is not None and ds<=tol and dq<=float(policy.get('bridge_tol',0.002)):
                detail['decision']='empirical width agreement, not a certificate'
            elif k+1==len(widths):
                detail['decision']='width budget reached'
            else:
                detail['decision']='widen; model bias unresolved'
            trace.append(detail)
            if detail['decision'].startswith('widen'):
                prev = (est,se,q)
                continue
        else:
            trace.append(detail)
        break
    out = dict(trace=trace)
    if want:
        out.update(interval=[0.0,upper],interval_kind=analytic_kind)
        if not w:
            out.update(I=0.0,sampling_se=0.0)
        else:
            t = time.process_time()
            raw,cv = sample(s,active,code,tables,n,np.random.default_rng(ss[-1]))
            a,ea = mse_stats(raw); z,ez = mse_stats(cv)
            value,se = (z,ez) if pick_cv else (a,ea)
            # Ideal iid Hoeffding statement, conditional on the pilot choices.
            Glo,Ghi = tables[4]
            span = 8*S+(Ghi-Glo if pick_cv else 0.0)
            radius = float(span*np.sqrt(np.log(40.0)/(2*n))) + bias
            L,U = max(lower,value-radius),min(upper,value+radius)
            out.update(I=float(value),sampling_se=float(se),sampling_target='positive strip model',interval=[float(lower),upper],mc95_physical_interval=[float(L),float(U)] if L<=U else None,mc95_kind='Hoeffding plus analytic model-bias bound, ideal iid arithmetic; separate from deterministic interval')
            trace.append(dict(action='fresh iid scoring',samples=n,estimator='connected control variate' if pick_cv else 'plain log likelihood ratio',cpu_s=time.process_time()-t,raw_estimate=a,raw_se=ea,cv_estimate=z,cv_se=ez,connected_mean=float(tables[3])))
    if task in ('local','joint','scalar'):
        t = time.process_time()
        if task=='scalar':
            side = [(l,min(l+d,lo)) for l in range(0,lo,d)] + [(l,min(l+d,C)) for l in range(hi,C,d)]
            out['F'] = s.F+sum(Strip(H[:,l:r-1],V[:,l:r],h[:,l:r]).F for l,r in side)
        else:
            out.update(local_outputs(H,V,h,s,lo,hi,d,policy.get('pairs',[])))
        out['model_kind'] = 'full physical model' if d==C else 'physical strip forest with deleted interstrip bonds'
        trace.append(dict(action='scalar or complete physical local tables',cpu_s=time.process_time()-t))
    if task=='probe':
        out['ports'] = w
        if w:
            out['bridge_tables'] = q.reshape(-1,2,2).tolist()
        if R<=16 and policy.get('exact_probe',True):
            from boundary import original_cut, physical_mps_cut
            t = time.process_time()
            out['exact_probe_I'] = float(original_cut(H,V,h,c).solve(1.0)['I'])
            trace.append(dict(action='probe only: independent target',cpu_s=time.process_time()-t))
            for rank in policy.get('probe_ranks',[]):
                t = time.process_time()
                ans = physical_mps_cut(H,V,h,c,int(rank)).solve(1.0)
                trace.append(dict(action='probe only: public physical-MPS',rank=int(rank),I=float(ans['I']),cpu_s=time.process_time()-t))
    return out
