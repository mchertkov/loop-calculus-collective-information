"""Verified fractional and positive region-belief corrections on binary Ising sectors.

A frozen dyadic chain gives an exactly normalized joint mass. Each local
residual is an original factor group divided by its assigned chain rows.
Prefix mass times conditional residual extrema encloses each prefix's sum.
"""
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from itertools import product
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from .hybrid import fractional, regions
from .hybrid.factors import Graph
from .hybrid.inference import DEN
from .stage2.enclosure import outward_float
from .workflow import Budget
from .workflow_factors import Meter


def _integer(options, name, default, lo, hi):
    value = options.get(name, default)
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in [{lo},{hi}]")
    return value


def _index(bits, scope):
    idx = np.zeros(len(bits), dtype=np.int64)
    for v in scope:
        idx = 2 * idx + bits[:, v]
    return idx


def _priority(model, scope, mode):
    strength = sum(abs(j) for i, k, j in model.edges if i in scope and k in scope)
    return (-strength, -len(scope), scope) if mode == "coupling" else (-len(scope), scope)


def _region_rows(beliefs, parents):
    """Disintegrate each selected parent into dyadic binary conditional rows."""
    rows = []
    seen = set()
    for r in parents:
        prior = [v for v in r if v in seen]
        for v in (v for v in r if v not in seen):
            axes = tuple(i for i, w in enumerate(r) if w not in prior and w != v)
            logm = logsumexp(beliefs[r], axis=axes)
            remain = [w for w in r if w in prior or w == v]
            logm = logm.transpose([remain.index(w) for w in [*prior, v]])
            plus = np.exp(logm[..., 1] - logsumexp(logm, axis=-1))
            nums = np.clip(np.rint(plus * DEN), 1, DEN - 1).astype(np.int64).ravel()
            rows.append((v, tuple(prior), nums, r))
            prior.append(v)
            seen.add(v)
    return rows


def _separator_transfers(parents, rows, groups, meter):
    """Move the midpoint log residual on an overlap into an earlier parent."""
    log_residual = {}
    for r in parents:
        bits = np.asarray(list(product((0,1), repeat=len(r))), dtype=np.int8)
        local = np.zeros(len(bits))
        for axes, coefficient in groups[r]:
            spins = 2*bits[:,[r.index(v) for v in axes]]-1
            local += coefficient * np.prod(spins, axis=1)
        for v, prior, nums, owner in rows:
            if owner == r:
                plus = nums[_index(bits, [r.index(w) for w in prior])]
                local -= np.log(np.where(bits[:,r.index(v)], plus, DEN-plus)/DEN)
        log_residual[r] = local.reshape((2,)*len(r))
        meter.charge(len(bits)*(len(r)+len(groups[r])+len(rows)+1),len(bits))

    moves = []
    for k in reversed(range(1,len(parents))):
        r = parents[k]
        previous = max(parents[:k], key=lambda p: len(set(r).intersection(p)))
        overlap = tuple(v for v in r if v in previous)
        if not overlap:
            continue
        axes = tuple(i for i,v in enumerate(r) if v not in overlap)
        local = log_residual[r]
        transfer = .5*local.min(axis=axes) + .5*local.max(axis=axes)
        for parent, shift in [(r,-transfer),(previous,transfer)]:
            groups[parent].append((overlap,shift))
            log_residual[parent] += shift.reshape(tuple(2 if v in overlap else 1 for v in parent))
        meter.charge(2*local.size + log_residual[previous].size, transfer.size)
        moves.append({"from": list(r), "to": list(previous), "scope": list(overlap),
                      "log_values": transfer.tolist()})
    return moves


def _fit(model, method, opts, meter, initial_messages=None, retain_messages=False):
    graph = Graph.from_model(model)
    sweeps = _integer(opts, "sweeps", 12, 0, 1000)
    tol = float(opts.get("tolerance", 1e-9))
    damping = float(opts.get("damping", .5))
    priority = opts.get("priority", "coupling")
    if priority not in ("coupling", "size") or not 0 <= tol < np.inf or not 0 <= damping < 1:
        raise ValueError("invalid priority, tolerance or damping")
    terms = [((i,), float(h)) for i, h in enumerate(model.fields)]
    terms.extend(((min(i,j), max(i,j)), float(jij)) for i,j,jij in model.edges)
    if method == "fractional":
        lam = float(opts.get("lambda", .5))
        signature = {"kind":"fractional_cavity_v1","n":model.n,
                     "edges":[list(s) for s in sorted({s for s,_ in terms if len(s)==2})],
                     "lambda":lam}
        initial = None
        if initial_messages is not None:
            if initial_messages.get("signature") != signature:
                raise ValueError("incompatible fractional warm-message coordinates")
            initial = np.asarray(initial_messages["values"], dtype=float)
            if not signature["edges"] and initial.shape == (0,):
                initial = initial.reshape(0,2)
            meter.charge(1+initial.size,initial.size)
        fit = fractional.solve(graph, lam, sweeps, tol, meter, initial=initial, damping=damping)
        # Freeze unary transfers extracted from the full fractional edge
        # log ratios. Using original J here also repairs all table roundoff.
        groups = {s: [] for s, _ in terms}
        for s, value in terms:
            groups[s].append((s, value))
        for factor in fit.log_ratio.factors:
            if len(factor.vars) != 2:
                continue
            for axis, v in enumerate(factor.vars):
                shift = float(np.diff(factor.logv.mean(axis=1-axis))[0]) / 2
                groups[factor.vars].append(((v,), shift))
                groups[(v,)].append(((v,), -shift))
        strengths = [abs(model.fields[v]) + sum(abs(j) for i,k,j in model.edges if v in (i,k))
                     for v in range(model.n)]
        rows = [(v, (), num, (v,)) for v, _, num in fit.proposal.rows]
        if priority == "coupling":
            rows.sort(key=lambda row: (-strengths[row[0]], row[0]))
        metrics = dict(fit.metrics)
        if retain_messages:
            meter.charge(1+fit.messages.size,fit.messages.size)
            metrics["warm_messages"] = {"signature":signature,"values":fit.messages.tolist()}
        metrics["pair_log_ratios"] = [{"scope": list(f.vars), "values": f.logv.tolist()}
                                      for f in fit.log_ratio.factors if len(f.vars) == 2]
        metrics["log_singleton_beliefs"] = fit.log_nodes.tolist()
        return rows, groups, fit.leading, metrics
    if method != "gbp":
        raise ValueError("method must be fractional or gbp")
    mode = opts.get("parents", "edges")
    parents = regions.parents_for(graph, mode, model.positions)
    parents.sort(key=lambda scope: _priority(model, scope, priority))
    signature = {"kind":"positive_gbp_log_message_v1","n":model.n,
                 "parents":[list(p) for p in sorted(parents)]}
    initial = None
    if initial_messages is not None:
        if initial_messages.get("signature") != signature:
            raise ValueError("incompatible GBP warm-message coordinates")
        initial = {}
        for row in initial_messages["tables"]:
            p,c = tuple(row["parent"]),tuple(row["child"])
            val = np.asarray(row["values"],dtype=float)
            if (p,c) in initial or val.shape != (2,)*len(c) or not np.isfinite(val).all():
                raise ValueError("invalid GBP warm-message table")
            meter.charge(1+val.size,val.size)
            initial[p,c] = val
    fit = regions.solve(graph, parents, sweeps, tol, damping, meter, initial=initial)
    if retain_messages:
        exported = []
        for (p,c),val in fit.messages.items():
            meter.charge(1+val.size,val.size)
            exported.append({"parent":list(p),"child":list(c),"values":val.tolist()})
        fit.metrics["warm_messages"] = {"signature":signature,"tables":exported}
    rows = _region_rows(fit.beliefs, parents)
    groups = {p: [] for p in parents}
    for s, value in terms:
        parent = next(p for p in parents if set(s) <= set(p))
        groups[parent].append((s, value))
    moves = _separator_transfers(parents, rows, groups, meter)
    return rows, groups, fit.logz, {**fit.metrics, "parents": [list(p) for p in parents],
                                    "separator_transfers": moves}


def _local_tables(rows, groups, digits, meter):
    """Enclose exp(original grouped energy)/q_group before float conversion."""
    down = Context(prec=digits, rounding=ROUND_FLOOR)
    up = Context(prec=digits, rounding=ROUND_CEILING)
    result = []
    for scope, terms in groups.items():
        entries = 1 << len(scope)
        owned = [(scope.index(v), tuple(scope.index(w) for w in prior), nums)
                 for v, prior, nums, owner in rows if owner == scope]
        # Ising coefficients are parity terms. An ndarray is a tabulated
        # transfer, inserted with the exact opposite sign in its second owner.
        terms = [(tuple(scope.index(v) for v in axes), value if isinstance(value,np.ndarray)
                  else Decimal.from_float(value)) for axes, value in terms]
        meter.charge(entries * (4 + 2*len(terms) + 2*len(owned)), entries)
        lo = np.empty(entries)
        hi = np.empty(entries)
        den = Decimal(DEN ** len(owned))
        for k, bits in enumerate(product((0,1), repeat=len(scope))):
            a = b = Decimal(0)
            for axes, value in terms:
                if isinstance(value,np.ndarray):
                    signed = Decimal.from_float(float(value[tuple(bits[i] for i in axes)]))
                else:
                    positive = bits[axes[0]] == 1 if len(axes) == 1 else bits[axes[0]] == bits[axes[1]]
                    signed = value if positive else value.copy_negate()
                a, b = down.add(a, signed), up.add(b, signed)
            num = 1
            for v, prior, nums in owned:
                ix = 0
                for i in prior:
                    ix = 2*ix + bits[i]
                p = int(nums[ix])
                num *= p if bits[v] else DEN-p
            a = down.divide(down.multiply(down.next_minus(down.exp(a)), den), Decimal(num))
            b = up.divide(up.multiply(up.next_plus(up.exp(b)), den), Decimal(num))
            lo[k], hi[k] = outward_float(a, False), outward_float(b, True)
        result.append((scope, lo, hi))
    return result


def _prefix_bounds(n, rows, tables, depth, meter):
    # IEEE binary64 primitive products/additions enclosed by adjacent floats.
    order = [row[0] for row in rows[:depth]]
    leaves = 1 << depth
    meter.charge(leaves * (n + 3*depth + sum(4+len(s) for s, _, _ in tables)), leaves)
    bits = np.zeros((leaves,n), dtype=np.int8)
    indices = np.arange(leaves)
    for i,v in enumerate(order):
        bits[:,v] = (indices >> i) & 1
    lo = np.ones(leaves)
    hi = np.ones(leaves)
    for v, prior, nums, _ in rows[:depth]:
        plus = nums[_index(bits, prior)]
        q = np.where(bits[:,v], plus, DEN-plus) / DEN
        lo = np.nextafter(lo*q, 0.)
        hi = np.nextafter(hi*q, np.inf)
    fixed = set(order)
    for scope, lower, upper in tables:
        axes = tuple(i for i,v in enumerate(scope) if v not in fixed)
        shape = (2,) * len(scope)
        lower = lower.reshape(shape).min(axis=axes).ravel()
        upper = upper.reshape(shape).max(axis=axes).ravel()
        ix = _index(bits, [v for v in scope if v in fixed])
        lo = np.nextafter(lo*lower[ix], 0.)
        hi = np.nextafter(hi*upper[ix], np.inf)
    while len(lo) > 1:
        lo = np.nextafter(lo[::2] + lo[1::2], 0.)
        hi = np.nextafter(hi[::2] + hi[1::2], np.inf)
    if not np.isfinite(hi[0]) or not 0 <= lo[0] <= hi[0]:
        raise ArithmeticError("partition interval exceeds binary64 capacity")
    return Decimal.from_float(float(lo[0])), Decimal.from_float(float(hi[0]))


def _diagnostics(model, rows, leading, count, seed, meter):
    """Independent proposal draws. Sample variance/correlation are descriptive."""
    if count == 0:
        return {"samples": 0}
    meter.charge(count * (3*model.n + len(model.edges) + sum(len(p) for _,p,_,_ in rows)), count)
    rng = np.random.default_rng(seed)
    bits = np.zeros((count,model.n), dtype=np.int8)
    logq = np.zeros(count)
    for v, prior, nums, _ in rows:
        p = nums[_index(bits, prior)]
        bits[:,v] = rng.integers(DEN, size=count) < p
        logq += np.log(np.where(bits[:,v], p, DEN-p)/DEN)
    energy = model.energy_logweight(2*bits-1)
    residual = energy - leading - logq
    shifted = np.exp(residual - residual.max())
    corr = None
    if count > 1 and np.ptp(energy) > 1e-14 and np.ptp(logq) > 1e-14:
        corr = float(np.corrcoef(energy,logq)[0,1])
    return {"samples": count, "seed": seed, "sample_log_residual_variance": float(residual.var()),
            "sample_weight_cv2": float(shifted.var()/shifted.mean()**2),
            "sample_energy_logq_correlation": corr, "sample_log_mean_correction":
                float(logsumexp(residual)-np.log(count))}


def regional_reparam(model, method, options=None, *, initial_messages=None, retain_messages=False):
    """Return a positive sector Z enclosure for exact binary64 input coefficients."""
    opts = dict(options or {})
    allowed = {"lambda","parents","priority","sweeps","damping","tolerance","depth","digits",
               "samples","seed","max_work","max_cells"}
    if opts.keys() - allowed:
        raise ValueError(f"unknown reparameterization options: {sorted(opts.keys()-allowed)}")
    if not 0 <= model.n <= 16 or len(model.fields) != model.n:
        raise ValueError("expected a sector of at most 16 spins")
    if method not in ("fractional", "gbp"):
        raise ValueError("unknown correction method")
    if any(not 0 <= i < model.n or not 0 <= j < model.n or i == j for i,j,_ in model.edges):
        raise ValueError("invalid sector edge")
    start = perf_counter()
    digits = _integer(opts, "digits", 50, 18, 100)
    depth = model.n if opts.get("depth", "full") == "full" else _integer(opts,"depth",0,0,model.n)
    count = _integer(opts,"samples",64,0,65536)
    seed = _integer(opts,"seed",0,0,2**63-1)
    cells = _integer(opts,"max_cells",65536,1,2**23)
    work_cap = _integer(opts,"max_work",100_000_000,1,10**12)
    meter = Meter(Budget(max_work=work_cap,max_entries=cells))
    if model.n:
        rows, groups, leading, info = _fit(model,method,opts,meter,initial_messages,retain_messages)
    else:
        rows, groups, leading, info = [], {}, 0., {"sweeps": 0, "converged": True}
    fit_work = meter.work
    fit_seconds = perf_counter()-start
    tables = _local_tables(rows,groups,digits,meter)
    lower, upper = _prefix_bounds(model.n,rows,tables,depth,meter)
    proof_work = meter.work-fit_work
    proof_seconds = perf_counter()-start-fit_seconds
    diagnostics = _diagnostics(model,rows,leading,count,seed,meter)
    # The finite iterate's declared leading scale is exp(exact frozen float).
    # The reciprocal interval below certifies the *full* correction Z / scale.
    down = Context(prec=digits,rounding=ROUND_FLOOR)
    up = Context(prec=digits,rounding=ROUND_CEILING)
    scale = Decimal.from_float(float(leading))
    slo, shi = down.next_minus(down.exp(scale)), up.next_plus(up.exp(scale))
    return {"method": method, "z_interval": [str(lower),str(upper)], "leading_logz": float(leading),
            "leading_scale_interval": [str(slo),str(shi)],
            "correction_interval": [str(down.divide(lower,shi)),str(up.divide(upper,slo))],
            "depth": depth, "prefixes": 1 << depth, "digits": digits, "metrics": info,
            "proposal_denominator": DEN, "proposal_rows": [
                {"spin":int(v),"given":list(p),"numerators":nums.tolist(),"parent":list(owner)}
                for v,p,nums,owner in rows],
            "work": int(meter.work), "fit_work":int(fit_work), "proof_work":int(proof_work),
            "diagnostic_work":int(meter.work-fit_work-proof_work), "peak_cells":int(meter.peak_entries),
            "prefix_live_bytes_estimate":(1<<depth)*(model.n+9*8)+sum(a.nbytes+b.nbytes for _,a,b in tables),
            "fit_seconds":fit_seconds,"proof_seconds":proof_seconds,"seconds":perf_counter()-start,
            "diagnostics":diagnostics}


def fractional_z(model, options=None):
    return regional_reparam(model, "fractional", options)


def gbp_z(model, options=None):
    return regional_reparam(model, "gbp", options)
