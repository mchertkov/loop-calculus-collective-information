"""Positive-law reference corrections and bounded factor compression after elimination.

An iterate or a pairwise projection designs a proposal. Every correction uses
the current positive target boxes, including all higher-order factors/scalars.
Empirical transition kernels and numerical enclosures have separate outputs.
"""
from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_CEILING
from itertools import product
import math

import numpy as np
from scipy.special import logsumexp

from .factors import Factor
from .hybrid import fractional, regions
from .hybrid.block_reference import _categorical
from .hybrid.factors import Graph
from .hybrid.inference import DEN, messages, project
from .stage2.enclosure import outward_float
from .trajectory_state import Box
from .workflow import digest


class _Meter:
    """Use the same budget for proposal fitting, transformations and deployment."""
    def __init__(self, state, prior=0, peak=0):
        self.state = state
        self.work = 0
        self.peak_entries = 0
        self.charge(prior, peak)

    def charge(self, work, entries=0):
        try:
            self.state.check(self.work + work, entries)
        except ValueError as exc:
            exc.work = self.state.work + self.work
            exc.peak_entries = max(self.state.peak_entries, self.peak_entries)
            raise
        self.work += int(work)
        self.peak_entries = max(self.peak_entries, int(entries))


def _up(x):
    y = np.nextafter(x, np.inf)
    if not np.isfinite(y).all():
        raise ArithmeticError("upper positive arithmetic overflow")
    return y


def _down(x):
    y = np.maximum(0., np.nextafter(x, -np.inf))
    if not np.isfinite(y).all():
        raise ArithmeticError("lower positive arithmetic overflow")
    return y


def _mid_logs(f):
    return (np.log(f.lo) + np.log(f.hi)) * .5


@dataclass(frozen=True)
class Proposal:
    """Independent disjoint blocks. Each count table sums exactly to 2**32."""
    family: str
    blocks: tuple
    work: int
    peak_entries: int
    diagnostics: dict

    def __post_init__(self):
        seen, frozen = set(), []
        for scope, counts in self.blocks:
            scope = tuple(scope)
            a = np.asarray(counts)
            if (not scope or len(scope)>4 or any(type(v)!=int or v<0 for v in scope)
                    or tuple(sorted(set(scope)))!=scope or seen.intersection(scope)
                    or a.shape!=(2,)*len(scope) or a.dtype.kind not in "iu"
                    or np.any(a<=0) or np.any(a>=DEN) or sum(map(int,a.flat))!=DEN):
                raise ValueError("proposal requires disjoint normalized positive dyadic blocks")
            seen.update(scope)
            frozen.append((scope,np.frombuffer(a.astype(np.int64).tobytes(),dtype=np.int64).reshape(a.shape)))
        if type(self.work)!=int or self.work<0 or type(self.peak_entries)!=int or self.peak_entries<0:
            raise ValueError("invalid proposal costs")
        object.__setattr__(self,"blocks",tuple(frozen))

    @property
    def nodes(self):
        return tuple(sorted(v for scope, _ in self.blocks for v in scope))

    def to_dict(self):
        return dict(kind="normalized_disjoint_dyadic_blocks", family=self.family,
                    denominator=DEN, blocks=[{"scope":list(s), "counts":a.tolist()}
                                             for s,a in self.blocks], work=self.work,
                    peak_entries=self.peak_entries, diagnostics=self.diagnostics)

    @classmethod
    def from_dict(cls, record, *, trusted_digest):
        """Import a donor's charged, normalized proposal with an external issuer receipt."""
        keys = {"kind","family","denominator","blocks","work","peak_entries","diagnostics"}
        if (type(record)!=dict or set(record)!=keys or record["kind"]!="normalized_disjoint_dyadic_blocks"
                or record["denominator"]!=DEN or digest(record)!=trusted_digest):
            raise ValueError("proposal receipt or schema mismatch")
        blocks = [(tuple(row["scope"]), np.asarray(row["counts"])) for row in record["blocks"]]
        return cls(record["family"],tuple(blocks),record["work"],record["peak_entries"],record["diagnostics"])

    def restrict(self, nodes):
        nodes = set(nodes)
        if not nodes <= set(self.nodes):
            raise ValueError("proposal does not cover target variables")
        blocks = []
        for scope, counts in self.blocks:
            keep = tuple(v for v in scope if v in nodes)
            axes = tuple(i for i,v in enumerate(scope) if v not in nodes)
            if keep:
                blocks.append((keep, counts.sum(axis=axes, dtype=np.int64)))
        return tuple(blocks)


def _blocks_from_gbp(graph, fit):
    """Disintegrate disjoint subsets of parent beliefs into normalized block laws."""
    used, blocks = set(), []
    for parent in sorted(fit.beliefs, key=lambda s:(-len(s), s)):
        available = tuple(v for v in parent if v not in used)
        for i in range(0,len(available),4):
            block = available[i:i+4]
            reduce = tuple(j for j,v in enumerate(parent) if v not in block)
            logs = logsumexp(fit.beliefs[parent], axis=reduce)
            counts = _categorical(logs.ravel()).reshape((2,)*len(block))
            blocks.append((block, counts))
            used.update(block)
    if used != set(graph.nodes):
        raise ValueError("incomplete GBP proposal coverage")
    return blocks


def reference(state, family="bp", sweeps=3):
    """Freeze an exactly normalized positive proposal, valid also after losing sites."""
    if family not in ("uniform","bp","gbp","fractional") or type(sweeps) != int or not 0 <= sweeps <= 64:
        raise ValueError("invalid proposal family or sweep count")
    meter = _Meter(state)
    cells = sum(f.lo.size for f in state.factors)
    peak = max((f.lo.size for f in state.factors), default=1)
    meter.charge(3*cells, peak)
    graph = Graph([Factor(f.scope, _mid_logs(f)) for f in state.factors])
    logs = {}
    metrics = {"source_scopes": [list(f.vars) for f in graph.factors],
               "high_order_factors":sum(len(f.vars)>2 for f in graph.factors),
               "source_kind":"mid_log_positive_boxes"}
    if family == "uniform" or not graph.nodes:
        logs = {v:np.zeros(2) for v in graph.nodes}
    elif family == "bp":
        fit = messages(graph, sweeps, meter)
        logs = {v:np.array([-h,h]) for v,h in fit["fields"].items()}
        metrics.update(sweeps=fit["sweeps"], update=fit["message_change"], leading_logz=fit["logz"])
    elif family == "fractional":
        # The published pairwise cavity equations are applied only to a surrogate.
        # All projected-away interactions remain in the target/residual.
        meter.charge(sum(f.logv.size*(1+len(f.vars)**2) for f in graph.factors))
        h, js = project(graph, pairs=True)
        spin = np.array([-1.,1.])
        surrogate = Graph([Factor((v,),x*spin) for v,x in h.items()] +
                          [Factor(pair,j*np.outer(spin,spin)) for pair,j in js.items() if j] +
                          [Factor((),sum(float(np.mean(f.logv)) for f in graph.factors))])
        fit = fractional.solve(surrogate, .5, sweeps, 0., meter)
        logs = dict(zip(surrogate.nodes,fit.log_nodes))
        metrics.update(pairwise_projection=True, sweeps=fit.metrics["sweeps"],
                       projection_offset=fit.metrics["reconstruction_offset_float"],
                       stationarity=fit.metrics["stationarity"],leading_logz=fit.leading)
    else:
        # Include actual high-order scopes and one small union at a strong overlap.
        scopes = [f.vars for f in sorted(graph.factors, key=lambda f:-np.ptp(f.logv)) if len(f.vars)>1]
        extra = []
        for scope in scopes:
            neighbor = next((s for s in scopes if s != scope and set(s)&set(scope)
                             and len(set(s)|set(scope))<=4), None)
            if neighbor:
                extra = [tuple(sorted(set(scope)|set(neighbor)))]
                break
        meter.charge((len(graph.factors)+1)**2)
        parents = regions.parents_for(graph, extra)
        fit = regions.solve(graph, parents, sweeps, 0., .5, meter)
        blocks = _blocks_from_gbp(graph, fit)
        metrics.update(parents=[list(p) for p in parents], sweeps=fit.metrics["sweeps"],
                       overlap=fit.metrics["overlap"], leading_logz=fit.logz)
    if family != "gbp" or not graph.nodes:
        blocks = [((v,), _categorical(z)) for v,z in sorted(logs.items())]
    for _,a in blocks:
        a.setflags(write=False)
    meter.charge(sum(3*a.size for _,a in blocks))
    return Proposal(family, tuple(blocks), meter.work, meter.peak_entries, metrics)


def _assign_proposal(factors, blocks, meter):
    """Absorb each q block into a covering factor, or retain a reciprocal block."""
    out = list(factors)
    for scope, counts in blocks:
        meter.charge(len(out) + counts.size)
        q = counts / DEN  # exactly representable dyadics
        k = next((i for i,f in enumerate(out) if set(scope)<=set(f.scope)), None)
        if k is None:
            meter.charge(2*counts.size, counts.size)
            out.append(Box(scope, _down(1./q), _up(1./q), ()))
        else:
            f = out[k]
            meter.charge(2*f.lo.size, f.lo.size)
            q = q.reshape(tuple(2 if v in scope else 1 for v in f.scope))
            out[k] = Box(f.scope, _down(f.lo/q), _up(f.hi/q), f.owners)
    return out


def _residual_detail(ref, residual):
    return dict(family=ref.family, reference_work=ref.work, reference_cells=sum(
        a.size for _,a in ref.blocks), proposal_digest=digest(ref.to_dict()),
        log_weight_range=sum(float(np.log(np.max(f.hi))-np.log(np.min(f.lo))) for f in residual),
        bound_description="sum of factor log oscillations (float diagnostic)")


def residual_state(state, ref):
    """Return the full q*(target/q) state. The incoming target is algebraically preserved."""
    meter = _Meter(state, ref.work, ref.peak_entries)
    blocks = ref.restrict(state.remaining)
    residual = _assign_proposal(state.factors, blocks, meter)
    detail = _residual_detail(ref, residual)
    factors = residual + [Box(scope, a/DEN, a/DEN, ()) for scope,a in blocks]
    return state.updated(factors, op="positive_reference_residual", detail=detail,
                         work=meter.work, peak_entries=meter.peak_entries)


def corrected(state, ref):
    s = residual_state(state, ref)
    out = s.finish()
    out.update(basis="outward_complete_q_times_residual", reference=ref.family)
    return out


def _split_one(f, meter, max_log_range):
    # The SVD chooses positive binary64 factors. Only a pointwise check against
    # both original endpoints certifies their product's missing residual.
    k = len(f.scope)//2
    rows, cols = 2**k, 2**(len(f.scope)-k)
    meter.charge(12*rows*cols + 4*min(rows,cols)**2*max(rows,cols), rows*cols)
    values = (.5*f.lo + .5*f.hi).reshape(rows,cols)
    u, singular, vt = np.linalg.svd(values, full_matrices=False)
    a, b = np.abs(u[:,0]*singular[0]), np.abs(vt[0])
    if np.min(a)<=0 or np.min(b)<=0:
        return None, {"reason":"nonpositive fit"}
    lo_prod = _down(a[:,None]*b[None,:])
    hi_prod = _up(a[:,None]*b[None,:])
    if np.min(lo_prod)<=0:
        return None, {"reason":"underflow"}
    lo = float(np.min(_down(f.lo.reshape(rows,cols)/hi_prod)))
    hi = float(np.max(_up(f.hi.reshape(rows,cols)/lo_prod)))
    span = float(np.log(hi)-np.log(lo)) if lo>0 else np.inf
    detail = dict(scope=list(f.scope), residual=[lo,hi], log_range=span,
                  second_to_first=float(singular[1]/singular[0]), accepted=span<=max_log_range)
    if span > max_log_range:
        return None, detail
    a = a.reshape((2,)*k)
    b = b.reshape((2,)*(len(f.scope)-k))
    return [Box(f.scope[:k], _down(a*lo), _up(a*hi), f.owners),
            Box(f.scope[k:], b, b, ())], detail


def split_state(state, max_log_range=.02, min_scope=2):
    """Positive low-rank factor replacements with uniform multiplicative residual boxes."""
    if not math.isfinite(max_log_range) or max_log_range<0 or type(min_scope)!=int or min_scope<2:
        raise ValueError("invalid compression controls")
    meter = _Meter(state)
    factors, trials = [], []
    for f in state.factors:
        if len(f.scope)<min_scope:
            factors.append(f)
            continue
        split, detail = _split_one(f, meter, max_log_range)
        factors.extend(split if split is not None else [f])
        trials.append(detail)
    return state.updated(factors, op="bounded_rank_one_split",
                         detail=dict(trials=trials, max_log_range=max_log_range, min_scope=min_scope),
                         work=meter.work, peak_entries=meter.peak_entries)


def simplify(state, max_log_range=.02):
    """Resolve the bracketing factorizations after attempting positive rank-one splits."""
    out = split_state(state, max_log_range).finish()
    out.update(basis="outward_low_rank_residual_sandwich")
    return out


def _draw(blocks, size, rng):
    bits = {}
    for scope, counts in blocks:
        uniform = rng.integers(DEN, size=size, dtype=np.int64)
        ints = np.searchsorted(np.cumsum(counts.flat), uniform, side="right")
        for j,v in enumerate(reversed(scope)):
            bits[v] = (ints >> j) & 1
    return bits


def _sum_bound(a, upper):
    values = np.asarray(a).ravel()
    outward = _up if upper else _down
    while values.size > 1:
        even = values.size//2*2
        merged = outward(values[:even:2] + values[1:even:2])
        values = np.r_[merged, values[-1:]] if even<values.size else merged
    return float(values[0])


def _mass_probability(low, high):
    from fractions import Fraction
    from .saw_counting import _float_interval
    lows = list(map(lambda x:Fraction(float(x)),low))
    highs = list(map(lambda x:Fraction(float(x)),high))
    pairs = []
    for i,(l,h) in enumerate(zip(lows,highs)):
        other_hi = sum(highs)-h
        other_lo = sum(lows)-l
        pairs.append(_float_interval(l/(l+other_hi) if l else Fraction(0),
                                     h/(h+other_lo) if h else Fraction(0)))
    return [p[0] for p in pairs], [p[1] for p in pairs]


def importance(state, ref, draws=128, seed=0):
    """Stratify the queried spins, integrate them jointly on each retained proposal draw.

    Fixed-size simultaneous Hoeffding bounds assume iid uniform random bits.
    Every weight is outward from the actual post-elimination factor tables.
    """
    if type(draws)!=int or not 2<=draws<=100000 or type(seed)!=int or seed<0:
        raise ValueError("invalid fixed-size draw budget or seed")
    meter = _Meter(state, ref.work, ref.peak_entries)
    free = tuple(v for v in state.remaining if v not in state.query)
    blocks = ref.restrict(free)
    residual = _assign_proposal(state.factors, blocks, meter)
    sectors = list(product((0,1), repeat=len(state.query)))
    cells = len(sectors)
    rng = np.random.default_rng(seed)
    cap = state.max_entries
    batch = min(draws, max(1,cap//max(1,len(free))), 64)
    sectors_lo, sectors_hi, meanw, strels = [], [], [], []
    # Per sector Hoeffding error is 0.05/cells; no independence of sectors needed.
    ctx = Context(prec=50, rounding=ROUND_CEILING)
    log_arg = ctx.next_plus(ctx.ln(Decimal(40*cells)))
    factor = outward_float(ctx.next_plus(ctx.sqrt(ctx.divide(log_arg,Decimal(2*draws)))),True)
    params = []
    for values in sectors:
        fixed = dict(zip(state.query,values))
        tables = []
        minimum = maximum = 1.
        for f in residual:
            idx = tuple(fixed.get(v, slice(None)) for v in f.scope)
            lo, hi = f.lo[idx], f.hi[idx]
            meter.charge(2*lo.size + 2, lo.size)
            minimum = float(_down(minimum*float(np.min(lo))))
            maximum = float(_up(maximum*float(np.max(hi))))
            tables.append((tuple(v for v in f.scope if v not in fixed),lo,hi))
        params.append((tables,minimum,maximum))
    sums = np.zeros((cells,2))
    # Store pointwise moment sums for reporting empirical dispersion only.
    means = np.zeros(cells)
    m2 = np.zeros(cells)
    for offset in range(0,draws,batch):
        count = min(batch,draws-offset)
        meter.charge(count*(len(blocks)+len(free)+cells*(4+len(residual)*3)),
                     max(count,count*len(free)))
        x = _draw(blocks, count, rng)
        for i,(tables,_,_) in enumerate(params):
            l, h = np.ones(count), np.ones(count)
            for scope,lo,hi in tables:
                idx = tuple(x[v] for v in scope)
                l = _down(l * lo[idx])
                h = _up(h * hi[idx])
            sums[i,0] = _down(sums[i,0]+_sum_bound(l,False))
            sums[i,1] = _up(sums[i,1]+_sum_bound(h,True))
            mid = .5*l + .5*h
            mean = np.mean(mid)
            delta = mean-means[i]
            means[i] += delta*count/(offset+count)
            m2[i] += float(np.sum((mid-mean)**2)) + delta**2*offset*count/(offset+count)
    for i,(_,minimum,maximum) in enumerate(params):
        radius = float(_up(_up(maximum-minimum)*factor))
        l = max(minimum,float(_down(_down(sums[i,0]/draws)-radius)))
        h = min(maximum,float(_up(_up(sums[i,1]/draws)+radius)))
        sectors_lo.append(l)
        sectors_hi.append(h)
        meanw.append(float(means[i]))
        strels.append(float(np.sqrt(m2[i]/(draws-1))/means[i]))
    if state.query:
        lower, upper = _mass_probability(sectors_lo, sectors_hi)
        estimate = (np.asarray(meanw)/sum(meanw)).tolist()
        kind = "marginal"
    else:
        # Positive deterministic minima persist for the finite Ising instances.
        if min(sectors_lo)<=0:
            raise ArithmeticError("importance weight lower range underflow")
        c = Context(prec=50)
        lower = outward_float(c.next_minus(c.ln(Decimal.from_float(sectors_lo[0]))),False)
        upper = outward_float(c.next_plus(c.ln(Decimal.from_float(sectors_hi[0]))),True)
        estimate = math.log(meanw[0])
        kind = "logz"
    return dict(kind=kind, query=list(state.query), lower=lower, upper=upper, estimate=estimate,
                target=state.target, basis="simultaneous_hoeffding_fixed_iid", confidence=.95,
                work=state.work+meter.work, peak_entries=max(state.peak_entries,meter.peak_entries),
                diagnostics=dict(draws=draws, seed=seed, family=ref.family, prep_work=ref.work,
                    integrated_query_spins=list(state.query), sampled_variables=len(free),
                    weight_cv=strels, sector_sample_means=meanw, sector_intervals=list(zip(sectors_lo,sectors_hi)),
                    support=[(l,h) for _,l,h in params], proposal_digest=digest(ref.to_dict()),
                    assumption="independent uniform bits; recorded seeded pseudorandom numerical trial"))


def _require_factorwise_target(state):
    # A pair of pointwise bracketing products can enclose every assignment
    # without specifying any single factorization on the reduced scopes.
    for event in state.events:
        if event["op"] in ("eliminate","eliminate_sliced","gauge","positive_reference_residual",
                           "for_query","structural_planning","bucket_decision","measure_switch","inspect_partition","measure_query_switch","measure_envelope"):
            continue
        if event["op"] in ("rank_gate","guard_rank") and event["detail"].get("accepted") is False:
            continue
        if event["op"]=="bounded_rank_one_split" and not any(
                row.get("accepted") for row in event["detail"]["trials"]):
            continue
        if event["op"]=="rank_split" and event["detail"].get("exact_residual_table") is True:
            continue
        raise ValueError("a sandwich or an unverified surrogate does not specify factorwise target conditionals")


def gibbs(state, sweeps=32, seed=0):
    """Finite deterministic-scan Gibbs chain and exact conditional measurement in float64."""
    if not state.query:
        raise ValueError("ordinary Gibbs samples do not estimate log Z")
    if type(sweeps)!=int or not 2<=sweeps<=100000 or type(seed)!=int or seed<0:
        raise ValueError("invalid Gibbs sweep count or seed")
    _require_factorwise_target(state)
    meter = _Meter(state)
    burn = sweeps//4
    rng = np.random.default_rng(seed)
    nodes = state.remaining
    meter.charge(sum(f.lo.size for f in state.factors),max(f.lo.size for f in state.factors))
    rows = [(f.scope,_mid_logs(f)) for f in state.factors]
    incident = {v:[(s,z) for s,z in rows if v in s] for v in nodes}
    relevant = [(s,z) for s,z in rows if any(v in s for v in state.query)]
    x = {v:0 for v in nodes}
    assignments = list(product((0,1), repeat=len(state.query)))
    acc = np.zeros(len(assignments))
    first = np.zeros_like(acc); second = np.zeros_like(acc)
    flip_count = 0
    for t in range(burn+sweeps):
        meter.charge(2*sum(len(fs) for fs in incident.values()) +
                     (len(assignments)*(1+len(relevant)) if t>=burn else 0),len(assignments))
        for v in nodes:
            old = x[v]
            logs = []
            for val in (0,1):
                x[v]=val
                logs.append(sum(z[tuple(x[a] for a in scope)] for scope,z in incident[v]))
            p = np.exp(logs[1]-np.logaddexp(*logs))
            x[v] = int(rng.random()<p)
            flip_count += old!=x[v]
        if t>=burn:
            original = [x[v] for v in state.query]
            logits = []
            for val in assignments:
                x.update(zip(state.query,val))
                logits.append(sum(z[tuple(x[a] for a in scope)] for scope,z in relevant))
            x.update(zip(state.query,original))
            conditioned = np.exp(logits-logsumexp(logits))
            acc += conditioned
            (first if t-burn<sweeps//2 else second)[:] += conditioned
    return dict(kind="marginal", query=list(state.query), lower=None, upper=None,
                estimate=(acc/sweeps).tolist(), basis="empirical_collapsed_gibbs",
                work=state.work+meter.work, peak_entries=max(state.peak_entries,meter.peak_entries),
                target=state.target, diagnostics=dict(sweeps=sweeps, burn=burn, seed=seed,
                transition_flip_rate=flip_count/(len(nodes)*(burn+sweeps)),
                first_half=(first/(sweeps//2)).tolist(), second_half=(second/(sweeps-sweeps//2)).tolist(),
                conditional_query_measurement=True, rounding="float64 midpoint transition kernels"))


def _cross_influence(f, v, w, meter):
    """Maximum binary conditional TV for a change of w through this one factor."""
    i, j = f.scope.index(v), f.scope.index(w)
    meter.charge(12*f.lo.size + 1, f.lo.size)
    l = np.moveaxis(f.lo, (i,j), (0,1))
    h = np.moveaxis(f.hi, (i,j), (0,1))
    def odds(a,b,c,d):
        numerator = _up(h[a,b]*h[c,d])
        denominator = _down(l[a,d]*l[c,b])
        if np.any(denominator<=0):
            return math.inf
        return float(np.max(_up(numerator/denominator)))
    # R bounds exp(|mixed log difference|) uniformly over other arguments.
    r = max(1., odds(0,0,1,1), odds(0,1,1,0))
    if not math.isfinite(r):
        return 1.
    # max sigmoid(x+log R)-sigmoid(x) = 1 - 2/(1+sqrt(R)).
    c = Context(prec=45,rounding=ROUND_CEILING)
    root = c.next_plus(c.sqrt(Decimal.from_float(r)))
    denom = c.add(1,root)
    lower_ctx = Context(prec=45,rounding="ROUND_FLOOR")
    return min(1.,outward_float(c.subtract(1,lower_ctx.divide(2,denom)),True))


def screened_finish(state, radius=2, iterations=24):
    """Certify a conditional patch through the actual post-VE single-site influences.

    Compare two exterior assignments coupled through common random-site heat-bath
    updates. Each site's stationary disagreement is bounded by the sum of its
    neighboring influences times disagreements. An exterior disagreement is at most
    one. Iteration from all ones gives a finite upper bound even when inconclusive.
    """
    from dataclasses import replace
    if (not state.query or type(radius)!=int or not 0<=radius<=32 or
        type(iterations)!=int or not 0<=iterations<=256):
        raise ValueError("screening requires protected marginals and finite radius/iteration controls")
    _require_factorwise_target(state)
    meter = _Meter(state)
    adj = {v:set() for v in state.remaining}
    for f in state.factors:
        meter.charge(len(f.scope)**2)
        for v in f.scope:
            adj[v].update(set(f.scope)-{v})
    core = set(state.query)
    frontier = core.copy()
    for _ in range(radius):
        frontier = {u for v in frontier for u in adj[v]}-core
        meter.charge(sum(len(adj[v]) for v in core))
        core.update(frontier)
        if not frontier:
            break
    inside = tuple(sorted(core))
    coeff = {v:{} for v in inside}
    factors=[]
    for f in state.factors:
        kept = tuple(v for v in f.scope if v in core)
        if not kept:
            continue
        # Fix each exterior bit to zero. Factors with no core site are constants of
        # this one conditional distribution and are absent from the marginal calculation.
        idx = tuple(slice(None) if v in core else 0 for v in f.scope)
        meter.charge(2*(1<<len(kept)),1<<len(kept))
        factors.append(Box(kept, f.lo[idx], f.hi[idx], f.owners))
        if core == set(state.remaining):
            continue
        for a,v in enumerate(f.scope):
            for w in f.scope[a+1:]:
                if v not in core and w not in core:
                    continue
                c = _cross_influence(f,v,w,meter)
                for center,neighbor in ((v,w),(w,v)):
                    if center in core:
                        slot = coeff[center]
                        slot[neighbor] = min(1., float(_up(slot.get(neighbor,0.)+c)))
    delta = dict.fromkeys(inside,0. if core==set(state.remaining) else 1.)
    if core!=set(state.remaining):
        for _ in range(iterations):
            meter.charge(sum(1+2*len(row) for row in coeff.values()))
            new = {}
            for v,row in coeff.items():
                t = 0.
                for w,x in row.items():
                    t = float(_up(t+_up(x*delta.get(w,1.))))
                new[v] = min(delta[v],t)
            delta = new
    # Keep a separate conditional identity. No checkpoint made from reduced scopes
    # purports to be a globally substitutable factor model.
    patch = replace(state, factors=tuple(factors),work=state.work+meter.work,
                    peak_entries=max(state.peak_entries,meter.peak_entries))
    exact = patch.finish()
    margin=0.
    for v in state.query:
        margin = min(1.,float(_up(margin+delta[v])))
    lo,hi=exact["lower"], exact["upper"]
    return dict(kind="marginal",query=list(state.query),target=state.target,
                lower=np.maximum(0.,np.nextafter(np.array(lo)-margin,-np.inf)).tolist(),
                upper=np.minimum(1.,np.nextafter(np.array(hi)+margin,np.inf)).tolist(),
                basis="uniform_post_elimination_patch_comparison",work=exact["work"],
                peak_entries=exact["peak_entries"],diagnostics=dict(core=list(inside),radius=radius,
                exterior_reference_bit=0,iterations=iterations,comparison_margin=margin,
                local_lower=lo,local_upper=hi,query_disagreements=[delta[v] for v in state.query],
                input_factor_count=len(state.factors),largest_input_scope=max(len(f.scope) for f in state.factors)))


def _component(nodes, edges, x, open_edges, pivot):
    links = {v:[] for v in nodes}
    for (u,v),opened in zip(edges,open_edges):
        if opened and x[u]==x[v]:
            links[u].append(v)
            links[v].append(u)
    component,stack = {pivot},[pivot]
    while stack:
        for v in links[stack.pop()]:
            if v not in component:
                component.add(v)
                stack.append(v)
    return component


def _conditional(table_rows, x, block):
    choices = list(product((0,1),repeat=len(block)))
    old = tuple(x[v] for v in block)
    logs = []
    for k in choices:
        x.update(zip(block,k))
        logs.append(sum(z[tuple(x[v] for v in s)] for s,z in table_rows))
    x.update(zip(block,old))
    return choices,np.exp(logs-logsumexp(logs))


def transitions(state, family, ref=None, sweeps=48, seed=0):
    """Block heat-bath, independence MH or ferromagnetic spin-cluster transitions."""
    _require_factorwise_target(state)
    if (family not in ("block_gibbs","independence_mh","cluster") or not state.query or
            type(sweeps)!=int or not 2<=sweeps<=100000 or type(seed)!=int or seed<0):
        raise ValueError("invalid transition family, observable or budget")
    if family=="cluster":
        state.require_pairwise()
    guided = family!="cluster"
    if guided and ref is None:
        raise ValueError("kernel requires a normalized block proposal or block geometry")
    meter = _Meter(state,ref.work if guided else 0,ref.peak_entries if guided else 0)
    meter.charge(4*sum(f.lo.size for f in state.factors),max(f.lo.size for f in state.factors))
    rows = [(f.scope,_mid_logs(f)) for f in state.factors]
    measure = [(s,z) for s,z in rows if set(s).intersection(state.query)]
    nodes = state.remaining
    if guided:
        blocks=ref.restrict(nodes)
        incident={b:[(s,z) for s,z in rows if set(s).intersection(b)] for b,_ in blocks}
    if family=="cluster":
        h, interaction=project(Graph([Factor(s,z) for s,z in rows]))
        if any(j<0 for j in interaction.values()):
            exc=ValueError("cluster control requires ferromagnetic couplings")
            exc.work=state.work+meter.work
            exc.peak_entries=max(state.peak_entries,meter.peak_entries)
            raise exc
        edges=tuple(interaction)
        probs=-np.expm1(-2*np.asarray(list(interaction.values())))
    def excess(x):
        return (sum(z[tuple(x[v] for v in s)] for s,z in rows) -
                sum(math.log(a[tuple(x[v] for v in s)]/DEN) for s,a in blocks))
    rng=np.random.default_rng(seed)
    x=dict.fromkeys(nodes,0)
    obs=np.zeros(1<<len(state.query))
    accepted=proposals=0
    burn=sweeps//4
    for t in range(burn+sweeps):
        if family=="block_gibbs":
            for scope,_ in blocks:
                meter.charge((1<<len(scope))*(len(incident[scope])+1),1<<len(scope))
                options,p=_conditional(incident[scope],x,scope)
                new=options[rng.choice(len(p),p=p)]
                accepted+=new!=tuple(x[v] for v in scope)
                proposals+=1
                x.update(zip(scope,new))
        elif family=="independence_mh":
            meter.charge(2*(len(rows)+len(blocks))+len(nodes))
            y={v:int(z[0]) for v,z in _draw(blocks,1,rng).items()}
            if math.log1p(-rng.random())<min(0.,excess(y)-excess(x)):
                accepted+=1
                x=y
            proposals+=1
        else:
            meter.charge(3*len(edges)+len(nodes),max(len(edges),len(nodes)))
            pivot=nodes[rng.integers(len(nodes))]
            comp=_component(nodes,edges,x,rng.random(len(edges))<probs,pivot)
            # The Wolff proposal is reversible for the zero-field bonds. Apply
            # a second MH acceptance for the original fields of this component.
            log_ratio=-2*sum(h[v]*(2*x[v]-1) for v in comp)
            if math.log1p(-rng.random())<min(0.,log_ratio):
                for v in comp:
                    x[v]=1-x[v]
                accepted+=1
            proposals+=1
        if t>=burn:
            meter.charge((1<<len(state.query))*(1+len(measure)),1<<len(state.query))
            _,p=_conditional(measure,x,state.query)
            obs+=p
    return dict(kind="marginal",query=list(state.query),basis="empirical_"+family,
                target=state.target,lower=None,upper=None,estimate=(obs/sweeps).tolist(),
                work=state.work+meter.work,peak_entries=max(state.peak_entries,meter.peak_entries),
                diagnostics=dict(sweeps=sweeps,burn=burn,seed=seed,proposals=proposals,
                                 accept_or_block_change_fraction=accepted/proposals,
                                 conditional_query_measurement=True))


def annealed(state,q,draws=16,levels=4,seed=0):
    """Existing AIS bridge kernel on a positive reduced model, empirical logZ."""
    from .hybrid.block_reference import BlockForest
    from .hybrid.inference import ais
    from .workflow import Budget
    from .workflow_factors import Meter
    if type(draws)!=int or not 2<=draws<=8192 or type(levels)!=int or not 2<=levels<=64 or type(seed)!=int or seed<0:
        raise ValueError("invalid AIS bridge settings")
    _require_factorwise_target(state)
    blocks=q.restrict(state.remaining)
    q0=BlockForest(state.remaining,[(s,(),a.reshape(1,-1)) for s,a in blocks],0.)
    graph=Graph([Factor(f.scope,(np.log(f.lo)+np.log(f.hi))*.5) for f in state.factors])
    m=Meter(Budget(max_work=state.max_work,max_entries=state.max_entries))
    m.charge(state.work+q.work,max(state.peak_entries,q.peak_entries))
    m.charge(sum(f.logv.size*4 for f in graph.factors) + sum(3*a.size for _,a in blocks))
    residual=q0.residual(graph)
    out=ais(q0,residual,draws,levels,seed,m)
    return dict(estimate=out["logz"],kind="logz",basis=("empirical_AIS_four_bridges" if levels==4 else "empirical_AIS"),
                work=m.work,peak_entries=m.peak_entries,lower=None,upper=None,diagnostics=out)
