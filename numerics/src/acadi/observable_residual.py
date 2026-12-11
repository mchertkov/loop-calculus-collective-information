"""Observable-specific positive residual bounds on a factorwise valid VE checkpoint."""

from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations
from time import perf_counter

import numpy as np

from .query_envelope import event_bounds, normalized_cells, select_factor, split
from .saw_counting import _float_interval
from .trajectory_corrections import _Meter, _cross_influence, _require_factorwise_target
from .trajectory_program import planned
from .trajectory_state import Box, State, _product, _widen
from .workflow import digest


@dataclass(frozen=True)
class Residual:
    original: Box
    reference: State  # positive State; its normalized law is q
    compact: tuple
    sector: State  # independent pointwise lower/upper replacement
    lower: np.ndarray
    upper: np.ndarray
    method: str

    @property
    def ratio(self):
        return Fraction(float(self.upper.max())) / Fraction(float(self.lower.min()))


def _prepare(state, scope, fit):
    f = select_factor(state, scope)
    if fit == "flat":
        rest = [b for b in state.factors if b is not f]
        retained = {v for b in rest for v in b.scope}
        ones = np.ones(2)
        compact = (
            Box((), 1.0, 1.0, f.owners),
            *(Box((v,), ones, ones, ()) for v in f.scope if v not in retained),
        )
        boxes = (*rest, *compact)
        sec = (*rest, Box((), f.lo.min(), f.hi.max(), f.owners), *compact[1:])
        fitted = state
    else:
        fitted = split(state, fit, scope=f.scope)
        left, right = fitted.factors[-2:]
        # The selected binary64 midpoint is an exact dyadic proposal coefficient.
        mid = left.lo * 0.5 + left.hi * 0.5
        compact = (Box(left.scope, mid, mid, left.owners), right)
        boxes = (*fitted.factors[:-2], *compact)
        sec = fitted.factors
    work = 12 * f.lo.size + sum(b.lo.size for b in compact) + len(state.factors)
    fitted.check(work, f.lo.size)
    l, h = _product(compact, f.scope)
    rl = _widen(f.lo / h, False)
    rh = _widen(f.hi / l, True)
    # Start from the original factorwise model; the bracket is a separate track.
    args = (dict(scope=f.scope, method=fit), fitted.work - state.work + work, fitted.peak_entries)
    ref = state._advance(boxes, "observable_reference", *args)
    ref = replace(
        ref,
        target=digest(["compact-law", state.target, fit, f.scope, [b.record() for b in compact]]),
    )
    sector = state._advance(sec, "observable_sector_bracket", *args)
    return Residual(f, ref, compact, sector, rl, rh, fit)


def prepare(state, scope=None, fit="mean"):
    """Issue an explicit F/Fhat table from an authenticated factorwise state."""
    _require_factorwise_target(state)
    if not state.query or fit not in ("flat", "mean", "lp", "svd", "bp", "fractional", "row"):
        raise ValueError("a positive marginal and supported factor fit are required")
    return _prepare(state, scope, fit)


class InfluenceCache:
    """Process-local store of issued bounds. Only the verifier publishes entries."""

    def __init__(self):
        self._issued = {}

    def __len__(self):
        return len(self._issued)


def _influence_key(state, scope, iterations):
    # A field can change any one-site conditional level, but the supremum of
    # its log-odds shift under a neighbor flip is uniform in all unary fields.
    relevant = [(f.scope, f.lo.tolist(), f.hi.tolist()) for f in state.factors if len(f.scope) > 1]
    return digest(["conditional-disagreement-v1", sorted(state.query), scope, iterations, relevant])


def coupling(state, scope, iterations=16, cache=None):
    """Bound joint conditional TV uniformly over pairs of query assignments."""
    if type(iterations) is not int or not 0 <= iterations <= 128:
        raise ValueError("invalid coupling horizon")
    meter = _Meter(state)
    if set(scope) & set(state.query):
        return 1.0, 0, dict(overlap=True)
    key = None
    if cache is not None:
        if not isinstance(cache, InfluenceCache):
            raise ValueError("expected a verifier-owned influence cache")
        meter.charge(sum(1 + 2 * f.lo.size for f in state.factors if len(f.scope) > 1))
        key = _influence_key(state, scope, iterations)
        if key in cache._issued:
            return cache._issued[key], meter.work, dict(hit=True, key=key)
    nodes = state.remaining
    pos = {v: i for i, v in enumerate(nodes)}
    coeff = [{} for _ in nodes]
    for f in state.factors:
        meter.charge(len(f.scope) + 1)
        for v, w in combinations(f.scope, 2):
            c = _cross_influence(f, v, w, meter)
            for a, b in ((pos[v], pos[w]), (pos[w], pos[v])):
                coeff[a][b] = min(1.0, float(np.nextafter(coeff[a].get(b, 0.0) + c, np.inf)))
    # Group rows by neighbor position for vectorized, explicitly rounded sums.
    groups = []
    for k in range(max(map(len, coeff), default=0)):
        pairs = [(i, *list(row.items())[k]) for i, row in enumerate(coeff) if len(row) > k]
        groups.append(
            tuple(np.asarray(x, dtype=int if j < 2 else float) for j, x in enumerate(zip(*pairs)))
        )
    free = np.array([v not in state.query for v in nodes])
    x = np.ones(len(nodes))
    for _ in range(iterations):
        meter.charge(len(nodes) + 2 * sum(map(len, coeff)))
        y = np.zeros(len(nodes))
        for a, b, c in groups:
            y[a] = np.nextafter(y[a] + np.nextafter(c * x[b], np.inf), np.inf)
        x[free] = np.minimum(x[free], y[free])
    value = min(Fraction(1), sum(Fraction(x[pos[v]]) for v in scope))
    d = _float_interval(value, value)[1]
    if cache is not None:
        cache._issued[key] = d
    return (
        d,
        meter.work,
        dict(
            hit=False,
            key=key,
            iterations=iterations,
            max_row_sum=max(sum(row.values()) for row in coeff),
        ),
    )


def joint_table(state, scope):
    """Directed unnormalized q(Q,S) masses; query and scope can overlap."""
    axes = tuple(sorted(set(scope) | set(state.query)))
    base = replace(state, query=axes)
    size = 1 << len(axes)
    base.check(0, size)
    base = base._advance(
        base.factors, "joint_order", {}, sum(len(f.scope) ** 2 for f in base.factors), 0
    )
    end = base.eliminate_sliced(base.minfill())
    extra = 2 * size * max(1, len(end.factors))
    end.check(extra, size)
    l, h = _product(end.factors, axes)
    return axes, l, h, end.work + extra, max(end.peak_entries, size)


def conditional_statistics(r, *, include_marginal=False):
    """Direct conditional TV and conditional residual means under each event/complement."""
    state = r.reference
    scope = r.original.scope
    n = 1 << len(state.query)
    m = 1 << len(scope)
    state.check(0, n * m)  # Event-by-support array includes incompatible overlapping assignments.
    axes, lo, hi, work, peak = joint_table(state, scope)
    peak = max(peak, n * m)
    cost = 32 * n * lo.size
    replace(state, work=work, peak_entries=peak).check(cost, n * m)
    shape = (n, m)
    lower = np.full(shape, Fraction(0), dtype=object)
    upper = lower.copy()
    qi = [axes.index(v) for v in state.query]
    si = [axes.index(v) for v in scope]

    def index(bits, positions):
        z = 0
        for i in positions:
            z = 2 * z + bits[i]
        return z

    for bits in np.ndindex(lo.shape):
        ij = index(bits, qi), index(bits, si)
        lower[ij] += Fraction(lo[bits])
        upper[ij] += Fraction(hi[bits])
    rl = [Fraction(x) for x in r.lower.flat]
    rh = [Fraction(x) for x in r.upper.flat]
    ds = []
    means = []
    laws = []
    for j in range(n):
        cond = []
        er = []
        for mask in ([j], [k for k in range(n) if k != j]):
            l = lower[mask].sum(axis=0)
            h = upper[mask].sum(axis=0)
            ls = sum(l)
            hs = sum(h)
            p = [
                (a / (a + hs - b), b / (b + ls - a)) if b else (Fraction(0), Fraction(0))
                for a, b in zip(l, h)
            ]
            cond.append(p)
            er.append(
                (
                    max(min(rl), sum(x * a for x, (a, b) in zip(rl, p))),
                    min(max(rh), sum(x * b for x, (a, b) in zip(rh, p))),
                )
            )
        tv = min(Fraction(1), sum(max(abs(b - c), abs(a - e)) for (a, b), (c, e) in zip(*cond)) / 2)
        ds.append(_float_interval(tv, tv)[1])
        means.append(er)
        laws.append(cond)
    result = ds, means, laws, work + cost, peak
    if include_marginal:
        extra = 4 * n * m + 8 * n * n
        replace(state, work=work + cost, peak_entries=peak).check(extra, n * m)
        cells = normalized_cells(lower.sum(axis=1), upper.sum(axis=1))
        return ds, means, laws, work + cost + extra, peak, cells
    return result


def probability_box(lo, hi, ratio, d):
    """The odds multiplier is between 1/B and B. Covers q=0 and q=1."""
    k = Fraction(ratio)
    tv = Fraction(d)
    if k < 1 or not 0 <= tv <= 1:
        raise ValueError("invalid residual ratio or TV")
    return event_bounds(lo, hi, 1 + (k - 1) * tv)


def _simplex(pairs):
    l, h = [list(map(Fraction, t)) for t in zip(*pairs)]
    if any(a > b for a, b in zip(l, h)) or sum(l) > 1 or sum(h) < 1:
        raise ArithmeticError("empty joint probability enclosure")
    result = [_float_interval(max(a, 1 - sum(h) + b), min(b, 1 - sum(l) + a)) for a, b in zip(l, h)]
    if any(a > b for a, b in result):
        raise ArithmeticError("empty joint probability enclosure")
    return tuple(map(list, zip(*result)))


def certify(
    state,
    positions,
    scope=None,
    fit="mean",
    method="coupling",
    iterations=16,
    *,
    cache=None,
    extra_scopes=(),
):
    """Correct a compact reference in reverse replacement order, with fresh influence at every step."""
    fused = method in ("joint_fused", "conditional_fused")
    if (fused or method in ("sector", "complete")) and extra_scopes:
        raise ValueError("single replacement required")
    if not fused and method not in (
        "sector",
        "complete",
        "uniform",
        "coupling",
        "joint",
        "conditional",
    ):
        raise ValueError("unknown residual certificate")
    start = perf_counter()
    first = prepare(state, scope, fit)
    layers = [first]
    for other in extra_scopes:
        layers.append(_prepare(layers[-1].reference, other, fit))
    r = layers[-1]
    s = r.reference
    prep = s.work - state.work
    prep_time = perf_counter() - start
    if method == "sector":
        s = r.sector
    if method == "complete":
        # Multiply the compact factors back into each residual entry, keeping rounding.
        l, h = _product(r.compact, r.original.scope)
        table = Box(
            r.original.scope,
            _widen(l * r.lower, False),
            _widen(h * r.upper, True),
            r.original.owners,
        )
        rest = [f for f in s.factors if all(f is not b for b in r.compact)]
        s = s._advance((*rest, table), "resolve_ratio", {}, 6 * r.lower.size, r.lower.size)
    start_solve = perf_counter()
    if fused:
        joint_d, joint_means, _, spent, peak, cells = conditional_statistics(
            r, include_marginal=True
        )
        base = dict(
            lower=[x for x, y in cells], upper=[y for x, y in cells], work=spent, peak_entries=peak
        )
    else:
        base = planned(s, positions, try_fill_first=True).finish()
    solve_time = perf_counter() - start_solve
    work = base["work"]
    peak = base["peak_entries"]
    lower, upper = base["lower"], base["upper"]
    chain = []
    bounds = [Fraction(1)] * len(lower)
    proof_start = perf_counter()
    basework = work
    for layer in reversed(layers):
        q = replace(layer.reference, work=work, peak_entries=peak)
        layer = replace(layer, reference=q)
        ds = None
        info = {}
        means = None
        if method == "coupling":
            d, w, info = coupling(q, layer.original.scope, iterations, cache)
            ds = [d] * len(lower)
            work += w
        elif fused:
            ds, means = joint_d, joint_means
        elif method in ("joint", "conditional"):
            ds, means, _, work, peak = conditional_statistics(layer)
        elif method == "uniform":
            ds = [1.0] * len(lower)
        ratio = layer.ratio
        if ds is not None:
            cost = 12 * len(lower) ** 2
            replace(q, work=work, peak_entries=peak).check(cost, peak)
            work += cost
            if method in ("conditional", "conditional_fused"):
                pairs = []
                for l, h, ((a, b), (c, e)) in zip(lower, upper, means):
                    l, h = Fraction(l), Fraction(h)
                    pairs.append(
                        _float_interval(
                            l * a / (l * a + (1 - l) * e), h * b / (h * b + (1 - h) * c)
                        )
                    )
            else:
                pairs = [probability_box(l, h, ratio, d) for l, h, d in zip(lower, upper, ds)]
            lower, upper = _simplex(pairs)
            bounds = [b * (1 + (ratio - 1) * Fraction(d)) for b, d in zip(bounds, ds)]
        chain.append(
            dict(
                scope=layer.original.scope,
                reference_target=layer.reference.target,
                fit=fit,
                ratio=_float_interval(ratio, ratio)[1],
                residual_min=float(layer.lower.min()),
                residual_max=float(layer.upper.max()),
                d=ds,
                conditional_means=(
                    [[list(_float_interval(a, b)) for a, b in pair] for pair in means]
                    if means
                    else None
                ),
                **info,
            )
        )
    return dict(
        kind="marginal",
        query=list(state.query),
        target=state.target,
        basis="observable_residual_" + method,
        lower=lower,
        upper=upper,
        base_cells=list(zip(base["lower"], base["upper"])),
        reference_cells=(
            None if method in ("sector", "complete") else list(zip(base["lower"], base["upper"]))
        ),
        layers=chain,
        cumulative_odds_ratio=[_float_interval(k, k)[1] for k in bounds],
        work=work,
        peak_entries=peak,
        costs=dict(
            prefix=state.work,
            representation=prep,
            contraction=basework - state.work - prep,
            certification=work - basework,
        ),
        timings=dict(
            representation=prep_time,
            contraction=solve_time,
            certification=perf_counter() - proof_start,
        ),
    )
