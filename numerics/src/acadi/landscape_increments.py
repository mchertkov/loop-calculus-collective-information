"""Directed partition increments and transfer of a retained boundary law."""
from dataclasses import dataclass, field
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
from itertools import product
import math
from types import MappingProxyType

from .factors import order_minfill
from .hybrid.verified import PRECISION, _binary64, _eliminated_factors, _log_bounds, _table_product
from .stage2.enclosure import ONE, ZERO, outward_float
from .workflow import digest
from .workflow_executor import validate_model
from .workflow_factors import BudgetExceeded, Scope


def _contexts():
    return Context(prec=PRECISION, rounding=ROUND_FLOOR), Context(prec=PRECISION, rounding=ROUND_CEILING)


def _edges(model):
    return {tuple(sorted((int(i), int(j)))): float(jval) for i, j, jval in model.edges}


def model_fingerprint(model):
    """Labeled original factors, independent of edge order, orientation and numerical metadata."""
    def code(x):
        return (0.0 if x == 0 else float(x)).hex()
    return digest(["binary64-ising-v1", model.n, [code(v) for v in model.fields],
                   [[*ij, code(v)] for ij, v in sorted(_edges(model).items())]])


def _scope(nodes, n):
    nodes = tuple(nodes)
    if any(type(i) is not int or not 0 <= i < n for i in nodes) or len(set(nodes)) != len(nodes):
        raise ValueError("expected distinct integer variable labels")
    return tuple(sorted(nodes))


@dataclass(frozen=True)
class JointLaw:
    source: str
    scope: tuple
    probabilities: MappingProxyType
    logz: tuple
    origin: str


class Knowledge:
    """Per-exploration cache with exact content keys and topology-only orders."""

    def __init__(self):
        self.joints = {}
        self.orders = {}
        self.cells = 0
        self.order_cells = 0
        self.numeric_hits = 0
        self.structural_hits = 0
        self.transported = 0

    def remember(self, law, cap):
        key = law.source, law.scope
        if key not in self.joints and self.cells + self.order_cells + len(law.probabilities) <= cap:
            self.joints[key] = law
            self.cells += len(law.probabilities)


def _normalize(weights, down, up):
    total_lo = total_hi = ZERO
    for lo, hi in weights.values():
        total_lo = down.add(total_lo, lo)
        total_hi = up.add(total_hi, hi)
    probabilities = {bits: (max(ZERO, down.divide(lo, total_hi)), min(ONE, up.divide(hi, total_lo)))
                     for bits, (lo, hi) in weights.items()}
    return MappingProxyType(probabilities), (total_lo, total_hi)


def joint_law(model, scope, meter, knowledge=None):
    """Outward VE retaining precisely scope. Also returns the parent's log partition."""
    validate_model(model, meter)
    scope = _scope(scope, model.n)
    source = model_fingerprint(model)
    meter.charge(1, 1 << len(scope))
    if knowledge is not None and knowledge.cells + knowledge.order_cells > meter.budget.max_cache_entries:
        raise BudgetExceeded("retained knowledge exceeds this query's cache budget")
    if knowledge is not None and (source, scope) in knowledge.joints:
        knowledge.numeric_hits += 1
        return knowledge.joints[source, scope]
    edges = sorted(_edges(model))
    key = model.n, tuple(edges), scope
    if knowledge is not None and key in knowledge.orders:
        order = knowledge.orders[key]
        knowledge.structural_hits += 1
    else:
        meter.charge((model.n + len(edges)) ** 2)
        scopes = [Scope((i,)) for i in range(model.n)] + [Scope(ij) for ij in edges]
        order = tuple(order_minfill(scopes, scope))
        if knowledge is not None:
            size = len(order) + 2 * len(edges) + len(scope) + 1
            if knowledge.cells + knowledge.order_cells + size <= meter.budget.max_cache_entries:
                knowledge.orders[key] = order
                knowledge.order_cells += size
    down, up = _contexts()
    reduced = _eliminated_factors(model, order, meter, down, up)
    joint = _table_product(reduced, meter, down, up)
    assert joint.vars == scope
    meter.charge(4 * len(joint.values))
    probabilities, total = _normalize(joint.values, down, up)
    law = JointLaw(source, scope, probabilities, tuple(_log_bounds(*total, down, up)), "directed VE")
    if knowledge is not None:
        knowledge.remember(law, meter.budget.max_cache_entries)
    return law


def spin_moment(law, sites):
    """Interval for one spin or the product of two distinct spins."""
    if len(sites) not in (1, 2) or len(set(sites)) != len(sites):
        raise ValueError("one spin or a distinct pair required")
    axes = [law.scope.index(i) for i in sites]
    lo = hi = ZERO
    down, up = _contexts()
    for bits, (a, b) in law.probabilities.items():
        sign = math.prod(2 * bits[k] - 1 for k in axes)
        if sign == 1:
            lo, hi = down.add(lo, a), up.add(hi, b)
        else:
            lo, hi = down.subtract(lo, b), up.subtract(hi, a)
    return max(ONE.copy_negate(), lo), min(ONE, hi)


def _exp_range(low, high, down, up):
    return down.next_minus(down.exp(low)), up.next_plus(up.exp(high))


def _binary_weights(old, new, down, up):
    a, b = _binary64(old), _binary64(new)
    # The difference of the two original binary64 coefficients may not fit in a float.
    dl, du = down.subtract(b, a), up.subtract(b, a)
    return (_exp_range(du.copy_negate(), dl.copy_negate(), down, up),
            _exp_range(dl, du, down, up))


def binary_log_ratio(old, new, moment):
    """Evaluate cosh(delta)+m sinh(delta) for a certified moment interval in [-1,1]."""
    ml, mu = (v if isinstance(v, Decimal) else Decimal.from_float(float(v)) for v in moment)
    if not (-1 <= ml <= mu <= 1):
        raise ValueError("invalid spin moment interval")
    down, up = _contexts()
    neg, pos = _binary_weights(old, new, down, up)
    def endpoint(m, ctx, k):
        pm = ctx.divide(ctx.subtract(ONE, m), 2)
        pp = ctx.divide(ctx.add(ONE, m), 2)
        return ctx.add(ctx.multiply(pm, neg[k]), ctx.multiply(pp, pos[k]))
    if new < old:
        ml, mu = mu, ml
    return tuple(_log_bounds(endpoint(ml, down, 0), endpoint(mu, up, 1), down, up))


@dataclass(frozen=True)
class Increment:
    parent: str
    child: str
    kind: str
    sites: tuple
    log_ratio: tuple
    parent_logz: tuple
    moment: tuple | None


def _add(left, right):
    down, up = _contexts()
    return (outward_float(down.add(Decimal.from_float(left[0]), Decimal.from_float(right[0])), False),
            outward_float(up.add(Decimal.from_float(left[1]), Decimal.from_float(right[1])), True))


def _vertex_weights(child, sites, down, up):
    spin = child.n - 1
    attached = {u: _binary64(j) for (u, v), j in _edges(child).items() if v == spin}
    table = {}
    for bits in product((0, 1), repeat=len(sites)):
        lo = hi = _binary64(child.fields[spin])
        for label, bit in zip(sites, bits):
            j = attached[label]
            shift = j if bit else j.copy_negate()
            lo, hi = down.add(lo, shift), up.add(hi, shift)
        p = _exp_range(lo, hi, down, up)
        m = _exp_range(hi.copy_negate(), lo.copy_negate(), down, up)
        table[bits] = down.add(p[0], m[0]), up.add(p[1], m[1])
    return table


def _change(parent, child):
    before, after = _edges(parent), _edges(child)
    if child.n < parent.n:
        raise ValueError("vertex removal is outside the addition identity")
    fields = [i for i in range(parent.n) if parent.fields[i] != child.fields[i]]
    existing = {ij: j for ij, j in after.items() if ij[1] < parent.n}
    changed = [ij for ij in before.keys() | existing.keys() if before.get(ij) != existing.get(ij)]
    if child.n == parent.n:
        if len(changed) + len(fields) != 1:
            raise ValueError("one field or one edge transformation required")
        if fields:
            v = fields[0]
            return "field", (v,), (parent.fields[v], child.fields[v])
        ij = changed[0]
        return "coupling", ij, (before.get(ij, 0.), after.get(ij, 0.))
    if changed or fields:
        raise ValueError("an addition must retain every original factor")
    sites = tuple(sorted({u for u, v in after if u < parent.n <= v}))
    return ("vertex" if child.n == parent.n + 1 else "region"), sites, None


def partition_increment(parent, child, meter, *, knowledge=None, retain=None, region_cache=None):
    """Validate the edit and transport a normalized law on retained old spins."""
    validate_model(parent, meter)
    validate_model(child, meter)
    kind, sites, coefficients = _change(parent, child)
    retain = sites if retain is None else _scope(retain, parent.n)
    if not set(sites) <= set(retain):
        raise ValueError("retained law must cover all changed old spins")
    law = joint_law(parent, retain, meter, knowledge)
    axes = tuple(retain.index(v) for v in sites)
    meter.charge((12 + len(retain)) * len(law.probabilities), len(law.probabilities))
    down, up = _contexts()
    moment = None
    if coefficients is not None:
        moment = spin_moment(law, sites)
        log_ratio = binary_log_ratio(*coefficients, moment)
        minus, plus = _binary_weights(*coefficients, down, up)
        factors = {bits: (plus if math.prod(2 * b - 1 for b in bits) == 1 else minus)
                   for bits in product((0, 1), repeat=len(sites))}
    elif kind == "vertex":
        factors = _vertex_weights(child, sites, down, up)
    else:
        from .landscape_regions import verify_region
        region = verify_region(child, tuple(range(parent.n, child.n)), sites, meter, cache=region_cache)
        if not region.complete:
            raise ValueError("growth requires every boundary configuration")
        factors = region.weights
    weights = {}
    for bits, (lo, hi) in law.probabilities.items():
        a, b = factors[tuple(bits[k] for k in axes)]
        weights[bits] = down.multiply(lo, a), up.multiply(hi, b)
    child_prob, total = _normalize(weights, down, up)
    expectation = tuple(_log_bounds(*total, down, up))
    if coefficients is not None:
        log_ratio = max(log_ratio[0], expectation[0]), min(log_ratio[1], expectation[1])
        if log_ratio[0] > log_ratio[1]:
            raise ArithmeticError("moment and joint increment enclosures disagree")
    else:
        log_ratio = expectation
    target = model_fingerprint(child)
    if knowledge is not None:
        new_law = JointLaw(target, retain, child_prob, _add(law.logz, log_ratio), "transport")
        knowledge.remember(new_law, meter.budget.max_cache_entries)
        knowledge.transported += 1
    return Increment(law.source, target, kind, sites, log_ratio, law.logz, moment)


@dataclass
class CertifiedPath:
    """Equal deterministic allocations for the seed and each increment; logZ checkpoints."""
    start: str
    initial: tuple
    steps: int
    tolerance: float
    current: str = field(init=False)
    logz: tuple = field(init=False)
    accumulated: tuple = field(init=False, default=(0., 0.))
    count: int = field(init=False, default=0)

    def __post_init__(self):
        if type(self.steps) is not int or self.steps < 1 or not math.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("positive finite path budget and number of steps required")
        self._check_allocation(self.initial)
        self.logz = self.initial
        self.current = self.start

    def _check_allocation(self, pair):
        a, b = map(Fraction, pair)
        if a > b or (b - a) / 2 > Fraction(self.tolerance) / (self.steps + 1):
            raise ValueError("outside allocated per-step error")

    def advance(self, inc):
        if inc.parent != self.current or self.count >= self.steps:
            raise ValueError("inconsistent lineage or exhausted step budget")
        self._check_allocation(inc.log_ratio)
        projected = _add(self.logz, inc.log_ratio)
        point = Fraction(sum(projected) / 2)
        if max(abs(point - Fraction(v)) for v in projected) > Fraction(self.tolerance):
            raise ValueError("reported midpoint exceeds total path error budget")
        self.logz = projected
        self.accumulated = _add(self.accumulated, inc.log_ratio)
        self.current = inc.child
        self.count += 1
        return self.logz

    def checkpoint(self, model, checked):
        if checked.origin != "directed VE" or checked.source != self.current:
            raise ValueError("checkpoint requires a direct certificate for the current model")
        interval = checked.logz
        if self.current != model_fingerprint(model):
            raise ValueError("checkpoint labels or coefficients changed")
        lo, hi = max(self.logz[0], interval[0]), min(self.logz[1], interval[1])
        if lo > hi:
            raise ArithmeticError("independent checkpoint disagrees with incremental path")
        self.logz = (lo, hi)

    def closed_cycle_consistent(self):
        if self.current != self.start:
            raise ValueError("open growth path")
        return self.accumulated[0] <= 0 <= self.accumulated[1]
