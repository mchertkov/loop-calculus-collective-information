"""Certified binary self-avoiding-walk singleton marginals (see docs/method_cards/saw.md)."""

from dataclasses import dataclass, field
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
from heapq import heappop, heappush
from itertools import product
import math
from numbers import Real
from time import perf_counter

from .factors import order_minfill
from .hybrid.cut_forest import _contract, _restrict
from .hybrid.gates import within
from .landscape_increments import model_fingerprint
from .model import Ising
from .stage2.enclosure import ONE, ZERO, PositiveFactor, outward_float
from .workflow_executor import validate_model
from .workflow_factors import BudgetExceeded, Scope

INF = Decimal("Infinity")
PRECISION = 48


class SawCache:
    """Structural children and immutable numerical answers. Retention is bounded by the caller's cache cap."""

    def __init__(self, numerical=True):
        self.numerical = numerical
        self.layouts = {}
        self.answers = {}
        self.cells = 0

    def put(self, bank, key, value, slots, cap):
        if key not in bank and self.cells + slots <= cap:
            bank[key] = value
            self.cells += slots


def _frac(q, context):
    return context.divide(Decimal(q.numerator), Decimal(q.denominator))


class _Arithmetic:
    def __init__(self, logarithmic):
        self.logarithmic = logarithmic
        self.down = Context(prec=PRECISION, rounding=ROUND_FLOOR)
        self.up = Context(prec=PRECISION, rounding=ROUND_CEILING)
        self.unknown = (INF.copy_negate(), INF) if logarithmic else (ZERO, INF)
        self._factors = {}

    def exponent(self, q):
        if q == 0:
            return ONE, ONE
        if q not in self._factors:
            dl, du = self.down, self.up
            self._factors[q] = (
                max(ZERO, dl.next_minus(dl.exp(_frac(q, dl)))),
                du.next_plus(du.exp(_frac(q, du))),
            )
        return self._factors[q]

    def field(self, h):
        t = 2 * h
        if self.logarithmic:
            return _frac(t, self.down), _frac(t, self.up)
        return self.exponent(t)

    def _negative_exp(self, z):
        if z == INF:
            return ZERO, ZERO
        if z > 512:
            # e^-512 < 2^-512 < 1e-150; avoids Decimal subnormal underflow.
            return ZERO, Decimal("1e-150")
        dl, du = self.down, self.up
        return max(ZERO, dl.next_minus(dl.exp(z.copy_negate()))), du.next_plus(
            du.exp(z.copy_negate())
        )

    def _softplus_negative(self, z, upper):
        ctx = self.up if upper else self.down
        y = self._negative_exp(z)[upper]
        val = ctx.ln(ctx.add(ONE, y))
        return ctx.next_plus(val) if upper else max(ZERO, ctx.next_minus(val))

    def _log_message(self, x, q, upper):
        # For |x|, |2J| positive: min(x,t)+log(1+e^-(x+t))-log(1+e^-|x-t|).
        # Computing the minimum directly avoids cancellation of two enormous logs.
        if not q or not x:
            return ZERO
        opposite = (x < 0) != (q < 0)
        high = not upper if opposite else upper
        ctx, other = (self.up, self.down) if high else (self.down, self.up)
        if x.is_infinite():
            magnitude = _frac(2 * abs(q), ctx)
        else:
            s = Fraction(x.copy_abs())
            t = 2 * abs(q)
            magnitude = _frac(min(s, t), ctx)
            a = self._softplus_negative(_frac(s + t, other), high)
            b = self._softplus_negative(_frac(abs(s - t), ctx), not high)
            magnitude = ctx.subtract(ctx.add(magnitude, a), b)
        return magnitude.copy_negate() if opposite else magnitude

    def message(self, q, interval):
        x, y = interval if q >= 0 else interval[::-1]
        if self.logarithmic:
            return self._log_message(x, q, False), self._log_message(y, q, True)
        if not q:
            return ONE, ONE
        lo, hi = self.exponent(2 * q)
        dl, du = self.down, self.up

        def lower(r):
            if r == INF:
                return lo
            return dl.divide(dl.add(dl.multiply(lo, r), ONE), du.add(r, hi))

        def upper(r):
            if r == INF:
                return hi
            return du.divide(du.add(du.multiply(hi, r), ONE), dl.add(r, lo))

        return lower(x), upper(y)

    def combine(self, field_interval, children):
        a, b = field_interval
        for coupling, bounds in children:
            lo, hi = self.message(coupling, bounds)
            if self.logarithmic:
                a, b = self.down.add(a, lo), self.up.add(b, hi)
            else:
                a, b = self.down.multiply(a, lo), self.up.multiply(b, hi)
        return a, b

    def probability(self, pair):
        dl, du = self.down, self.up

        def endpoint(x, upper):
            if self.logarithmic:
                if x >= 0:
                    e = self._negative_exp(x)
                    return (
                        du.divide(ONE, dl.add(ONE, e[0]))
                        if upper
                        else dl.divide(ONE, du.add(ONE, e[1]))
                    )
                a, b = self._negative_exp(x.copy_abs())
                return du.divide(b, dl.add(ONE, a)) if upper else dl.divide(a, du.add(ONE, b))
            if x == INF:
                return ONE
            return du.divide(x, dl.add(ONE, x)) if upper else dl.divide(x, du.add(ONE, x))

        return [
            max(0.0, outward_float(endpoint(pair[0], False), False)),
            min(1.0, outward_float(endpoint(pair[1], True), True)),
        ]


@dataclass
class _Node:
    path: tuple
    parent: object
    bounds: tuple
    influence: float
    children: list = field(default_factory=list)
    base: tuple | None = None


def _layout(path, adjacent, ascending):
    vertex = path[-1]
    previous = path[-2] if len(path) > 1 else None
    closures, free = [], []
    for j in adjacent[vertex]:
        if j == previous:
            continue
        if j in path:
            first = path[path.index(j) + 1]
            spin = 1 if ((vertex > first) == ascending) else -1
            closures.append((j, spin))
        else:
            free.append(j)
    return tuple(closures), tuple(free)


def _hybrid(path, adj, fields, pins, ascending, arithmetic, meter, limit):
    """Marginal in the exact telescoped branch: drop ancestors and impose their ordered fields."""
    root = path[-1]
    removed = set(path[:-1]) | set(pins)
    component = {root}
    todo = [root]
    while todo:
        v = todo.pop()
        for w in adj[v]:
            if w not in removed and w not in component:
                component.add(w)
                todo.append(w)
    edges = [
        (v, w, k) for v in sorted(component) for w, k in adj[v].items() if v < w and w in component
    ]
    meter.charge(len(component) + sum(len(adj[v]) for v in component))
    # The root will be fixed in the two summations. Check the largest active scope
    # before allocating any eliminated table.
    scopes = [{v} for v in component] + [{v, w} for v, w, _ in edges]
    active = [s - {root} for s in scopes]
    meter.charge(len(component) * len(active))
    order = order_minfill([Scope(tuple(sorted(s))) for s in active])
    for v in order:
        bucket = [s for s in active if v in s]
        joint = set.union(*bucket)
        if 1 << len(joint) > limit:
            return None
        active = [s for s in active if v not in s] + [joint - {v}]
    if edges and limit < 4:
        return None
    if limit < 2:
        return None
    meter.charge(8 * (len(component) + len(edges)), 4 if edges else 2)
    factors = []
    departures = dict(zip(path[:-1], path[1:]))
    for v in sorted(component):
        h = fields[v]
        for w, k in adj[v].items():
            if w in pins:
                h += k * pins[w]
            elif w in departures and departures[w] != v:
                h += k * (1 if ((v > departures[w]) == ascending) else -1)
        factors.append(
            PositiveFactor((v,), {(0,): arithmetic.exponent(-h), (1,): arithmetic.exponent(h)})
        )
    for v, w, k in edges:
        factors.append(
            PositiveFactor(
                (v, w),
                {
                    (a, b): arithmetic.exponent(k if a == b else -k)
                    for a, b in product((0, 1), repeat=2)
                },
            )
        )
    dl, du = arithmetic.down, arithmetic.up
    z = []
    for b in (0, 1):
        meter.charge(sum(len(f.values) for f in factors))
        z.append(_contract([_restrict(f, {root: b}) for f in factors], order, meter, dl, du))
    return dl.divide(z[1][0], z[0][1]), du.divide(z[1][1], z[0][0])


def marginal(
    model,
    root,
    meter,
    *,
    pins=None,
    depth=32,
    max_nodes=4096,
    order="ascending",
    strategy="adaptive",
    hybrid_entries=0,
    tolerance=0.0,
    cache=None,
    max_path_cells=262144,
):
    """Enclose the original-model conditional P(root=+1). Depth counts edges from the root."""
    start = perf_counter()
    before = meter.work
    if type(model) is not Ising:
        raise ValueError("SAW requires an original positive binary pairwise Ising model")
    validate_model(model, meter)
    if not (
        type(root) is int
        and 0 <= root < model.n
        and type(depth) is int
        and 0 <= depth <= 512
        and type(max_nodes) is int
        and 1 <= max_nodes <= 262144
        and type(max_path_cells) is int
        and max_path_cells >= 1
        and type(hybrid_entries) is int
        and hybrid_entries >= 0
        and 0 <= tolerance <= 1
        and order in ("ascending", "descending")
        and strategy in ("adaptive", "breadth")
    ):
        raise ValueError("invalid SAW request")
    if pins is None:
        pins = {}
    else:
        pairs = list(pins.items() if hasattr(pins, "items") else pins)
        pins = dict(pairs)
        if len(pins) != len(pairs):
            raise ValueError("duplicate pin")
    if any(
        type(i) is not int or not 0 <= i < model.n or type(s) is not int or s not in (-1, 1)
        for i, s in pins.items()
    ):
        raise ValueError("pins require integer labels and spin signs -1 or +1")
    cap = meter.budget.max_cache_entries
    if cache is not None and cache.cells > cap:
        raise BudgetExceeded("retained SAW cache exceeds budget")
    asc = order == "ascending"
    adj = [{} for _ in range(model.n)]
    fields = []

    def number(x):
        if not isinstance(x, Real) or x != float(x):
            raise ValueError("SAW requires real coefficients losslessly represented in binary64")
        return Fraction.from_float(float(x))

    for h in model.fields:
        fields.append(number(h))
    for i, j, w in model.edges:
        if w:
            adj[int(i)][int(j)] = adj[int(j)][int(i)] = number(w)
    adjacent = [tuple(sorted(nb, reverse=not asc)) for nb in adj]
    meter.charge(model.n + 2 * len(model.edges))
    # Scores from unchanged inputs and evidence are reusable. Layouts below permit
    # more local reuse when another part of the topology changes.
    answer_key = None
    if cache is not None and cache.numerical:
        answer_key = (
            model_fingerprint(model),
            root,
            tuple(sorted(pins.items())),
            order,
            strategy,
            depth,
            max_nodes,
            hybrid_entries,
            tolerance,
            max_path_cells,
        )
        if answer_key in cache.answers:
            old = cache.answers[answer_key]
            return dict(
                old,
                interval=list(old["interval"]),
                numeric_hit=True,
                structural_hits=0,
                newly_expanded=0,
                work=meter.work - before,
                wall_s=perf_counter() - start,
            )
    largest = max(
        [abs(float(v)) for v in fields] + [abs(float(j)) for nb in adj for j in nb.values()],
        default=0.0,
    )
    # Keep exponentials in the ordinary odds regime far inside Decimal's exponent range.
    log_mode = largest > 512 or largest * (model.n + 2 * len(model.edges)) > 200000
    ar = _Arithmetic(log_mode)
    initial = _Node((root,), None, ar.unknown, 1.0)
    queue = [(0, 0, initial)]
    count = cells = 1
    unresolved = 1
    deepest = closures = pinned_leaves = hybrid_calls = hybrid_attempts = hits = expanded = 0
    reason = "resolved"
    stopped = set()
    bounds = [0.0, 1.0]
    if root in pins:
        p = float(pins[root] == 1)
        bounds = [p, p]
        unresolved = 0
        queue.clear()
    while queue:
        if tolerance and within(sum(bounds) / 2, bounds, tolerance):
            reason = "tolerance"
            break
        _, _, node = heappop(queue)
        path = node.path
        v = path[-1]
        if len(path) - 1 >= depth:
            stopped.add("depth")
            continue
        try:
            meter.charge(2 + len(path) + len(adj[v]) * (1 + len(path)))
            # Reserve the entire propagation before changing this tree. A denied
            # update leaves both the certificate and its recorded frontier intact.
            ancestor = node.parent
            propagation_work = 0
            while ancestor is not None:
                propagation_work += 12 * (1 + len(ancestor.children))
                ancestor = ancestor.parent
            meter.charge(propagation_work)
            exact = None
            if hybrid_entries and node.parent is not None and not log_mode:
                hybrid_attempts += 1
                exact = _hybrid(
                    path,
                    adj,
                    fields,
                    pins,
                    asc,
                    ar,
                    meter,
                    min(hybrid_entries, meter.budget.max_entries),
                )
            if exact is None:
                ck = (path, adjacent[v], asc)
                if cache is not None and ck in cache.layouts:
                    close, free = cache.layouts[ck]
                    hits += 1
                else:
                    close, free = _layout(path, adjacent, asc)
                    if cache is not None:
                        cache.put(
                            cache.layouts, ck, (close, free), len(path) + 3 * len(adj[v]) + 2, cap
                        )
                live = [j for j in free if j not in pins]
                if (
                    count + len(live) > max_nodes
                    or cells + (len(path) + 1) * len(live) > max_path_cells
                ):
                    stopped.add("node_or_path_memory")
                    continue
                h = fields[v] + sum((adj[v][j] * spin for j, spin in close), Fraction())
                h += sum((adj[v][j] * pins[j] for j in free if j in pins), Fraction())
                meter.charge(12 * (1 + len(live)))
                node.base = ar.field(h)
                closures += len(close)
                pinned_leaves += len(free) - len(live)
                for j in live:
                    k = adj[v][j]
                    influence = node.influence * abs(math.tanh(float(k)))
                    t = _Node(path + (j,), node, ar.unknown, influence)
                    node.children.append((k, t))
                    count += 1
                    cells += len(t.path)
                    deepest = max(deepest, len(t.path) - 1)
                    heappush(
                        queue, (len(t.path) if strategy == "breadth" else -influence, count, t)
                    )
                unresolved += len(live)
                node.bounds = ar.combine(node.base, [(k, t.bounds) for k, t in node.children])
            else:
                hybrid_calls += 1
                node.bounds = exact
            unresolved -= 1
            expanded += 1
            ancestor = node.parent
            while ancestor is not None:
                if ancestor.base is None:
                    raise ArithmeticError("invalid SAW ancestry")
                ancestor.bounds = ar.combine(
                    ancestor.base, [(k, t.bounds) for k, t in ancestor.children]
                )
                ancestor = ancestor.parent
            bounds = ar.probability(initial.bounds)
        except BudgetExceeded as err:
            # bounds is the previous fully propagated root certificate.
            reason = str(err)
            break
    else:
        if unresolved:
            reason = "+".join(sorted(stopped)) or "unresolved"
    midpoint = sum(bounds) / 2
    result = dict(
        interval=bounds,
        value=midpoint,
        meets_tolerance=within(midpoint, bounds, tolerance),
        nodes=count,
        expanded=expanded,
        newly_expanded=expanded,
        unresolved=unresolved,
        depth=deepest,
        path_cells=cells,
        closure_pins=closures,
        evidence_leaves=pinned_leaves,
        hybrid_attempts=hybrid_attempts,
        hybrid_calls=hybrid_calls,
        structural_hits=hits,
        numeric_hit=False,
        arithmetic="log odds" if log_mode else "odds",
        stopped=reason,
        width=bounds[1] - bounds[0],
        work=meter.work - before,
        wall_s=perf_counter() - start,
    )
    if answer_key is not None and reason in ("resolved", "tolerance"):
        cache.put(
            cache.answers, answer_key, dict(result, interval=tuple(bounds)), 24 + 2 * len(pins), cap
        )
    return result
