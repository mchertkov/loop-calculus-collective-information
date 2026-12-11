"""Certified additive pairwise Ising loop series. See docs/method_cards/loop_clusters.md."""
from collections import Counter, deque
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from itertools import combinations, islice
import math
from operator import index

from .model import Ising
from .workflow_factors import BudgetExceeded

D0, D1 = Decimal(0), Decimal(1)
ZERO, ONE = (D0, D0), (D1, D1)
TWO = (Decimal(2), Decimal(2))


def _decimal(x):
    if isinstance(x, Decimal):
        if x.is_finite():
            return x
    elif math.isfinite(float(x)) and x == float(x):
        return Decimal.from_float(float(x))
    raise ValueError("expected finite Decimal or losslessly representable binary64 coefficient")


def _neg(x):
    return x[1].copy_negate(), x[0].copy_negate()


def _absmax(x):
    return max(t.copy_abs() for t in x)


def _absolute(x):
    return (D0 if x[0] <= 0 <= x[1] else min(t.copy_abs() for t in x), _absmax(x))


class _Arithmetic:
    """Signed intervals. Decimal exp and ln round to nearest, so pad at both ends."""
    def __init__(self, precision, max_work=None, max_cells=None):
        self.down = Context(prec=precision, rounding=ROUND_FLOOR)
        self.up = Context(prec=precision, rounding=ROUND_CEILING)
        self.ops = self.work = self.cells = 0
        self.max_work, self.max_cells = max_work, max_cells

    def _exhausted(self, reason):
        failure = BudgetExceeded(reason)
        failure.charged_work, failure.charged_cells = self.work, self.cells
        raise failure

    def charge(self, units):
        if self.max_work is not None and self.work + units > self.max_work:
            self._exhausted("loop work cap")
        self.work += units

    def reserve(self, cells):
        if self.max_cells is not None and self.cells + cells > self.max_cells:
            self._exhausted("loop logical cell cap")
        self.cells += cells

    def _numeric(self, units):
        self.charge(units)
        self.ops += units

    def add(self, a, b):
        self._numeric(2)
        return self.down.add(a[0], b[0]), self.up.add(a[1], b[1])

    def mul(self, a, b):
        if a == ONE or b == ZERO:
            return b
        if b == ONE or a == ZERO:
            return a
        if a[0] >= 0 and b[0] >= 0:
            self._numeric(2)
            return self.down.multiply(a[0], b[0]), self.up.multiply(a[1], b[1])
        self._numeric(8)
        return (min(self.down.multiply(x, y) for x in a for y in b),
                max(self.up.multiply(x, y) for x in a for y in b))

    def div(self, a, b):
        if b[0] <= 0:
            raise ArithmeticError("positive denominator enclosure required")
        self._numeric(2)
        return self.mul(a, (self.down.divide(D1, b[1]), self.up.divide(D1, b[0])))

    def exp(self, a):
        if a == ZERO:
            return ONE
        self._numeric(4)
        return self.down.next_minus(self.down.exp(a[0])), self.up.next_plus(self.up.exp(a[1]))

    def ln(self, a):
        if a == ONE:
            return ZERO
        self._numeric(4)
        return self.down.next_minus(self.down.ln(a[0])), self.up.next_plus(self.up.ln(a[1]))

    def prod(self, values):
        out = ONE
        for value in values:
            out = self.mul(out, value)
        return out


def _boltzmann(ar, x):
    return ar.exp(_neg(x)), ar.exp(x)


def _response(ar, kernel, cavity):
    a, b = kernel   # diagonal and off-diagonal
    p, q = _boltzmann(ar, cavity)
    return ar.add(ar.mul(a, p), ar.mul(b, q)), ar.add(ar.mul(b, p), ar.mul(a, q))


def _edge_split(ar, kernel, fields):
    """K_st = (a_s b_t + det(K) u_s v_t)/c for every pair of spins."""
    p, q = (_boltzmann(ar, h) for h in fields)
    a, b = (_response(ar, kernel, h) for h in reversed(fields))
    c = ar.add(ar.mul(p[0], a[0]), ar.mul(p[1], a[1]))
    det = ar.add(ar.mul(kernel[0], kernel[0]), _neg(ar.mul(kernel[1], kernel[1])))
    u, v = (p[1], _neg(p[0])), (q[1], _neg(q[0]))
    return a, b, c, det, u, v


def _fixed_box(ar, fields, edges, incidents, kernels, sweeps):
    """Brouwer on cavity fields, refined in odds coordinates with a rational BP map."""
    source = [v for i, j, _ in edges for v in (i, j)]
    field_odds = [ar.exp(ar.mul(TWO, (h, h))) for h in fields]
    box = []
    ar.charge(sum(len(ns)**2 for ns in incidents) + len(source))
    for e, v in enumerate(source):
        # |T_J(x)| <= |J|: F maps this compact field box into itself.
        h = (fields[v], fields[v])
        for other in incidents[v]:
            if other != e:
                j = edges[other // 2][2].copy_abs()
                h = ar.add(h, (j.copy_negate(), j))
        box.append(ar.exp(ar.mul(TWO, h)))

    def response(edge, value):
        if value == D1 or edges[edge][2] == 0:
            return ONE
        z = (value, value)
        a, b = kernels[edge]
        return ar.div(ar.add(b, ar.mul(a, z)), ar.add(a, ar.mul(b, z)))

    updates = 0
    for _ in range(sweeps):
        ar.charge(sum(len(ns)**2 for ns in incidents) + 4*len(source))
        incoming = []
        for k, z in enumerate(box):
            e = k // 2
            # (b+a z)/(a+b z) increases for J>0 and decreases for J<0.
            lo, hi = z if edges[e][2] >= 0 else reversed(z)
            left = response(e, lo)
            right = left if lo == hi else response(e, hi)
            incoming.append((left[0], right[1]))
        tightened = []
        for k, v in enumerate(source):
            image = field_odds[v]
            for other in incidents[v]:
                if other != k:
                    image = ar.mul(image, incoming[other ^ 1])
            tightened.append((max(box[k][0], image[0]), min(box[k][1], image[1])))
        updates += len(box)
        if any(l > u for l, u in tightened):
            raise ArithmeticError("empty fixed-point enclosure")
        if tightened == box:
            break
        box = tightened
    return [ar.div(ar.ln(value), TWO) for value in box], updates


def _finite_gauge(ar, fields, edges, incidents, sweeps, partial):
    source = [v for i, j, _ in edges for v in (i, j)]
    xs = [0.] * len(source)
    accepted = proposals = 0

    def logcosh(x):
        return abs(x) + math.log1p(math.exp(-2 * abs(x))) - math.log(2)

    for _ in range(sweeps):
        ar.charge(sum(len(ns)**2 for ns in incidents) + len(xs)*(12 + (len(xs).bit_length() if partial else 0)))
        sent = []
        for k, x in enumerate(xs):
            j = float(edges[k // 2][2])
            sent.append(0.5 * (logcosh(x + j) - logcosh(x - j)))
        target = [float(fields[v]) + math.fsum(sent[o ^ 1] for o in incidents[v] if o != k)
                  for k, v in enumerate(source)]
        proposals += len(xs)
        active = range(len(xs))
        if partial:
            active = sorted(active, key=lambda k: -abs(target[k] - xs[k]))[:(len(xs)+1)//2]
        changed = False
        for k in active:
            changed |= xs[k] != target[k]
            xs[k] = target[k]
            accepted += 1
        if not changed:
            break
    return [(v, v) for v in map(_decimal, xs)], accepted, proposals


class _Sets:
    def __init__(self, n):
        self.p = list(range(n))

    def root(self, v):
        while v != self.p[v]:
            self.p[v] = self.p[self.p[v]]
            v = self.p[v]
        return v

    def join(self, i, j):
        i, j = self.root(i), self.root(j)
        self.p[i] = j
        return i != j


def _cycle_choices(n, edges, weights):
    """Fundamental cycles of a maximum-|coupling| spanning forest."""
    sets, forest, chords = _Sets(n), [[] for _ in range(n)], []
    for e in sorted(range(len(edges)), key=lambda k: weights[k].copy_abs(), reverse=True):
        i, j, _ = edges[e]
        if sets.join(i, j):
            forest[i].append((j, e))
            forest[j].append((i, e))
        else:
            chords.append(e)
    paths = {}
    for root in range(n):
        if root in paths:
            continue
        paths[root] = 0
        stack = [root]
        while stack:
            v = stack.pop()
            for w, e in forest[v]:
                if w not in paths:
                    paths[w] = paths[v] ^ (1 << e)
                    stack.append(w)
    return [(1 << e) ^ paths[edges[e][0]] ^ paths[edges[e][1]] for e in chords], chords


def _core_choices(n, edges):
    """Peel leaves, then identify the choices on every maximal degree-two chain."""
    adjacent = [set() for _ in range(n)]
    for e, (i, j, _) in enumerate(edges):
        adjacent[i].add(e)
        adjacent[j].add(e)
    leaves = deque(v for v, a in enumerate(adjacent) if len(a) == 1)
    while leaves:
        v = leaves.popleft()
        if not adjacent[v]:
            continue
        e = adjacent[v].pop()
        i, j, _ = edges[e]
        w = i if j == v else j
        adjacent[w].remove(e)
        if len(adjacent[w]) == 1:
            leaves.append(w)
    sets = _Sets(len(edges))
    for a in adjacent:
        if len(a) == 2:
            sets.join(*a)
    groups = {}
    for e in sorted(set().union(*adjacent)):
        k = sets.root(e)
        groups[k] = groups.get(k, 0) | (1 << e)
    return list(groups.values())


def _bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


def _strings(x):
    return [str(v) for v in x]


def loop_partition(model, *, gauge='bp', bp_sweeps=6, max_order=None, max_terms=65536,
                   precision=48, cavity_fields=None, max_work=None, max_cells=None):
    """Enclose Z of the given Ising coefficients, without an omitted additive field constant.

    Gauges: 'zero' Fourier, 'fixed_bp' outward fixed-point enclosure, 'bp' finite
    synchronous messages, 'partial_bp' largest-half residual updates, 'frozen'
    supplied binary64/Decimal directed cavity pairs in input-edge order (i,j).
    'bp' also accepts explicit frozen pairs. max_terms includes the vacuum and
    charges every examined mask. Order counts independent cycle coordinates,
    2-core chains or physical edges according to the returned order_basis.

    lower/upper bound Z. leading, correction and remainder are *additive*
    Z-unit endpoint pairs: vacuum, included nonempty sectors, omitted sectors.
    max_work and max_cells bound charged operations and conservative logical
    slots prior to allocation/evaluation. A cap raises BudgetExceeded. One
    slot is a scalar, endpoint, label or mask, not a Python byte count.
    """
    if gauge not in {'bp', 'fixed_bp', 'zero', 'partial_bp', 'frozen'}:
        raise ValueError("unknown loop gauge")
    if (type(precision) is not int or not 16 <= precision <= 256 or type(max_terms) is not int
            or max_terms < 1 or type(bp_sweeps) is not int or bp_sweeps < 0
            or (max_order is not None and (type(max_order) is not int or max_order < 0))):
        raise ValueError("invalid loop-series budget or precision")
    if not isinstance(model, Ising) or len(model.fields) != model.n:
        raise ValueError("expected an Ising model with one field per site")
    n = index(model.n)
    for cap in (max_work, max_cells):
        if cap is not None and (type(cap) is not int or cap < 1):
            raise ValueError("loop work and logical cell caps must be positive integers")
    ar = _Arithmetic(precision, max_work, max_cells)
    # Covers edge/vertex arrays, fixed-point iterates, forest masks, per-mask
    # support and connectivity scratch, and returned diagnostic intervals.
    ar.reserve(64 + 48*n + 128*len(model.edges))
    ar.charge(4*n + 12*len(model.edges))
    fields = list(map(_decimal, model.fields))
    edges = [(index(i), index(j), _decimal(x)) for i, j, x in model.edges]
    m = len(edges)
    incidents = [[] for _ in range(n)]
    for e, (i, j, _) in enumerate(edges):
        if not 0 <= i < n or not 0 <= j < n or i == j:
            raise ValueError("expected distinct endpoints in the model")
        incidents[i].append(2*e)
        incidents[j].append(2*e+1)
    kernels = [tuple(reversed(_boltzmann(ar, (j, j)))) for _, _, j in edges]
    updates = proposals = 0
    if cavity_fields is not None or gauge == 'frozen':
        if gauge not in {'bp', 'frozen'} or cavity_fields is None:
            raise ValueError("supply explicit fields only for a frozen gauge")
        pairs = list(cavity_fields)
        if len(pairs) != m or any(len(p) != 2 for p in pairs):
            raise ValueError("one directed cavity-field pair per edge")
        box = [(v, v) for p in pairs for v in map(_decimal, p)]
        gauge = 'frozen'
    elif gauge == 'zero' or all(h == 0 for h in fields):
        box = [ZERO] * (2*m)
    elif gauge == 'fixed_bp':
        box, updates = _fixed_box(ar, fields, edges, incidents, kernels, bp_sweeps)
        proposals = updates
    else:
        box, updates, proposals = _finite_gauge(ar, fields, edges, incidents, bp_sweeps, gauge == 'partial_bp')
    is_fourier = all(x == ZERO for x in box)
    fixed = gauge == 'fixed_bp' or (is_fourier and not any(fields))
    normalized = ZERO
    absolute_nonempty = ZERO
    tail_visited = ZERO
    by_order = {}
    kinds = Counter()
    kind_sums = {}
    moments = []
    cache = [{} for _ in range(n)]
    examined = vertex_visits = selected_edges = cache_hits = 0
    if is_fourier:
        # With zero cavity fields, odd vertices require their unique ghost edge.
        virtual = [(v, n, h) for v, h in enumerate(fields) if h != 0]
        aug = edges + virtual
        factors = kernels + [tuple(reversed(_boltzmann(ar, (h, h)))) for _, _, h in virtual]
        tanhs = []
        leading = (Decimal(1 << n),)*2
        for a, b in factors:
            total = ar.add(a, b)
            leading = ar.mul(leading, ar.div(total, TWO))
            tanhs.append(ar.div(ar.add(a, _neg(b)), total))
        ar.charge(6*(n+len(aug)) + len(aug)*len(aug).bit_length())
        choices, chords = _cycle_choices(n+1, aug, [e[2] for e in aug])
        # Forest edges have |tanh| <= 1 exactly, even if their intervals overshoot.
        weights = [min(D1, _absmax(tanhs[e])) for e in chords]
        order_basis = 'fundamental_cycles'
    else:
        leading = ONE
        vacuum = [list(_boltzmann(ar, (h, h))) for h in fields]
        ratios = [None] * (2*m)
        determinants, edge_max = [], []
        for e, (i, j, _) in enumerate(edges):
            a, b, c, det, u, v = _edge_split(ar, kernels[e], box[2*e:2*e+2])
            leading = ar.div(leading, c)
            determinants.append(det)
            for side, (site, a0, u0) in enumerate(((i, a, u), (j, b, v))):
                ratios[2*e+side] = [ar.div(y, x) for y, x in zip(u0, a0)]
                vacuum[site] = [ar.mul(x, y) for x, y in zip(vacuum[site], a0)]
            magnitude = ar.prod([(q, q) for q in (_absmax(det), *(
                max(_absmax(x) for x in ratio) for ratio in ratios[2*e:2*e+2]))])
            edge_max.append(magnitude[1])
        for p, q in vacuum:
            z = ar.add(p, q)
            leading = ar.mul(leading, z)
            moments.append((ar.div(p, z), ar.div(q, z)))
        ar.charge(8*(n+m))
        choices = _core_choices(n, edges) if fixed else [1 << e for e in range(m)]
        weights = [ar.prod((edge_max[e], edge_max[e]) for e in _bits(mask))[1]
                   for mask in choices]
        order_basis = 'two_core_chains' if fixed else 'physical_edges'
    dimension = len(choices)
    ar.charge(dimension*(1+dimension.bit_length()))
    choices_weights = sorted(zip(choices, weights), key=lambda p: p[1], reverse=True)
    choices = [mask for mask, _ in choices_weights]
    weights = [weight for _, weight in choices_weights]
    cap = dimension if max_order is None else min(max_order, dimension)
    potential = 1 << dimension
    complete = cap == dimension and max_terms >= potential
    if not complete:
        tail_total = ar.prod(ar.add(ONE, (q, q)) for q in weights)
    physical_bits = (1 << m)-1
    for order in range(cap+1):
        count = min(math.comb(dimension, order), max_terms - examined)
        if not count:
            break
        for chosen in islice(combinations(range(dimension), order), count):
            ar.charge(2 + 2*order)
            examined += 1
            if not complete:
                majorant = ar.prod((weights[k], weights[k]) for k in chosen)
                tail_visited = ar.add(tail_visited, majorant)
            if order == 0:
                continue
            mask = 0
            for k in chosen:
                mask ^= choices[k]
            physical = mask & physical_bits
            ar.charge(n + 6*mask.bit_count())
            ends = {}
            support = list(_bits(physical))
            selected_edges += len(support)
            for e in support:
                i, j, _ = edges[e]
                ends[i] = ends.get(i, 0) | (1 << (2*e))
                ends[j] = ends.get(j, 0) | (1 << (2*e+1))
            vertex_visits += len(ends)
            degrees = [x.bit_count() for x in ends.values()]
            dangling = 1 in degrees
            if fixed and dangling:
                kinds['fixed_point_dangling_zero'] += 1
                continue
            if is_fourier:
                amp = ar.prod(tanhs[k] for k in _bits(mask))
            else:
                amp = ar.prod(determinants[k] for k in support)
                for site, local_mask in ends.items():
                    moment = cache[site].get(local_mask)
                    if moment is None:
                        a, b = moments[site]
                        for t in _bits(local_mask):
                            a, b = ar.mul(a, ratios[t][0]), ar.mul(b, ratios[t][1])
                        moment = ar.add(a, b)
                        if len(cache[site]) < 256 and (max_cells is None or ar.cells + 4 <= max_cells):
                            ar.reserve(4)
                            cache[site][local_mask] = moment
                    else:
                        cache_hits += 1
                    amp = ar.mul(amp, moment)
            normalized = ar.add(normalized, amp)
            absolute_nonempty = ar.add(absolute_nonempty, _absolute(amp))
            by_order[order] = ar.add(by_order.get(order, ZERO), amp)
            components = _Sets(n)
            joins = sum(components.join(*edges[e][:2]) for e in support)
            labels = []
            if dangling:
                labels.append('dangling')
            if max(degrees, default=0) > 2:
                labels.append('branching')
            if any(k > 1 and k % 2 for k in degrees):
                labels.append('odd_branching')
            if len(ends) - joins > 1:
                labels.append('disconnected')
            for label in labels:
                kinds[label] += 1
                kind_sums[label] = ar.add(kind_sums.get(label, ZERO), amp)

    correction = ar.mul(leading, normalized)
    if complete:
        remainder = ZERO
    else:
        radius = max(D0, ar.add(tail_total, _neg(tail_visited))[1])
        radius = ar.mul(leading, (radius, radius))[1]
        remainder = radius.copy_negate(), radius
    raw = ar.add(ar.add(leading, correction), remainder)
    # Uniform-spin Jensen and pointwise energy maximum are independent of gauge.
    total_energy = ZERO
    for x in fields + [x for _, _, x in edges]:
        total_energy = ar.add(total_energy, (x.copy_abs(),)*2)
    jensen = Decimal(1 << n)
    energetic_upper = ar.mul((jensen, jensen), ar.exp(total_energy))[1]
    lo, hi = max(jensen, raw[0]), min(energetic_upper, raw[1])
    if not lo <= hi:
        raise ArithmeticError("inconsistent loop certificate")
    absolute_with_vacuum = ar.add(ONE, absolute_nonempty)
    avg = ar.div(ar.add(ONE, normalized), absolute_with_vacuum)
    avg = (max(Decimal(-1), avg[0]), min(D1, avg[1]))
    return {
        'normalized_abs_nonempty_sum': _strings(absolute_nonempty),
        'normalized_abs_sum_including_vacuum': _strings(absolute_with_vacuum),
        'average_sign_including_vacuum': _strings(avg),
        'signed_diagnostic_scope': 'full' if complete else 'evaluated_prefix',
        'lower': str(lo), 'upper': str(hi), 'leading': _strings(leading),
        'correction': _strings(correction), 'remainder': _strings(remainder),
        'status': 'complete' if complete else 'bounded_tail', 'gauge': gauge,
        'admissible_fixed_point': fixed, 'precision': precision, 'order_basis': order_basis,
        'cavity_fields': [[_strings(box[2*e]), _strings(box[2*e+1])] for e in range(m)],
        'normalized_by_order': {str(k): _strings(v) for k, v in by_order.items()},
        'normalized_by_kind': {k: _strings(v) for k, v in kind_sums.items()},
        'counts': {'physical_masks': 1 << m, 'candidate_masks': potential, 'examined': examined,
                   'omitted_candidates': potential - examined, 'structural_zeros': (1 << m) - potential,
                   **kinds},
        'work': {'charged_work': ar.work, 'decimal_endpoint_ops': ar.ops, 'gauge_updates': updates,
                 'gauge_proposals': proposals, 'selected_edge_visits': selected_edges,
                 'selected_site_visits': vertex_visits, 'site_moment_cache_hits': cache_hits},
        'memory': {'charged_cells': ar.cells, 'site_moment_cache_intervals': sum(map(len, cache)), 'choice_masks': dimension,
                   'directed_field_intervals': 2*m, 'peak_support_edges_bound': m},
    }
