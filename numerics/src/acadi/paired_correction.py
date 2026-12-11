"""Outward two-clamp separator contraction with one common positive exterior correction."""
from decimal import Decimal
from fractions import Fraction
from itertools import product
from time import perf_counter

import numpy as np

from .model_space import key
from .saw import _Arithmetic
from .stage2.enclosure import outward_float
from .workflow import Budget
from .workflow_executor import validate_model
from .workflow_factors import BudgetExceeded, Meter


def _step(value, upper):
    result = np.nextafter(value, np.inf if upper else -np.inf)
    if not np.isfinite(result).all() or np.any(result <= 0):
        raise ArithmeticError("positive binary64 tensor outside supported range")
    return result


def _terms(model, inside, boundary, *, omit_root=None):
    inside = set(inside)
    support = inside | set(boundary)
    terms = [((i,), float(model.fields[i])) for i in sorted(inside) if i != omit_root]
    for i, j, w in model.edges:
        if w and (i in inside or j in inside):
            if i not in support or j not in support:
                raise ValueError("incomplete factor ownership")
            terms.append((tuple(sorted((int(i), int(j)))), float(w)))
    return sorted(terms)


def _panel(axes, terms, arithmetic, meter):
    size = 1 << len(axes)
    meter.charge((2 * len(terms) + 2) * size, 10 * size)
    signs = {}
    for axis, v in enumerate(axes):
        shape = [1] * len(axes)
        shape[axis] = 2
        signs[v] = np.array([-1, 1], dtype=np.int8).reshape(shape)
    low = np.ones((2,) * len(axes))
    high = low.copy()
    for scope, w in terms:
        if w == 0:
            continue
        parity = signs[scope[0]]
        if len(scope) == 2:
            parity = parity * signs[scope[1]]
        value = Fraction(w)
        positive, negative = arithmetic.exponent(value), arithmetic.exponent(-value)
        for upper, array in ((False, low), (True, high)):
            weights = np.where(parity == 1, outward_float(positive[upper], upper),
                               outward_float(negative[upper], upper))
            array[:] = _step(array * weights, upper)
    return low, high


def _sum_last(array, count, upper):
    for _ in range(count):
        array = _step(array[..., 0] + array[..., 1], upper)
    return array


def _core(model, root, inside, boundary, arithmetic, meter, bank):
    # The root field multiplies each entire row and is applied only on deployment.
    terms = _terms(model, inside, boundary, omit_root=root)
    meter.charge(model.n + len(model.edges) + len(terms))
    signature = key(["paired-core-v1", root, inside, boundary,
                     [(scope, value.hex()) for scope, value in terms]])
    if bank is not None and signature in bank:
        return bank[signature], signature, True, 0
    start = meter.work
    axes = boundary + (root,) + tuple(v for v in inside if v != root)
    panel = _panel(axes, terms, arithmetic, meter)
    meter.charge(2 * (1 << len(axes)))
    table = tuple(_sum_last(x, len(inside) - 1, upper).reshape(-1, 2)
                  for upper, x in enumerate(panel))
    for x in table:
        x.setflags(write=False)
    return table, signature, False, meter.work - start


def _decompose(model, root, max_inner, max_boundary, max_cells, meter):
    adjacency = [dict() for _ in range(model.n)]
    for u, v, coupling in model.edges:
        if coupling:
            adjacency[u][v] = adjacency[v][u] = float(coupling)
    inside = {root}
    boundary = set(adjacency[root])
    meter.charge(model.n + 2 * len(model.edges))
    if len(boundary) > max_boundary or 10 * (1 << (1 + len(boundary))) > max_cells:
        raise BudgetExceeded("initial separator tensor exceeds budget")
    while boundary and len(inside) < max_inner:
        # Grow toward the most strongly attached site among feasible additions.
        choices = []
        for v in sorted(boundary):
            meter.charge(1 + len(adjacency[v]) + len(boundary))
            new = (boundary | adjacency[v].keys()) - inside - {v}
            if len(new) <= max_boundary and 10 * (1 << (len(inside) + 1 + len(new))) <= max_cells:
                strength = sum(abs(w) for j, w in adjacency[v].items() if j in inside)
                choices.append((-strength, len(new), v, new))
        if not choices:
            break
        _, _, v, boundary = min(choices)
        inside.add(v)
    return adjacency, tuple(sorted(inside)), tuple(sorted(boundary))


def _edge_increment(field, tilt, arithmetic):
    """Z(field+tilt)/Z(field) for an isolated two-state spin."""
    dl, du = arithmetic.down, arithmetic.up
    a, b = arithmetic.exponent(2 * field)
    factor = arithmetic.exponent(tilt)
    inverse = arithmetic.exponent(-tilt)
    # (exp(-tilt) + exp(2h) exp(tilt)) / (1 + exp(2h))
    return (dl.divide(dl.add(inverse[0], dl.multiply(a, factor[0])), du.add(1, b)),
            du.divide(du.add(inverse[1], du.multiply(b, factor[1])), dl.add(1, a)))


def _exterior_rows(model, adjacency, inside, boundary, arithmetic, meter):
    """Enclose Z_T(h+t(b))/Z_T(h); retain an independent-site leading gauge."""
    blocked = set(inside) | set(boundary)
    outer = sorted({v for u in boundary for v in adjacency[u]} - blocked)
    position = {u: i for i, u in enumerate(boundary)}
    specifications = []
    for v in outer:
        touching = [(position[u], Fraction(w)) for u, w in adjacency[v].items() if u in position]
        radius = sum((abs(Fraction(w)) for u, w in adjacency[v].items() if u not in blocked), Fraction())
        specifications.append((Fraction(float(model.fields[v])), radius, touching))
    rows = []
    dl, du = arithmetic.down, arithmetic.up
    memo = {}
    for state in product((-1, 1), repeat=len(boundary)):
        lo = hi = lead_lo = lead_hi = Decimal(1)
        for field, radius, edges in specifications:
            meter.charge(20 + len(edges))
            t = sum((state[i] * w for i, w in edges), Fraction())
            if not t:
                continue
            cache_key = field, radius, t
            if cache_key not in memo:
                meter.charge(32, 6 * (len(memo) + 1) + 8 * (1 << len(boundary)))
                h1, h2 = (field - radius, field + radius) if t > 0 else (field + radius, field - radius)
                memo[cache_key] = (_edge_increment(h1, t, arithmetic)[0],
                                   _edge_increment(h2, t, arithmetic)[1],
                                   *_edge_increment(field, t, arithmetic))
            low, high, ref_low, ref_high = memo[cache_key]
            lo, hi = dl.multiply(lo, low), du.multiply(hi, high)
            lead_lo, lead_hi = dl.multiply(lead_lo, ref_low), du.multiply(lead_hi, ref_high)
        rows.append((lo, hi, lead_lo, lead_hi))
    return rows, tuple(outer)


def _box_extreme(matrix, weights, minimize):
    """Exact rational threshold scan of a positive linear-fractional objective."""
    endpoint = 0 if minimize else 1
    triples = [(Fraction(float(matrix[endpoint][k, 1])), Fraction(float(matrix[1-endpoint][k, 0])),
                Fraction(lo), Fraction(hi)) for k, (lo, hi) in enumerate(weights)]
    triples.sort(key=lambda row: row[0] / row[1], reverse=not minimize)
    a = sum((p*l for p, _, l, _ in triples), Fraction())
    b = sum((m*l for _, m, l, _ in triples), Fraction())
    for p, m, l, u in triples:
        if (p*b >= m*a) if minimize else (p*b <= m*a):
            break
        a += p * (u-l)
        b += m * (u-l)
    return a / b


def _decimal(x, ctx):
    return ctx.divide(Decimal(x.numerator), Decimal(x.denominator))


def _odds_bounds(matrix, rows, root_factor, arithmetic, shared):
    dl, du = arithmetic.down, arithmetic.up
    lead_weights = [r[2:] for r in rows]
    weights = [r[:2] for r in rows]

    def independent(ws):
        plus_lo = plus_hi = minus_lo = minus_hi = Fraction()
        for i, (lo, hi) in enumerate(ws):
            l, u = Fraction(lo), Fraction(hi)
            plus_lo += Fraction(float(matrix[0][i, 1])) * l
            minus_lo += Fraction(float(matrix[0][i, 0])) * l
            plus_hi += Fraction(float(matrix[1][i, 1])) * u
            minus_hi += Fraction(float(matrix[1][i, 0])) * u
        return plus_lo / minus_hi, plus_hi / minus_lo

    control = independent(weights)
    ratio = (_box_extreme(matrix, weights, True), _box_extreme(matrix, weights, False)) if shared else control
    def restore(pair):
        return (dl.multiply(root_factor[0], _decimal(pair[0], dl)),
                du.multiply(root_factor[1], _decimal(pair[1], du)))
    return restore(ratio), restore(independent(lead_weights)), restore(control)


def _apply_boundary(model, boundary, matrix, arithmetic, meter):
    terms = [((u,), float(model.fields[u])) for u in boundary]
    selected = set(boundary)
    terms.extend(((int(u), int(v)), float(w)) for u, v, w in model.edges if u in selected and v in selected)
    if not terms:
        return matrix
    potentials = _panel(boundary, terms, arithmetic, meter)
    return tuple(_step(x * p.reshape(-1, 1), upper)
                 for upper, (x, p) in enumerate(zip(matrix, potentials)))


def _next_layer(model, prior, boundary, outer, matrix, arithmetic, meter):
    # Input matrix already owns all factors in prior and within boundary.
    bset, xset = set(boundary), set(outer)
    crossing = [((int(u), int(v)), float(w)) for u, v, w in model.edges
                if (u in bset and v in xset) or (v in bset and u in xset)]
    panel = _panel(outer + boundary, crossing, arithmetic, meter)
    size = 1 << (len(outer) + len(boundary))
    meter.charge(12 * size, 10 * size)
    shape = (2,) * len(outer) + (2,) * len(boundary)
    answer = []
    for upper, (x, p) in enumerate(zip(matrix, panel)):
        columns = []
        for k in (0, 1):
            joint = _step(p * x[:, k].reshape((2,) * len(boundary)), upper).reshape(shape)
            columns.append(_sum_last(joint, len(boundary), upper).reshape(-1))
        answer.append(np.column_stack(columns))
    return _apply_boundary(model, outer, answer, arithmetic, meter)


def _probability(odds, arithmetic):
    dl, du = arithmetic.down, arithmetic.up
    return [str(dl.divide(odds[0], du.add(1, odds[0]))),
            str(du.divide(odds[1], dl.add(1, odds[1])))]


def paired_separator(model, root, *, max_inner=5, max_boundary=8, max_outer=4,
                     max_cells=65536, max_work=1000000, bank=None, shared=True):
    """Use a trusted process-local tensor bank. Every deployment reconstructs exterior bounds."""
    start = perf_counter()
    meter = Meter(Budget(max_spins=max(1, model.n), max_entries=max_cells, max_work=max_work))
    if type(root) is not int or not 0 <= root < model.n or max_inner < 1 or min(max_outer, max_boundary) < 0:
        raise ValueError("invalid root or separator limits")
    result = dict(interval=["0", "1"], work=0, peak_entries=0, preparation_work=0,
                  cache_hit=False, leading_odds=None, correction_ratio=None, stages=[])
    try:
        validate_model(model, meter)
        if any(float(v) != v for v in model.fields) or any(float(w) != w for _, _, w in model.edges):
            raise ValueError("requires losslessly representable binary64 coefficients")
        adj, inner, boundary = _decompose(model, root, max_inner, max_boundary, max_cells, meter)
        arithmetic = _Arithmetic(False)
        table, sig, hit, prep = _core(model, root, inner, boundary, arithmetic, meter, bank)
        cells = 4 * (1 << len(boundary))
        result.update(interior=list(inner), separator=list(boundary), cache_hit=hit, preparation_work=prep,
                      artifact=dict(schema="paired-core-v1", signature=sig, cells=cells,
                                    root_field_excluded=True, axes=[*boundary, root], spin_order=[-1, 1]))
        matrix = _apply_boundary(model, boundary, table, arithmetic, meter)
        root_factor = arithmetic.exponent(2 * Fraction(float(model.fields[root])))
        def stage(inside, ports, m):
            meter.charge((12 + 2 * len(ports)) * (1 << len(ports)), 12 * (1 << len(ports)))
            rows, outer = _exterior_rows(model, adj, inside, ports, arithmetic, meter)
            odds, leading, control = _odds_bounds(m, rows, root_factor, arithmetic, shared)
            result["stages"].append(dict(ports=list(ports), exterior_front=list(outer),
                                         interval=_probability(odds, arithmetic),
                                         separate_interval=_probability(control, arithmetic)))
            return odds, leading, outer
        odds, leading, outer = stage(inner, boundary, matrix)
        result.update(status="returned", leading_odds=list(map(str, leading)))
        if bank is not None and not hit and sum(x[0].size + x[1].size for x in bank.values()) + cells <= max_cells:
            bank[sig] = table
        if outer and len(outer) <= max_outer:
            try:
                refined = _next_layer(model, inner, boundary, outer, matrix, arithmetic, meter)
                second, _, _ = stage(inner + boundary, outer, refined)
                odds = max(odds[0], second[0]), min(odds[1], second[1])
            except BudgetExceeded as exc:
                result["refinement_stop"] = str(exc)
        if odds[1] < odds[0]:
            raise ArithmeticError("inconsistent separator stages")
        result.update(interval=_probability(odds, arithmetic), odds=list(map(str, odds)),
                      correction_ratio=[str(arithmetic.down.divide(odds[0], leading[1])),
                                        str(arithmetic.up.divide(odds[1], leading[0]))])
    except (BudgetExceeded, ArithmeticError) as exc:
        result.update(status="unresolved", reason=str(exc))
    return dict(result, work=meter.work, peak_entries=meter.peak_entries, wall_s=perf_counter()-start)


def conditional_jh_marginal(model, root, *, use_lp=False, max_leaves=8, max_work=1000000,
                            max_cells=65536, sweeps=3, tolerance=0.0):
    """Clamp both sectors of one normalized positive dyadic product proposal."""
    from .hybrid.conditional import certify
    from .hybrid.factors import Graph, tighten
    from .hybrid.inference import DEN, messages, reference

    if type(root) is not int or not 0 <= root < model.n or not 0 <= sweeps <= 32:
        raise ValueError("invalid root or message-sweep count")
    start = perf_counter()
    meter = Meter(Budget(max_spins=64, max_entries=max_cells, max_work=max_work))
    result = dict(status="unresolved", interval=["0", "1"], preparation_work=0, sectors={},
                  use_lp=use_lp, leading_odds=None, correction_ratio=None)
    try:
        validate_model(model, meter)
        graph = Graph.from_model(model)
        message_fields = messages(graph, sweeps, meter)["fields"] if sweeps else None
        proposal = reference(graph, "product", fields=message_fields)
        meter.charge(4*model.n+4*len(model.edges))
        nums = {int(v):int(nums[0]) for v, _, nums in proposal.rows}
        nominal = Fraction(nums[root], DEN-nums[root])
        if use_lp:
            _, lp = tighten(proposal.residual(graph), meter)
        else:
            lp = {"moves":[]}
        result.update(lp=lp, proposal=dict(denominator=DEN, plus_numerators=nums, sweeps=sweeps),
                      preparation_work=meter.work)
        for spin in (-1, 1):
            sector = certify(model, (), proposal, lp["moves"], max_leaves, tolerance,
                             meter, fixed_bits={root:int(spin==1)})
            result["sectors"][str(spin)] = sector
        plus, minus = (result["sectors"][s]["interval"] for s in ("1", "-1"))
        arithmetic = _Arithmetic(False)
        lower = arithmetic.exponent(Fraction(plus[0])-Fraction(minus[1]))[0]
        upper = arithmetic.exponent(Fraction(plus[1])-Fraction(minus[0]))[1]
        dl, du = arithmetic.down, arithmetic.up
        result.update(status="returned", interval=_probability((lower, upper), arithmetic),
                      odds=[str(lower), str(upper)],
                      leading_odds=[str(_decimal(nominal, dl)), str(_decimal(nominal, du))],
                      correction_ratio=[str(dl.divide(lower, _decimal(nominal, du))),
                                        str(du.divide(upper, _decimal(nominal, dl)))])
    except (BudgetExceeded, ArithmeticError) as exc:
        result["reason"] = str(exc)
    return dict(result, work=meter.work, peak_entries=meter.peak_entries, wall_s=perf_counter()-start)
