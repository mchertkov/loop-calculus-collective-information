"""Budgeted cutset selection and heterogeneous certified sector resolution for Ising."""
from decimal import Context, ROUND_CEILING, ROUND_FLOOR
from itertools import product
import math

import networkx as nx

from .hybrid.cut_forest import _restrict, _contract
from .hybrid.gates import within
from .hybrid.verified import PRECISION, _eliminated_factors, _log_bounds
from .landscape_policy import _forecast
from .stage2.enclosure import ZERO, ONE
from .workflow_executor import validate_model
from .workflow_factors import BudgetExceeded

HEURISTICS = ("first_bucket", "degree", "min_peak", "separator", "work_per_branch")
RESOLUTIONS = ("exact", "adaptive")


def _choose(scopes, first, cap, meter, heuristic):
    graph = nx.Graph()
    for scope in scopes:
        graph.add_nodes_from(scope)
        if len(scope) == 2:
            graph.add_edge(*scope)
    meter.charge(len(graph) + len(graph.edges))
    if heuristic in ("first_bucket", "degree"):
        candidates = first if heuristic == "first_bucket" else graph.nodes
        return min(candidates, key=lambda v: (-graph.degree(v), v))
    if heuristic == "separator":
        # Prefer a balanced single-vertex separator, then maximum remaining degree.
        def separator_score(v):
            meter.charge(len(graph) + len(graph.edges))
            sizes = [len(c) for c in nx.connected_components(nx.restricted_view(graph, [v], []))]
            return max(sizes, default=0), -len(sizes), -graph.degree(v), v
        return min(graph, key=separator_score)

    def score(v):
        _, _, peak, work = _forecast([set(s) - {v} for s in scopes], cap, meter)
        if heuristic == "min_peak":
            return peak, v
        return 2*work, peak, v
    return min(graph, key=score)


def _sector_envelope(factors, meter, down, up):
    """Dominant unary assignment and independently maximized interaction envelope."""
    unary = {}
    upper = ONE
    for factor in factors:
        meter.charge(2 * len(factor.values))
        if len(factor.vars) == 1:
            v, = factor.vars
            a, b = unary.get(v, (ONE, ONE))
            unary[v] = (up.multiply(a, factor.values[(0,)][1]),
                        up.multiply(b, factor.values[(1,)][1]))
        else:
            upper = up.multiply(upper, max(x[1] for x in factor.values.values()))
    assignment = {}
    for v, (a, b) in unary.items():
        assignment[v] = int(b > a)
        upper = up.multiply(upper, up.add(a, b))
    lower = ONE
    for factor in factors:
        bits = tuple(assignment[v] for v in factor.vars)
        lower = down.multiply(lower, factor.values[bits][0])
    return lower, upper


def cutset_logz(model, meter, *, heuristic="first_bucket", resolution="exact",
                epsilon=.05, max_sectors=128):
    validate_model(model, meter)
    if heuristic not in HEURISTICS or resolution not in RESOLUTIONS:
        raise ValueError("unknown conditioning heuristic or sector resolver")
    if not math.isfinite(epsilon) or not 0 < epsilon <= 1 or type(max_sectors) is not int or not 1 <= max_sectors <= 4096:
        raise ValueError("invalid tolerance or sector limit")
    down = Context(prec=PRECISION, rounding=ROUND_FLOOR)
    up = Context(prec=PRECISION, rounding=ROUND_CEILING)
    factors = _eliminated_factors(model, (), meter, down, up)
    fixed = []
    cap = meter.budget.max_entries
    plan_start = meter.work
    forecasts = []
    while True:
        scopes = [set(f.vars).difference(fixed) for f in factors]
        order, first, peak, predicted = _forecast(scopes, cap, meter)
        forecasts.append(dict(peak=peak, work_per_sector=predicted, oversized=first))
        if peak <= cap:
            break
        if 2 << len(fixed) > max_sectors:
            raise BudgetExceeded("cutset sector limit exhausted")
        fixed.append(_choose(scopes, first, cap, meter, heuristic))
    plan_work = meter.work - plan_start
    lower = upper = ZERO
    sectors = []
    for bits in product((0, 1), repeat=len(fixed)):
        evidence = dict(zip(fixed, bits))
        before = meter.work
        meter.charge(sum(1 << (len(f.vars) - sum(v in evidence for v in f.vars)) for f in factors))
        reduced = [_restrict(f, evidence) for f in factors]
        method = "outward_ve"
        if resolution == "adaptive":
            a, b = _sector_envelope(reduced, meter, down, up)
            interval = _log_bounds(a, b, down, up)
            if within(sum(interval)/2, interval, epsilon):
                method = "unary_envelope"
        if method == "outward_ve":
            a, b = _contract(reduced, order, meter, down, up)
        lower, upper = down.add(lower, a), up.add(upper, b)
        sectors.append(dict(bits=bits, method=method, work=meter.work-before))
    ends = _log_bounds(lower, upper, down, up)
    point = sum(ends)/2
    return (dict(logz=point, certified_interval=ends, basis="directed_cutset",
                 meets_tolerance=within(point, ends, epsilon)),
            dict(heuristic=heuristic, conditioned=fixed, forecast=forecasts,
                 plan_work=plan_work, sectors=sectors))


def valid_params(p, number, integer):
    return (p["heuristic"] in HEURISTICS and p["resolution"] in RESOLUTIONS
            and number(p["epsilon"]) and 0 < p["epsilon"] <= 1
            and integer(p["max_sectors"], 1, 4096))
