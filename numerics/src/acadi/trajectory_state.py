"""Restartable, positive sum-product trajectories on binary variables.

A Box encloses the *unnormalized* factor in the product. Scalar boxes are
part of that product. Elimination is the distributive law, independently of
how many arguments each new table has. Bounds use correctly rounded Decimal
exp/log and IEEE binary64 elementary positive operations widened one ULP.
An out-of-range (including underflowed lower) result fails closed.
"""
from dataclasses import dataclass, replace
from decimal import Decimal
from numbers import Integral, Real
import json
import math

import numpy as np

from .factors import order_minfill
from .hybrid.verified import _exp_interval, _log_bounds
from .landscape_increments import _contexts
from .model import Ising
from .saw_counting import _float_interval
from .stage2.enclosure import outward_float
from .workflow import Budget, digest
from .workflow_executor import validate_model
from .workflow_factors import BudgetExceeded, Meter


def _index(x):
    return isinstance(x, Integral) and not isinstance(x, (bool, np.bool_)) and x >= 0


def _limits(work, entries):
    if not _index(work) or not _index(entries) or entries < 1:
        raise ValueError("expected finite integer work and table limits")


class TrajectoryLimit(BudgetExceeded):
    """Preserve actual work spent before declining the next allocation."""
    def __init__(self, work, peak, requested_work, requested_entries):
        self.work = work
        self.peak_entries = peak
        self.requested_work = requested_work
        self.requested_entries = requested_entries
        super().__init__(f"after work {work}, peak {peak}, request needs "
                         f"{requested_work} additional work and {requested_entries} entries")


@dataclass(frozen=True, eq=False)
class Box:
    scope: tuple
    lo: np.ndarray
    hi: np.ndarray
    owners: tuple

    def __post_init__(self):
        axes = tuple(self.scope)
        if any(not _index(v) for v in axes) or tuple(sorted(set(axes))) != axes:
            raise ValueError("factor needs distinct sorted nonnegative axes")
        owners = tuple(self.owners)
        if any(type(v) is not str or not v for v in owners) or len(set(owners)) != len(owners):
            raise ValueError("invalid original factor ownership")
        object.__setattr__(self, "scope", tuple(map(int, axes)))
        object.__setattr__(self, "owners", owners)
        for key in ("lo", "hi"):
            a = np.asarray(getattr(self, key), dtype=np.float64)
            if a.shape != (2,) * len(axes):
                raise ValueError("table shape must agree with its declared scope")
            # Immutable byte buffer also protects shared continuation branches.
            a = np.frombuffer(a.tobytes(order="C"), dtype=np.float64).reshape(a.shape)
            object.__setattr__(self, key, a)
        if not (np.all(self.lo > 0) and np.all(self.lo <= self.hi) and np.isfinite(self.hi).all()):
            raise ArithmeticError("expected strictly positive finite factor enclosure")

    @property
    def vars(self):
        return self.scope  # protocol consumed by acadi.factors.order_minfill

    def record(self):
        return dict(scope=list(self.scope), lower=self.lo.tolist(), upper=self.hi.tolist(),
                    owners=list(self.owners))


def _owners(factors):
    return sorted(s for f in factors for s in f.owners)


def _variables(factors):
    return tuple(sorted({i for f in factors for i in f.scope}))


def _expanded(array, scope, joint):
    return array.reshape(tuple(2 if i in scope else 1 for i in joint))


def _widen(x, upper):
    bound = np.nextafter(x, math.inf if upper else -math.inf)
    if not np.isfinite(bound).all() or np.any(bound <= 0):
        raise ArithmeticError("positive arithmetic exceeded supported binary64 range")
    return bound


def _product(factors, axes):
    if not factors:
        return np.array(1.0), np.array(1.0)
    first, *rest = factors
    lo = _expanded(first.lo, first.scope, axes)
    hi = _expanded(first.hi, first.scope, axes)
    for f in rest:
        lo = _widen(lo * _expanded(f.lo, f.scope, axes), False)
        hi = _widen(hi * _expanded(f.hi, f.scope, axes), True)
    return lo, hi


def _evidence(mapping):
    if mapping is None:
        return ()
    if any(not _index(i) or not isinstance(s, Integral) or isinstance(s, (bool, np.bool_))
           or int(s) not in (-1, 1) for i, s in mapping.items()):
        raise ValueError("invalid exterior evidence")
    return tuple(sorted((int(i), int(s)) for i, s in mapping.items()))


@dataclass(frozen=True, eq=False)
class State:
    """Trusted kernel state for the stated original region and ordered observable.

    Evidence records *external parent labels*. The caller supplies the exactly
    folded local Ising input. Calling start does not clamp local variables.
    """
    factors: tuple
    query: tuple
    evidence: tuple
    target: str
    work: int
    peak_entries: int
    max_work: int
    max_entries: int
    history: tuple = ()  # canonical immutable JSON event strings

    @classmethod
    def start(cls, model, query, *, evidence=None, max_work=2_000_000, max_entries=4096):
        _limits(max_work, max_entries)
        if not isinstance(model, Ising):
            raise TypeError("expected original positive Ising input")
        meter = Meter(Budget(max_spins=8192, max_work=max_work, max_entries=max_entries))
        validate_model(model, meter)
        query = tuple(query)
        if (len(query) > 2 or any(not _index(v) or v >= model.n for v in query)
                or len(set(query)) != len(query)):
            raise ValueError("query must contain zero to two distinct free local variables")
        query = tuple(map(int, query))
        evidence = _evidence(evidence)
        edges = sorted((int(min(i, j)), int(max(i, j)), w) for i, j, w in model.edges)
        original = [((i,), h) for i, h in enumerate(model.fields)]
        original.extend(((i,j), w) for i,j,w in edges)
        cells = 2*model.n + 4*len(edges)
        meter.charge(cells * 2, max(2, 4 if edges else 0))
        down, up = _contexts()
        # Cache is strictly local to this initialization; work is charged per cell.
        exp_cache = {}
        boxes = []
        fingerprint = []
        for scope, x in original:
            if not isinstance(x, Real) or x != float(x) or not math.isfinite(float(x)):
                raise ValueError("coefficient must be losslessly representable in binary64")
            x = float(x)
            if abs(x) > 700:
                raise ArithmeticError("coefficient outside binary64 exponent range")
            fingerprint.append([scope, x.hex()])
            for y in (x, -x):
                if y not in exp_cache:
                    l, h = _exp_interval(Decimal.from_float(y), down, up)
                    exp_cache[y] = outward_float(l, False), outward_float(h, True)
            a, b = exp_cache[x], exp_cache[-x]
            pairs = [b, a] if len(scope) == 1 else [a, b, b, a]
            rows = np.array(pairs).reshape((2,)*len(scope)+(2,))
            owner = ":".join(map(str, scope))
            boxes.append(Box(scope, rows[...,0], rows[...,1], (owner,)))
        return cls(tuple(boxes), query, evidence, digest(["regional-Ising/v1", fingerprint, evidence]),
                   meter.work, meter.peak_entries, max_work, max_entries)

    @property
    def remaining(self):
        return _variables(self.factors)

    @property
    def kind(self):
        return "positive_higher_order" if any(len(f.scope)>2 for f in self.factors) else "positive_binary"

    @property
    def events(self):
        return [json.loads(e) for e in self.history]

    def check(self, work, entries=0):
        if not _index(work) or not _index(entries):
            raise ValueError("invalid resource request")
        if entries > self.max_entries or work > self.max_work-self.work:
            raise TrajectoryLimit(self.work, self.peak_entries, int(work), int(entries))

    def _advance(self, boxes, op, detail, work, entries):
        self.check(work, entries)
        event = json.dumps(dict(op=op, detail=detail, work=int(work), entries=int(entries)),
                           sort_keys=True, separators=(",", ":"), allow_nan=False)
        return replace(self, factors=tuple(boxes), history=self.history+(event,),
                       work=self.work+int(work), peak_entries=max(self.peak_entries, int(entries)))

    def updated(self, factors, *, op, detail, work, peak_entries=0):
        """Trusted operation hook. The issuer must prove its pointwise identity.

        Data-only programs cannot supply factors or call this Python method.
        Ownership/shape checks alone do not certify an algebraic identity.
        """
        boxes = tuple(factors)
        if not all(isinstance(f, Box) for f in boxes):
            raise TypeError("positive factor boxes required")
        if _variables(boxes) != self.remaining or _owners(boxes) != _owners(self.factors):
            raise ValueError("replacement lost variables or original factor ownership")
        peak_entries = max([peak_entries, *(f.lo.size for f in boxes)])
        return self._advance(boxes, op, detail, work, peak_entries)

    def minfill(self):
        return tuple(order_minfill(self.factors, self.query))

    def for_query(self, query):
        """Use the same owned marginal weight to answer a new surviving observable."""
        query = tuple(query)
        if (len(query)>2 or any(not _index(i) or i not in self.remaining for i in query)
                or len(query)!=len(set(query))):
            raise ValueError("new observable contains an absent, duplicate or eliminated spin")
        auxiliary = {e["detail"]["auxiliary"] for e in self.events if "auxiliary" in e["detail"]}
        if auxiliary.intersection(query):
            raise ValueError("auxiliary labels cannot become physical query sites")
        new = tuple(map(int, query))
        event = dict(previous=list(self.query), query=list(new))
        return replace(self._advance(self.factors, "for_query", event, len(new)+1, 0), query=new)

    def eliminate(self, order):
        return self._eliminate(order, sliced=False)

    def eliminate_sliced(self, order):
        """Accumulate both eliminated-spin branches over only the surviving axes."""
        return self._eliminate(order, sliced=True)

    def _eliminate(self, order, *, sliced):
        order = tuple(order)
        remaining = set(self.remaining)
        if (any(not _index(v) or v not in remaining or v in self.query for v in order)
                or len(set(order)) != len(order)):
            raise ValueError("elimination order removes an absent, duplicate or protected variable")
        current = self
        for v in map(int,order):
            bucket = [f for f in current.factors if v in f.scope]
            axes = _variables(bucket)
            dest = tuple(i for i in axes if i != v)
            size = 1 << len(axes)
            entries = size//2 if sliced else size
            # Same arithmetic visit count in both orders; views and indexing add wall time.
            work = 2*size*max(0,len(bucket)-1) + size
            current.check(work, entries)
            if sliced:
                branches = []
                for spin in (0, 1):
                    lo = hi = None
                    for f in bucket:
                        positions = tuple(spin if a == v else slice(None) for a in f.scope)
                        sub = tuple(a for a in f.scope if a != v)
                        a = _expanded(f.lo[positions], sub, dest)
                        b = _expanded(f.hi[positions], sub, dest)
                        if lo is None:
                            lo, hi = a, b
                        else:
                            lo, hi = _widen(lo*a,False), _widen(hi*b,True)
                    branches.append((lo, hi))
                lo = _widen(branches[0][0]+branches[1][0],False)
                hi = _widen(branches[0][1]+branches[1][1],True)
            else:
                lo, hi = _product(bucket, axes)
                axis = axes.index(v)
                lo = _widen(lo.take(0,axis)+lo.take(1,axis),False)
                hi = _widen(hi.take(0,axis)+hi.take(1,axis),True)
            f = Box(dest, lo, hi, tuple(_owners(bucket)))
            rest = [a for a in current.factors if v not in a.scope]
            op = "eliminate_sliced" if sliced else "eliminate"
            current = current._advance([*rest, f], op, dict(variable=v, scope=list(axes)),
                                       work, entries)
        return current

    def gauge(self, variable=None, source=None, destination=None, multiplier=None):
        """Multiply a destination by D(s) and divide its source by the same D.

        D(-)=1. A finite positive binary64 D(+) defines an exact dyadic
        transfer, independent of stationarity. Default parameters balance
        one pair's mean conditional log contrasts, a local heuristic.
        """
        if variable is None and source is None and destination is None and multiplier is None:
            locations = {}
            scans = sum(2*f.lo.size*len(f.scope) for f in self.factors)
            self.check(scans)
            for k, f in enumerate(self.factors):
                for axis, v in enumerate(f.scope):
                    # Only initial selection is heuristic; directed updates use fixed D.
                    logw = (np.log(f.lo)+np.log(f.hi))*.5
                    contrast = logw.take(1,axis).mean()-logw.take(0,axis).mean()
                    locations.setdefault(v, []).append((float(contrast), k))
            choice = None
            for v, options in locations.items():
                if len(options)<2:
                    continue
                a, b = min(options), max(options)
                key = (b[0]-a[0], -v, b[1], a[1])
                if choice is None or key > choice:
                    choice = key
            if choice is None:
                self.check(scans)
                return self._advance(self.factors, "gauge", dict(selection="no_overlap"), scans, 0)
            contrast, neg_v, source, destination = choice
            variable = -neg_v
            multiplier = round(32*math.exp(min(math.log(8.), contrast/2.)))/32
            selected = True
        else:
            scans, selected = 0, False
        if (not _index(source) or not _index(destination) or source == destination
                or max(source,destination) >= len(self.factors) or not _index(variable)
                or not isinstance(multiplier, Real) or multiplier != float(multiplier)
                or not 0 < multiplier < math.inf):
            raise ValueError("invalid positive gauge")
        source, destination, variable = map(int, (source, destination, variable))
        multiplier = float(multiplier)
        boxes = list(self.factors)
        for i in (source, destination):
            if variable not in boxes[i].scope:
                raise ValueError("gauge needs an actual common spin")
        entries = max(boxes[i].lo.size for i in (source, destination))
        work = scans + 2*sum(boxes[i].lo.size for i in (source, destination))
        self.check(work, entries)
        for i in (source, destination):
            f = boxes[i]
            d = _expanded(np.array([1.,multiplier]), (variable,), f.scope)
            operation = np.divide if i == source else np.multiply
            boxes[i] = Box(f.scope, _widen(operation(f.lo, d),False), _widen(operation(f.hi,d),True), f.owners)
        return self._advance(boxes, "gauge", dict(variable=variable, source=source,
                             destination=destination, multiplier=multiplier, automatic=selected), work, entries)

    def finish(self):
        state = self.eliminate(self.minfill())
        axes = tuple(sorted(state.query))
        cells = 1 << len(axes)
        # The final normalization operates on at most four entries.
        work = 2*cells*max(0,len(state.factors)-1) + 2*cells*cells
        state.check(work, cells)
        low, high = _product(state.factors, axes)
        if state.query:
            from fractions import Fraction
            perm = tuple(axes.index(v) for v in state.query)
            lows = [Fraction(float(x)) for x in np.transpose(low,perm).flat]
            highs = [Fraction(float(x)) for x in np.transpose(high,perm).flat]
            pairs = [_float_interval(l/(l+sum(highs)-h), h/(h+sum(lows)-l)) for l,h in zip(lows,highs)]
            lower, upper = map(list, zip(*pairs))
            kind = "marginal"
        else:
            lower, upper = _log_bounds(Decimal.from_float(float(low)), Decimal.from_float(float(high)), *_contexts())
            kind = "logz"
        return dict(kind=kind, query=list(self.query), lower=lower, upper=upper,
                    basis="directed_positive_sum_product", work=state.work+work,
                    peak_entries=max(cells,state.peak_entries), target=self.target,
                    order=[e["detail"]["variable"] for e in state.events if e["op"] in ("eliminate","eliminate_sliced")])

    def require_pairwise(self):
        if any(len(f.scope)>2 for f in self.factors):
            raise ValueError("operation requires pairwise factors; unresolved higher-order tables remain")

    def profile(self):
        """Exploratory diagnostics on the largest actual factor; no rank truncation.

        Work is separate from path cost; used for selecting an action only when charged
        by the invoking experiment. One centered bipartition and all midpoint-log
        Walsh coefficients are profiled on this factor.
        """
        f = max(self.factors, key=lambda f: (len(f.scope), f.scope))
        d = len(f.scope)
        logv = (np.log(f.lo)+np.log(f.hi))*.5
        w = np.exp(logv-np.max(logv)).reshape(1<<(d//2),-1)
        s = np.linalg.svd(w, compute_uv=False)
        coefficients = logv.copy()
        for axis in range(d):
            left, right = coefficients.take(0,axis), coefficients.take(1,axis)
            coefficients = np.stack(((right+left)*.5,(right-left)*.5),axis=axis)
        higher = [abs(float(a)) for ix,a in np.ndenumerate(coefficients) if sum(ix)>2]
        next_sizes = {}
        for v in self.remaining:
            if v not in self.query:
                next_sizes[v] = 1 << len({u for b in self.factors if v in b.scope for u in b.scope})
        return dict(representation=self.kind, remaining=len(self.remaining), factors=len(self.factors),
                    largest_scope=list(f.scope), largest_entries=f.lo.size,
                    live_endpoint_bytes=sum(b.lo.nbytes+b.hi.nbytes for b in self.factors),
                    next_min_bucket=min(next_sizes.values(),default=0),
                    next_max_bucket=max(next_sizes.values(),default=0),
                    log_range=float(np.ptp(logv)), singular_values=s.tolist(),
                    rank_relative_1e_8=int(np.count_nonzero(s>s[0]*1e-8)),
                    sparsity_exact=0., higher_order_l1=sum(higher), higher_order_max=max(higher,default=0.),
                    profile_work=int(f.lo.size*(2*d+1+min(w.shape)) + sum(len(b.scope)**2 for b in self.factors)),
                    resources=dict(work=self.work, remaining=self.max_work-self.work, peak_entries=self.peak_entries))

    def to_dict(self):
        record = dict(schema="acadi-positive-trajectory-v1", kind=self.kind, target=self.target,
                      query=list(self.query), evidence=[list(p) for p in self.evidence], remaining=list(self.remaining),
                      factors=[f.record() for f in self.factors], history=self.events,
                      scalars="included_in_factors", work=self.work, peak_entries=self.peak_entries,
                      max_work=self.max_work, max_entries=self.max_entries)
        return {**record, "digest":digest(record)}

    @classmethod
    def from_dict(cls, doc, model=None, *, query=None, evidence=None, trusted_digest=None,
                  max_work=2_000_000, max_entries=4096):
        """Replay from a trusted original target, or use a trusted issuer's external digest.

        A digest embedded in the handed-off JSON is insufficient. Replay of a
        foreign trusted operation requires its issuer's receipt. Caller limits
        are hard ceilings regardless of the serialized budget.
        """
        _limits(max_work,max_entries)
        if type(doc) is not dict or doc.get("schema")!="acadi-positive-trajectory-v1":
            raise ValueError("unknown checkpoint type")
        content = {k:v for k,v in doc.items() if k!="digest"}
        if digest(content) != doc.get("digest"):
            raise ValueError("checkpoint contents and digest differ")
        _limits(doc["max_work"],doc["max_entries"])
        if doc["max_work"] > max_work or doc["max_entries"] > max_entries:
            raise ValueError("checkpoint budget exceeds recipient limits")
        if query is not None and list(query)!=doc["query"]:
            raise ValueError("wrong requested observable")
        if evidence is not None and [list(p) for p in _evidence(evidence)]!=doc["evidence"]:
            raise ValueError("wrong exterior evidence")
        if model is not None:
            initial = next((e["detail"]["previous"] for e in doc["history"] if e["op"]=="for_query"), doc["query"])
            state = cls.start(model, initial, evidence=dict(doc["evidence"]),
                              max_work=doc["max_work"], max_entries=doc["max_entries"])
            if state.target != doc["target"]:
                raise ValueError("checkpoint originates from a different original target")
        elif trusted_digest is None:
            raise ValueError("need a trusted original model or an independent issuer digest")
        if trusted_digest is not None:
            if trusted_digest != doc["digest"]:
                raise ValueError("issuer receipt and checkpoint differ")
            factors = tuple(Box(tuple(f["scope"]), f["lower"], f["upper"], tuple(f["owners"])) for f in doc["factors"])
            events = tuple(json.dumps(e, sort_keys=True, separators=(",",":"),allow_nan=False) for e in doc["history"])
            state = cls(factors,tuple(doc["query"]),tuple(map(tuple,doc["evidence"])),doc["target"],
                        doc["work"],doc["peak_entries"],doc["max_work"],doc["max_entries"],events)
        else:
            for event in doc["history"]:
                op, params = event["op"], event["detail"]
                if op=="eliminate":
                    state=state.eliminate([params["variable"]])
                elif op=="eliminate_sliced":
                    state=state.eliminate_sliced([params["variable"]])
                elif op=="for_query":
                    state=state.for_query(params["query"])
                elif op=="gauge" and (params.get("automatic") or params.get("selection")=="no_overlap"):
                    state=state.gauge()
                elif op=="gauge":
                    state=state.gauge(**{k:params[k] for k in ("variable","source","destination","multiplier")})
                else:
                    raise ValueError("trusted issuer receipt required for this transformation")
        if state.to_dict()["digest"] != doc["digest"]:
            raise ValueError("trusted replay and requested checkpoint differ")
        return state
