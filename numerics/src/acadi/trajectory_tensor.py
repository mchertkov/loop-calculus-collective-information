"""Staged positive rank compression and exact signed edge-excitation contraction."""
from dataclasses import dataclass
import json
from decimal import Decimal

import numpy as np

from .factors import order_minfill
from .loop_calculus import _Arithmetic, _Sets
from .stage2.enclosure import outward_float
from .trajectory_state import Box
from .workflow import digest
from .workflow_factors import BudgetExceeded


def _down(x):
    return np.nextafter(x, -np.inf)


def _up(x):
    return np.nextafter(x, np.inf)


def rank_split(state, splits=1, *, full_residual=False):
    """Replace each selected higher-order table by a positive dyadic product and residual.

    Full mode retains a separate factor enclosing every residual value. Compact mode
    bounds the residual uniformly over right assignments *for each left assignment*.
    """
    if type(splits) is not int or not 1 <= splits <= 32 or type(full_residual) is not bool:
        raise ValueError("rank split expects 1..32 tables and a boolean residual flag")
    eligible = sorted((f for f in state.factors if len(f.scope) >= 3),
                      key=lambda f: (-len(f.scope), f.scope, f.owners))
    if not eligible:
        raise ValueError("rank split requires a factor with three or more axes")
    for f in eligible[:splits]:
        d = len(f.scope)
        mid = d // 2
        nr, nc = 1 << mid, 1 << (d-mid)
        cells = nr * nc
        # Dense thin SVD, row/column extraction, diagnostic and bound evaluations.
        work = cells * (8*min(nr, nc) + 28)
        state.check(work, cells)
        lo, hi = f.lo.reshape(nr, nc), f.hi.reshape(nr, nc)
        u, s, vh = np.linalg.svd(0.5*lo + 0.5*hi, full_matrices=False)
        a, b = np.abs(u[:, 0])*s[0], np.abs(vh[0, :])
        if not np.all(np.isfinite(a)) or not np.all(a > 0) or not np.all(b > 0):
            raise ArithmeticError("leading singular vectors do not represent a positive finite proposal")
        product = a[:, None] * b
        if not np.all(_down(product) > 0) or not np.all(np.isfinite(_up(product))):
            raise ArithmeticError("rank reference underflow or overflow")
        rlo, rhi = _down(lo / _up(product)), _up(hi / _down(product))
        if not np.all(np.isfinite(rhi)) or not np.all(rlo > 0):
            raise ArithmeticError("invalid positive residual range")
        left, right = f.scope[:mid], f.scope[mid:]
        keep = [t for t in state.factors if t is not f]
        if full_residual:
            keep.append(Box(f.scope, rlo.reshape(f.lo.shape), rhi.reshape(f.hi.shape), f.owners))
            amin = amax = a
            owners = ()
        else:
            amin = _down(a * rlo.min(axis=1))
            amax = _up(a * rhi.max(axis=1))
            owners = f.owners
        keep.extend([Box(left, amin.reshape((2,)*len(left)), amax.reshape((2,)*len(left)), owners),
                     Box(right, b.reshape((2,)*len(right)), b.reshape((2,)*len(right)), ())])
        detail = dict(scope=list(f.scope), owners=list(f.owners), matricization=[nr, nc],
                      spectrum=s.tolist(), empirical_rank_1e_8=int(np.sum(s>s[0]*1e-8)),
                      residual_lower=float(rlo.min()), residual_upper=float(rhi.max()),
                      worst_row_ratio=float(_up(rhi.max(axis=1)/rlo.min(axis=1)).max()),
                      exact_residual_table=full_residual, input_entries=cells,
                      replacement_entries=nr+nc+(cells if full_residual else 0),
                      scratch_bytes_estimate=8*(12*cells+4*min(nr,nc)**2))
        state = state.updated(keep, op="rank_split", detail=detail, work=work, peak_entries=cells)
    return state


def rank_then_contract(state, splits=1, *, full_residual=False):
    reduced = rank_split(state, splits, full_residual=full_residual)
    result = reduced.finish()
    result["tensor_stages"] = [record for record in reduced.events
                               if record["op"] == "rank_split"]
    return result


@dataclass(frozen=True, eq=False)
class _Signed:
    vars: tuple
    lo: np.ndarray
    hi: np.ndarray


class _Counter:
    def __init__(self, state):
        self.work = state.work
        self.peak = state.peak_entries
        self.max_work = state.max_work
        self.max_entries = state.max_entries

    def add(self, operations, entries=1):
        if self.work + operations > self.max_work or entries > self.max_entries:
            error = BudgetExceeded("signed loop continuation exceeds work or table ceiling")
            error.work = error.charged_work = self.work
            error.peak_entries = self.peak
            raise error
        self.work += operations
        self.peak = max(self.peak, entries)


def _join(bucket, meter):
    axes = tuple(sorted({v for f in bucket for v in f.vars}))
    size = 1 << len(axes)
    meter.add(size * max(1, 10 * len(bucket)), size)
    lo = hi = np.ones((2,)*len(axes), dtype=float)
    for f in bucket:
        shape = tuple(2 if v in f.vars else 1 for v in axes)
        a, b = f.lo.reshape(shape), f.hi.reshape(shape)
        if np.all(lo >= 0) and np.all(a >= 0):
            lo, hi = _down(lo*a), _up(hi*b)
        else:
            # Four corner products are required for intervals crossing zero.
            products = (lo*a, lo*b, hi*a, hi*b)
            lo, hi = _down(np.minimum.reduce(products)), _up(np.maximum.reduce(products))
    if not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)):
        raise ArithmeticError("signed contraction exceeded binary64 range")
    return _Signed(axes, lo, hi)


def _sum_branch(factors, query, meter):
    fs = list(factors)
    nodes = {v for f in fs for v in f.vars}
    meter.add(len(nodes)**2 + sum(len(f.vars)**2 for f in fs))
    order = order_minfill(fs, query)
    for v in order:
        group = [f for f in fs if v in f.vars]
        joint = _join(group, meter)
        axis = joint.vars.index(v)
        meter.add(joint.lo.size*2)
        lo = _down(joint.lo.take(0, axis=axis) + joint.lo.take(1, axis=axis))
        hi = _up(joint.hi.take(0, axis=axis) + joint.hi.take(1, axis=axis))
        fs = [f for f in fs if v not in f.vars] + [_Signed(tuple(x for x in joint.vars if x!=v), lo, hi)]
    joined = _join(fs, meter)
    axes = [joined.vars.index(v) for v in query]
    return joined.lo.transpose(axes).reshape(-1), joined.hi.transpose(axes).reshape(-1)


def _split_edge(f):
    # F(s,t) = a(t) + s d(t), including for non-symmetric positive pair tables.
    i, j = f.scope
    alo = _down(_down(f.lo[0] + f.lo[1])*0.5)
    ahi = _up(_up(f.hi[0] + f.hi[1])*0.5)
    dlo = _down(_down(f.lo[1] - f.hi[0])*0.5)
    dhi = _up(_up(f.hi[1] - f.lo[0])*0.5)
    ones = np.ones(2)
    signs = np.array([-1., 1.])
    # Retain even an isolated i as a dummy unary identity.
    leading = [_Signed((i,), ones, ones), _Signed((j,), alo, ahi)]
    excitation = [_Signed((i,), signs, signs), _Signed((j,), dlo, dhi)]
    return leading, excitation


def _probabilities(lo, hi):
    lo, hi = np.maximum(0., lo), np.maximum(0., hi)
    if np.any(lo > hi) or not np.any(hi > 0):
        raise ArithmeticError("inconsistent signed sector bounds")
    lower, upper = [], []
    for k in range(len(lo)):
        other_lo = other_hi = 0.
        for j in range(len(lo)):
            if j != k:
                other_lo = max(0., _down(other_lo + lo[j]))
                other_hi = _up(other_hi + hi[j])
        den_lo, den_hi = max(0., _down(hi[k]+other_lo)), _up(lo[k]+other_hi)
        lower.append(max(0., float(_down(lo[k]/den_hi))) if den_hi else 0.)
        upper.append(min(1., float(_up(hi[k]/den_lo))) if den_lo else 1.)
    return lower, upper


def loop_then_contract(state, cuts=1):
    """Expand selected chords and contract the disjoint first-excitation tails.

    For original Ising edges this is a partial high-temperature loop expansion.
    For general pair factors its rigorous identity is a one-index Walsh expansion.
    Any other positive higher-order table remains an unexpanded elementary factor.
    """
    if type(cuts) is not int or not 1 <= cuts <= 16:
        raise ValueError("loop cuts must be an integer in [1,16]")
    meter = _Counter(state)
    meter.add(len(state.factors)*4 + len(state.remaining))
    labels = {v:k for k,v in enumerate(state.remaining)}
    forest = _Sets(len(labels))
    selected = []
    for idx, f in enumerate(state.factors):
        if len(f.scope) == 2 and not forest.join(*(labels[v] for v in f.scope)):
            selected.append(idx)
            if len(selected) == cuts:
                break
    if not selected:
        error = ValueError("loop expansion needs a pairwise chord")
        error.charged_work = error.work = meter.work
        raise error
    meter.add(30*len(selected))
    splits = [_split_edge(state.factors[i]) for i in selected]
    base = [_Signed(f.scope, f.lo, f.hi) for f in state.factors]
    branches = []
    # leading: all selected edges in their vacuum state. Tail j: earlier edges
    # in vacuum, chord j excited, all later edges retain both contributions.
    for first in [None, *range(len(selected))]:
        removed = selected if first is None else selected[:first+1]
        fs = [f for j,f in enumerate(base) if j not in removed]
        for k in range(len(removed)):
            fs.extend(splits[k][int(k==first)])
        before = meter.work
        l, h = _sum_branch(fs, state.query, meter)
        branches.append(dict(first_excitation=first, lower=l.tolist(), upper=h.tolist(),
                             contraction_work=meter.work-before))
    meter.add(12*len(branches)*(1 << len(state.query)))
    lo = hi = np.zeros(1 << len(state.query))
    for branch in branches:
        lo, hi = _down(lo+branch["lower"]), _up(hi+branch["upper"])
    result = _result(state, meter, lo, hi, "signed_disjoint_chord_elimination")
    result["tensor_stages"] = dict(chords=[list(state.factors[i].scope) for i in selected],
                                   requested_cuts=cuts, branches=branches,
                                   remainder_method="signed VE on each disjoint first excitation")
    return result


def _result(state, meter, lo, hi, basis):
    if np.any(~np.isfinite(lo)) or np.any(~np.isfinite(hi)) or np.any(hi <= 0):
        raise ArithmeticError("signed sector cancellation lost positivity or finiteness")
    if state.query:
        lower, upper = _probabilities(lo, hi)
        kind = "marginal"
    else:
        if lo[0] <= 0:
            raise ArithmeticError("signed sum enclosure cannot certify a finite logZ")
        logz = _Arithmetic(48).ln(tuple(Decimal.from_float(float(x)) for x in (lo[0],hi[0])))
        lower, upper = outward_float(logz[0],False), outward_float(logz[1],True)
        kind = "logz"
    return dict(kind=kind, query=list(state.query), target=state.target, basis=basis,
                lower=lower, upper=upper, work=meter.work, peak_entries=meter.peak)


def _sheared(tensor, site, t, dual):
    """Shear G or its inverse transpose on a binary axis (t is exact dyadic)."""
    i = tensor.vars.index(site)
    lo, hi = np.moveaxis(tensor.lo,i,0).copy(), np.moveaxis(tensor.hi,i,0).copy()
    if t and dual:
        lo[1] = _down(lo[1] - _up(t*hi[0]))
        hi[1] = _up(hi[1] - _down(t*lo[0]))
    elif t:
        lo[0] = _down(lo[0] + _down(t*lo[1]))
        hi[0] = _up(hi[0] + _up(t*hi[1]))
    return _Signed(tensor.vars, np.moveaxis(lo,0,i), np.moveaxis(hi,0,i))


def shear_stage(state, choice="fixed"):
    """Exact paired wire gauge on one current bucket, followed by signed elimination.

    At fixed values of other spins the eliminated index is a two-dimensional
    inner product. All factors incident to that index occupy exactly two tensors.
    """
    if choice not in ("identity","fixed","optimized"):
        raise ValueError("unknown wire shear")
    meter = _Counter(state)
    meter.add(len(state.remaining)**2 + sum(len(f.scope)**2 for f in state.factors))
    fs = [_Signed(f.scope,f.lo,f.hi) for f in state.factors]
    site = next((v for v in state.minfill() if sum(v in f.vars for f in fs) >= 2),None)
    if site is None:
        error = ValueError("paired gauge requires an unprotected variable with two incident factors")
        error.work = meter.work
        raise error
    bucket = sorted((f for f in fs if site in f.vars), key=lambda f:(len(f.vars),f.vars))
    # Separate the largest table; joining the other factors is explicitly charged.
    a, b = _join(bucket[:-1], meter), bucket[-1]
    other = [f for f in fs if site not in f.vars]
    choices = {"identity":[0.], "fixed":[1.5], "optimized":[0., 0.5, 1., 1.5, 2.]}[choice]
    best_score = np.inf
    costs = []
    for t in choices:
        size = a.lo.size+b.lo.size
        meter.add(12*size,max(a.lo.size,b.lo.size))
        left = _sheared(a,site,t,False)
        right = _sheared(b,site,t,True)
        score = float(np.sum(np.maximum(np.abs(left.lo),np.abs(left.hi))) *
                      np.sum(np.maximum(np.abs(right.lo),np.abs(right.hi))))
        if not np.isfinite(score):
            raise ArithmeticError("local gauge score overflowed")
        costs.append(dict(shear=t, absolute_product_proxy=score))
        if score < best_score:
            best_score, selected, new_a, new_b = score,t,left,right
    detail = dict(site=site, bucket_scopes=[list(f.vars) for f in bucket], shear=selected,
                  trials=costs, choice=choice, preprocessing_work=meter.work-state.work,
                  negative_entries=sum(int(np.sum(f.hi<0)) for f in (new_a,new_b)),
                  interval_proven_zero_entries=sum(int(np.sum((f.lo==0)&(f.hi==0))) for f in (new_a,new_b)),
                  final_scopes=[list(new_a.vars),list(new_b.vars)])
    # All transformed buffers belong to this stage; unaffected positive boxes
    # already have immutable buffers. Freeze the new signed tables the same way.
    def freeze(t):
        def frozen(x):
            return np.frombuffer(x.tobytes(), dtype=np.float64).reshape(x.shape)
        return _Signed(t.vars,frozen(t.lo),frozen(t.hi))
    return SignedBucket(state,tuple([*other,freeze(new_a),freeze(new_b)]),meter.work,meter.peak,
                        json.dumps(detail,sort_keys=True,separators=(",",":"),allow_nan=False))


@dataclass(frozen=True, eq=False)
class SignedBucket:
    """A transformed contraction. Its elementary entries can be negative."""
    source: object
    tensors: tuple
    work: int
    peak_entries: int
    stage_json: str

    def finish(self):
        meter = _Counter(self.source)
        meter.work, meter.peak = self.work, self.peak_entries
        lo, hi = _sum_branch(self.tensors,self.source.query,meter)
        result = _result(self.source,meter,lo,hi,"paired_signed_gauge_elimination")
        result["tensor_stages"] = dict(**json.loads(self.stage_json), contraction_work=meter.work-self.work)
        return result

    def to_dict(self):
        # Serialization belongs to the broker; it may reuse the immutable state
        # across local operations without serializing all tensors first.
        data = dict(schema="acadi-signed-bucket-v1", source_digest=self.source.to_dict()["digest"],
                    query=list(self.source.query), target=self.source.target,
                    work=self.work, peak_entries=self.peak_entries,
                    max_entries=self.source.max_entries, max_work=self.source.max_work,
                    stage=json.loads(self.stage_json), evidence=[list(x) for x in self.source.evidence],
                    tensors=[dict(axes=list(t.vars),lower=t.lo.tolist(),upper=t.hi.tolist()) for t in self.tensors])
        return {**data,"digest":digest(data)}

    @classmethod
    def from_dict(cls, document, source):
        """Recover from a trusted positive precursor by replay, including its budget."""
        if not isinstance(document,dict) or document.get("schema")!="acadi-signed-bucket-v1":
            raise ValueError("wrong signed checkpoint schema")
        if document.get("source_digest") != source.to_dict()["digest"]:
            raise ValueError("signed checkpoint has a different positive precursor")
        signed = shear_stage(source,document["stage"]["choice"])
        if signed.to_dict()!=document:
            raise ValueError("signed checkpoint cannot be verified against positive precursor")
        return signed


def shear_then_contract(state, choice="fixed"):
    return shear_stage(state,choice).finish()
