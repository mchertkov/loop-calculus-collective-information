"""Outward sparse wire elimination after paired, exactly invertible dyadic shears."""
from dataclasses import dataclass
from decimal import Decimal
from itertools import product

from .factors import order_minfill
from .loop_calculus import _Arithmetic, _absolute, _boltzmann, _decimal, _neg, _strings, ONE, ZERO
from .workflow_factors import BudgetExceeded


@dataclass
class _Factor:
    vars: tuple
    table: dict


def _shear(ar, factor, wire, step, dual):
    """Act by G(t) on the spin and G(t)^(-T) on its pair tensor."""
    axis = factor.vars.index(wire)
    step = step.copy_negate() if dual else step
    table = dict(factor.table)
    for bits, value in factor.table.items():
        from_bit = 0 if dual else 1
        if bits[axis] != from_bit:
            continue
        target = bits[:axis] + (1-from_bit,) + bits[axis+1:]
        table[target] = ar.add(table.get(target, ZERO), ar.mul((step, step), value))
        if table[target] == ZERO:
            del table[target]
    return _Factor(factor.vars, table)


def _local_score(ar, factor):
    z = factor.table.get((0,)*len(factor.vars), ZERO)
    if z[0] <= 0:
        return None
    absolute = ZERO
    for v in factor.table.values():
        absolute = ar.add(absolute, _absolute(v))
    return ar.div(absolute, z)[1]


def _contract(ar, original, order, max_cells):
    fs = list(original)
    peak = sum(len(f.table) for f in fs)
    joins = 0
    for wire in order:
        bucket = [f for f in fs if wire in f.vars]
        fs = [f for f in fs if wire not in f.vars]
        if not 1 <= len(bucket) <= 2:
            raise ArithmeticError("wire incidence lost")
        f = bucket[0]
        g = bucket[1] if len(bucket) == 2 else _Factor((), {(): ONE})
        shared = tuple(w for w in g.vars if w in f.vars)
        shared_f = [f.vars.index(w) for w in shared]
        shared_g = [g.vars.index(w) for w in shared]
        extra = [k for k, w in enumerate(g.vars) if w not in shared]
        joint = f.vars + tuple(g.vars[k] for k in extra)
        cut = joint.index(wire)
        axes = joint[:cut] + joint[cut+1:]
        # Original factors stay live during the signed and absolute passes.
        # Count hash index rows and reserve the dense upper limit for the output.
        live = (sum(len(t.table) for t in original) + sum(len(t.table) for t in fs) +
                len(f.table) + 2*len(g.table) + (1 << len(axes)))
        if live > max_cells:
            raise BudgetExceeded("wire VE live entry cap")
        peak = max(peak, live)
        ar.charge(2*len(fs) + len(g.table)*(1+len(shared)) + len(f.table)*(1+len(shared)))
        index = {}
        for bits, value in g.table.items():
            key = tuple(bits[k] for k in shared_g)
            index.setdefault(key, []).append((tuple(bits[k] for k in extra), value))
        output = {}
        for bits, value in f.table.items():
            key = tuple(bits[k] for k in shared_f)
            for extension, right in index.get(key, ()):
                ar.charge(2+len(joint))
                state = bits + extension
                reduced = state[:cut] + state[cut+1:]
                output[reduced] = ar.add(output.get(reduced, ZERO), ar.mul(value, right))
                joins += 1
        fs.append(_Factor(axes, {k:v for k, v in output.items() if v != ZERO}))
    return ar.prod(f.table.get((), ZERO) for f in fs), peak, joins


def gauge_contract(model, *, gauge='shear', fixed_spins=None, precision=48,
                   max_cells=65536, max_work=2_000_000):
    """Signed interval Z, absolute-wire sum, average sign, vacuum and dangling sectors.

    'identity' preserves structural zeros. 'shear' sets all paired shears
    to 3/2. 'optimized' tries four dyadic choices on every fourth wire.
    Inputs use original binary64 or exact Decimal Hamiltonian coefficients.
    """
    if gauge not in ('identity','shear','optimized') or not 16<=precision<=256:
        raise ValueError('invalid gauge or precision')
    ar = _Arithmetic(precision, max_work=max_work)
    pins = dict(fixed_spins or {})
    if any(not 0<=v<model.n or s not in (-1,1) for v,s in pins.items()):
        raise ValueError('invalid pin')
    n, m = model.n, len(model.edges)
    incidence = [[] for _ in range(n)]
    for k,(i,j,_) in enumerate(model.edges):
        if not (0<=i<n and 0<=j<n and i!=j):
            raise ValueError('invalid pair endpoints')
        incidence[i].append(2*k)
        incidence[j].append(2*k+1)
    # Hold source, transformed and trial factors plus absolute factors and scratch.
    source_cells = 4*m + sum(1 << len(row) for row in incidence)
    prep_peak = 6*source_cells + 4*m
    if prep_peak > max_cells:
        raise BudgetExceeded("gauge setup live entry cap")
    ar.charge(n+8*m)
    fs = []
    for v, (h, wires) in enumerate(zip(model.fields,incidence,strict=True)):
        d = _decimal(h)
        weights = _boltzmann(ar, (d,d))
        table = {}
        for bit, value in enumerate(weights):
            if pins.get(v, 2*bit-1) == 2*bit-1:
                key = (bit,)*len(wires)
                table[key] = ar.add(table.get(key,ZERO),value)
        fs.append(_Factor(tuple(wires),table))
    for k,(_,_,coupling) in enumerate(model.edges):
        d = _decimal(coupling)
        off, diag = _boltzmann(ar,(d,d))
        fs.append(_Factor((2*k,2*k+1),{(i,j):diag if i==j else off for i,j in product(range(2),repeat=2)}))
    steps = [Decimal(0) if gauge=='identity' else Decimal('1.5') for _ in range(2*m)]
    endpoints = [(v,n+k) for k,(i,j,_) in enumerate(model.edges) for v in (i,j)]
    for wire,(v,e) in enumerate(endpoints):
        if steps[wire]:
            fs[v] = _shear(ar,fs[v],wire,steps[wire],False)
            fs[e] = _shear(ar,fs[e],wire,steps[wire],True)
    def score():
        scores = [_local_score(ar,f) for f in fs]
        return ar.prod((q,q) for q in scores)[1] if None not in scores else None
    initial = score()
    accepted = trials = 0
    if gauge=='optimized':
        for wire in range(0,2*m,4):
            v,e = endpoints[wire]
            left,right = fs[v],fs[e]
            old = steps[wire]
            best = None
            for trial in map(Decimal, ('1.5','0.5','1','2')):
                delta = ar.down.subtract(trial,old)  # exactly dyadic
                a,b = ((_shear(ar,left,wire,delta,False),_shear(ar,right,wire,delta,True))
                       if delta else (left,right))
                l,r = _local_score(ar,a),_local_score(ar,b)
                trials += 1
                if l is None or r is None:
                    continue
                value = ar.mul((l,l),(r,r))[1]
                if best is None or value<best[0]:
                    best = value,trial,a,b
            if best is not None and best[1]!=old:
                _,steps[wire],fs[v],fs[e] = best
                accepted += 1
    final = score()
    zero_bits = [(0,)*len(f.vars) for f in fs]
    vacs = [f.table.get(bits,ZERO) for bits,f in zip(zero_bits,fs)]
    vacuum = ar.prod(vacs)
    singles = ZERO
    single_abs = ZERO
    for wire,(v,e) in enumerate(endpoints):
        pending = []
        for idx, (f,bits) in enumerate(zip(fs,zero_bits)):
            if idx in (v,e):
                k = f.vars.index(wire)
                bits = bits[:k] + (1,) + bits[k+1:]
                pending.append(f.table.get(bits,ZERO))
            else:
                pending.append(vacs[idx])
        term = ar.prod(pending)
        singles, single_abs = ar.add(singles,term), ar.add(single_abs,_absolute(term))
    ar.charge((2*m)**2 + 2*m*len(fs))
    order = order_minfill(fs)
    signed, peak, joins = _contract(ar, fs, order, max_cells-source_cells)
    abs_fs = [_Factor(f.vars,{k:_absolute(v) for k,v in f.table.items()}) for f in fs]
    absolute, peak_abs, joins_abs = _contract(ar, abs_fs, order, max_cells-source_cells)
    ratio = ar.div(signed,absolute)
    return dict(z_interval=_strings(signed), abs_interval=_strings(absolute),
                average_sign=_strings((max(Decimal(0),ratio[0]),min(Decimal(1),ratio[1]))),
                vacuum=_strings(vacuum), single_wire_sum=_strings(singles),
                single_wire_abs_sum=_strings(single_abs), gauges=list(map(str,steps)), order=order,
                optimization=dict(trials=trials, accepted=accepted,
                       initial_upper_objective=str(initial),final_upper_objective=str(final)),
                negative_local_entries=sum(v[1]<0 for f in fs for v in f.table.values()),
                structural_zero_entries=source_cells-sum(len(f.table) for f in fs),
                possible_wire_assignments=1 << (2*m), sparse_rows_joined=joins, absolute_rows_joined=joins_abs,
                work=ar.work, peak_cells=max(prep_peak,source_cells+peak,source_cells+peak_abs), precision=precision)
