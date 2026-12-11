"""Small signed binary tensor networks. Axis transforms act on column vectors.

The input Ising representation uses one binary wire per spin--pair incidence.
Vacuum normalization and signed contraction are float64 numerical operations.
"""
from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from ..model import Ising


@dataclass(frozen=True)
class Tensor:
    wires: tuple[int, ...]
    values: np.ndarray

    def __post_init__(self):
        value = np.asarray(self.values, dtype=float)
        if len(set(self.wires)) != len(self.wires) or value.shape != (2,) * len(self.wires):
            raise ValueError("one binary axis per distinct wire is required")
        if not np.isfinite(value).all():
            raise ValueError("nonfinite tensor")
        object.__setattr__(self, "values", value)


@dataclass(frozen=True)
class Network:
    tensors: tuple[Tensor, ...]

    @property
    def wires(self) -> tuple[int, ...]:
        return tuple(sorted({w for t in self.tensors for w in t.wires}))


def normal_graph(model: Ising, *, max_tensor_entries: int = 4096) -> Network:
    """Equality tensors carry unary weights. Each pair tensor owns two wires."""
    at_spin = [[] for _ in range(model.n)]
    pairs = []
    spins = np.array([-1., 1.])
    for k, (i, j, coupling) in enumerate(model.edges):
        if i == j or not (0 <= i < model.n and 0 <= j < model.n):
            raise ValueError("expected distinct Ising pair endpoints")
        pair = (2 * k, 2 * k + 1)
        at_spin[i].append(pair[0])
        at_spin[j].append(pair[1])
        pairs.append(Tensor(pair, np.exp(coupling * np.outer(spins, spins))))
    copies = []
    for wires, h in zip(at_spin, model.fields, strict=True):
        if (1 << len(wires)) > max_tensor_entries:
            raise ValueError("spin tensor entry budget")
        weights = np.exp(h * spins)
        if wires:
            table = np.zeros((2,) * len(wires))
            table[(0,) * len(wires)], table[(1,) * len(wires)] = weights
        else:
            table = np.array(weights.sum())
        copies.append(Tensor(tuple(wires), table))
    return Network(tuple(copies + pairs))


def _endpoints(network):
    ends = {}
    for k, tensor in enumerate(network.tensors):
        for axis, wire in enumerate(tensor.wires):
            ends.setdefault(wire, []).append((k, axis))
    if any(len(pair) != 2 for pair in ends.values()):
        raise ValueError("each normal-graph wire must have two endpoints")
    return ends


def rotation(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def _on_axis(tensor, axis, matrix):
    value = np.moveaxis(np.tensordot(matrix, tensor.values, axes=(1, axis)), 0, axis)
    return Tensor(tensor.wires, value)


def apply_gauges(network: Network, matrices: Mapping[int, np.ndarray]) -> Network:
    """Act with G at the first tensor in network order and inverse transpose at the other."""
    ends = _endpoints(network)
    factors = list(network.tensors)
    for wire, matrix in matrices.items():
        matrix = np.asarray(matrix, dtype=float)
        if wire not in ends or matrix.shape != (2, 2) or not np.isfinite(matrix).all():
            raise ValueError("invalid gauge or wire")
        dual = np.linalg.inv(matrix).T
        for (k, axis), transform in zip(ends[wire], (matrix, dual)):
            factors[k] = _on_axis(factors[k], axis, transform)
    return Network(tuple(factors))


@dataclass(frozen=True)
class VacuumResidual:
    vacuum: float
    factors: Network
    local_objective: float


def _denominator(tensor, floor):
    value = float(tensor.values.flat[0])
    if abs(value) <= floor * max(1., float(np.abs(tensor.values).max())):
        raise ValueError("vacuum denominator below floor")
    return value


def vacuum_residual(network: Network, floor: float = 1e-12) -> VacuumResidual:
    if not math.isfinite(floor) or floor <= 0:
        raise ValueError("expected a positive vacuum floor")
    den = [_denominator(t, floor) for t in network.tensors]
    vacuum = math.prod(den)
    if not math.isfinite(vacuum) or vacuum == 0:
        raise ValueError("vacuum product outside representable range")
    normalized = Network(tuple(Tensor(t.wires, t.values / d) for t, d in zip(network.tensors, den)))
    loss = math.fsum(math.log(np.abs(t.values).sum()) for t in normalized.tensors)
    return VacuumResidual(vacuum, normalized, loss)


def optimize_rotations(network: Network, selected: Sequence[int] | None = None, *,
                       start: Mapping[int, float] | None = None,
                       steps: Sequence[float] = (0.3, 0.12, 0.05),
                       floor: float = 1e-12) -> tuple[Network, dict]:
    """One deterministic coordinate sweep per step size, two trials per selected wire."""
    ends = _endpoints(network)
    active = tuple(sorted(ends)) if selected is None else tuple(selected)
    if len(set(active)) != len(active) or not set(active) <= ends.keys():
        raise ValueError("invalid optimization wires")
    if len(steps) > 32 or not all(math.isfinite(s) and s > 0 for s in steps):
        raise ValueError("invalid coordinate search schedule")
    angles = dict(start or {})
    current = apply_gauges(network, {w: rotation(a) for w, a in angles.items()})
    factors = list(current.tensors)
    initial = vacuum_residual(current, floor).local_objective
    scores = [math.log(np.abs(t.values).sum() / abs(_denominator(t, floor))) for t in factors]
    accepted = rejected_floor = updates = entries = 0
    for step in steps:
        for wire in active:
            pair = ends[wire]
            best = scores[pair[0][0]] + scores[pair[1][0]]
            winner = None
            for delta in (-step, step):
                trial = [_on_axis(factors[k], axis, rotation(delta)) for k, axis in pair]
                updates += 2
                entries += sum(t.values.size for t in trial)
                try:
                    losses = [math.log(np.abs(t.values).sum() / abs(_denominator(t, floor))) for t in trial]
                except ValueError:
                    rejected_floor += 1
                    continue
                if sum(losses) < best - 1e-14:
                    best = sum(losses)
                    winner = (delta, trial, losses)
            if winner is not None:
                delta, trial, losses = winner
                for (k, _), tensor, loss in zip(pair, trial, losses):
                    factors[k], scores[k] = tensor, loss
                angles[wire] = angles.get(wire, 0.) + delta
                accepted += 1
    return Network(tuple(factors)), {"angles": angles, "initial_loss": initial, "final_loss": sum(scores),
        "trials": updates // 2, "trial_tensor_entries": entries, "accepted": accepted,
        "rejected_floor": rejected_floor}


def bp_gauges(network: Network, *, max_sweeps: int = 250, tol: float = 1e-11,
              damping: float = 0.5) -> tuple[dict[int, np.ndarray], dict]:
    """Find dual bases whose one-excitation entries vanish at a genuine BP fixed point.

    For first endpoint A the outgoing cavity is a and incoming cavity is b.
    Its two rows are b and a vector perpendicular to a. Duality makes the partner's
    first row parallel to a and second row perpendicular to b.
    """
    if not 1 <= max_sweeps <= 10000 or not 0 <= damping < 1 or not 0 < tol < 1:
        raise ValueError("invalid BP budget or tolerance")
    if any(np.min(t.values) < 0 for t in network.tensors):
        raise ValueError("BP gauge initialization requires nonnegative tensors")
    ends = _endpoints(network)
    partner = {(k, w): other for w, pair in ends.items()
               for (k, _), (other, _) in (pair, pair[::-1])}
    messages = {kw: np.ones(2) / 2 for kw in partner}
    entries = 0
    for sweep in range(1, max_sweeps + 1):
        updated = {}
        change = fixed_point_error = 0.
        for (k, w), old in messages.items():
            tensor = network.tensors[k]
            value = tensor.values.copy()
            axis = tensor.wires.index(w)
            for j, v in enumerate(tensor.wires):
                if v != w:
                    shape = [1] * value.ndim
                    shape[j] = 2
                    value *= messages[partner[k, v], v].reshape(shape)
            raw = value.sum(axis=tuple(i for i in range(value.ndim) if i != axis))
            if raw.sum() <= 0:
                raise ValueError("BP cavity normalization failed")
            proposal = raw / raw.sum()
            fixed_point_error = max(fixed_point_error, float(np.max(np.abs(proposal - old))))
            message = damping * old + (1 - damping) * proposal
            updated[k, w] = message
            change = max(change, float(np.max(np.abs(message - old))))
            entries += value.size
        messages = updated
        if fixed_point_error <= tol:
            break
    if fixed_point_error > tol:
        raise ValueError(f"BP gauge did not reach tolerance in {max_sweeps} sweeps")
    gauges = {}
    for w, ((i, _), (j, _)) in ends.items():
        a, b = messages[i, w], messages[j, w]
        gauges[w] = np.stack([b / np.linalg.norm(b), np.array([-a[1], a[0]]) / np.linalg.norm(a)])
    return gauges, {"bp_sweeps": sweep, "bp_message_updates": sweep * len(messages),
                    "bp_cavity_tensor_entries": entries, "bp_max_message_change": change,
                    "bp_undamped_residual": fixed_point_error}


def partial_contract(network: Network, selected: Sequence[int], *, max_entries: int = 65536,
                     max_work: int = 2000000) -> tuple[Network, dict]:
    """Exact signed sum-product on selected binary wires in the supplied order."""
    selected = tuple(selected)
    if len(set(selected)) != len(selected) or not set(selected) <= set(network.wires):
        raise ValueError("invalid contraction order")
    factors = list(network.tensors)
    peak = work = 0
    for wire in selected:
        bucket = [t for t in factors if wire in t.wires]
        scope = tuple(sorted({w for t in bucket for w in t.wires}))
        size = 1 << len(scope)
        work += size * len(bucket) + size // 2
        if size > max_entries or work > max_work:
            raise ValueError("signed contraction budget")
        peak = max(peak, size)
        joint = np.ones((2,) * len(scope))
        for tensor in bucket:
            axes = sorted(range(len(tensor.wires)), key=lambda j: tensor.wires[j])
            shape = tuple(2 if w in tensor.wires else 1 for w in scope)
            joint *= tensor.values.transpose(axes).reshape(shape)
        result = Tensor(tuple(w for w in scope if w != wire), joint.sum(axis=scope.index(wire)))
        factors = [t for t in factors if wire not in t.wires] + [result]
    return Network(tuple(factors)), {"peak_joint_entries": peak, "entry_operations": work,
                                      "eliminated_wires": len(selected)}


def exact_correction(residual: VacuumResidual, order: Sequence[int] | None = None, *,
                     max_entries: int = 65536, max_work: int = 2000000) -> tuple[float, dict]:
    """Sum the complete normalized network, including vacuum, then restore its scale."""
    wires = residual.factors.wires
    order = wires if order is None else tuple(order)
    if set(order) != set(wires):
        raise ValueError("full correction requires every wire")
    scalars, costs = partial_contract(residual.factors, order, max_entries=max_entries, max_work=max_work)
    total = math.prod(float(t.values) for t in scalars.tensors)
    estimate = residual.vacuum * total
    if not math.isfinite(estimate):
        raise ValueError("nonfinite signed correction")
    return estimate, {**costs, "normalized_sum": total}


def residual_diagnostics(residual: VacuumResidual, *, max_states: int = 65536) -> dict:
    """Exhaustive small-instance diagnostics; dangling means degree one at any tensor."""
    graph = residual.factors
    wires = graph.wires
    nstates = 1 << len(wires)
    if nstates > max_states or len(wires) > 60:
        raise ValueError("signed diagnostic state budget")
    ix = {wire: i for i, wire in enumerate(wires)}
    ids = np.arange(nstates, dtype=np.int64)
    weights = np.ones(nstates)
    dangling = np.zeros(nstates, dtype=bool)
    for t in graph.tensors:
        bits = tuple((ids >> ix[w]) & 1 for w in t.wires)
        weights *= t.values[bits]
        dangling |= sum(bits) == 1
    signed = math.fsum(weights)
    mass = math.fsum(abs(weights))
    tails = weights[1:]
    tail_abs = math.fsum(abs(tails))
    return {"states": nstates, "factor_lookups": nstates * len(graph.tensors),
            "signed_sum": signed, "absolute_sum": mass,
            "average_sign": signed / mass, "absolute_tail": tail_abs,
            "signed_tail": math.fsum(tails), "dangling_abs": math.fsum(abs(weights[dangling])),
            "dangling_signed": math.fsum(weights[dangling]),
            "negative_abs": -math.fsum(weights[weights < 0]),
            "tail_terms_above_1e-12": int((abs(tails) > 1e-12).sum())}


PROGRAM_CONTRACT = {
    "version": "normal-binary-signed-v1",
    "input": "finite pairwise Ising, no self edges",
    "transform": "invertible wire-local G and inverse transpose preserve full contraction",
    "residual": "normalized real signed factors with explicit scalar vacuum",
    "correction": "exact sum-product in supplied order, float64 empirical arithmetic",
    "cache": "none",
    "budgets": "spin tensor entries, coordinate sweeps, peak joint entries, contraction entry operations, diagnostic states",
}
