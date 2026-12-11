"""Separator identity and resource accounting for binary log factors."""
from dataclasses import dataclass
from itertools import product

import networkx as nx
import numpy as np

from .factors import Factor, log_partition, order_minfill
from .minibucket import model_factors
from .workflow import digest


class BudgetExceeded(ValueError):
    pass


class Meter:
    def __init__(self, budget):
        self.budget = budget
        self.work = 0
        self.peak_entries = 0

    def charge(self, work, entries=0):
        if entries > self.budget.max_entries:
            raise BudgetExceeded(f"requires {entries} entries in one table")
        if work > self.budget.max_work - self.work:
            raise BudgetExceeded(f"work request {work} exceeds remaining {self.budget.max_work - self.work}")
        self.work += work
        self.peak_entries = max(self.peak_entries, entries)


@dataclass(frozen=True)
class Scope:
    vars: tuple


def elimination_cost(scopes):
    """Mirror the production min-fill order without allocating its dense buckets."""
    scopes = [Scope(tuple(s)) for s in scopes]
    order = order_minfill(scopes)
    active = [set(s.vars) for s in scopes]
    total, peak = 1, 1
    for v in order:
        touching = [s for s in active if v in s]
        joint = set.union(*touching)
        entries = 1 << len(joint)
        total += entries
        peak = max(peak, entries)
        active = [s for s in active if v not in s]
        active.append(joint - {v})
    return total, peak


@dataclass
class Component:
    nodes: tuple
    boundary: tuple
    factors: list

    def key(self):
        return digest(["conditional-ve-v1", self.nodes, self.boundary,
                       [(tuple(map(int, f.vars)), f.logv.tolist()) for f in self.factors]])


@dataclass
class Parts:
    separator: tuple
    base: list
    components: list


def decompose(model, separator):
    remaining = nx.Graph()
    remaining.add_nodes_from(set(range(model.n)) - set(separator))
    remaining.add_edges_from((i, j) for i, j, _ in model.edges if i in remaining and j in remaining)
    interiors = sorted(tuple(sorted(c)) for c in nx.connected_components(remaining))
    owner = {v: index for index, nodes in enumerate(interiors) for v in nodes}
    bundles = [[] for _ in interiors]
    base = []
    for factor in model_factors(model):
        components = {owner[v] for v in factor.vars if v in owner}
        if components:
            index, = components
            bundles[index].append(factor)
        else:
            base.append(factor)
    parts = []
    for nodes, factors in zip(interiors, bundles):
        boundary = tuple(sorted({v for f in factors for v in f.vars if v not in owner}))
        parts.append(Component(nodes, boundary, factors))
    return Parts(separator, base, parts)


@dataclass(frozen=True)
class Table:
    boundary: tuple
    values: tuple

    def factor(self):
        return Factor(self.boundary, np.asarray(self.values))

    def record(self):
        return {"boundary": self.boundary, "log_values": self.values}


class TableCache:
    """One serial store per candidate across a task sequence."""
    def __init__(self):
        self._tables = {}

    @property
    def entries(self):
        return sum(len(t.values) for t in self._tables.values())

    def fork(self):
        copy = TableCache()
        copy._tables = self._tables
        return copy

    def get(self, key):
        return self._tables.get(key)

    def commit(self, pending):
        if pending:
            self._tables = {**self._tables, **pending}

    def export(self):
        return {key: t.record() for key, t in self._tables.items()}


def conditional_table(component, meter):
    boundary = component.boundary
    axes = {v: i for i, v in enumerate(boundary)}
    free_scopes = [tuple(v for v in f.vars if v not in axes) for f in component.factors]
    work, peak = elimination_cost(free_scopes)
    rows = 1 << len(boundary)
    meter.charge(rows * work, max(peak, rows))
    values = []
    for assignment in product((0, 1), repeat=len(boundary)):
        conditioned = []
        for f, free in zip(component.factors, free_scopes):
            index = tuple(assignment[axes[v]] if v in axes else slice(None) for v in f.vars)
            conditioned.append(Factor(free, f.logv[index]))
        values.append(log_partition(conditioned))
    if not np.isfinite(values).all():
        raise ArithmeticError("nonfinite conditional log partition")
    return Table(boundary, tuple(values))


def reduce_components(parts, keys, cache, pending, meter, detail):
    factors = list(parts.base)
    detail.update(cache_hits=0, conditional_solves=0, tables=[])
    pending_entries = sum(len(t.values) for t in pending.values())
    for index, component in enumerate(parts.components):
        key = None if keys is None else keys[index]
        table = (pending.get(key) or cache.get(key)) if key is not None else None
        rows = 1 << len(component.boundary)
        if table is None:
            if key is not None and cache.entries + pending_entries + rows > meter.budget.max_cache_entries:
                raise BudgetExceeded("conditional cache capacity exceeded")
            table = conditional_table(component, meter)
            detail["conditional_solves"] += rows
            if key is not None:
                pending[key] = table
                pending_entries += rows
        else:
            meter.charge(rows, rows)
            detail["cache_hits"] += 1
        detail["tables"].append({"key": key, "nodes": component.nodes, "boundary": table.boundary,
                                 "entries": rows})
        factors.append(table.factor())
    return factors
