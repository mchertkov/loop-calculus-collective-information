"""Finite labeled Ising model spaces. Parameters are signed multiples of 1/16."""
from dataclasses import dataclass
from hashlib import sha256
import json

import networkx as nx
import numpy as np

from .model import Ising


def key(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def integer(x):
    if type(x) is not int:
        raise ValueError("integer coordinates required")
    return x


@dataclass(frozen=True)
class Instance:
    fields: tuple
    edges: tuple = ()

    def __post_init__(self):
        if not self.fields or any(type(h) is not int for h in self.fields):
            raise ValueError("nonempty labeled integer fields required")
        pairs = set()
        for u, v, j in self.edges:
            if not (0 <= integer(u) < integer(v) < len(self.fields) and integer(j)) or (u, v) in pairs:
                raise ValueError("expected unique nonzero couplings in label order")
            pairs.add((u, v))
        if tuple(sorted(self.edges)) != self.edges:
            raise ValueError("edges must use canonical order")

    @property
    def id(self):
        return key(["labeled-ising-sixteenths-v1", self.fields, self.edges])

    def model(self):
        return Ising(len(self.fields), [(u, v, j / 16) for u, v, j in self.edges],
                     np.array(self.fields, dtype=float) / 16)


def diagnostics(model):
    graph = nx.Graph()
    graph.add_nodes_from(range(model.n))
    graph.add_edges_from((i, j, {"sign": 1 if w > 0 else -1}) for i, j, w in model.edges if w)
    gauge = {}
    for root in graph:
        if root in gauge:
            continue
        gauge[root] = 1
        for i, j in nx.bfs_edges(graph, root, sort_neighbors=sorted):
            gauge[j] = gauge[i] * graph[i][j]["sign"]
    defects = sum(gauge[i] * gauge[j] != a["sign"] for i, j, a in graph.edges(data=True))
    neg = sum(a["sign"] < 0 for _, _, a in graph.edges(data=True))
    m = graph.number_of_edges()
    sign_class = "no interactions" if not m else ("ferromagnetic" if neg == 0 else
                  "antiferromagnetic" if neg == m else "mixed-sign")
    return dict(weight_representation="positive classical", interaction_class=sign_class,
                negative_edges=neg, gauge=list(gauge[i] for i in range(model.n)),
                frustrated=bool(defects), tree_gauge_negative_edges=defects,
                planar=nx.check_planarity(graph)[0], zero_field=not np.any(model.fields).item(),
                max_abs_field=float(np.max(np.abs(model.fields))), n=model.n, m=m)


@dataclass(frozen=True)
class Neighborhood:
    insertion_ticks: tuple = (1, 2, 4, 8, 12)
    parameter_step: int = 1
    max_new: int = 16

    def __post_init__(self):
        if not self.insertion_ticks or any(integer(t) <= 0 for t in self.insertion_ticks):
            raise ValueError("new edge magnitudes must be positive integers")
        if integer(self.parameter_step) <= 0 or integer(self.max_new) <= 0:
            raise ValueError("step size and region limit must be positive")
        object.__setattr__(self, "insertion_ticks", tuple(self.insertion_ticks))

    def apply(self, src, move):
        """Return target and exact changed factor IDs. No implicit relabeling."""
        op = move["op"]
        n = len(src.fields)
        h = list(src.fields)
        ed = {(i, j): w for i, j, w in src.edges}
        changed = []

        def vertex(v):
            if not 0 <= integer(v) < len(h):
                raise ValueError("unknown vertex")
            return v

        def edge(i, j):
            u, v = sorted((vertex(i), vertex(j)))
            if u == v:
                raise ValueError("self edge")
            return (u, v)

        def install(i, j, w):
            p = edge(i, j)
            if p in ed or abs(integer(w)) not in self.insertion_ticks:
                raise ValueError("duplicate or inadmissible new edge")
            ed[p] = w
            changed.append(("J", *p))

        if op == "field":
            i, d = vertex(move["i"]), integer(move["delta"])
            if abs(d) != self.parameter_step:
                raise ValueError("field step")
            h[i] += d
            changed.append(("h", i))
        elif op in ("add_edge", "remove_edge", "coupling", "flip_sign"):
            p = edge(move["i"], move["j"])
            if op == "add_edge":
                install(*p, move["ticks"])
            else:
                if p not in ed:
                    raise ValueError("missing edge")
                if op == "remove_edge":
                    del ed[p]
                elif op == "flip_sign":
                    ed[p] = -ed[p]
                else:
                    d = integer(move["delta"])
                    if abs(d) != self.parameter_step or ed[p] + d == 0:
                        raise ValueError("use permitted coupling step or explicit removal")
                    ed[p] += d
                changed.append(("J", *p))
        elif op in ("vertex", "region", "glue"):
            new = list(move["fields"])
            if not 1 <= len(new) <= self.max_new or (op == "vertex" and len(new) != 1):
                raise ValueError("new region size")
            if any(abs(integer(w)) not in (0, *self.insertion_ticks) for w in new):
                raise ValueError("inadmissible new field")
            boundary = tuple(sorted(set(vertex(v) for v in move["boundary"])))
            h.extend(new)
            changed.extend(("h", i) for i in range(n, len(h)))
            touched = set()
            for a, b, ticks in move["edges"]:
                i, j = edge(a, b)
                if j < n:
                    raise ValueError("old factors cannot be owned by new region")
                if i < n:
                    touched.add(i)
                install(i, j, ticks)
            if touched != set(boundary):
                raise ValueError("boundary must equal old neighbors")
            if op == "glue":
                # The component's local labels list boundary first. It owns no
                # shared fields or shared/shared edges under this convention.
                labels = boundary + tuple(range(n, len(h)))
                local = {v: i for i, v in enumerate(labels)}
                component = Instance((0,) * len(boundary) + tuple(new),
                         tuple(sorted((*sorted((local[a], local[b])), w) for a,b,w in move["edges"])))
                if component.id != move["component"] or len(boundary) > 3:
                    raise ValueError("glued component digest or separator mismatch")
        else:
            raise ValueError("unknown transformation")
        return Instance(tuple(h), tuple(sorted((u, v, j) for (u, v), j in ed.items()))), changed


class ModelSpace:
    def __init__(self, neighborhood=None):
        self.rule = neighborhood or Neighborhood()
        self.models = {}
        self.roots = []
        self.links = []
        self._seen = set()

    def seed(self, model):
        self.models[model.id] = model
        if model.id not in self.roots:
            self.roots.append(model.id)
        return model.id

    def grow(self, parent, move):
        child, deps = self.rule.apply(self.models[parent], move)
        ident = child.id
        self.models.setdefault(ident, child)
        edge_key = (parent, ident, key(move))
        if edge_key not in self._seen:
            self.links.append(dict(parent=parent, child=ident, move=move, changed=deps))
            self._seen.add(edge_key)
        return ident

    def manifest(self):
        return dict(format="labeled-sixteenths-v1", rule=vars(self.rule),
                    roots={r:vars(self.models[r]) for r in self.roots}, links=self.links)

    @classmethod
    def restore(cls, manifest):
        if manifest["format"] != "labeled-sixteenths-v1":
            raise ValueError("unknown graph format")
        space = cls(Neighborhood(**manifest["rule"]))
        for ident, spec in manifest["roots"].items():
            root = Instance(tuple(spec["fields"]), tuple(map(tuple, spec["edges"])))
            if space.seed(root) != ident:
                raise ValueError("seed hash mismatch")
        for link in manifest["links"]:
            ident = space.grow(link["parent"], link["move"])
            if ident != link["child"] or key(space.links[-1]["changed"]) != key(link["changed"]):
                raise ValueError("transition digest mismatch")
        return space
