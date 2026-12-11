"""Categorical sum-product and exact dyadic sampling on a forest of small spin blocks."""
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy.special import logsumexp

from ..factors import Factor
from .inference import DEN, Reference


def _blocks(graph, block_size):
    """Grow disjoint clusters along the strongest joint factor oscillations."""
    clusters = {v: (v,) for v in graph.nodes}
    for f in sorted(graph.factors, key=lambda f: -float(np.ptp(f.logv))):
        if f.logv.size == 1:
            continue
        joined = tuple(sorted({w for v in f.vars for w in clusters[v]}))
        if len(joined) <= block_size:
            for v in joined:
                clusters[v] = joined
    return sorted(set(clusters.values()))


def _categorical(logits):
    # Reserve one unit of mass per state; distribute the remaining units by largest remainder.
    probabilities = np.exp(logits - logsumexp(logits))
    scaled = probabilities * (DEN - probabilities.size)
    integral = np.floor(scaled).astype(np.int64)
    nums = integral + 1
    remainder = DEN - int(nums.sum())
    if not 0 <= remainder <= len(nums):
        raise ArithmeticError("categorical rounding failed")
    nums[np.argsort(integral - scaled, kind="stable")[:remainder]] += 1
    return nums


@dataclass
class BlockForest:
    nodes: tuple
    # Each row stores child spins, parent spins, and categorical masses indexed by parent state.
    rows: list
    logz0: float

    def log_factors(self):
        result = []
        for child,parent,nums in self.rows:
            axes = parent + child
            result.append(Factor(axes,np.log(nums / DEN).reshape((2,) * len(axes))))
        return result

    def draw(self, count, rng):
        bits = np.empty((count,len(self.nodes)),dtype=np.int8)
        columns = {v:i for i,v in enumerate(self.nodes)}
        states = {():np.zeros(count,dtype=int)}
        for child,parent,nums in self.rows:
            uniforms = rng.integers(DEN,size=count,dtype=np.int64)
            thresholds = np.cumsum(nums,axis=1)
            # Sampling by parent class keeps the working set linear in the sample count.
            picked = np.empty(count,dtype=int)
            for idx,threshold in enumerate(thresholds):
                mask = states[parent] == idx
                picked[mask] = np.searchsorted(threshold,uniforms[mask],side="right")
            states[child] = picked
            for j,v in enumerate(reversed(child)):
                bits[:,columns[v]] = (picked >> j) & 1
        return bits

    residual = Reference.residual


def block_reference(graph, meter, block_size=4):
    if type(block_size) != int or not 1 <= block_size <= 4:
        raise ValueError("expected block size between one and four")
    blocks = _blocks(graph,block_size)
    owner = {v:b for b in blocks for v in b}
    unary = {b:np.zeros(1 << len(b)) for b in blocks}
    joint = {}
    graph_of_blocks = nx.Graph()
    graph_of_blocks.add_nodes_from(blocks)
    constant = 0.
    for f in graph.factors:
        scope = tuple(sorted({owner[v] for v in f.vars}))
        if not scope:
            constant += float(f.logv)
            continue
        if len(scope) > 2:
            continue
        axes = tuple(v for b in scope for v in b)
        cells = 1 << len(axes)
        meter.charge((1+len(axes))*cells,cells)
        # Assignments for one block are ordered with its last spin varying fastest.
        permutation = [axes.index(v) for v in f.vars]
        ordered = f.logv.transpose(np.argsort(permutation))
        shape = tuple(2 if v in f.vars else 1 for v in axes)
        expanded = np.broadcast_to(ordered.reshape(shape),(2,)*len(axes))
        if len(scope) == 1:
            unary[scope[0]] += expanded.ravel()
        else:
            left,right = scope
            if scope not in joint:
                joint[scope] = np.zeros((len(unary[left]),len(unary[right])))
            joint[scope] += expanded.reshape(joint[scope].shape)
    for (left,right),table in joint.items():
        graph_of_blocks.add_edge(left,right,weight=float(np.ptp(table)))
    forest = nx.maximum_spanning_tree(graph_of_blocks)
    rows = []
    for component in nx.connected_components(forest):
        tree = nx.bfs_tree(forest,min(component))
        pending = {}
        for block in reversed(list(tree)):
            parent = next(iter(tree.predecessors(block)),())
            logits = unary[block]
            if parent:
                key = tuple(sorted((parent,block)))
                t = joint[key] if key[0]==parent else joint[key].T
                conditional = t + logits[None,:]
                unary[parent] += logsumexp(conditional,axis=1)
            else:
                constant += float(logsumexp(logits))
                conditional = logits[None,:]
            meter.charge(10*conditional.size,conditional.size)
            nums = np.stack([_categorical(row) for row in conditional])
            pending[block] = (block,parent,nums)
        rows.extend(pending[block] for block in tree)
    return BlockForest(graph.nodes,rows,constant)
