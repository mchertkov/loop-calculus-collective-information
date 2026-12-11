"""Finite two-color extension. Compare local patches and row-MPS on the same opened pair."""

import os

for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import json, sys, time
from cdl import unit


def compress(v, n, rank):
    local = v.reshape(1, -1)
    cores = []
    for i in range(n - 1):
        left = local.shape[0]
        u, s, vh = np.linalg.svd(local.reshape(left * 2, -1), full_matrices=False)
        k = min(rank, len(s))
        cores.append(u[:, :k].reshape(left, 2, k))
        local = s[:k, None] * vh[:k]
    a = local
    for core in reversed(cores):
        a = np.tensordot(core, a, axes=([-1], [0]))
    return a.reshape(-1)


def compare(alpha, gamma):
    n = 4
    spins = (np.arange(2 ** (n * n))[:, None] >> np.arange(n * n)) & 1
    x = spins.reshape(-1, n, n)
    bonds = (x == np.roll(x, 1, axis=1)).sum((1, 2)) + (x == np.roll(x, 1, axis=2)).sum((1, 2))
    w = np.exp(-4 * alpha * spins.sum(1) + gamma * bonds)
    key = 2 * spins[:, 0] + spins[:, 1]
    truth = unit(np.bincount(key, weights=w))
    out = []
    for keep in ((0, 1), (0, 1, 4, 5)):
        ts = time.process_time()
        indices = [i for i in range(n * n) if i not in keep]
        i = (spins[:, indices] == 0).all(axis=1)
        est = unit(np.bincount(key[i], weights=w[i]))
        out.append(
            dict(
                method="pinned exterior",
                sites=len(keep),
                error=np.linalg.norm(est - truth),
                cpu_s=time.process_time() - ts,
            )
        )
    b = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    intra = -4 * alpha * b.sum(1) + gamma * np.sum(b == np.roll(b, 1, axis=1), axis=1)
    T = np.exp(intra[None, :] + gamma * np.sum(b[:, None, :] == b[None, :, :], axis=2))
    pair = 2 * b[:, 0] + b[:, 1]
    for rank in (1, 2, 4):
        ts = time.process_time()
        mass = []
        for i in range(len(b)):
            v = np.eye(len(b))[i]
            for k in range(n - 1):
                v = compress(v @ T, n, rank)
            mass.append(v @ T[:, i])
        est = unit(np.bincount(pair, weights=mass))
        out.append(
            dict(
                method="periodic row MPS",
                rank=rank,
                error=np.linalg.norm(est - truth),
                cpu_s=time.process_time() - ts,
            )
        )
    assert out[-1]["error"] < 1e-12
    return dict(n=n, states=len(w), alpha=alpha, gamma=gamma, rows=out)


if __name__ == "__main__":
    ts = time.process_time()
    rows = [compare(a, g) for a in (0.1, 0.4) for g in (0.0, 0.15, 0.5, 1.0)]
    with open(sys.argv[1], "x") as f:
        json.dump(dict(rows=rows, cpu_s=time.process_time() - ts), f, indent=2)
