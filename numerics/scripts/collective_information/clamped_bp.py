"""Positive approximate physical boundary laws from separately calibrated edge BP."""

from boundary import Cut, np, states
from acadi.model import Ising
from acadi.solvers import bp
from scipy.special import logsumexp


def clamped_bp(H, V, h, col):
    w, n = h.shape
    if w > 8 or not 0 < col < n:
        raise ValueError("explicit BP calibration cap")
    spins, vertical = states(w)

    def side(H, V, h):
        # Last column is entirely pinned; its incident bonds become fields or constants.
        l = h.shape[1] - 1
        offsets = spins @ h[:, -1] + vertical @ V[:, -1]
        if l:
            edges = [
                (i * l + j, i * l + j + 1, H[i, j])
                for i in range(w)
                for j in range(l - 1)
            ]
            edges.extend(
                (i * l + j, (i + 1) * l + j, V[i, j])
                for i in range(w - 1)
                for j in range(l)
            )
            for k, s in enumerate(spins):
                fields = h[:, :l].copy()
                fields[:, -1] += H[:, -1] * s
                value = bp(Ising(w * l, edges, fields.ravel()), tol=1e-10)
                if not value.details["converged"]:
                    raise ArithmeticError("clamped BP did not converge")
                offsets[k] += value.logz
        z = logsumexp(offsets)
        ids = np.flatnonzero(Hcut)
        return (
            np.bincount(
                (spins[:, ids] < 0) @ (1 << np.arange(len(ids))),
                weights=np.exp(offsets - z),
            ),
            z,
        )

    Hcut = H[:, col - 1]
    a, za = side(H[:, : col - 1], V[:, :col], h[:, :col])
    b, zb = side(H[:, col:][:, ::-1], V[:, col:][:, ::-1], h[:, col:][:, ::-1])
    return Cut(a, b, Hcut[Hcut != 0], za + zb)
