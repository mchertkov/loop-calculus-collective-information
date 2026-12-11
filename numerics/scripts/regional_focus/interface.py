"""Shared joint interface variance and an optional collective field response closure."""

from base import np
from regions import Bank, conditional
from rectangle import solve_bank
from dense import reference


def second(a):
    """Return scalar cumulants only. Within-interface groups are exact at full coarse width."""
    H, V, h, _ = a
    (A, B), masks, g = reference(a)
    bank = Bank(A, B, h, g)
    width = max(bank.nr, bank.nc)
    if width > 16:
        raise ValueError("exact collective interface control requires coarse width <=16")
    q = solve_bank(bank, width, "full", return_pair_environments=True)
    ph, pv = q.pop("pair_environments")
    direction = np.zeros_like(h)
    first = within = between = proxy_groups = 0.0
    boundary = {}

    def side(i, j, edge):
        r, s = bank.rows[i : i + 2]
        c, d = bank.cols[j : j + 2]
        n, w = s - r, d - c
        coords = {
            "left": [(t, 0) for t in range(n)],
            "right": [(t, w - 1) for t in range(n)],
            "up": [(0, t) for t in range(w)],
            "down": [(n - 1, t) for t in range(w)],
        }[edge]
        ii, jj = np.array(coords).T
        m = bank.tiles[i, j].m
        missing = [p for p in coords if (i, j, p) not in boundary]
        if missing:
            vector = np.zeros((len(missing), n, w))
            for z, (u, v) in enumerate(missing):
                vector[z, u, v] = 1
            inputs = [
                np.repeat(x[None], len(missing), axis=0)
                for x in (A[r:s, c : d - 1], B[r : s - 1, c:d], h[r:s, c:d])
            ]
            cov = conditional(*inputs, vector, bonds=False)[-1]
            for z, p in enumerate(missing):
                boundary[i, j, p] = cov[z] + m[:, p[0], p[1], None, None] * m
        return (
            (ii + r, jj + c),
            m[:, ii, jj],
            np.stack([boundary[i, j, p][:, ii, jj] for p in coords], axis=1),
        )

    def group(i, j, vertical):
        i2, j2 = i + vertical, j + 1 - vertical
        raw1 = bank.tiles[i, j].raw
        raw2 = bank.tiles[i2, j2].raw
        if vertical:
            raw1 = raw1.transpose(0, 3, 4, 1, 2)
            raw2 = raw2.transpose(0, 3, 4, 1, 2)
            env = pv[j, i]
            s1, s2 = "down", "up"
        else:
            env = ph[i, j]
            s1, s2 = "right", "left"
        P = np.einsum("plxud,qxrvw,lruvdw->pq", raw1, raw2, env.reshape((2,) * 6), optimize=True)
        if abs(P.sum() - 1) > 1e-9 or P.min() < -1e-13:
            raise ArithmeticError("joint port law")
        sites1, m1, S1 = side(i, j, s1)
        sites2, m2, S2 = side(i2, j2, s2)
        delta = (V - B if vertical else H - A)[sites1]
        weighted_mean = (m1 * delta) @ m2.T
        mean = np.sum(P * weighted_mean)
        cond2 = np.einsum("pij,qij,i,j->pq", S1, S2, delta, delta, optimize=True)
        wcond = np.sum(P * (cond2 - weighted_mean**2))
        wbetween = np.sum(P * (weighted_mean - mean) ** 2)
        # Additive physical field surrogate for this interface's score.
        p1, p2 = P.sum(1), P.sum(0)
        u = delta * (p2 @ m2)
        v = delta * (p1 @ m1)
        direction[sites1] += u
        direction[sites2] += v
        mean_proxy = p1 @ m1 @ u + p2 @ m2 @ v
        e2 = (
            u @ np.einsum("p,pij->ij", p1, S1) @ u
            + v @ np.einsum("q,qij->ij", p2, S2) @ v
            + 2 * (m1 @ u) @ P @ (m2 @ v)
        )
        return mean, wcond, wbetween, e2 - mean_proxy**2

    for i, j in bank.tiles:
        for vert in (0, 1):
            if i + vert >= bank.nr or j + 1 - vert >= bank.nc:
                continue
            lin, cond, coll, proxy = group(i, j, vert)
            first += lin
            within += cond
            between += coll
            proxy_groups += proxy
    tangent = Bank(A, B, h, g, v=direction, bonds=False)
    cv = solve_bank(tangent, width, "Cv")
    surrogate = np.sum(direction * cv["Cv"])
    var = within + between
    return dict(
        F0=q["F"],
        linear=first,
        within_interfaces=within,
        between_ports=between,
        independent_interface_variance=var,
        collective_proxy_variance=surrogate,
        cross_interface_proxy=surrogate - proxy_groups,
        F_first=q["F"] + first,
        F_interface=q["F"] + first + var / 2,
        F_collective=q["F"] + first + (var + surrogate - proxy_groups) / 2,
    )
