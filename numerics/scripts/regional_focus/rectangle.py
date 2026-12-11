"""Differentiable bounded rectangular CCE with batched single and joined environments."""

from collections import defaultdict
from base import np, interval_coeff, source, joint
from regions import Bank, partition, sparse_reference


# All arrays below have a leading rectangle-batch axis. Fused physical mark axes
# are restored only once, after signed accumulation in virtual coordinates.
def matrix(t):
    B, l, r, u, d = t.shape
    return t.transpose(0, 3, 1, 4, 2).reshape(B, u * l, d * r)


def left_matrix(x, a, b, l, u):
    return x.reshape(len(x), a, u, b, l).transpose(0, 1, 3, 2, 4).reshape(len(x), a * b, u * l)


def right_matrix(x, a, b, r, d):
    return x.reshape(len(x), a, d, b, r).transpose(0, 1, 3, 2, 4).reshape(len(x), a * b, d * r)


def unpack(x, a, b, k, last):
    return x.reshape(len(x), a, b, k, last).transpose(0, 1, 3, 2, 4).reshape(len(x), -1)


def environment(x, y, a, b, shape):
    l, r, u, d = shape
    f = left_matrix(x, a, b, l, u)
    g = right_matrix(y, a, b, r, d)
    return (f.swapaxes(1, 2) @ g).reshape(len(x), u, l, d, r).transpose(0, 2, 4, 1, 3)


def joined(A, B):
    # Match t16's physical two-tile insertion; leading axes may index marks or rectangles.
    return source("public_t16_syntax")._horizontal(A, B)


def add_env(dst, idx, value, sign):
    # Each batch origin is distinct within this shape and local position.
    dst[idx] += value * sign.reshape((-1,) + (1,) * (value.ndim - 1))


def oriented(T, dT, origins, R, C, single, pairs, dsingle):
    ii, jj, sign = origins.T
    B = len(ii)
    X = np.ones((B, 1))
    dx = np.zeros_like(X) if dT is not None else None
    logs = np.zeros(B)
    tape = []
    for i in range(R):
        a = 1
        for j in range(C):
            idx = (ii + i, jj + j)
            cut = (j == 0, j == C - 1, i == 0, i == R - 1)
            axes = tuple(k + 1 for k, c in enumerate(cut) if c)
            t = T[idx].sum(axis=axes, keepdims=True)
            b = 2 ** (C - j - 1) if i else 1
            l, r, u, d = t.shape[1:]
            M = matrix(t)
            A = left_matrix(X, a, b, l, u)
            z = A @ M
            norm = z.max((1, 2))
            if not np.all(norm > 0):
                raise ArithmeticError("nonpositive rectangle mass")
            logs += np.log(norm)
            dt = dm = None
            if dx is not None:
                dt = dT[idx].sum(axis=axes, keepdims=True)
                dm = matrix(dt)
                dz = left_matrix(dx, a, b, l, u) @ M + A @ dm
            if single is not None or pairs is not None:
                tape.append((X, dx, t, dt, M, dm, a, b, idx, j))
            X = unpack(z / norm[:, None, None], a, b, d, r)
            if dx is not None:
                dx = unpack(dz / norm[:, None, None], a, b, d, r)
            a *= d
    G = np.ones((B, 1))
    dg = np.zeros_like(G) if dT is not None else None
    for X, dx, t, dt, M, dm, a, b, idx, j in reversed(tape):
        l, r, u, d = t.shape[1:]
        if single is not None:
            e = environment(X, G, a, b, t.shape[1:])
            den = (e * t).sum((1, 2, 3, 4), keepdims=True)
            e /= den
            add_env(single, idx, e, sign)
            if dx is not None:
                de = environment(dx, G, a, b, t.shape[1:]) + environment(X, dg, a, b, t.shape[1:])
                dden = (de * t).sum((1, 2, 3, 4), keepdims=True) / den + (e * dt).sum(
                    (1, 2, 3, 4), keepdims=True
                )
                add_env(dsingle, idx, de / den - e * dden, sign)
        if pairs is not None and j + 1 < C:
            pair = joined(t, next_t)
            # Skip both neighbors in the prefix/suffix. A cut may remove either
            # external leg but both upward legs (and both downward legs) agree.
            e = environment(X, after_next, a, b // next_t.shape[3], pair.shape[1:])
            den = (e * pair).sum((1, 2, 3, 4), keepdims=True)
            add_env(pairs, idx, e / den, sign)
        after_next, next_t = G, t
        D = right_matrix(G, a, b, r, d)
        adj = D @ M.swapaxes(1, 2)
        norm = adj.max((1, 2))[:, None, None]
        if dg is not None:
            dadj = right_matrix(dg, a, b, r, d) @ M.swapaxes(1, 2) + D @ dm.swapaxes(1, 2)
            dg = unpack(dadj / norm, a, b, u, l)
        G = unpack(adj / norm, a, b, u, l)
    return sign @ logs


def rectangles(nr, nc, k):
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("positive integer rectangle order required")
    groups = defaultdict(list)
    for a, b, s in interval_coeff(range(nr + 1), k):
        for c, d, t in interval_coeff(range(nc + 1), k):
            groups[b - a, d - c].append((a, c, s * t))
    return groups


def solve_bank(bank, k=7, task="full", return_pair_environments=False):
    if task not in ("F", "Fm", "full", "Cv"):
        raise ValueError("unknown physical output")
    tangent = task == "Cv"
    if tangent and bank.dT is None:
        raise ValueError("field direction required")
    T = bank.T
    single = np.zeros_like(T)
    dsingle = np.zeros_like(T) if tangent else None
    pairH = pairV = None
    if task == "full":
        pairH = np.zeros((bank.nr, bank.nc - 1, 2, 2, 4, 4))
        pairV = np.zeros((bank.nc, bank.nr - 1, 2, 2, 4, 4))
    F = bank.base
    groups = rectangles(bank.nr, bank.nc, k)
    if min(k, bank.nc) > 1:
        F += bank.logH.sum()
    if min(k, bank.nr) > 1:
        F += bank.logV.sum()
    for (R, C), parts in groups.items():
        if C > 18 or (task == "full" and R > 18):
            raise ValueError("exact rectangle frontier exceeds 18")
        batch = max(1, min(128, 1_500_000 // (R * C * 2 ** max(C, R if task == "full" else 0))))
        for start in range(0, len(parts), batch):
            origins = np.array(parts[start : start + batch])
            F += oriented(
                T,
                bank.dT if tangent else None,
                origins,
                R,
                C,
                single if task != "F" else None,
                pairH,
                dsingle,
            )
            if task == "full" and R > 1:
                oriented(
                    T.transpose(1, 0, 4, 5, 2, 3),
                    None,
                    origins[:, [1, 0, 2]],
                    C,
                    R,
                    None,
                    pairV,
                    None,
                )
    out = {"F": float(F)}
    if task == "F":
        return out
    out["m"] = np.zeros(bank.shape)
    if tangent:
        within = np.zeros(bank.shape)
        collective = np.zeros(bank.shape)
    if task == "full":
        n, w = bank.shape
        out["qH"] = np.zeros((n, w - 1))
        out["qV"] = np.zeros((n - 1, w))
    marks = {}
    for (i, j), tile in bank.tiles.items():
        r, s = bank.rows[i : i + 2]
        c, d = bank.cols[j : j + 2]
        raw = tile.raw.reshape(16, 16)
        env = single[i, j].ravel()
        p = raw @ env
        out["m"][r:s, c:d] = np.einsum("p,pij->ij", p, tile.m)
        if tangent:
            dp = p * tile.score + raw @ dsingle[i, j].ravel()
            within[r:s, c:d] = np.einsum("p,pij->ij", p, tile.dm)
            collective[r:s, c:d] = np.einsum("p,pij->ij", dp, tile.m)
        if task == "full":
            out["qH"][r:s, c : d - 1] = np.einsum("p,pij->ij", p, tile.hbond)
            out["qV"][r : s - 1, c:d] = np.einsum("p,pij->ij", p, tile.vbond)
            marks[i, j] = (tile.m.reshape(16, -1).T @ raw).reshape(s - r, d - c, 2, 2, 2, 2)
    if tangent:
        out.update(Cv=within + collective, within=within, collective=collective)
    if task == "full":
        for (i, j), m in marks.items():
            r, s = bank.rows[i : i + 2]
            c, d = bank.cols[j : j + 2]
            if j + 1 < bank.nc:
                y = joined(m[:, -1], marks[i, j + 1][:, 0])
                out["qH"][r:s, d - 1] = y.reshape(s - r, -1) @ pairH[i, j].ravel()
            if i + 1 < bank.nr:
                top = m[-1].transpose(0, 3, 4, 1, 2)
                bottom = marks[i + 1, j][0].transpose(0, 3, 4, 1, 2)
                y = joined(top, bottom)
                out["qV"][s - 1, c:d] = y.reshape(d - c, -1) @ pairV[j, i].ravel()
    if return_pair_environments:
        if task != "full":
            raise ValueError("joint environments require the full physical track")
        out["pair_environments"] = (pairH, pairV)
    return out


def solve(H, V, h, task, policy):
    if task == "F":
        rows, cols = partition(H, V, h, policy)
        x, y = sparse_reference(H, V, rows, cols)
        if np.any(x != H) or np.any(y != V):
            # Extend the same scalar off the zero-seam manifold for physical
            # source probes. Each free rectangle has its own active extra ports.
            total = 0.0
            for (nr, nc), parts in rectangles(
                len(rows) - 1, len(cols) - 1, policy.get("k", 7)
            ).items():
                for i, j, sign in parts:
                    r, s = rows[i], rows[i + nr]
                    c, d = cols[j], cols[j + nc]
                    geometry = dict(
                        row_cuts=[v - r for v in rows[i : i + nr + 1]],
                        col_cuts=[v - c for v in cols[j : j + nc + 1]],
                    )
                    total += (
                        sign
                        * joint(H[r:s, c : d - 1], V[r : s - 1, c:d], h[r:s, c:d], geometry, "F")[
                            "F"
                        ]
                    )
            return {"F": total}
    bank = Bank(
        H, V, h, policy, v=np.asarray(policy["v"]) if task == "Cv" else None, bonds=task == "full"
    )
    return solve_bank(bank, policy.get("k", 7), task)
