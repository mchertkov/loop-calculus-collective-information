"""Damped physical plaquette GBP using exact parent marginals and all overlap constraints."""

from dressed import np
from scipy.special import logsumexp


def solve_plaquettes(a, cap=4000, step=0.08):
    H, V, h, _ = a
    nodes = np.arange(h.size).reshape(h.shape)
    faces = np.stack(
        (nodes[:-1, :-1], nodes[:-1, 1:], nodes[1:, :-1], nodes[1:, 1:]), axis=-1
    ).reshape(-1, 4)
    ends = np.c_[
        np.r_[nodes[:, :-1].ravel(), nodes[:-1].ravel()],
        np.r_[nodes[:, 1:].ravel(), nodes[1:].ravel()],
    ]
    ih = np.arange(H.size).reshape(H.shape)
    iv = H.size + np.arange(V.size).reshape(V.shape)
    sides = np.stack((ih[:-1], ih[1:], iv[:, :-1], iv[:, 1:]), axis=-1).reshape(-1, 4)
    states = (np.arange(16)[:, None] >> np.arange(4)) & 1
    spin = 2 * states - 1
    pair = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    pairs = [(0, 1), (2, 3), (0, 2), (1, 3)]
    J = np.r_[H.ravel(), V.ravel()]
    ep = h.ravel()[ends] @ pair.T + J[:, None] * pair.prod(1)
    sp = h.ravel()[:, None] * np.array([-1, 1])
    fp = h.ravel()[faces] @ spin.T + J[sides] @ np.stack(
        [spin[:, a] * spin[:, b] for a, b in pairs]
    )
    ec = 1 - np.bincount(sides.ravel(), minlength=len(J))
    sc = 1 - np.bincount(faces.ravel(), minlength=h.size)
    np.add.at(sc, ends.ravel(), -np.repeat(ec, 2))
    groups = []
    for ids, index, count, potential in [
        (sides, np.array([2 * states[:, a] + states[:, b] for a, b in pairs]), ec, ep),
        (faces, states.T, sc, sp),
    ]:
        n = potential.shape[1]
        mask = np.eye(n)[index]
        groups.append(
            (
                ids,
                index,
                mask,
                count,
                potential,
                np.bincount(ids.ravel(), minlength=len(count)) + count,
            )
        )
    msgs = [
        np.zeros((*ids.shape, potential.shape[-1]))
        for ids, index, mask, count, potential, den in groups
    ]
    for it in range(cap + 1):
        p = fp.copy()
        for msg, group in zip(msgs, groups):
            index = group[1]
            for d in range(4):
                p += msg[:, d, index[d]]
        p = np.exp(p - logsumexp(p, axis=1, keepdims=True))
        child = []
        gap = change = 0.0
        for msg, (ids, index, mask, count, potential, den) in zip(msgs, groups):
            m = np.stack([p @ M for M in mask], axis=1)
            cav = np.log(np.maximum(m, 1e-300)) - msg
            logq = count[:, None] * potential
            np.add.at(logq, ids.ravel(), cav.reshape(-1, potential.shape[1]))
            logq = logq / den[:, None]
            logq -= logsumexp(logq, axis=1, keepdims=True)
            q = np.exp(logq)
            child.append(q)
            delta = logq[ids] - cav - msg
            delta -= delta.mean(axis=2, keepdims=True)
            gap = max(gap, np.max(abs(q[ids] - m).sum(2)))
            change = max(change, np.max(abs(delta)))
            msg += step * delta
        if max(gap, change) < 1e-8:
            break
    objective = np.sum(p * (fp - np.log(np.maximum(p, 1e-300))))
    for q, (_, _, _, count, potential, _) in zip(child, groups):
        objective += np.sum(count[:, None] * q * (potential - np.log(np.maximum(q, 1e-300))))
    marks = child[0] @ pair.prod(1)
    return dict(
        F=objective,
        m=(child[1][:, 1] - child[1][:, 0]).reshape(h.shape),
        qH=marks[: H.size].reshape(H.shape),
        qV=marks[H.size :].reshape(V.shape),
        overlap=gap,
        log_message_residual=change,
        sweeps=it,
        converged=bool(max(change, gap) < 1e-8),
    )
