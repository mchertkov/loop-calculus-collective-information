"""Opened-bond CDL transfer and a dual face interaction control."""

import numpy as np


def unit(a):
    return a / np.linalg.norm(a)


def opened(alpha, d=6):
    sig = np.diag(np.exp(-alpha * np.arange(d)))
    strand = np.linalg.matrix_power(sig, 4)
    # Independent contraction of the two four-corner paths with open endpoints.
    oracle = np.einsum(
        "ab,bc,cd,de,fg,gh,hi,ij->afej", sig, sig, sig, sig, sig, sig, sig, sig, optimize=True
    ).reshape(d * d, d * d)
    e = np.zeros_like(sig)
    e[0, 0] = 1
    tail = strand - e
    vac = np.kron(e, e)
    single = vac + np.kron(tail, e) + np.kron(e, tail)
    double = single + np.kron(tail, tail)
    rows = []
    for m in range(1, d + 1):
        # Schmidt cut of the boundary double line. The open pair sees four corners.
        u, s, vh = np.linalg.svd(sig @ sig)
        half = (u[:, :m] * s[:m]) @ vh[:m]
        ans = np.kron(half @ half, half @ half)
        rows.append(
            dict(
                rank=m,
                error=np.linalg.norm(unit(oracle) - unit(ans)),
                leading_cost=(d * d) ** 4 * m * m,
            )
        )
    return dict(
        alpha=alpha,
        D=d * d,
        rows=rows,
        one_face_error=np.linalg.norm(unit(single) - unit(oracle)),
        two_face_error=np.linalg.norm(unit(double) - unit(oracle)),
        single_cost=(d * d) ** 3,
        double_cost=(d * d) ** 4,
    )


def interacting(alpha, gamma):
    # On a face-color torus adjacent equal colors receive a local positive weight.
    cfg = (np.arange(512)[:, None] >> np.arange(9)) & 1
    edges = [(3 * i + j, 3 * ((i + 1) % 3) + j) for i in range(3) for j in range(3)]
    edges += [(3 * i + j, 3 * i + (j + 1) % 3) for i in range(3) for j in range(3)]
    weights = np.exp(
        -4 * alpha * cfg.sum(1) + gamma * sum(cfg[:, a] == cfg[:, b] for a, b in edges)
    )

    def partial(free):
        keep = np.all(cfg[:, [i for i in range(9) if i not in free]] == 0, axis=1)
        return np.bincount(cfg[:, 0] * 2 + cfg[:, 1], weights=weights * keep, minlength=4)

    truth = partial(range(9))
    return dict(
        alpha=alpha,
        gamma=gamma,
        error_two=np.linalg.norm(unit(partial([0, 1])) - unit(truth)),
        error_four=np.linalg.norm(unit(partial([0, 1, 3, 4])) - unit(truth)),
        exact_pair=(truth / truth.sum()).tolist(),
    )
