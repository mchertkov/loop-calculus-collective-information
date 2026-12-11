"""Cumulants around the true interacting sparse reference in original coordinates."""

from base import np, joint, states
from regions import partition, sparse_reference

KEYS = ("m", "qH", "qV")


def reference(a):
    H, V, h, g = a
    rr, cc = partition(H, V, h, g)
    x, y = sparse_reference(H, V, rr, cc)
    # Include omitted seam coordinates even at an exactly zero perturbation.
    masks = [np.zeros_like(H, dtype=bool), np.zeros_like(V, dtype=bool)]
    for c in cc[1:-1]:
        masks[0][:, c - 1] = True
        for r, s in zip(rr, rr[1:]):
            masks[0][(r + s) // 2, c - 1] = False
    for r in rr[1:-1]:
        masks[1][r - 1] = True
        for c, d in zip(cc, cc[1:]):
            masks[1][r - 1, (c + d) // 2] = False
    return [x, y], masks, dict(row_cuts=rr, col_cuts=cc)


def cumulant(a, order=1, promote=0, restored_moments=False, reserve_tilt=False):
    """Exact first Taylor coefficient and optional diagonal second cumulant with all gradients.

    A fixed finite tilt isolates one covariance column algebraically. All physical
    marks, including the other omitted edges, come back together from that contraction.
    """
    import time

    if order not in (0, 1, 2):
        raise ValueError("order must be 0, 1, or 2 (diagonal)")
    H, V, h, _ = a
    base, masks, g = reference(a)
    q0 = joint(*base, h, g)
    edges = [(d, int(i), int(j)) for d, mask in enumerate(masks) for i, j in np.argwhere(mask)]

    def delta(e):
        d, i, j = e
        return (H, V)[d][i, j]

    def key(e):
        return ("qH", "qV")[e[0]]

    begin = time.process_time()
    ranked = sorted(
        edges,
        key=lambda e: abs(delta(e)) * np.sqrt(max(0.0, 1 - q0[key(e)][e[1:]] ** 2)),
        reverse=True,
    )
    selected = []
    occupied = set()
    for d, i, j in ranked:
        if len(selected) >= promote:
            break
        interface = (
            d,
            np.searchsorted(g["row_cuts"], i, side="right"),
            np.searchsorted(g["col_cuts"], j, side="right"),
        )
        if delta((d, i, j)) == 0 or (reserve_tilt and interface in occupied):
            continue
        selected.append((d, i, j))
        occupied.add(interface)
    for d, i, j in selected:
        base[d][i, j] = (H, V)[d][i, j]
        masks[d][i, j] = False
    selection_s = time.process_time() - begin
    if selected:
        q0 = joint(*base, h, g)
    out = {k: np.copy(q0[k]) for k in ("F", *KEYS)}
    linear = diag = 0.0
    delta_response = {k: np.zeros_like(q0[k]) for k in KEYS}
    diag_response = {k: np.zeros_like(q0[k]) for k in KEYS}
    calls = 1 + bool(selected)
    if order:
        tilt = 0.5
        t = np.tanh(tilt)
        for e in edges:
            d, i, j = e
            if not masks[d][i, j] or delta(e) == 0:
                continue
            mu = q0[key(e)][i, j]
            weight = delta(e)
            tilted = [x.copy() for x in base]
            tilted[d][i, j] += tilt
            other = joint(*tilted, h, g)
            calls += 1
            linear += weight * mu
            diag += 0.5 * weight**2 * (1 - mu**2)
            for k in KEYS:
                column = (other[k] - q0[k]) * ((1 + t * mu) / t)
                delta_response[k] += weight * column
                if order == 2:
                    diag_response[k] -= weight**2 * mu * column
        for k in KEYS:
            out[k] += delta_response[k] + diag_response[k]
        out["F"] += linear + (diag if order == 2 else 0.0)
    quadratic = 0.0
    for d, (arr, k) in enumerate(zip((H, V), ("qH", "qV"))):
        mask = masks[d]
        mu = q0[k][mask]
        dd = arr[mask]
        quadratic += 0.5 * np.sum(dd * delta_response[k][mask])
        # Derivative with respect to the perturbing coordinate, holding the base fixed.
        out[k][mask] = (
            (mu + dd * (1 - mu**2) if order == 2 else mu) if order or restored_moments else 0.0
        )
    out.update(
        linear=linear,
        diagonal_half_variance=diag,
        full_half_variance=quadratic,
        promoted=selected,
        selection_s=selection_s,
        regional_calls=calls,
    )
    return out


def multiply(a, b):
    return np.stack(
        [a[0] * b[0], a[1] * b[0] + a[0] * b[1], a[2] * b[0] + a[1] * b[1] + a[0] * b[2]]
    )


def quotient(a, b):
    x = a[0] / b[0]
    y = (a[1] - b[1] * x) / b[0]
    return np.stack([x, y, (a[2] - b[1] * y - b[2] * x) / b[0]])


def edge_gate(x, j, J, d, mark=False):
    """Apply a physical two-state transfer gate in degree-two Taylor arithmetic."""
    a = x.reshape(3, -1, 2, 1 << j)
    l, r = a[:, :, 0], a[:, :, 1]
    pos, neg = np.exp(J - abs(J)), np.exp(-J - abs(J))
    if mark:
        neg = -neg
    same = np.stack([l, r], axis=2) * pos
    flip = np.stack([r, l], axis=2) * neg
    y = same + flip
    y[1:] += d * (same[:-1] - flip[:-1])
    y[2] += 0.5 * d * d * (same[0] + flip[0])
    return y.reshape(x.shape)


def physical_jet(a, order=2):
    """Independent narrow-width transfer for all mixed cumulant gradients, without an edge-pair matrix."""
    H, V, h, _ = a
    if order not in (1, 2) or h.shape[0] > 16:
        raise ValueError("physical Taylor transfer requires width <=16 and order 1 or 2")
    (A, B), masks, _ = reference(a)
    dh, dv = H - A, V - B
    s, pair = states(h.shape[0])
    e = s @ h + pair @ B
    shift = e.max(axis=0)
    w0 = np.exp(e - shift)
    vscore = pair @ dv
    w = np.stack([w0, w0 * vscore, 0.5 * w0 * vscore**2])
    f = [w[:, :, 0]]
    scale = shift.sum() + abs(A).sum()
    for j in range(h.shape[1] - 1):
        x = f[-1]
        for i in range(len(h)):
            x = edge_gate(x, i, A[i, j], dh[i, j])
        x = multiply(x, w[:, :, j + 1])
        norm = x[0].sum()
        scale += np.log(norm)
        f.append(x / norm)
    z = f[-1].sum(1)
    linear = z[1] / z[0]
    half = z[2] / z[0] - 0.5 * linear**2
    out = dict(
        F=float(scale + np.log(z[0]) + linear + (half if order == 2 else 0.0)),
        linear=linear,
        full_half_variance=half,
    )
    m = np.zeros_like(h)
    u = np.zeros_like(H)
    v = np.zeros_like(V)
    b = np.zeros_like(f[-1])
    b[0] = 1.0
    for j in reversed(range(h.shape[1])):
        p = multiply(f[j], b)
        p = quotient(p, p.sum(1)[:, None])
        m[:, j] = p[: order + 1].sum(0) @ s
        q = p @ pair
        v[:, j] = q[: order + 1].sum(0) - masks[1][:, j] * q[order]
        if j:
            column = j - 1
            prefix = [f[column]]
            for i in range(len(h)):
                prefix.append(edge_gate(prefix[-1], i, A[i, column], dh[i, column]))
            x = multiply(b, w[:, :, j])
            den = multiply(prefix[-1], x).sum(1)
            for i in reversed(range(len(h))):
                marked = edge_gate(prefix[i], i, A[i, column], dh[i, column], True)
                coeff = quotient(multiply(marked, x).sum(1), den)
                u[i, column] = sum(coeff[: order + 1 - int(masks[0][i, column])])
                x = edge_gate(x, i, A[i, column], dh[i, column])
            b = x / x[0].max()
    out.update(m=m, qH=u, qV=v)
    return out
