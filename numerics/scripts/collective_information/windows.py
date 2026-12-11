"""Positive boundary log weights from a connected interval expansion along the cut."""

from boundary import Cut, original_cut, sparse_cut, physical_mps_cut, np
from scipy.special import logsumexp


def windows(H, V, h, geometry, col, k, *, tiles=False, rank=None):
    rows = list(geometry["row_cuts"]) if tiles else list(range(h.shape[0] + 1))
    w = len(rows) - 1
    if not 1 <= k <= w:
        raise ValueError("invalid window size")
    active = (
        np.array([(a + b) // 2 for a, b in zip(rows, rows[1:])])
        if tiles
        else np.flatnonzero(H[:, col - 1])
    )
    if len(active) > 16:
        raise ValueError("explicit output boundary cap is 16")
    codes = np.arange(1 << len(active))
    la = np.zeros(len(codes))
    lb = la.copy()
    offset = 0.0

    def compressed(H, V, h, geo):
        return (
            sparse_cut(H, V, h, geo, col, rank=rank)
            if tiles
            else physical_mps_cut(H, V, h, col, rank)
        )

    if rank is not None:
        whole = compressed(H, V, h, geometry)
        la = np.log(whole.U)
        lb = np.log(whole.V)
        offset = whole.logZ0
    for length, starts, sign in (
        (k, range(w - k + 1), 1),
        (k - 1, range(1, w - k + 1), -1),
    ):
        if not length:
            continue
        for i in starts:
            y, z = rows[i], rows[i + length]
            sub = (H[y:z], V[y : z - 1], h[y:z])
            if tiles:
                geo = dict(
                    row_cuts=[r - y for r in rows[i : i + length + 1]],
                    col_cuts=geometry["col_cuts"],
                )
                v = sparse_cut(*sub, geo, col)
            else:
                geo = {}
                v = original_cut(*sub, col)
            ix = np.flatnonzero((active >= y) & (active < z))
            idx = (codes >> int(ix[0])) % len(v.U) if len(ix) else np.zeros_like(codes)
            a, b, z0 = np.log(v.U), np.log(v.V), v.logZ0
            if rank is not None:
                approx = compressed(*sub, geo)
                a -= np.log(approx.U)
                b -= np.log(approx.V)
                z0 -= approx.logZ0
            la += sign * a[idx]
            lb += sign * b[idx]
            offset += sign * z0
    za, zb = logsumexp(la), logsumexp(lb)
    return Cut(np.exp(la - za), np.exp(lb - zb), H[active, col - 1], offset + za + zb)
