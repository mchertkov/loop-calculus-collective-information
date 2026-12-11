"""Physical marginal tables from original transfer or the marked regional functional."""

from boundary import np, partition, sparse_reference
from rectangle import solve
from base import exact


def requested_pairs(h, pairs):
    result = []
    for first, second in pairs:
        i, j = tuple(first), tuple(second)
        for site in (i, j):
            if len(site) != 2 or any(
                not isinstance(z, (int, np.integer)) or not 0 <= z < n
                for z, n in zip(site, h.shape)
            ):
                raise ValueError("expected two physical integer coordinates per site")
        if i == j:
            raise ValueError("specify distinct original spins")
        result.append((i, j))
    return result


def probability_tables(mark, longer):
    m = mark["m"]
    sign = np.array([1.0, -1.0])

    def table(a, b, q):
        return (
            1
            + a[..., None, None] * sign[:, None]
            + b[..., None, None] * sign
            + q[..., None, None] * np.outer(sign, sign)
        ) / 4

    horizontal = table(m[:, :-1], m[:, 1:], mark["qH"])
    vertical = table(m[:-1], m[1:], mark["qV"])
    singleton = (1 + m[..., None] * sign) / 2
    selected = {(i, j): table(m[i], m[j], q) for (i, j), q in longer.items()}
    arrays = [singleton, horizontal, vertical, *selected.values()]
    return dict(
        F=mark["F"],
        singleton=singleton,
        horizontal=horizontal,
        vertical=vertical,
        longer=selected,
        minimum_probability=min(float(p.min()) for p in arrays if p.size),
        negative_cells=sum(int(np.sum(p < 0)) for p in arrays),
    )


def marginals(arrays, pairs=(), k=None):
    H, V, h, geo = arrays
    pairs = requested_pairs(h, pairs)
    rows, cols = partition(H, V, h, geo)
    if any(np.any(x != y) for x, y in zip(sparse_reference(H, V, rows, cols), (H, V))):
        raise ValueError("unrepresented seam in sparse marginal method")
    geom = dict(
        row_cuts=rows,
        col_cuts=cols,
        k=max(len(rows) - 1, len(cols) - 1) if k is None else k,
    )
    mark = solve(H, V, h, "full", geom)
    m = mark["m"]
    selected = {}
    directions = {}
    for i, j in pairs:
        if j not in directions:
            v = np.zeros_like(h)
            v[j] = 1
            directions[j] = solve(H, V, h, "Cv", dict(**geom, v=v))["Cv"]
        selected[i, j] = m[i] * m[j] + directions[j][i]
    return dict(**probability_tables(mark, selected), tangent_calls=len(directions))


def physical_marginals(arrays, pairs=(), max_width=16):
    H, V, h, g = arrays
    pairs = requested_pairs(h, pairs)
    if min(h.shape) > max_width:
        raise ValueError("original transfer exceeds width cap")

    def marks(field):
        if h.shape[0] <= h.shape[1]:
            return exact((H, V, field, g))
        m = exact((V.T, H.T, field.T, {}))
        return dict(F=m["F"], m=m["m"].T, qH=m["qV"].T, qV=m["qH"].T)

    mark = marks(h)
    m = mark["m"]
    sources = {}
    selected = {}
    delta = 0.5
    for i, j in pairs:
        if j not in sources:
            field = h.copy()
            field[j] += delta
            sources[j] = marks(field)["m"]
        # exp(delta*s) = cosh(delta) + s*sinh(delta), exactly for a binary spin.
        shifted = sources[j][i]
        selected[i, j] = shifted * m[j] + (shifted - m[i]) / np.tanh(delta)
    return dict(**probability_tables(mark, selected), extra_transfers=len(sources))
