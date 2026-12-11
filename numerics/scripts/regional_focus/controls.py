"""Original-spin oracles for the actual bounded functional, its marks and tangent."""

from base import np, states, exact, generate, source, joint, assess
from regions import Bank, conditional, BITS
from rectangle import solve, rectangles
from measure import run


def free_physical(a, k):
    H, V, h, g = a
    rr, cc = g["row_cuts"], g["col_cuts"]
    out = dict(F=0.0, m=np.zeros_like(h), qH=np.zeros_like(H), qV=np.zeros_like(V))
    # Compute signed weights by subtracting all proper subrectangles directly.
    # This oracle does not use the factorized interval implementation.
    nr, nc = len(rr) - 1, len(cc) - 1
    subs = [
        (i, j, s, d)
        for i in range(nr)
        for j in range(nc)
        for s in range(i + 1, min(nr, i + k) + 1)
        for d in range(j + 1, min(nc, j + k) + 1)
    ]
    weights = {}
    for box in sorted(subs, key=lambda z: -(z[2] - z[0]) * (z[3] - z[1])):
        i, j, s, d = box
        mult = 1 - sum(
            v for (I, J, S, D), v in weights.items() if I <= i and J <= j and S >= s and D >= d
        )
        weights[box] = mult
        if not mult:
            continue
        r, c, b, e = rr[i], cc[j], rr[s], cc[d]
        ref = exact((H[r:b, c : e - 1], V[r : b - 1, c:e], h[r:b, c:e], {}))
        out["F"] += mult * ref["F"]
        out["m"][r:b, c:e] += mult * ref["m"]
        out["qH"][r:b, c : e - 1] += mult * ref["qH"]
        out["qV"][r : b - 1, c:e] += mult * ref["qV"]
    return out


def enumerate_split(a, v):
    H, V, h, _ = a
    r, c = h.shape
    s = states(h.size)[0].reshape(-1, r, c)
    e = (
        (s * h).sum((1, 2))
        + (s[:, :, :-1] * s[:, :, 1:] * H).sum((1, 2))
        + (s[:, :-1] * s[:, 1:] * V).sum((1, 2))
    )
    p = np.exp(e - e.max())
    p /= p.sum()
    flat = s.reshape(len(p), -1)
    score = flat @ v.ravel()
    m = p @ flat
    cv = (p * (score - p @ score)) @ flat
    ports = np.stack(
        [s[:, i, j + c0] for c0 in (0, 3) for i, j in [(0, 1), (2, 1), (1, 0), (1, 2)]], axis=1
    )
    address = (ports < 0) @ (2 ** np.arange(8))
    mass = np.bincount(address, weights=p)
    conditional_score = np.bincount(address, weights=p * score) / mass
    collective = (p * (conditional_score[address] - p @ score)) @ flat
    return [z.reshape(h.shape) for z in (cv, cv - collective, collective)]


def main(j):
    rng = np.random.default_rng(130100)
    H, V, h = (
        rng.normal(size=(3, 5)) * 0.5,
        rng.normal(size=(2, 6)) * 0.5,
        rng.normal(size=(3, 6)) * 0.3,
    )
    H[:, 2] = [0, 0.52, 0]
    a = H, V, h, dict(row_cuts=[0, 3], col_cuts=[0, 3, 6])
    v = rng.normal(size=h.shape)
    ref = j.call("18-spin enumeration and total covariance", lambda: enumerate_split(a, v))
    x = j.call(
        "analytic 18-spin marked tangent", lambda: solve(H, V, h, "Cv", {**a[3], "k": 2, "v": v})
    )
    diff = {
        key: float(abs(x[key] - y).max()) for key, y in zip(("Cv", "within", "collective"), ref)
    }
    j.rows[-1]["max_errors"] = diff
    assert max(diff.values()) < 1e-11, diff
    # Every one of the 16 port assignments of a frustrated tile.
    tile = (H[:, :2], V[:, :3], h[:, :3])
    direc = v[:, :3]
    s = states(9)[0].reshape(-1, 3, 3)

    def local_check():
        z, off, m, qh, qv, dlog, dm = conditional(*(p[None] for p in tile), direc[None])
        pair = s[:, :, :-1] * s[:, :, 1:]
        vert = s[:, :-1] * s[:, 1:]
        fv = (s * direc).sum((1, 2))
        e = (s * tile[2]).sum((1, 2)) + (pair * tile[0]).sum((1, 2)) + (vert * tile[1]).sum((1, 2))
        addr = np.stack([s[:, 0, 1], s[:, 2, 1], s[:, 1, 0], s[:, 1, 2]], axis=-1)
        gaps = []
        for p, bits in enumerate(BITS):
            w = np.exp(e) * np.all(addr == bits, axis=1)
            total = w.sum()
            w /= total
            vm = w @ fv
            truth = [
                np.log(total),
                np.einsum("s,sij->ij", w, s),
                np.einsum("s,sij->ij", w, pair),
                np.einsum("s,sij->ij", w, vert),
                vm,
                np.einsum("s,sij->ij", w * (fv - vm), s),
            ]
            actual = [np.log(z[0, p]) + off[0], m[0, p], qh[0, p], qv[0, p], dlog[0, p], dm[0, p]]
            gaps.append([float(np.max(abs(value - y))) for value, y in zip(actual, truth)])
        return gaps

    gaps = j.call("conditional mass and five marked tables by port state", local_check)
    j.rows[-1]["absolute_errors"] = gaps
    assert np.max(gaps) < 1e-11
    for L, geo, k in [
        (12, "regular", 2),
        (12, "regular", 3),
        (16, "irregular", 2),
        (16, "irregular", 4),
        (12, "regular", 1),
    ]:
        a = generate("II", L, 130101, 0.65, geo)
        H, V, h, g = a
        tag = dict(L=L, geometry=geo, k=k)
        q = j.call("bounded rectangles", lambda: solve(H, V, h, "full", {**g, "k": k}), **tag)
        oracle = j.call("embedded original-spin Mobius sum", lambda: free_physical(a, k), **tag)
        err = assess(q, oracle)
        j.rows[-1]["errors"] = err
        assert err["F_abs"] < 1e-9 and max(err[t]["maximum"] for t in ("m", "q")) < 1e-10
        if k == 2:
            seam = g["col_cuts"][1] - 1
            i = int(np.flatnonzero(H[:, seam] == 0)[0])
            for which, coord, mark in [(0, (i, seam), "qH"), (1, (2, 2), "qV"), (2, (1, 2), "m")]:
                points = []
                for step in (1e-4, 5e-5):

                    def derivative():
                        vals = []
                        for sign in (1, -1):
                            inputs = [x.copy() for x in (H, V, h)]
                            inputs[which][coord] += step * sign
                            vals.append(solve(*inputs, "F", {**g, "k": k})["F"])
                        return (vals[0] - vals[1]) / (2 * step)

                    d = j.call(
                        "original-coordinate source",
                        derivative,
                        **tag,
                        mark=mark,
                        coord=coord,
                        step=step,
                    )
                    j.rows[-1].update(reported=q[mark][coord], estimate=d)
                    assert abs(d - q[mark][coord]) < 2e-7
    for L, geo in [(12, "regular"), (32, "irregular"), (64, "regular")]:
        a = generate("II", L, 130101, 0.65, geo)
        H, V, h, g = a
        v = rng.choice([-1.0, 1.0], h.shape)
        policy = dict(**g, k=L // 4, v=v)
        x = j.call(
            "exact analytic regional Cv", lambda: solve(H, V, h, "Cv", policy), L=L, geometry=geo
        )
        j.rows[-1].update(
            within_rms=np.mean(x["within"] ** 2) ** 0.5,
            collective_rms=np.mean(x["collective"] ** 2) ** 0.5,
        )
        gt = dict(row_cuts=g["col_cuts"], col_cuts=g["row_cuts"], k=L // 4, v=v.T)
        y = j.call(
            "transposed analytic Cv", lambda: solve(V.T, H.T, h.T, "Cv", gt), L=L, geometry=geo
        )
        gap = np.max(abs(x["Cv"] - y["Cv"].T))
        j.rows[-1]["max_gap"] = gap
        assert gap < 1e-9
        for step in (1e-4, 5e-5, 2.5e-5):

            def diff():
                m = [joint(H, V, h + v * step * sgn, g, "Fm")["m"] for sgn in (1, -1)]
                return (m[0] - m[1]) / (2 * step)

            fd = j.call("independent perturbed t16 gradients", diff, L=L, geometry=geo, step=step)
            j.rows[-1]["max_error"] = float(abs(fd - x["Cv"]).max())
            assert j.rows[-1]["max_error"] < 3e-4


if __name__ == "__main__":
    run(main)
