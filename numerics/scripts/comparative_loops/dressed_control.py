"""Verify the normalized belief product and boundary fields for every patch port assignment."""

from dressed import PortBP, solve, embedded_rectangles, np
from regions import BITS
from base import generate
from scipy.special import logsumexp
import time, json, sys


def check():
    a = generate("II", 12, 140124, 0.65, "regular")
    env = PortBP(a)
    bank = env.bank
    h = a[2]
    logb = {}
    physical = {}
    field = {}
    pairs = {}
    deg = {u: 0 for u in bank.tiles}
    bp = 0.0
    allstates = 0
    for u in bank.tiles:
        i, j = u
        r, s = bank.rows[i : i + 2]
        c, d = bank.cols[j : j + 2]
        spins = (
            2 * ((np.arange(1 << ((s - r) * (d - c)))[:, None] >> np.arange((s - r) * (d - c))) & 1)
            - 1
        )
        spins = spins.reshape(-1, s - r, d - c)
        mass = (
            (spins * h[r:s, c:d]).sum((1, 2))
            + (spins[:, :, 1:] * spins[:, :, :-1] * a[0][r:s, c : d - 1]).sum((1, 2))
            + (spins[:, 1:] * spins[:, :-1] * a[1][r : s - 1, c:d]).sum((1, 2))
        )
        P = np.stack([spins[:, x - r, y - c] for x, y in env.sites[u]], axis=1)
        key = ((P > 0) * (1 << np.arange(4))).sum(1)
        labels = ((BITS > 0) * (1 << np.arange(4))).sum(1)
        physical[u] = np.array([logsumexp(mass[key == l]) for l in labels])
        field[u] = np.r_[env.x, 0.0][env.inbox[u]]
        b = physical[u] + BITS @ field[u]
        logb[u] = b - logsumexp(b)
        bp += np.exp(logb[u]) @ physical[u]
    mismatch = 0.0
    for i, j in bank.tiles:
        u = i, j
        for v, k in [((i + 1, j), 1), ((i, j + 1), 3)]:
            if v not in bank.tiles:
                continue
            l = k ^ 1
            r, c = env.sites[u][k]
            J = a[int(k == 1)][r, c]
            interaction = J * np.outer(BITS[:, k], BITS[:, l])
            b = (
                (logb[u] - field[u][k] * BITS[:, k])[:, None]
                + (logb[v] - field[v][l] * BITS[:, l])[None, :]
                + interaction
            )
            b -= logsumexp(b)
            p = np.exp(b)
            mismatch = max(
                mismatch, max(abs(p.sum(1) - np.exp(logb[u]))), max(abs(p.sum(0) - np.exp(logb[v])))
            )
            pairs[u, v] = b - logb[u][:, None] - logb[v][None, :], interaction, k, l
            bp += np.sum(p * (interaction - b))
            deg[u] += 1
            deg[v] += 1
    bp += sum((1 - deg[u]) * (-np.exp(logb[u]) @ logb[u]) for u in deg)
    F = bp
    max_pointwise = 0.0
    boxes = 0
    for coeff, r, s, c, d, _, __ in embedded_rectangles(a, 2, env):
        nodes = [u for u in bank.tiles if r <= bank.rows[u[0]] < s and c <= bank.cols[u[1]] < d]
        states = np.indices((16,) * len(nodes)).reshape(len(nodes), -1)
        lookup = dict(zip(nodes, states))
        allstates += states.shape[1]
        boxes += 1
        logY = sum(logb[u][v] for u, v in lookup.items())
        direct = sum((physical[u] + BITS @ field[u])[v] for u, v in lookup.items())
        for (u, v), (factor, K, k, l) in pairs.items():
            if u in lookup and v in lookup:
                x, y = lookup[u], lookup[v]
                logY += factor[x, y]
                direct += K[x, y] - field[u][k] * BITS[x, k] - field[v][l] * BITS[y, l]
        max_pointwise = max(max_pointwise, float(np.ptp(logY - direct)))
        F += coeff * logsumexp(logY)
    implementation = solve(a, 2, env=env)["F"]
    assert mismatch < 1e-10 and max_pointwise < 1e-10 and abs(F - implementation) < 1e-9
    return dict(
        seed=140124,
        L=12,
        order=2,
        physical_configurations_per_tile=65536,
        boxes=boxes,
        patch_assignments=allstates,
        calibration_gap=mismatch,
        max_logweight_ratio_range=max_pointwise,
        bethe=bp,
        belief_CCE=F,
        boundary_field_CCE=implementation,
        scalar_gap=abs(F - implementation),
    )


if __name__ == "__main__":
    t = time.process_time()
    r = check()
    r["cpu_s"] = time.process_time() - t
    with open(sys.argv[1], "x") as f:
        json.dump(r, f, indent=2)
