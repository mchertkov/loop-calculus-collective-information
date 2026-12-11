"""Exact public cut and interval laws, and compressed, optionally latent, entropy sums."""

from pathlib import Path
import sys
from itertools import product

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/collective_information"))
from boundary import (
    np,
    Cut,
    apply,
    tile_tables,
    BITS,
    xlogy,
    mutual,
    sparse_cut,
    pair_table,
)
from base import generate

SPIN = np.array([1.0, -1.0])


def entropy(p):
    if np.min(p) < 0 or not np.isfinite(p).all():
        raise ValueError("invalid entropy mass")
    return float(-xlogy(p, p).sum())


def normalized(p):
    if np.min(p) < 0 or not np.isfinite(p).all() or p.sum() <= 0:
        raise ValueError("invalid probability table")
    return p / p.sum()


def physical(cut):
    """Joint entropy directly from log weights; never materialize a joint of size 4**w."""
    u, v, j = cut.U, cut.V, cut.J
    a = u * apply(v, j)
    z = a.sum()
    a /= z
    b = v * apply(u, j) / z
    sol = cut.solve()
    hx = np.log(z) + sum(abs(j)) - a @ np.log(u) - b @ np.log(v) - j @ sol["q"]
    h = np.array([entropy(a), entropy(b), hx])
    np.testing.assert_allclose(h[0] + h[1] - h[2], sol["I"], atol=5e-12, rtol=0)
    return h


def interval(cut, ids):
    """Contract the complement over matching binary gates, with little-endian local codes."""
    w = len(cut.J)
    rem = [i for i in range(w) if i not in ids]
    n = 1 << len(ids)

    def group(v):
        return (
            v.reshape((2,) * w, order="F")
            .transpose([*ids, *rem])
            .reshape(n, -1, order="F")
        )

    u, v = group(cut.U), group(cut.V)
    for i in range(len(rem)):
        j = cut.J[rem[i]]
        a = v.reshape(n, -1, 2, 1 << i)
        same, flip = np.exp([j - abs(j), -j - abs(j)])
        x, y = a[:, :, 0], a[:, :, 1]
        v = np.stack([same * x + flip * y, flip * x + same * y], axis=2).reshape(n, -1)
    spins = 1 - 2 * ((np.arange(n)[:, None] >> np.arange(len(ids))) & 1)
    kernel = np.exp((spins * cut.J[list(ids)]) @ spins.T - sum(abs(cut.J[list(ids)])))
    return normalized((u @ v.T) * kernel)


def ent3(p):
    return np.array([entropy(p.sum(1)), entropy(p.sum(0)), entropy(p)])


def prefix3(p):
    n = len(p) // 2
    return ent3(p.reshape(2, n, 2, n).sum((0, 2)))


def exact_orders(cut, kmax):
    hs = physical(cut)
    rows = []
    for k in range(1, kmax + 1):
        contrib = []
        for end in range(len(cut.J)):
            if end + 1 < k:
                contrib.append(rows[-1]["sites"][end])
                continue
            p = interval(cut, list(range(end - k + 1, end + 1)))
            contrib.append(ent3(p) - prefix3(p))
        h = np.sum(contrib, axis=0)
        rows.append(dict(k=k, h=h, excess=h - hs, I=h[0] + h[1] - h[2], sites=contrib))
    assert np.min([r["excess"] for r in rows]) > -3e-10
    assert len(rows) == 1 or np.max(np.diff([r["h"] for r in rows], axis=0)) < 3e-10
    return hs, rows


def ends(chain):
    left = [np.ones(1)]
    for c in chain:
        x = left[-1] @ c.sum(1)
        left.append(x / np.max(abs(x)))
    right = [np.ones(1)]
    for c in reversed(chain):
        x = c.sum(1) @ right[-1]
        right.append(x / np.max(abs(x)))
    return left, right[::-1]


def window_table(chain, right, start, end):
    # [oldest ... newest, latent just before start]; C ordering, newest symbol fastest.
    table = right[end + 1][None, :]
    for i in range(end, start - 1, -1):
        a = chain[i]
        table = (a.reshape(-1, a.shape[2]) @ table.T).reshape(
            a.shape[0], a.shape[1], -1
        )
        table = table.reshape(a.shape[0], -1).T
    return table


def obs(chain):
    pairs = [c.reshape(c.shape[0], 2, 2, c.shape[2]) for c in chain]
    return ([c.sum(2) for c in pairs], [c.sum(1) for c in pairs], chain)


def cond_entropy(p):
    """Rows are conditioning events, columns are possible current observations."""
    return entropy(p) - entropy(p.sum(1))


def bounds(chain, k, latent=False):
    if latent and any(c.min() < 0 for c in chain):
        raise ValueError("latent bracket requires entrywise nonnegative cores")
    intervals = []
    for seq in obs(chain):
        left, right = ends(seq)
        q = seq[0].shape[1]
        lo = hi = 0.0
        for i in range(len(seq)):
            j = max(0, i - k + 1)
            t = window_table(seq, right, j, i)
            p = normalized(t @ left[j])
            hi += cond_entropy(p.reshape(-1, q))
            if latent:
                joint = normalized(t * left[j]).reshape(-1, q, len(left[j]))
                lo += cond_entropy(joint.transpose(0, 2, 1).reshape(-1, q))
        intervals.append([lo if latent else None, hi])
    a, b, x = intervals
    return dict(
        entropy=intervals,
        I_k=a[1] + b[1] - x[1],
        I_interval=(
            [max(0.0, a[0] + b[0] - x[1]), min(a[1], b[1], a[1] + b[1] - x[0])]
            if latent
            else None
        ),
    )


def join(a, b, j):
    return [
        np.stack(
            [
                np.kron(c[:, v, :], d[:, w, :])
                * np.exp(g * (1 - 2 * v) * (1 - 2 * w) - abs(g))
                for v, w in product(range(2), repeat=2)
            ],
            axis=1,
        )
        for c, d, g in zip(a, b, j)
    ]


def expand(chain):
    v = np.ones(1)
    for c in chain:
        v = np.tensordot(v, c, axes=(-1, 0))
    mass = v[..., 0].ravel(order="F")
    if mass.min() < 0:
        raise ValueError(
            f"signed half mass on {np.count_nonzero(mass<0)} assignments; minimum {mass.min():.8g}"
        )
    return normalized(mass)


def project(chain, m):
    """Positive Markov extension of open-half marginals; unique hidden path per sequence."""
    left, right = ends(chain)
    out = []
    for i in range(len(chain)):
        j = max(0, i - m)
        p = normalized(window_table(chain, right, j, i) @ left[j]).reshape(-1, 2)
        p = p / p.sum(1, keepdims=True)
        size = 1 if i + 1 == len(chain) else min(1 << m, 2 * len(p))
        c = np.zeros((len(p), 2, size))
        for s in range(2):
            hist = np.arange(len(p))
            c[hist, s, (2 * hist + s) % size] = p[:, s]
        out.append(c)
    return out


def sample_mi(chain, n, seed, local=None):
    """Sequential observable sampling; hidden index never sampled. Reject negative conditional laws."""
    rng = np.random.default_rng(seed)
    seqs = obs(chain)
    right = [ends(s)[1] for s in seqs]
    prefix = [np.ones((n, 1)) for _ in seqs]
    logs = np.zeros((3, n))
    local_logs = np.zeros_like(logs)
    history = [np.zeros(n, dtype=int) for _ in seqs]
    for i in range(len(chain)):
        choices = []
        for t in [2, 0, 1]:
            c = seqs[t][i]
            prob = prefix[t] @ (c @ right[t][i + 1])
            p = prob / prob.sum(1, keepdims=True)
            if p.min() < 0 or not np.isfinite(p).all():
                raise ValueError("invalid sampled conditional")
            if t == 2:
                y = (rng.random(n)[:, None] > p.cumsum(1)[:, :-1]).sum(1)
                choices = [y // 2, y % 2, y]
            z = choices[t]
            logs[t] += np.log(p[np.arange(n), z])
            if local is not None:
                cond = local["tables"][t][i]
                history[t] = (history[t] * c.shape[1] + z) % cond.size
                local_logs[t] += np.log(cond.ravel()[history[t]])
            nex = np.zeros((n, c.shape[2]))
            for symbol in range(c.shape[1]):
                take = z == symbol
                nex[take] = prefix[t][take] @ c[:, symbol, :]
            prefix[t] = nex / np.max(abs(nex), axis=1, keepdims=True)
    score = logs[2] - logs[0] - logs[1]
    result = dict(
        I=score.mean(), se=score.std(ddof=1) / np.sqrt(n), samples=n, seed=seed
    )
    if local is not None:
        residual = score - (local_logs[2] - local_logs[0] - local_logs[1])
        result.update(
            corrected_I=local["I"] + residual.mean(),
            corrected_se=residual.std(ddof=1) / np.sqrt(n),
        )
    return result


def local_scores(chain, k):
    """Expected and pathwise truncated information scores under one common law."""
    tables = []
    sums = []
    for seq in obs(chain):
        left, right = ends(seq)
        q = seq[0].shape[1]
        h = 0.0
        t = []
        for i in range(len(seq)):
            j = max(0, i - k + 1)
            p = normalized(window_table(seq, right, j, i) @ left[j]).reshape(-1, q)
            cond = np.divide(
                p,
                p.sum(1, keepdims=True),
                out=np.zeros_like(p),
                where=p.sum(1, keepdims=True) > 0,
            )
            t.append(cond)
            h += cond_entropy(p)
        sums.append(h)
        tables.append(t)
    return dict(I=sums[0] + sums[1] - sums[2], tables=tables)
