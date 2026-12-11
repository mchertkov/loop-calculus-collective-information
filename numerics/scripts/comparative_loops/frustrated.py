"""Translation-invariant parent/child GBP on the tensor indices of TSK Fig. 3."""

from itertools import combinations, product
from functools import lru_cache
import numpy as np
from scipy.special import logsumexp

DIR = ((1, 0), (0, 1), (1, -1))


def translate(scope, x, y):
    return tuple((i + x, j + y, k) for i, j, k in scope)


class Regions:
    def __init__(self, model, level):
        self.model = model
        self.period = 2 if model == "villain" else 1
        self.degree = 2 if model == "villain" else 3

        def incident(x, y):
            return [(x, y, k) for k in range(self.degree)] + [
                (x - dx, y - dy, k) for k, (dx, dy) in enumerate(DIR[: self.degree])
            ]

        self.incident = incident

        def canonical(scope):
            x = min(i for i, j, k in scope)
            y = min(j for i, j, k in scope) // self.period * self.period
            return tuple(sorted(translate(scope, -x, -y)))

        outer = set()
        for y in range(self.period):
            faces = (
                [[(0, y), (1, y), (1, y + 1), (0, y + 1)]]
                if model == "villain"
                else [[(0, y), (1, y), (0, y + 1)], [(1, y), (1, y + 1), (0, y + 1)]]
            )
            if level <= 1:
                outer.add(canonical(incident(0, y)))
            if level:
                for face in faces:
                    legs = [e for site in face for e in incident(*site)]
                    outer.add(canonical({e for e in legs if level == 2 or legs.count(e) == 2}))

        def embeddings(s, target):
            a, b, k = s[0]
            for i, j, l in target:
                if k == l and (j - b) % self.period == 0:
                    t = translate(s, i - a, j - b)
                    if set(t) <= set(target):
                        yield t

        # Generate intersections locally, representing each translation orbit once.
        regions = set(outer)
        while True:
            new = set()
            for a in regions:
                for b in outer:
                    shifts = {
                        (i - x, j - y)
                        for i, j, k in a
                        for x, y, l in b
                        if k == l and (j - y) % self.period == 0
                    }
                    for dx, dy in shifts:
                        ov = set(a).intersection(translate(b, dx, dy))
                        if ov:
                            new.add(canonical(ov))
            if new <= regions:
                break
            regions |= new
        self.regions = sorted(regions, key=lambda a: (-len(a), a))
        self.parents = [i for i, r in enumerate(self.regions) if r in outer]
        self.children = [i for i, r in enumerate(self.regions) if r not in outer]
        self.count = []
        for i, r in enumerate(self.regions):
            self.count.append(
                1
                - sum(
                    self.count[j] * sum(1 for _ in embeddings(r, s))
                    for j, s in enumerate(self.regions[:i])
                    if len(s) > len(r)
                )
            )
        self.bits = []
        self.owners = []
        for r in self.regions:
            bits = ((np.arange(1 << len(r))[:, None] >> np.arange(len(r))) & 1).astype(np.int8)
            vertices = {(i, j) for i, j, k in r} | {(i + DIR[k][0], j + DIR[k][1]) for i, j, k in r}
            owned = [
                (y, [r.index(e) for e in incident(x, y)])
                for x, y in sorted(vertices)
                if set(incident(x, y)) <= set(r)
            ]
            mask = np.ones(len(bits), bool)
            if model == "triangular":
                for y, idx in owned:
                    mask &= np.all(bits[:, idx[3:]] == bits[:, idx[3:4]], axis=1)
            self.bits.append(bits[mask])
            self.owners.append(owned)
        # Marginal consistency propagates hard copy constraints to intersections
        # containing only two of the three bare legs. Prune all unsupported states.
        links = {c: [] for c in self.children}
        for c in self.children:
            for p in self.parents:
                for emb in embeddings(self.regions[c], self.regions[p]):
                    links[c].append((p, [self.regions[p].index(e) for e in emb]))
        while True:
            self.links = {c: [] for c in self.children}
            keep = [np.ones(len(b), bool) for b in self.bits]
            for c, ls in links.items():
                weights = 1 << np.arange(len(self.regions[c]))
                legal = self.bits[c] @ weights
                for p, axes in ls:
                    values = self.bits[p][:, axes] @ weights
                    lookup = np.full(1 << len(weights), -1)
                    lookup[legal] = np.arange(len(legal))
                    ix = lookup[values]
                    keep[p] &= ix >= 0
                    keep[c] &= np.isin(legal, values)
                    self.links[c].append((p, ix))
            if all(k.all() for k in keep):
                break
            self.bits = [b[k] for b, k in zip(self.bits, keep)]
        if sum(self.count[i] * len(t) for i, t in enumerate(self.owners)) != self.period:
            raise ArithmeticError("tensor ownership")
        if sum(c * len(r) for c, r in zip(self.count, self.regions)) != self.degree * self.period:
            raise ArithmeticError("index count")

    def potentials(self, beta):
        out = []
        deriv = []
        for bits, owned in zip(self.bits, self.owners):
            phi = np.zeros(len(bits))
            dphi = phi.copy()
            for y, idx in owned:
                spin = 1 - 2 * bits[:, idx]
                if self.model == "triangular":
                    energy = -spin[:, 3] * spin[:, :3].sum(axis=1)
                    phi += beta * energy
                    dphi += energy
                    continue
                # Spectral square root of the positive ferromagnetic matrix.
                # Dark rows attach W- on the left and identity on the right.
                ev = np.array([2 * np.cosh(beta), 2 * np.sinh(beta)])
                root = np.sqrt(ev)
                dr = ev[::-1] / (2 * root)
                terms = []
                grads = []
                for sign in (1, -1):
                    ss = sign * spin
                    val = np.ones(len(bits))
                    score = np.zeros(len(bits))
                    for k in range(4):
                        if y % 2 and k == 0:
                            val *= ss[:, k] == 1
                        elif y % 2 and k == 2:
                            val *= np.exp(-beta * ss[:, k])
                            score -= ss[:, k]
                        else:
                            vv = (root[0] + ss[:, k] * root[1]) / 2
                            val *= vv
                            score += (dr[0] + ss[:, k] * dr[1]) / (2 * vv)
                    terms.append(val)
                    grads.append(val * score)
                t = sum(terms)
                phi += np.log(t)
                dphi += sum(grads) / t
            out.append(phi)
            deriv.append(dphi)
        return out, deriv

    def solve(
        self, beta, cap=5000, tol=3e-9, start=None, damping=0.07, anchor=None, beliefs_out=None
    ):
        phi, dphi = self.potentials(beta)
        msgs = (
            {c: [np.zeros(len(self.bits[c])) for e in ls] for c, ls in self.links.items()}
            if start is None
            else start
        )
        for it in range(cap + 1):
            beliefs = {p: phi[p].copy() for p in self.parents}
            for c, links in self.links.items():
                for (p, ix), m in zip(links, msgs[c]):
                    beliefs[p] += m[ix]
            probs = {p: np.exp(b - logsumexp(b)) for p, b in beliefs.items()}
            updated = {}
            residual = 0.0
            for c, links in self.links.items():
                marg = [
                    np.bincount(ix, weights=probs[p], minlength=len(self.bits[c]))
                    for p, ix in links
                ]
                cavities = [np.log(np.maximum(x, 1e-300)) - m for x, m in zip(marg, msgs[c])]
                count = self.count[c]
                potential = count * phi[c]
                if anchor is not None and count < 0:
                    potential = potential - count * np.log(anchor[c])
                    count = 0
                b = (potential + sum(cavities)) / (count + len(links))
                b -= logsumexp(b)
                probs[c] = np.exp(b)
                updated[c] = []
                for cav, m, x in zip(cavities, msgs[c], marg):
                    new = b - cav
                    new -= new.mean()
                    new = (new + new[::-1]) * 0.5  # zero-field, spin-inversion symmetric branch
                    updated[c].append(m + damping * (new - m))
                    residual = max(residual, np.abs(probs[c] - x).sum())
            if residual <= tol or it == cap:
                break
            msgs = updated
        if beliefs_out is not None:
            beliefs_out.update(probs)
        u = sum(nc * np.dot(probs[r], dphi[r]) for r, nc in enumerate(self.count)) / self.period
        logz = (
            sum(
                nc * np.dot(probs[r], phi[r] - np.log(np.maximum(probs[r], 1e-300)))
                for r, nc in enumerate(self.count)
            )
            / self.period
        )
        return (
            dict(
                logZ_density=logz,
                entropy=logz - beta * u,
                energy=-u,
                overlap=residual,
                iterations=it,
                converged=bool(residual <= tol),
                counts=self.count,
                max_indices=max(map(len, self.regions)),
                max_supported_states=max(map(len, self.bits)),
            ),
            msgs,
        )
