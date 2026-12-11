"""Lift the triangular tensor-index region orbits to a three-sublattice cover.

Sequential block updates visit one child orbit (all translations) at a time.
A final simultaneous readout measures marginal consistency at a single iterate.
"""

from lab import OUT, dump
from frustrated import Regions, translate
import numpy as np
import time


def normalize(x):
    w = np.exp(x - x.max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True)


class Cover:
    def __init__(self, level):
        self.r = r = Regions("triangular", level)
        self.links = {}
        for c in r.children:
            child = r.regions[c]
            x, y, k = child[0]
            offsets = []
            for p in r.parents:
                target = r.regions[p]
                for i, j, d in target:
                    if d == k and set(translate(child, i - x, j - y)) <= set(target):
                        offsets.append((p, (i - x - j + y) % 3))
            assert [p for p, _ in offsets] == [p for p, _ in r.links[c]]
            self.links[c] = [
                (p, shift, index) for (_, shift), (p, index) in zip(offsets, r.links[c])
            ]
        self.index_counts = [
            sum(
                cnt * sum(e[2] == k for e in region)
                for cnt, region in zip(r.count, r.regions)
            )
            for k in range(3)
        ]
        assert self.index_counts == [1] * 3

    def solve(self, beta, seed, strength, mode, warm, cap, damping):
        r = self.r
        energy, deriv = r.potentials(beta)
        rng = np.random.default_rng(seed)
        messages = {}
        for c, links in self.links.items():
            for i, (_, _, ix) in enumerate(links):
                shape = (3, len(r.bits[c]))
                pattern = np.array([1.0, -0.5, -0.5])[:, None] * (
                    1.0 - 2 * r.bits[c][:, 0]
                )
                noise = rng.normal(size=shape) + pattern
                z = warm[c][i][None, :] + strength * noise
                messages[c, i] = z - z.mean(axis=1, keepdims=True)
        order = r.children if mode == "forward" else list(reversed(r.children))

        def sweep(apply):
            logits = {p: np.tile(energy[p], (3, 1)) for p in r.parents}
            for c, links in self.links.items():
                for i, (p, shift, ix) in enumerate(links):
                    logits[p] += np.roll(messages[c, i], -shift, axis=0)[:, ix]
            probs = {p: normalize(logits[p]) for p in r.parents}
            res = 0.0
            for c in order:
                links = self.links[c]
                marg = [
                    np.roll(
                        np.asarray(
                            [
                                np.bincount(ix, weights=w, minlength=len(r.bits[c]))
                                for w in probs[p]
                            ]
                        ),
                        shift,
                        axis=0,
                    )
                    for p, shift, ix in links
                ]
                cavities = [
                    np.log(np.maximum(m, 1e-300)) - messages[c, i]
                    for i, m in enumerate(marg)
                ]
                count = r.count[c]
                b = (count * energy[c] + sum(cavities)) / (count + len(links))
                bc = normalize(b)
                res = max(res, max(np.abs(m - bc).sum(axis=1).max() for m in marg))
                probs[c] = bc
                if apply:
                    for i, (p, shift, ix) in enumerate(links):
                        update = b - cavities[i]
                        update -= update.mean(axis=1, keepdims=True)
                        delta = damping * (update - messages[c, i])
                        messages[c, i] += delta
                        logits[p] += np.roll(delta, -shift, axis=0)[:, ix]
                    for p in {p for p, _, _ in links}:
                        probs[p] = normalize(logits[p])
            return res, probs

        begin = time.process_time()
        for it in range(cap):
            err, _ = sweep(True)
            if err < 2e-8:
                break
        err, p = sweep(False)
        entropy = sum(
            n * np.mean(np.sum(-p[i] * np.log(np.maximum(p[i], 1e-300)), axis=1))
            for i, n in enumerate(r.count)
        )
        u = sum(n * np.mean(p[i] @ deriv[i]) for i, n in enumerate(r.count))
        return dict(
            sweeps=it + 1,
            overlap=err,
            converged=bool(err < 3e-8),
            entropy=entropy,
            pressure=entropy + beta * u,
            phase_distance=max(
                np.max(np.abs(q - np.roll(q, 1, axis=0)).sum(axis=1))
                for q in p.values()
            ),
            cpu_s=time.process_time() - begin,
        )


def main():
    rows = []
    for lev in (1, 2):
        cover = Cover(lev)
        beta = 3.0
        one, warm = cover.r.solve(beta, damping=0.14 if lev == 1 else 0.05, cap=10000)
        assert one["converged"]
        for strength, mode in [(0.0, "forward"), (0.15, "forward"), (0.6, "reverse")]:
            ans = cover.solve(
                beta,
                150143,
                strength,
                mode,
                warm,
                1600 if lev == 1 else 950,
                0.27 if lev == 1 else 0.13,
            )
            rows.append(
                dict(
                    level=lev,
                    beta=beta,
                    cell="(x-y) mod 3",
                    seed=150143,
                    strength=strength,
                    order=mode,
                    orbit_counts=cover.index_counts,
                    one_cell_entropy=one["entropy"],
                    **ans,
                )
            )
            if strength == 0:
                assert abs(ans["entropy"] - one["entropy"]) < 1e-7
    dump(OUT / "triangular-cells.json", rows)


if __name__ == "__main__":
    main()
