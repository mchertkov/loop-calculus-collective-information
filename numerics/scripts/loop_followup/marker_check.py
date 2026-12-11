"""Disjoint implied suppression intervals after propagating the published marker uncertainty."""

from lab import OUT, ROOT, dump
from scipy.optimize import brentq
import json, numpy as np


def main():
    points = json.loads(
        (ROOT / "results/comparative_loops/figure-points.json").read_text()
    )["cdl"]
    results = []
    for p in points:
        A = np.exp(-8 * p["alpha"] * np.arange(1, 6)).sum()

        def err(w):
            return np.sqrt(
                2 - 2 * (1 + 2 * w * A) / ((1 + A) * np.sqrt(1 + 2 * w * w * A))
            )

        rng = [
            brentq(lambda w: err(w) - p["single"] - s * p["ordinate_uncertainty"], 0, 1)
            for s in (1, -1)
        ]
        results.append(dict(alpha=p["alpha"], allowed_weight=rng))
    assert results[0]["allowed_weight"][0] > results[1]["allowed_weight"][1]
    dump(OUT / "cdl-weight-intervals.json", results)


if __name__ == "__main__":
    main()
