"""Score predictions in original rectangular-grid coordinates."""

import numpy as np


def grid(bundle):
    f, m, horizontal, vertical = [
        np.asarray(bundle[key], dtype=float) for key in ("F", "m", "qH", "qV")
    ]
    if m.ndim != 2 or not m.size:
        raise ValueError("magnetizations require a nonempty physical grid")
    rows, cols = m.shape
    if f.shape != () or horizontal.shape != (rows, cols - 1) or vertical.shape != (rows - 1, cols):
        raise ValueError("physical output shapes disagree")
    if not all(np.isfinite(x).all() for x in (f, m, horizontal, vertical)):
        raise ValueError("nonfinite physical output")
    return float(f), m, horizontal, vertical


def errors(difference):
    x = np.abs(difference)
    if x.size == 0:
        return dict(n=0, mean=None, median=None, p95=None, maximum=None)
    return dict(
        n=x.size,
        mean=float(x.mean()),
        median=float(np.median(x)),
        p95=float(np.quantile(x, 0.95)),
        maximum=float(x.max()),
    )


def assess(prediction, reference):
    f, m, horizontal, vertical = grid(prediction)
    f0, m0, horizontal0, vertical0 = grid(reference)
    if m.shape != m0.shape:
        raise ValueError("model grids disagree")
    q = np.r_[horizontal.ravel(), vertical.ravel()]
    q0 = np.r_[horizontal0.ravel(), vertical0.ravel()]
    left = np.r_[m[:, :-1].ravel(), m[:-1].ravel()]
    right = np.r_[m[:, 1:].ravel(), m[1:].ravel()]
    connected0 = np.r_[
        (horizontal0 - m0[:, :-1] * m0[:, 1:]).ravel(), (vertical0 - m0[:-1] * m0[1:]).ravel()
    ]
    cells = np.array([(1 + s * left + t * right + s * t * q) / 4 for s in (-1, 1) for t in (-1, 1)])
    return dict(
        F_abs=abs(f - f0),
        F_per_site=abs(f - f0) / m.size,
        m=errors(m - m0),
        qH=errors(horizontal - horizontal0),
        qV=errors(vertical - vertical0),
        q=errors(q - q0),
        connected_neighbor=errors(q - left * right - connected0),
        negative_pair_cells=int(np.count_nonzero(cells < -1e-10)),
        negative_singleton_cells=int(np.count_nonzero(np.abs(m) > 1 + 2e-10)),
        minimum_pair_probability=float(cells.min()) if cells.size else None,
    )


def assess_response(predicted_action, reference_action, direction):
    predicted, reference, probe = (
        np.asarray(x, dtype=float) for x in (predicted_action, reference_action, direction)
    )
    if (
        predicted.ndim != 2
        or not predicted.size
        or predicted.shape != reference.shape
        or probe.shape != reference.shape
    ):
        raise ValueError("response and field direction require the same nonempty physical grid")
    if not all(np.isfinite(x).all() for x in (predicted, reference, probe)):
        raise ValueError("nonfinite response or field direction")
    delta = predicted - reference
    norm = np.linalg.norm(reference)
    return dict(
        Cv=errors(delta),
        relative_l2=float(np.linalg.norm(delta) / norm) if norm else None,
        predicted_curvature=float(np.sum(probe * predicted)),
        reference_curvature=float(np.sum(probe * reference)),
    )
