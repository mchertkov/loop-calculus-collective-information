"""Fixed and implicit derivatives of a BP-dressed embedded rectangle functional."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "regional_focus"))
from base import np, joint, interval_coeff
from regions import BITS, Bank
from dense import physical_jet, reference
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve


class PortBP:
    """Cavity fields received at each physical midpoint, calibrated on the sparse reference."""

    def __init__(self, a):
        (H, V), _, g = reference(a)
        self.bank = b = Bank(H, V, a[2], g)
        self.links = []
        self.sites = {}
        self.inbox = {}
        for (i, j), tile in b.tiles.items():
            r, s = b.rows[i : i + 2]
            c, d = b.cols[j : j + 2]
            self.sites[i, j] = [
                (r, (c + d) // 2),
                (s - 1, (c + d) // 2),
                ((r + s) // 2, c),
                ((r + s) // 2, d - 1),
            ]
            self.inbox[i, j] = np.full(4, -1, dtype=int)
        for i, j in b.tiles:
            for k, (di, dj) in enumerate([(-1, 0), (1, 0), (0, -1), (0, 1)]):
                other = i + di, j + dj
                if other not in b.tiles:
                    continue
                site = self.sites[i, j][k]
                p = self.sites[other][k ^ 1]
                eid = (int(di != 0), min(site[0], p[0]), min(site[1], p[1]))
                n = len(self.links)
                self.links.append(((i, j), k, eid))
                self.inbox[other][k ^ 1] = n
        self.logmass = {s: np.log(tile.raw.reshape(16, -1).sum(1)) for s, tile in b.tiles.items()}
        self.t = np.array([np.tanh((H, V)[axis][r, c]) for _, _, (axis, r, c) in self.links])
        self.insets = np.array([self.inbox[s] for s, _, _ in self.links], dtype=int).reshape(-1, 4)
        self.ports = np.array([k for s, k, e in self.links], dtype=int)
        self.logs = np.array([self.logmass[s] for s, _, _ in self.links]).reshape(-1, 16)
        self.x = np.zeros(len(self.links))
        for self.steps in range(1, 4001):
            p, mu = self.cavities(self.x)
            update = np.arctanh(self.t * mu)
            self.residual = float(np.max(abs(update - self.x), initial=0))
            if self.residual < 1e-12:
                break
            self.x = 0.55 * self.x + 0.45 * update
        else:
            raise ValueError("port BP did not reach the registered residual")
        self.p = p
        self.mu = mu

    def cavities(self, x):
        incoming = np.r_[x, 0.0][self.insets]
        incoming[np.arange(len(x)), self.ports] = 0.0
        z = self.logs + incoming @ BITS.T
        w = np.exp(z - z.max(axis=1, keepdims=True))
        p = w / w.sum(axis=1, keepdims=True)
        return p, np.sum(p * BITS[:, self.ports].T, axis=1)

    def adjoint(self, source, marks):
        """Add lambda^T d_theta Phi to the physical gradient. x=Phi(x,theta)."""
        rows = []
        cols = []
        vals = []
        vectors = []
        for n, (s, k, e) in enumerate(self.links):
            v = (
                self.p[n]
                * (BITS[:, k] - self.mu[n])
                * self.t[n]
                / (1 - (self.t[n] * self.mu[n]) ** 2)
            )
            vectors.append(v)
            for l, j in enumerate(self.insets[n]):
                if j >= 0 and l != k:
                    rows.append(n)
                    cols.append(j)
                    vals.append(v @ BITS[:, l])
        A = coo_matrix((vals, (rows, cols)), shape=(len(source), len(source))).tocsr()
        M = eye(len(source), format="csr") - A.T
        lam = spsolve(M.tocsc(), source) if len(source) else source
        for n, ((i, j), _, (ax, u, w)) in enumerate(self.links):
            r, s = self.bank.rows[i : i + 2]
            c, d = self.bank.cols[j : j + 2]
            tile = self.bank.tiles[i, j]
            v = lam[n] * vectors[n]
            for name, local, ix in [
                ("m", tile.m, np.s_[r:s, c:d]),
                ("qH", tile.hbond, np.s_[r:s, c : d - 1]),
                ("qV", tile.vbond, np.s_[r : s - 1, c:d]),
            ]:
                marks[name][ix] += np.tensordot(v, local, axes=1)
            marks[("qH", "qV")[ax]][u, w] += (
                lam[n] * self.mu[n] * (1 - self.t[n] ** 2) / (1 - (self.t[n] * self.mu[n]) ** 2)
            )
        return float(np.max(abs(M @ lam - source), initial=0))


def embedded_rectangles(a, k, env):
    H, V, h, _ = a
    b = env.bank
    for i, j, cr in interval_coeff(range(b.nr + 1), k):
        for l, t, cc in interval_coeff(range(b.nc + 1), k):
            sign = cr * cc
            r, s = b.rows[i], b.rows[j]
            c, d = b.cols[l], b.cols[t]
            geom = dict(
                row_cuts=[u - r for u in b.rows[i : j + 1]],
                col_cuts=[u - c for u in b.cols[l : t + 1]],
            )
            fields = h[r:s, c:d].copy()
            boundary = []
            for coord, side in (
                [((i, y), 0) for y in range(l, t)]
                + [((j - 1, y), 1) for y in range(l, t)]
                + [((y, l), 2) for y in range(i, j)]
                + [((y, t - 1), 3) for y in range(i, j)]
            ):
                idx = env.inbox[coord][side]
                if idx >= 0:
                    u, w = env.sites[coord][side]
                    fields[u - r, w - c] += env.x[idx]
                    boundary.append((idx, u - r, w - c))
            local = H[r:s, c : d - 1], V[r : s - 1, c:d], fields, geom
            yield sign, r, s, c, d, local, boundary


def solve(a, k=2, jet=0, env=None, adapt=True):
    H, V, h, g = a
    if k < 2:
        raise ValueError("normalized boundary-field simplification requires order >=2")
    env = env if env is not None else PortBP(a)
    out = dict(F=0.0, m=np.zeros_like(h), qH=np.zeros_like(H), qV=np.zeros_like(V))
    sens = np.zeros(len(env.x))
    variance = 0.0
    boxes = 0
    for sign, r, s, c, d, local, boundary in embedded_rectangles(a, k, env):
        fields, geom = local[2:]
        z = physical_jet(local, jet) if jet else joint(local[0], local[1], fields, geom)
        boxes += 1
        variance += sign * 2 * z.get("full_half_variance", 0.0)
        out["F"] += sign * z["F"]
        out["m"][r:s, c:d] += sign * z["m"]
        out["qH"][r:s, c : d - 1] += sign * z["qH"]
        out["qV"][r : s - 1, c:d] += sign * z["qV"]
        for idx, u, w in boundary:
            sens[idx] += sign * z["m"][u, w]
    ar = env.adjoint(sens, out) if adapt else None
    out["diagnostics"] = dict(
        bp_steps=env.steps,
        bp_residual=env.residual,
        adjoint_residual=ar,
        boundary_gradient_norm=float(np.linalg.norm(sens)),
        rectangles=boxes,
        variance_coefficient=variance,
    )
    return out
