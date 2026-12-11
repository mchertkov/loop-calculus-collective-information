"""Assignment-level check of the conditional connected expansion on a signed 4x4 grid."""

import argparse, json, time
from pathlib import Path
from verify_import import square_oracle, joint_of, codes
from boundary import np, states
from windows import windows
from base import generate


def check():
    H, V, h, _ = generate("I", 4, 13003, 0.56, flux="all")
    edges = [(4 * r + c, 4 * r + c + 1) for r in range(4) for c in range(3)]
    edges.extend((4 * r + c, 4 * r + c + 4) for r in range(3) for c in range(4))
    s, p, F, _ = square_oracle(4, edges, np.r_[h.flat, H.flat, V.flat])
    a, b = codes(s[:, 1::4]), codes(s[:, 2::4])
    P = joint_of(p, a, b)
    boundary_spin = states(4)[0]
    W = np.exp((boundary_spin * H[:, 1]) @ boundary_spin.T)
    records = []
    for rank in (None, 1):
        cut = windows(H, V, h, {}, 2, 4, rank=rank)
        joint = cut.U[:, None] * W * cut.V[None, :]
        z = joint.sum()
        cell = abs(joint / z - P).max()
        gap = abs(cut.logZ0 + np.log(z) - F)
        assert max(cell, gap) < 1e-12
        records.append(
            dict(rank=rank, cells=P.size, maximum_cell_error=cell, logZ_error=gap)
        )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    dest = parser.parse_args().destination
    with dest.open("x") as out:
        rows = check()
        json.dump(dict(rows=rows, cpu_seconds=time.process_time()), out, indent=2)
        out.write("\n")
