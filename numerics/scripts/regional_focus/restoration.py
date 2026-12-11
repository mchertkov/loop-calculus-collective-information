"""Compare solving promoted ports directly with the archived finite-source restoration."""

from base import np, generate, source, joint, exact, assess
from dense import reference
from measure import run


def main(j):
    source("public_t16_syntax")
    for L in (8, 12, 32):
        a = generate("III", L, 130113, 0.18)
        H, V, h, _ = a
        base, masks, g = reference(a)
        edges = [("H", 0, 3), ("V", 3, 0)]
        base[0][0, 3] = H[0, 3]
        base[1][3, 0] = V[3, 0]
        y = j.call("direct two-port extension", lambda: joint(*base, h, g), L=L)
        z = j.call(
            "t29 two-edge finite-source restoration",
            lambda: source("t29").solve(
                *base, h, "full", dict(**g, edges=edges, strict=True, max_states=524288)
            ),
            L=L,
        )
        gap = assess(y, z)
        j.rows[-1]["same_represented_model"] = gap
        assert gap["q"]["maximum"] < 1e-9
        if L <= 12:
            phys = j.call("exact original dense model", lambda: exact(a), L=L)
            j.rows[-1]["unrestored_seam_errors"] = assess(y, phys)


if __name__ == "__main__":
    run(main)
