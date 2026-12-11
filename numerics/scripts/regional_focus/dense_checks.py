"""Check dense Taylor gradients in separate physical coordinates and decompose variance."""

from base import np, generate, joint, assess
from dense import reference, cumulant, physical_jet
from variance import port_variance
from measure import run


def main(j):
    a = generate("III", 8, 130101, 0.18)
    H, V, h, g = a
    dec = j.call("conditional four-region variance", lambda: port_variance(a))
    j.rows[-1].update(dec)
    jets = j.call("all-pair physical jet", lambda: physical_jet(a))
    assert abs(jets["full_half_variance"] * 2 - dec["variance"]) < 1e-10
    assert abs(jets["linear"] - dec["mean"]) < 1e-10
    j.rows[-1].update(variance=2 * jets["full_half_variance"], mean=jets["linear"])
    for method, fn in [
        ("Taylor2", physical_jet),
        ("diagonal", lambda a: cumulant(a, 2)),
        ("promote+first", lambda a: cumulant(a, 1, 2)),
    ]:

        def check():
            actual = fn(a)
            out = []
            for ax, coord, k in [
                (0, (0, 3), "qH"),
                (0, (2, 3), "qH"),
                (1, (3, 0), "qV"),
                (2, (1, 4), "m"),
            ]:
                step = 2e-5
                fs = []
                for sign in (-1, 1):
                    inp = [x.copy() for x in a[:3]]
                    inp[ax][coord] += sign * step
                    val = fn((*inp, g))
                    if val.get("promoted") != actual.get("promoted"):
                        raise ValueError("membership switch in derivative control")
                    fs.append(val["F"])
                out.append(
                    dict(
                        coord=coord,
                        mark=k,
                        source=(fs[1] - fs[0]) / (2 * step),
                        reported=actual[k][coord],
                    )
                )
            return out

        rows = j.call(method + " physical source gradients", check)
        j.rows[-1]["derivatives"] = rows
        assert max(abs(r["source"] - r["reported"]) for r in rows) < 5e-8
    # Exactly two additional active links: promoting both must recover the physical model.
    from base import exact

    base, masks, g = reference(a)
    for d, pos in [(0, (0, 3)), (1, (3, 0))]:
        base[d][pos] = a[d][pos]
    model = (*base, h, g)
    y = j.call("directly promoted ports original-coordinate test", lambda: cumulant(model, 1, 2))
    z = j.call("direct original transfer two active seams", lambda: exact(model))
    gap = assess(y, z)
    j.rows[-1].update(gaps=gap, promoted=y["promoted"])
    assert gap["q"]["maximum"] < 1e-10


if __name__ == "__main__":
    run(main)
