from base import np, generate, exact, assess, joint
from dense import cumulant, physical_jet, reference
from variance import port_variance
from interface import second
from measure import run


def main(j):
    for L in (8, 12, 32):
        for eps in (0.03, 0.18):
            for seed in (130111, 130112) if L <= 12 else (130111,):
                a = generate("III", L, seed, eps)
                meta = dict(L=L, seed=seed, eps=eps)
                y = j.call("grouped interfaces and collective closure", lambda: second(a), **meta)
                j.rows[-1]["coefficients"] = y
                if L <= 12:
                    exact2 = j.call(
                        "full Taylor variance reference", lambda: physical_jet(a, 2), **meta
                    )
                    j.rows[-1].update(
                        variance=2 * exact2["full_half_variance"], linear=exact2["linear"]
                    )
                    assert abs(exact2["linear"] - y["linear"]) < 1e-9
                    target = j.call("dense physical exact reference", lambda: exact(a), **meta)
                    j.rows[-1]["F"] = target["F"]
                    val = j.call(
                        "reserve a tilt before promotion",
                        lambda: cumulant(a, 1, 2, reserve_tilt=True),
                        **meta,
                    )
                    j.rows[-1].update(
                        metrics=assess(val, target),
                        promoted=val["promoted"],
                        selection_s=val["selection_s"],
                    )
                if L == 8:
                    # Single physical interface group: both variance terms separately agree.
                    H, V, h, g = a
                    base, masks, _ = reference(a)
                    base[0][:4, 3] = H[:4, 3]
                    single = (*base, h, g)
                    one = j.call("isolated interface moments", lambda: second(single), **meta)
                    dec = j.call(
                        "independent complete port assignment sum",
                        lambda: port_variance(single),
                        **meta,
                    )
                    gap = max(
                        abs(one["within_interfaces"] - dec["within"]),
                        abs(one["between_ports"] - dec["collective"]),
                        abs(one["cross_interface_proxy"]),
                    )
                    j.rows[-1].update(max_decomposition_gap=gap)
                    assert gap < 1e-10


if __name__ == "__main__":
    run(main)
