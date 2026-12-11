"""Re-solve the lifted branches independently at neighboring temperatures."""

from lab import OUT, dump
from triangular_cells import Cover


def main():
    rows = []
    for level in (1, 2):
        cover = Cover(level)
        for beta in (2.999, 3.0, 3.001):
            one, w = cover.r.solve(
                beta, damping=0.14 if level == 1 else 0.05, cap=10000
            )
            assert one["converged"]
            for strength, order in ((0.6, "reverse"), (0.15, "forward")):
                if beta != 3 and order == "forward":
                    continue
                r = cover.solve(
                    beta, 150143, strength, order, w, 4200, 0.27 if level == 1 else 0.13
                )
                rows.append(
                    dict(
                        level=level,
                        beta=beta,
                        start_strength=strength,
                        order=order,
                        **r,
                    )
                )
    checks = []
    for level in (1, 2):
        a, b, c = [r for r in rows if r["level"] == level and r["order"] == "reverse"]
        deriv = (c["pressure"] - a["pressure"]) / 0.002
        checks.append(
            dict(
                level=level,
                center_entropy=b["entropy"],
                entropy_from_pressure=b["pressure"] - 3 * deriv,
                all_converged=all(r["converged"] for r in (a, b, c)),
            )
        )
    dump(OUT / "triangular-polished.json", dict(rows=rows, checks=checks))


if __name__ == "__main__":
    main()
