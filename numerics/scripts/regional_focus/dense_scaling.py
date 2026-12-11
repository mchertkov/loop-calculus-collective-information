"""Public width extension of the dense panel. Only width 16 has exact truth."""

from base import assess, baseline, exact, generate
from dense import cumulant, physical_jet
from interface import second
from measure import run


def main(j):
    for L in (16, 32):
        a = generate("III", L, 130112, 0.03)
        meta = dict(L=L, seed=130112, eps=0.03)
        comparison = j.call(
            "original transfer" if L == 16 else "physical MPS16 comparison only",
            lambda: exact(a) if L == 16 else baseline(a, "mps", rank=16),
            **meta,
        )
        for name, fn in [
            ("joint first order", lambda: cumulant(a)),
            ("grouped second scalar", lambda: second(a)),
            ("physical MPS8", lambda: baseline(a, "mps", rank=8)),
            ("physical Taylor 2", lambda: physical_jet(a, 2)),
        ]:
            try:
                value = j.call(name, fn, **meta)
            except (ValueError, ArithmeticError):
                continue
            row = j.rows[-1]
            row["comparison"] = "exact original" if L == 16 else "approximate physical MPS16"
            if "m" in value:
                row["discrepancy"] = assess(value, comparison)
            else:
                row["F_per_site_gap"] = abs(value["F_collective"] - comparison["F"]) / L**2
            if "regional_calls" in value:
                row["regional_calls"] = value["regional_calls"]


if __name__ == "__main__":
    run(main)
