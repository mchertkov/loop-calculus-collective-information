"""Check the new marked-column implementation against original physical-spin transfer."""

import time
from compare import write
from joint import MarkedGrid, execute, core, np
from boundary import original_cut
from marginals import physical_marginals


def main():
    start = time.process_time()
    rows = []
    for shape in ("regular", "irregular"):
        inp = core.fixture(3, 14173, shape, 1.1, 1.75)
        H, V, h, geo, col = inp
        original = original_cut(H, V, h, col)
        physical = physical_marginals(inp[:4])
        marked = MarkedGrid(*inp[:4])
        a, b = core.exact_halves(marked)
        half_error = max(abs(a - original.U).max(), abs(b - original.V).max())
        for name in ("shared-exact", "shared-MPS8"):
            val, tables, gap = execute(inp, name)
            error = {
                k: float(abs(physical[k] - tables[k]).max())
                for k in ("singleton", "horizontal", "vertical")
            }
            mi_error = abs(val - original.solve()["I"])
            assert max(*error.values(), mi_error, gap, half_error) < 1e-10
            rows.append(
                dict(
                    shape=shape,
                    seed=14173,
                    width=marked.w,
                    method=name,
                    maximum_cell_error=error,
                    MI_error=mi_error,
                    crossing_TV_gap=gap,
                    maximum_half_assignment_error=half_error,
                )
            )
    write(
        "joint-control",
        dict(
            rows=rows,
            cpu_s=time.process_time() - start,
            precision="float64",
            tolerance=1e-10,
            oracle="original physical column transfer, every singleton/NN probability and both open half vectors",
        ),
    )


if __name__ == "__main__":
    main()
