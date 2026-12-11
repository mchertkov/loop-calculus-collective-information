"""Compare a global directional seam reference with the same signed patch functional."""

from dressed import np, PortBP, embedded_rectangles, solve
from base import generate
from dense import cumulant, physical_jet
from interface import second
from variance import port_variance
import json
import sys
import time


def panel():
    out = []
    for L in (12, 32):
        a = generate("III", L, 140124, 0.03, "regular")

        def timed(fn, *args):
            start = time.process_time()
            x = fn(*args)
            return x, time.process_time() - start

        ref, rt = timed(cumulant, a)
        env, et = timed(PortBP, a)
        tangent, dt = timed(solve, a, 2, 2, env)
        start = time.process_time()
        within = collective = linear = 0.0
        boxes = 0
        audits = []
        for sign, r, s, c, d, local, _ in embedded_rectangles(a, 2, env):
            nr = len(local[3]["row_cuts"]) - 1
            nc = len(local[3]["col_cuts"]) - 1
            if nr == nc == 1:
                continue
            if nr == nc == 2:
                z = port_variance(local)
                w, v, m = z["within"], z["collective"], z["mean"]
            else:
                z = second(local)
                w, v, m = z["within_interfaces"], z["between_ports"], z["linear"]
            control = physical_jet(local, 2)
            audits.append(
                max(abs(m - control["linear"]), abs(w + v - 2 * control["full_half_variance"]))
            )
            within += sign * w
            collective += sign * v
            linear += sign * m
            boxes += 1
        variance = tangent["diagnostics"]["variance_coefficient"]
        assert max(audits) < 1e-10 and abs(within + collective - variance) < 1e-10
        out.append(
            dict(
                L=L,
                seed=140124,
                epsilon=0.03,
                boxes_with_interfaces=boxes,
                global_tilts=ref["regional_calls"],
                global_reference_cpu_s=rt,
                global_variance=2 * ref["full_half_variance"],
                global_linear=ref["linear"],
                bp_calibration_cpu_s=et,
                dressed_full_gradient_cpu_s=dt,
                decomposition_and_independent_checks_cpu_s=time.process_time() - start,
                signed_within=within,
                signed_collective=collective,
                signed_linear=linear,
                signed_variance=variance,
                max_patch_disagreement=max(audits),
            )
        )
    return out


if __name__ == "__main__":
    start = time.process_time()
    rows = panel()
    with open(sys.argv[1], "x") as f:
        json.dump(dict(rows=rows, cpu_s=time.process_time() - start), f, indent=2)
