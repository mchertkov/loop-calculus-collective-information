"""Publish small deployable physical fixtures and verify their solver outputs."""

import subprocess, sys, hashlib
from pathlib import Path
from base import np, generate, solve_sparse, exact, assess
from measure import run


def main(j):
    out = j.path.parent / "examples"
    out.mkdir(exist_ok=False)
    for L, geo, fam, method in [
        (32, "regular", "II", "geometry"),
        (32, "irregular", "II", "geometry"),
        (12, "regular", "III", "geometry"),
        (8, "regular", "III", "promote"),
    ]:
        a = generate(fam, L, 130113, 0.65 if fam == "II" else 0.03, geo)
        H, V, h, g = a
        name = f"{fam}-{geo}-{L}"
        grid = out / (name + ".npz")
        # Omit cuts on the irregular input to exercise discovery from coefficients.
        np.savez_compressed(
            grid,
            H=H,
            V=V,
            h=h,
            direction=np.random.default_rng(130115).choice([-1.0, 1.0], h.shape),
            **(g if geo == "regular" else {}),
        )
        z = j.call(
            "independent exemplar reference",
            lambda: solve_sparse(a, g["row_cuts"], g["col_cuts"])[0] if L > 16 else exact(a),
            case=name,
        )
        for m in [method, "analytic"] if name == "II-regular-32" else [method]:
            dst = out / (name + "-" + m + ".npz")
            cmd = [
                sys.executable,
                str(Path(__file__).with_name("deploy.py")),
                m,
                str(grid),
                str(dst),
            ]
            if m == "analytic":
                cmd += ["--task", "Cv", "--k", "8"]
            j.call(
                "CLI exemplar",
                lambda: subprocess.run(cmd, check=True, capture_output=True),
                case=name,
                solver=m,
            )
            with np.load(dst) as f:
                if m != "analytic":
                    j.rows[-1]["metrics"] = assess(f, z)
                else:
                    j.rows[-1]["decomposition_gap"] = float(
                        abs(f["within"] + f["collective"] - f["Cv"]).max()
                    )
            j.rows[-1].update(
                input_sha256=hashlib.sha256(grid.read_bytes()).hexdigest(),
                output_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
            )


if __name__ == "__main__":
    run(main)
