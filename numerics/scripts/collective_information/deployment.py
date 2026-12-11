"""Cold JSON deployment and same-interior, changed-bridge repeated inference timing."""

from pathlib import Path
import argparse, json, os, subprocess, sys, time
from boundary import np
from base import generate


def run():
    results = []
    for kind in ("regular", "irregular"):
        H, V, h, g = generate("II", 64, 13001, 0.65, kind)
        for ts in ([1.0], [0.1, 0.5, 1.0, 1.5]):
            start = time.perf_counter()
            packet = json.dumps(
                dict(
                    H=H.tolist(),
                    V=V.tolist(),
                    h=h.tolist(),
                    geometry=g,
                    cut_column=g["col_cuts"][8],
                    method="regional",
                    task="MI",
                    strengths=ts,
                )
            )
            child = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("infer.py"))],
                input=packet,
                text=True,
                capture_output=True,
                check=True,
            )
            result = json.loads(child.stdout)
            total = time.perf_counter() - start
            results.append(
                dict(
                    kind=kind,
                    strengths=ts,
                    wall_seconds=total,
                    per_query=total / len(ts),
                    kernel_seconds=[r["kernel_seconds"] for r in result["rows"]],
                    build_seconds=result["build_seconds"],
                    I=[r["I"] for r in result["rows"]],
                    request_bytes=len(packet),
                    response_bytes=len(child.stdout),
                )
            )
    return results


if __name__ == "__main__":
    import resource

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    with args.destination.open("x") as out:
        start = time.perf_counter()
        results = run()
        cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
        json.dump(
            dict(
                rows=results,
                wall=time.perf_counter() - start,
                cpu_seconds=time.process_time() + cpu.ru_stime + cpu.ru_utime,
            ),
            out,
            indent=2,
        )
        out.write("\n")
