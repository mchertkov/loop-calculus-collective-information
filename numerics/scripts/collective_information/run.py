"""Replay the offline v0.13 public controls in fresh, separately metered processes."""

from pathlib import Path
import argparse, json, os, sys, time, platform, resource, subprocess, hashlib

JOBS = (
    "mechanisms",
    "imported",
    "local",
    "islands",
    "villain_dense",
    "cdl",
    "aklt",
    "independent",
    "physical_output",
    "general_interface",
)
HERE = Path(__file__).resolve().parent
THREAD_KEYS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def worker(job):
    import verify_import as checks
    import public_cases, aklt, independent

    def imported():
        return dict(
            verification=checks.imported(), compatible_entropy=checks.entropy_counts()
        )

    return dict(
        mechanisms=checks.mechanisms,
        imported=imported,
        local=public_cases.public_local,
        islands=public_cases.public_islands,
        villain_dense=public_cases.finite_comparison,
        cdl=public_cases.cdl,
        aklt=aklt.run,
        independent=independent.run,
        physical_output=checks.physical_output,
        general_interface=checks.general_interface,
    )[job]()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jobs", nargs="+", choices=JOBS, default=JOBS)
    parser.add_argument("--worker", choices=JOBS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    d = args.directory.resolve()
    if args.worker:
        value = worker(args.worker)
        with (d / (args.worker + ".json")).open("x") as f:
            json.dump(value, f, indent=2, allow_nan=False, default=lambda x: x.tolist())
            f.write("\n")
        return
    d.mkdir(parents=True, exist_ok=True)
    for job in args.jobs:
        if any((d / (job + s)).exists() for s in (".json", ".log", ".receipt.json")):
            raise FileExistsError(f"fresh output required for {job}")
        start = time.monotonic()
        with (d / (job + ".log")).open("x") as f:
            p = subprocess.Popen(
                [sys.executable, "-B", __file__, str(d), "--worker", job],
                env={**os.environ, **dict.fromkeys(THREAD_KEYS, "1")},
                stdout=f,
                stderr=subprocess.STDOUT,
            )
            _, status, usage = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
        record = dict(
            job=job,
            exit=p.returncode,
            wall_seconds=time.monotonic() - start,
            cpu_seconds=usage.ru_utime + usage.ru_stime,
            peak_rss_bytes=usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
            python=platform.python_version(),
            platform=platform.platform(),
            threads=1,
        )
        if not p.returncode:
            record["sha256"] = hashlib.sha256(
                (d / (job + ".json")).read_bytes()
            ).hexdigest()
        (d / (job + ".receipt.json")).write_text(json.dumps(record, indent=2) + "\n")
        if not (d / (job + ".log")).stat().st_size:
            (d / (job + ".log")).unlink()
        print(job, record, flush=True)
        if p.returncode:
            raise RuntimeError((d / (job + ".log")).read_text())


if __name__ == "__main__":
    main()
