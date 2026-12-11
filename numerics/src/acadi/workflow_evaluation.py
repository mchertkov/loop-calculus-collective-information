"""Trusted evaluation boundary. Only frozen data programs enter the held-out phase."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import math
import resource
import signal
import subprocess
import sys
import time

from .minibucket import mini_bucket_interval
from .model import modular_ising
from .solvers import bp, generic_variable_elimination, ModularExact
from .team import Query, TeamController
from .workflow import OPS, canonical
from .workflow_executor import execute, point
from .workflow_factors import TableCache


@dataclass(frozen=True)
class Case:
    id: str
    seed: int
    block_seed: int
    ports_per_interface: int = 1
    regime: str = "mixed"
    side: int = 2

    def model_spec(self):
        fields = asdict(self)
        del fields["id"]
        return fields


@contextmanager
def deadline(seconds):
    """POSIX main-thread timer; native kernels yield at Python signal checks."""
    def expired(signum, frame):
        raise TimeoutError("per-task wall budget exceeded")

    if signal.getitimer(signal.ITIMER_REAL) != (0, 0):
        raise RuntimeError("evaluation needs its own wall timer")
    previous = signal.signal(signal.SIGALRM, expired)
    try:
        started = time.monotonic()
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
        if time.monotonic() - started > seconds:
            raise TimeoutError("per-task wall budget exceeded")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


BASELINES = ("fixed_ve", "fixed_transfer", "fixed_bp", "fixed_mini_bucket",
             "single_controller", "process_team")


def run_baseline(name, model, engine, tolerance):
    if name in ("single_controller", "process_team"):
        run = engine.run(model, Query(eps_logz=tolerance), policy=name, include_scout=False)
        return {"output": point(run["logz_estimate"], run["method"]), "events": run["events"],
                "solver_s": run["runtime_solver"], "choice": run["method"]}
    if name == "fixed_mini_bucket":
        bound = mini_bucket_interval(model, i_bound=3)
        return {"output": dict(kind="interval", lower=bound["lower"], upper=bound["upper"],
                               basis="real_bound_float64"), "solver_s": bound["elapsed"]}
    if name == "fixed_transfer":
        result = engine.solve(model, compute_means=False)
    elif name == "fixed_bp":
        result = bp(model)
    else:
        result = generic_variable_elimination(model)
    return {"output": point(result.logz, result.status), "solver_s": result.elapsed,
            "details": result.details}


def children_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def evaluate_frozen(programs, cases, budget, *, tolerance=1e-9, seconds_per_run=5.0,
                    include_baselines=False):
    """Run all decisions before invoking the reference. No feedback channel to the proposer."""
    if not math.isfinite(tolerance) or tolerance < 0 or not math.isfinite(seconds_per_run) or seconds_per_run <= 0:
        raise ValueError("invalid evaluation limits")
    if not programs or set(programs) & set(BASELINES):
        raise ValueError("supply named candidates distinct from controls")
    if any(OPS[p.steps[-1].op].output not in ("logz", "interval") for p in programs.values()):
        raise ValueError("held-out query requires logZ or a logZ interval")
    if not cases or len({c.id for c in cases}) != len(cases):
        raise ValueError("supply distinct case ids")
    if any(c.side != 2 or 4 * c.side**2 > budget.max_spins for c in cases):
        raise ValueError("case outside Stage 1 verification or spin budget")

    frozen = {k: {"sha256": p.sha256, "program": p.document()} for k, p in programs.items()}
    caches = {name: TableCache() for name in programs}
    engines = {"fixed_transfer": ModularExact(), "single_controller": TeamController(),
               "process_team": TeamController()}
    packet = {"tolerance": tolerance, "cases": []}
    records = []
    for case in cases:
        start = time.perf_counter()
        model = modular_ising(**case.model_spec())
        generation = time.perf_counter() - start
        runs, predictions = {}, {}
        names = [*programs, *(BASELINES if include_baselines else ())]
        for name in names:
            tick, cpu, child = time.perf_counter(), time.process_time(), children_cpu()
            run = {}
            try:
                with deadline(seconds_per_run):
                    if name in programs:
                        staged = caches[name].fork()
                        run = execute(programs[name], model, budget, staged)
                    else:
                        run = run_baseline(name, model, engines.get(name), tolerance)
                        run["status"] = "ok"
                if name in programs and run["status"] == "ok":
                    caches[name] = staged
            except (ArithmeticError, ValueError, TimeoutError, subprocess.SubprocessError) as exc:
                run.pop("output", None)
                run.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                if name in engines:
                    engines[name] = type(engines[name])()
                    run["baseline_cache_reset"] = True
            run.update(measured_wall_s=time.perf_counter()-tick, measured_cpu_s=time.process_time()-cpu,
                       child_cpu_s=children_cpu()-child)
            runs[name] = run
            predictions[name] = {"workflow_sha256": frozen[name]["sha256"] if name in frozen else None,
                                 "output": run.get("output")}
        records.append({"id": case.id, "model": case.model_spec(), "generation_s": generation, "runs": runs})
        packet["cases"].append({"id": case.id, "model": case.model_spec(), "predictions": predictions})

    tick = time.perf_counter()
    proc = subprocess.run([sys.executable, "-m", "acadi.workflow_verifier"], input=canonical(packet),
                          text=True, capture_output=True, timeout=60)
    if proc.returncode:
        raise RuntimeError(f"oracle failed: {proc.stderr}")
    scores = json.loads(proc.stdout)
    return {"query": "logz", "absolute_tolerance": tolerance, "seconds_per_run": seconds_per_run,
            "workflow_budget": asdict(budget), "frozen": frozen, "cases": records,
            "verification": scores, "verification_subprocess_wall_s": time.perf_counter()-tick,
            "artifacts": {name: cache.export() for name, cache in caches.items()}}
