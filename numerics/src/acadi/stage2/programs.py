"""Stage 1 DAGs and additional trusted numerical entry points for the two levels."""
from dataclasses import dataclass, replace
import json
import math
import time

from ..planar import planar_logz_kw
from ..solvers import ModularExact
from ..workflow import Budget, OPS, PARAMS, Workflow, canonical, digest
from ..workflow_evaluation import deadline
from ..workflow_executor import execute, point, validate_model
from ..workflow_factors import Meter, TableCache
from .enclosure import certified_mini_bucket
from ..hybrid import workflow as hybrid
from .. import trajectory_program


FIXED = {
    "block_transfer": "2x2 modular grid blocks; exact real-arithmetic logZ, cold solver",
    "interface_bound": "modular structural interval; float64 endpoints",
    "planar_kw": "embedded planar graph with zero fields; exact real-arithmetic logZ",
    "certified_mini_bucket": "outward binary64 interval for exact input coefficients, width 2..8",
}


@dataclass(frozen=True, init=False)
class Proposal:
    encoded: str

    def __init__(self, document):
        if not isinstance(document, dict):
            raise ValueError("expected workflow document")
        if type(document.get("version")) is int and document["version"] == 2:
            if (set(document) != {"version", "method", "params"} or
                    not isinstance(document["method"], str) or document["method"] not in FIXED):
                raise ValueError("unknown fixed numerical method")
            params = document["params"]
            if document["method"] == "certified_mini_bucket":
                if (not isinstance(params, dict) or set(params) != {"width"}
                        or type(params["width"]) is not int or not 2 <= params["width"] <= 8):
                    raise ValueError("expected integer width from 2 through 8")
            elif params != {}:
                raise ValueError("unexpected method parameters")
        elif document.get("version") == 4:
            trajectory_program.validate(document)
        elif document.get("version") == 3:
            hybrid.validate(document)
        else:
            Workflow(document)  # Sampling is eligible for a public diagnostic only.
        object.__setattr__(self, "encoded", canonical(document))

    @classmethod
    def freeze(cls, document):
        return cls(document)

    @property
    def document(self):
        return json.loads(self.encoded)

    @property
    def sha256(self):
        return digest(self.document)


def tool_library(include_hybrids=False):
    library = {"v1": {name: {"inputs": s.inputs, "output": s.output, "params": PARAMS.get(name, {})}
                   for name, s in OPS.items()}, "v2_fixed": FIXED}
    if include_hybrids:
        library["v4"] = {name: sorted(params) for name,params in trajectory_program.PARAMS.items()}
        library["v3"] = {name: {"inputs": sig.inputs, "output": sig.output,
                                 "params": sorted(hybrid.KEYS.get(name, set()))}
                         for name, sig in hybrid.OPS.items()}
    return library


def run_candidate(program, model, cache, budget=Budget(), seconds=5.0, *, strategy_state=None):
    started, cpu = time.perf_counter(), time.process_time()
    document = program.document
    staged = cache.fork()
    result = {}
    try:
        with deadline(seconds):
            if document["version"] == 1:
                result = execute(Workflow(document), model, budget, staged)
            elif document["version"] == 4:
                result = trajectory_program.execute(document, model, budget)
                if result["status"]=="ok" and not document["query"]:
                    out=result["output"]
                    if out.get("lower") is not None:
                        out["kind"]="interval"
                    else:
                        out["value"]=out["estimate"]
                for event in result.get("events",[]):
                    event["op"]=event["step"]["op"]
            elif document["version"] == 3:
                result, staged = hybrid.run(document, model, staged, budget, strategy_state)
            else:
                meter = Meter(budget)
                validate_model(model, meter)
                method = document["method"]
                if method == "certified_mini_bucket":
                    output = certified_mini_bucket(model, document["params"]["width"], budget)
                    units = output["work_units"]
                elif method == "planar_kw":
                    if any(h != 0 for h in model.fields):
                        raise ValueError("planar identity requires exactly zero input fields")
                    k = max(1, 2 * len(model.edges))
                    meter.charge(k**3, k*k)
                    output = point(planar_logz_kw(model).logz, "kac_ward_float64")
                    units = meter.work
                else:
                    if model.side is None or model.block_id is None or model.interface is None:
                        raise ValueError("modular grid metadata required")
                    # Only trusted generated grid instances reach these fixed adapters.
                    side = model.side
                    ports = {v for i, j, _ in model.interface for v in (i, j)}
                    width = max(sum(int(model.block_id[v]) == b for v in ports) for b in range(4))
                    peak = 1 << (2*side)
                    if method == "block_transfer":
                        # Cover the grid kernels and the worst-case port factor elimination.
                        meter.charge(4*(1 << width)*side*peak + len(ports)*(1 << len(ports)),
                                     max(peak, 1 << len(ports)))
                        output = point(ModularExact().solve(model, compute_means=False).logz,
                                       "block_transfer_float64")
                    else:
                        meter.charge(4*side*peak, peak)
                        lo, hi = ModularExact().structural_logz_bound(model)
                        output = dict(kind="interval", lower=float(lo), upper=float(hi),
                                      basis="interface_bound_float64")
                    units = meter.work
                result = {"status": "ok", "output": output, "work_units": units,
                          "events": [{"op": method, "params": document["params"], "work_units": units}]}
    except (ArithmeticError, ValueError, TimeoutError) as exc:
        result.pop("output", None)
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    result.update(workflow_sha256=program.sha256, wall_s=time.perf_counter()-started,
                  cpu_s=time.process_time()-cpu)
    return result, staged if result["status"] == "ok" else cache


def clamp(model, site, spin):
    """Remove the fixed spin's terms and retain it as an independent dummy vertex."""
    fields = model.fields.copy()
    fields[site] = 0
    for i, j, w in model.edges:
        if site in (i, j):
            fields[j if i == site else i] += spin*w
    def decouple(edges):
        return [(i, j, 0. if site in (i, j) else w) for i, j, w in edges]
    return replace(model, fields=fields, edges=decouple(model.edges),
                   interface=None if model.interface is None else decouple(model.interface))


def run_request(program, model, sites, cache, budget, seconds=5.0):
    """One logZ or a vector of singleton P(+1); one shared work and time budget."""
    doc = program.document
    if doc["version"] == 4:
        if list(sites or ()) != doc["query"]:
            return {"status":"failed","error":"request differs from protected v4 query"}, cache
        result,staged=run_candidate(program,model,cache,budget,seconds)
        if sites and result["status"]=="ok":
            from fractions import Fraction
            from ..saw_counting import _float_interval
            from itertools import product
            out=result["output"]
            lower,upper=out.get("lower"),out.get("upper")
            vals=out.get("estimate")
            masks=list(product((0,1),repeat=len(sites)))
            bounds=[]; estimates=[]
            for axis in range(len(sites)):
                yes=[i for i,row in enumerate(masks) if row[axis]]
                if lower is not None:
                    l=sum(Fraction(lower[i]) for i in yes)
                    h=sum(Fraction(upper[i]) for i in yes)
                    bounds.append(_float_interval(max(0,l),min(1,h)))
                estimates.append(sum(vals[i] for i in yes) if vals is not None else sum(bounds[-1])/2)
            result["output"]=dict(kind="singleton_p_plus",sites=list(sites),values=estimates,
                                intervals=bounds,basis=out["basis"],joint=out)
        return result,staged
    if doc["version"] == 3:
        target = next(step for step in doc["steps"] if step["id"] == doc["output"])
        if target["op"] in ("paired_marginal","jh_marginal","marginal_from_sectors"):
            # A local boundary certificate cannot answer an unconditional singleton request.
            result, staged = run_candidate(program,model,cache,budget,seconds)
            if result["status"]=="ok":
                out=result["output"]
                if out.get("pins") or list(sites or ())!=out["sites"]:
                    return {**{k:v for k,v in result.items() if k!="output"},"status":"failed",
                            "error":"requested quantity differs from conditioned singleton"}, cache
            return result, staged
        if target["op"] in ("saw_marginal", "conditional_marginal"):
            params = target["params"]
            if list(() if sites is None else sites) != [params["root"]] or params["pins"]:
                return {"status":"failed","error":"requested quantity differs from frozen singleton"}, cache
            return run_candidate(program, model, cache, budget, seconds)
    if not sites:
        return run_candidate(program, model, cache, budget, seconds)
    if len(set(sites)) != len(sites) or any(type(i) is not int or not 0 <= i < model.n for i in sites):
        raise ValueError("invalid marginal sites")
    tick = time.perf_counter()
    staged, remaining, calls, probabilities = cache.fork(), budget.max_work, [], []
    for i in sites:
        z = []
        for spin in (-1, 1):
            left = seconds - (time.perf_counter()-tick)
            if left <= 0 or remaining < 1:
                return {"status": "failed", "error": "request budget exhausted", "calls": calls}, cache
            r, staged = run_candidate(program, clamp(model, i, spin), staged,
                                      replace(budget, max_work=remaining), left)
            calls.append(r)
            if r["status"] != "ok" or r["output"]["kind"] != "logz":
                return {"status": "failed", "error": "clamped request requires point logZ", "calls": calls}, cache
            remaining -= r["work_units"]
            z.append(r["output"]["value"] + spin*float(model.fields[i]))
        d = z[1] - z[0]
        e = math.exp(-abs(d))
        probabilities.append(1/(1+e) if d >= 0 else e/(1+e))
    return {"status": "ok", "output": {"kind": "singleton_p_plus", "sites": sites, "values": probabilities,
            "basis": "clamped_logz_float64"}, "work_units": budget.max_work-remaining,
            "wall_s": time.perf_counter()-tick, "calls": calls}, staged
