"""Typed executor adapters for signed binary tensor networks."""
from math import log

from . import sectors, tensor

SIGNATURES = [
    ("start_series","signed_residual","sector_remainder"),("absorb_sectors","sector_remainder","sector_remainder"),
    ("finish_series","sector_remainder","logz"),
    ("graph_network","graph","tensor_network"),("bp_gauge","tensor_network","tensor_network"),
    ("loop_sectors","signed_residual","logz"),("log_clusters","signed_residual","logz"),
    ("sparse_correction","signed_residual","logz"),
    ("normal_graph", "model", "tensor_network"),
    ("rotate", "tensor_network", "tensor_network"),
    ("optimize_rotations", "tensor_network", "tensor_network"),
    ("contract_wires", "tensor_network", "tensor_network"),
    ("vacuum", "tensor_network", "signed_residual"),
    ("signed_correction", "signed_residual", "logz"),
]
PARAMETERS = {"absorb_sectors":{"degree"},"loop_sectors":{"degree"},"log_clusters":{"degree"},"bp_gauge":{"sweeps","tolerance"},"rotate":{"wire","angle"}, "optimize_rotations":{"wires","steps"},
              "contract_wires":{"wires"}}


def execute(op, obj, params, meter):
    if op=="start_series":
        return sectors.SeriesRemainder(obj),{"vacuum":obj.vacuum}
    if op in ("absorb_sectors","finish_series"):
        k=params["degree"] if op=="absorb_sectors" else len(obj.residual.factors.wires)
        out,d=obj.extend(k,meter)
        if op=="finish_series":
            return {"logz":log(out.residual.vacuum*out.prefix),"basis":"signed_identity_float64"},d
        return out,d
    if op=="graph_network":
        return sectors.from_graph(obj,meter),{}
    if op=="bp_gauge":
        cost=sum((len(t.wires)+1)**2*t.values.size for t in obj.tensors)
        meter.charge(cost*params["sweeps"],max(t.values.size for t in obj.tensors))
        matrices,d=tensor.bp_gauges(obj,max_sweeps=params["sweeps"],tol=params["tolerance"])
        return tensor.apply_gauges(obj,matrices),d
    if op in ("loop_sectors","log_clusters","sparse_correction"):
        if op=="sparse_correction":
            z,d=sectors.sparse(obj,meter)
        else:
            z,d=sectors.sectors(obj,params["degree"],meter,op=="log_clusters")
        complete=op=="sparse_correction" or d.get("complete",False)
        return {"logz":z,"basis":"signed_identity_float64" if complete else "truncated_empirical"},d
    if op == "normal_graph":
        degrees = [0] * obj.n
        for i, j, _ in obj.edges:
            degrees[i] += 1
            degrees[j] += 1
        sizes = [1 << d for d in degrees] + [4] * len(obj.edges)
        meter.charge(sum(sizes), max(sizes))
        return tensor.normal_graph(obj, max_tensor_entries=meter.budget.max_entries), {}
    if op in ("contract_wires", "signed_correction"):
        caps = dict(max_entries=meter.budget.max_entries,max_work=meter.budget.max_work-meter.work)
        if op == "contract_wires":
            result, cost = tensor.partial_contract(obj,params["wires"],**caps)
        else:
            z, cost = tensor.exact_correction(obj,**caps)
            if z <= 0:
                raise ArithmeticError("nonpositive signed contraction of a positive target")
            result = {"logz":log(z),"basis":"signed_identity_float64"}
        meter.charge(cost["entry_operations"], cost["peak_joint_entries"])
        return result, cost
    cells = sum(t.values.size for t in obj.tensors)
    peak = max(t.values.size for t in obj.tensors)
    if op == "rotate":
        meter.charge(2*cells, peak)
        return tensor.apply_gauges(obj, {params["wire"]:tensor.rotation(params["angle"])}), {}
    if op == "optimize_rotations":
        wires = params["wires"]
        touched = sum(t.values.size * len(set(t.wires).intersection(wires)) for t in obj.tensors)
        meter.charge(2*cells+4*len(params["steps"])*touched, peak)
        return tensor.optimize_rotations(obj,wires,steps=params["steps"])
    meter.charge(3*cells, peak)
    residual = tensor.vacuum_residual(obj)
    return residual, {"vacuum":residual.vacuum,"local_objective":residual.local_objective}
