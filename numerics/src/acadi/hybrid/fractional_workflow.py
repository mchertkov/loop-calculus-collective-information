"""Fractional belief, reference and correction operations in the positive DAG."""
import numpy as np
from ..workflow import digest
from . import fractional
from .conditional import certify
from .factors import envelope, partial, tighten
from .gates import within

SIGNATURES = [
    ("sector_forest","model","logz"),
    ("fractional_bp","graph","fractional_beliefs"),("choose_fractional","graph","fractional_beliefs"),
    ("fractional_free_energy","fractional_beliefs","logz"),
    ("fractional_reference","fractional_beliefs","reference"),
    ("fractional_reparameterize","fractional_beliefs","graph"),
    ("conditional_certificate","graph reference","logz"),
]
KEYS = {"sector_forest":{"ve_cap","max_evaluations","tolerance"},"fractional_bp":{"lambda","sweeps","tolerance","damping"},
        "choose_fractional":{"grid","sweeps","tolerance","damping"},
        "conditional_certificate":{"max_leaves","tolerance","lp"}}


def valid(op,p,num,integer):
    if op=="sector_forest":
        return (integer(p["ve_cap"],0,65536) and integer(p["max_evaluations"],1,255)
                and num(p["tolerance"]) and 0<=p["tolerance"]<=1)
    if op=="conditional_certificate":
        return integer(p["max_leaves"],1,256) and type(p["lp"]) is bool and num(p["tolerance"]) and 0<=p["tolerance"]<=1
    if op not in ("fractional_bp","choose_fractional"):
        return True
    vals = p["grid"] if op=="choose_fractional" else [p["lambda"]]
    return (type(vals) is list and 1<=len(vals)<=17 and all(num(x) and 0<=x<=1 for x in vals)
            and integer(p["sweeps"],0,500) and num(p["tolerance"]) and 0<=p["tolerance"]<=1
            and num(p["damping"]) and 0<=p["damping"]<1)


def execute(op,args,p,meter,model,order,state,pending,step_id):
    a = args[0]
    if op=="sector_forest":
        from .cut_forest import bound
        return bound(model,meter,**p)
    if op=="conditional_certificate":
        if order is None or args[1][0] is not a:
            raise ValueError("certificate needs original elimination lineage and matching proposal")
        q = args[1][1]
        moves = []
        if p["lp"]:
            _,d = tighten(q.residual(a),meter)
            moves = d["moves"]
        proof = certify(model,order,q,moves,p["max_leaves"],p["tolerance"],meter)
        bounds = proof["interval"]
        midpoint = sum(bounds)/2
        return {"logz":midpoint,"basis":"outward_conditional_jensen_hoeffding",
                "certified_interval":bounds,"meets_tolerance":within(midpoint,bounds,p["tolerance"])},proof
    if op=="fractional_free_energy":
        return {"logz":a.leading,"basis":"fractional_variational_float64"},a.metrics
    if op=="fractional_reference":
        return (a.graph,a.proposal),{"normalizer":a.leading,"dyadic":True}
    if op=="fractional_reparameterize":
        # Reconstruct target from published beliefs; stationarity is required.
        if (not a.metrics["converged"] or a.metrics["stationarity"]>1e-8 or
                abs(a.metrics["reconstruction_offset_float"])>1e-8):
            raise ValueError("stationarity/reconstruction inadequate for belief identity")
        from ..factors import Factor
        from .factors import Graph
        return Graph([Factor((),a.leading)]+[Factor((v,),ln) for v,ln in zip(a.graph.nodes,a.log_nodes)]
                     +a.log_ratio.factors),a.metrics
    candidates=[]
    key=digest(["fractional-messages-v1",step_id,[f.vars for f in a.factors]])
    init=state.messages.get(key) if state.warm_messages else None
    for lam in p.get("grid",[p.get("lambda")]):
        f=fractional.solve(a,lam,p["sweeps"],p["tolerance"],meter,init,p["damping"])
        lo,hi=envelope(f.proposal.residual(a))
        candidates.append((hi-lo,f))
    width,best=min(candidates,key=lambda x:x[0])
    if state.warm_messages:
        pending[key]=best.messages.copy()
    return best,{**best.metrics,"warm":init is not None,"grid_ranges":[[f.lam,w] for w,f in candidates]}
