"""Version 3 of the data-only ACADI typed DAG, for positive residual workflows."""
from dataclasses import dataclass, field
from time import perf_counter
import numpy as np

from ..factors import Factor
from ..workflow import Signature, digest
from ..workflow_executor import validate_model
from ..workflow_factors import Meter
from .. import local_workflow, representation_workflow
from . import fractional_workflow, region_workflow, tensor_workflow, saw_workflow
from .factors import Graph, partial, tighten, transfer
from .inference import ais, importance, messages, prediction_features, reference

OPS = {name: Signature(tuple(inputs.split()),output) for name,inputs,output in [*representation_workflow.SIGNATURES,local_workflow.SIGNATURE,saw_workflow.SIGNATURE,*tensor_workflow.SIGNATURES, *fractional_workflow.SIGNATURES,*region_workflow.SIGNATURES,
    ("factors","model","graph"),("eliminate","graph","graph"),("gauge","graph","graph"),
    ("balance","graph","graph"),("bp","graph","messages"),("bethe","messages","logz"),
    ("reference","graph","reference"),("guided_reference","graph messages","reference"),
    ("predicted_reference","graph","reference"),("residual","graph reference","ratio"),
    ("tighten","ratio","ratio"),("importance","ratio","logz"),("ais","ratio","logz"),
    ("checked_is","graph reference","logz"),("forest_gate","graph reference","logz"),
    ("exact","graph","logz")]}
TENSOR_OPS = frozenset(name for name,_,_ in tensor_workflow.SIGNATURES)
FRACTIONAL_OPS = {name for name,_,_ in fractional_workflow.SIGNATURES}
REGION_OPS = {name for name,_,_ in region_workflow.SIGNATURES}
REPRESENTATION_OPS = {name for name,_,_ in representation_workflow.SIGNATURES}
KEYS = {**representation_workflow.KEYS, "conditional_marginal":local_workflow.PARAMS,"saw_marginal":saw_workflow.PARAMS, **region_workflow.KEYS, **fractional_workflow.KEYS, **tensor_workflow.PARAMETERS, "checked_is":{"tolerance","draws","seed"}, "forest_gate":{"tolerance"}, "eliminate":{"subset"}, "gauge":{"from","to","spin","shift"}, "bp":{"sweeps","tolerance"},
        "reference":{"family"},"predicted_reference":{"coefficients","refine"},
        "importance":{"draws","seed"},"ais":{"draws","seed","levels"}}


def integer(x,lo,hi):
    return type(x) is int and lo<=x<=hi


def number(x):
    return type(x) in (int,float) and np.isfinite(x) and abs(x)<=1e6


def validate(doc):
    if type(doc) is not dict or set(doc)!={"version","steps","output"} or type(doc["version"])!=int or doc["version"]!=3:
        raise ValueError("expected v3 workflow")
    if type(doc["steps"]) is not list or not 1<=len(doc["steps"])<=32:
        raise ValueError("invalid DAG length")
    types={"model":"model"}
    for s in doc["steps"]:
        if type(s) is not dict or set(s)!={"id","op","inputs","params"}:
            raise ValueError("invalid step")
        key,op,args,p=(s[k] for k in ("id","op","inputs","params"))
        if type(key)!=str or len(key)>32 or not key.isidentifier() or key in types or type(op)!=str or op not in OPS:
            raise ValueError("invalid operation or node id")
        if type(args)!=list or any(type(a)!=str for a in args) or tuple(types.get(a) for a in args)!=OPS[op].inputs:
            raise ValueError("input type or topological order")
        if type(p)!=dict or set(p)!=KEYS.get(op,set()):
            raise ValueError("incorrect parameter schema")
        if op in REPRESENTATION_OPS:
            valid=representation_workflow.valid(op,p,integer)
        elif op=="conditional_marginal":
            valid=local_workflow.valid(p,number,integer)
        elif op=="saw_marginal":
            valid=saw_workflow.valid(p,number,integer)
        elif op in REGION_OPS:
            valid=region_workflow.valid(op,p,number,integer)
        elif op in FRACTIONAL_OPS:
            valid=fractional_workflow.valid(op,p,number,integer)
        elif op=="eliminate":
            subset=p["subset"]
            valid=(type(subset)==str and subset in ("interiors","checkerboard","all","none")) or (
                type(subset)==list and len(subset)<=512 and all(integer(v,0,511) for v in subset)
                and len(subset)==len(set(subset)))
        elif op=="bp":
            valid=integer(p["sweeps"],0,200) and number(p["tolerance"]) and 0<=p["tolerance"]<=1
        elif op in ("loop_sectors","log_clusters","absorb_sectors"):
            valid=integer(p["degree"],0,64)
        elif op=="bp_gauge":
            valid=integer(p["sweeps"],1,500) and number(p["tolerance"]) and 0<p["tolerance"]<1
        elif op=="rotate":
            valid=integer(p["wire"],0,8191) and number(p["angle"])
        elif op in ("optimize_rotations","contract_wires"):
            wires=p["wires"]
            valid=(type(wires)==list and len(wires)<=512 and all(integer(w,0,8191) for w in wires)
                   and len(wires)==len(set(wires)))
            if op=="optimize_rotations":
                valid=valid and type(p["steps"])==list and 1<=len(p["steps"])<=16 and all(
                    number(x) and x>0 for x in p["steps"])
        elif op=="gauge":
            valid=all(integer(p[k],0,10000) for k in ("from","to","spin")) and number(p["shift"])
        elif op=="reference":
            valid=type(p["family"])==str and p["family"] in ("uniform","product","forest","block_forest")
        elif op=="predicted_reference":
            valid=(type(p["coefficients"])==list and len(p["coefficients"])==2
                   and all(number(x) for x in p["coefficients"]) and integer(p["refine"],0,10))
        elif op in ("checked_is","forest_gate"):
            valid=number(p["tolerance"]) and 0 < p["tolerance"] <= 1
            if op=="checked_is":
                valid=valid and integer(p["draws"],2,4096) and integer(p["seed"],0,2**32-1)
        elif op in ("importance","ais"):
            valid=integer(p["draws"],2,65536) and integer(p["seed"],0,2**32-1)
            if op=="ais":
                valid=valid and integer(p["levels"],1,128)
        else:
            valid=True
        if not valid:
            raise ValueError(f"invalid {op} parameters")
        types[key]=OPS[op].output
    if type(doc["output"])!=str or types.get(doc["output"]) not in ("logz","singleton"):
        raise ValueError("logZ or singleton output required")
    used={doc["output"]}
    for s in reversed(doc["steps"]):
        if s["id"] not in used:
            raise ValueError("unused operation")
        used.update(s["inputs"])


@dataclass
class StrategyState:
    messages: dict = field(default_factory=dict)
    warm_messages: bool = False
    reuse_tables: bool | str = True

    def __post_init__(self):
        if type(self.reuse_tables) is not bool and self.reuse_tables != "structure":
            raise ValueError("expected a boolean cache flag or structure-only reuse")


def run(doc,model,cache,budget,state=None):
    validate(doc)
    if len(doc["steps"])>budget.max_steps:
        raise ValueError("step budget exceeded")
    meter=Meter(budget)
    validate_model(model,meter)
    state=state if state is not None else StrategyState()
    values={"model":model}
    events=[]
    pending_messages={}
    original_graphs=set()
    replay_orders={}
    staged=cache.fork()
    for step in doc["steps"]:
        op=step["op"]; p=step["params"]; args=[values[a] for a in step["inputs"]]; a=args[0]
        detail={}; tick=perf_counter(); before=meter.work
        try:
            meter.charge(1)
            if op in REPRESENTATION_OPS:
                value,detail=representation_workflow.execute(op,args,p,meter)
            elif op=="conditional_marginal":
                value,detail=local_workflow.execute(a,p,meter)
            elif op=="saw_marginal":
                value,detail=saw_workflow.execute(a,p,meter)
            elif op in REGION_OPS:
                value,detail=region_workflow.execute(op,a,p,meter,model,state,pending_messages)
            elif op in FRACTIONAL_OPS:
                value,detail=fractional_workflow.execute(op,args,p,meter,model,replay_orders.get(step["inputs"][0]),
                                                        state,pending_messages,step["id"])
            elif op in TENSOR_OPS:
                value,detail=tensor_workflow.execute(op,a,p,meter)
            elif op=="factors":
                value=Graph.from_model(model)
                original_graphs.add(step["id"])
                replay_orders[step["id"]]=()
            elif op in ("eliminate","exact"):
                selection="all" if op=="exact" else p["subset"]
                if selection=="interiors":
                    if model.interface is None:
                        raise ValueError("block interface metadata required")
                    ports={v for i,j,_ in model.interface for v in (i,j)}
                    subset=[v for v in a.nodes if v not in ports]
                elif selection=="checkerboard":
                    if model.positions is None:
                        raise ValueError("lattice positions required")
                    subset=[v for v in a.nodes if int(sum(model.positions[v]))%2==0]
                elif selection=="all":
                    subset=a.nodes
                elif selection=="none":
                    subset=[]
                else:
                    subset=selection
                value,detail=partial(a,subset,meter,staged,state.reuse_tables)
                if op=="eliminate" and step["inputs"][0] in original_graphs:
                    replay_orders[step["id"]]=detail["order"]
                detail.update(remaining=len(value.nodes),max_scope=max((len(f.vars) for f in value.factors),default=0))
                if op=="exact":
                    value={"logz":float(value.evaluate(np.zeros((1,0),int))[0]),"basis":"exact_identity_float64"}
            elif op=="gauge":
                value=transfer(a,p["from"],p["to"],Factor((p["spin"],),[-p["shift"],p["shift"]]))
            elif op=="balance":
                value,detail=tighten(a,meter)
            elif op=="bp":
                topology=digest(["bp-v1",step["id"],[f.vars for f in a.factors]])
                initial=state.messages.get(topology) if state.warm_messages else None
                out=messages(a,p["sweeps"],meter,p["tolerance"],initial)
                if state.warm_messages:
                    pending_messages[topology]=out["messages"]
                detail={k:out[k] for k in ("sweeps","converged","message_change")}
                detail["warm_initialization"]=initial is not None
                value=(a,out)
            elif op=="bethe":
                value={"logz":a[1]["logz"],"basis":"factor_bp_empirical"}
            elif op in ("reference","guided_reference","predicted_reference"):
                fields=None
                family=p.get("family","product")
                if op=="guided_reference":
                    if a is not args[1][0]:
                        raise ValueError("messages belong to a different DAG graph")
                    fields=args[1][1]["fields"]
                if op=="predicted_reference":
                    predicted=prediction_features(a) @ np.asarray(p["coefficients"])
                    fields=dict(zip(a.nodes,predicted))
                    if p["refine"]:
                        degree={v:sum(v in f.vars for f in a.factors) for v in a.nodes}
                        initial=[np.array([[0.,2*fields[v]/degree[v]] for v in f.vars]).reshape(-1,2)
                                 for f in a.factors]
                        fields=messages(a,p["refine"],meter,initial=initial)["fields"]
                meter.charge(sum((1+len(f.vars)**2)*f.logv.size for f in a.factors))
                if family=="block_forest":
                    from .block_reference import block_reference
                    ref=block_reference(a,meter)
                else:
                    ref=reference(a,family,fields)
                detail={"family":family,"logz0":ref.logz0,"nodes":len(ref.nodes)}
                value=(a,ref)
            elif op in ("checked_is","forest_gate"):
                from .gates import resolve
                if a is not args[1][0]:
                    raise ValueError("reference belongs to a different DAG graph")
                value,detail=resolve(op,a,args[1][1],replay_orders.get(step["inputs"][0]),
                                     model,staged,meter,state.reuse_tables,p)
            elif op=="residual":
                if a is not args[1][0]:
                    raise ValueError("reference belongs to a different DAG graph")
                ref=args[1][1]; value=(ref,ref.residual(a))
            elif op=="tighten":
                ref,r=a; optimized,detail=tighten(r,meter); value=(ref,optimized)
            else:
                ref,r=a
                value=(importance(ref,r,p["draws"],p["seed"],meter) if op=="importance"
                       else ais(ref,r,p["draws"],p["levels"],p["seed"],meter))
                value["basis"]="stochastic_z_float64"
            values[step["id"]]=value
        except (ValueError,ArithmeticError,TimeoutError) as exc:
            events.append({"op":op,"status":"failed","error":str(exc),"wall_s":perf_counter()-tick,
                           "work_units":meter.work-before})
            return {"status":"failed","error":str(exc),"events":events,"work_units":meter.work},cache
        events.append({"id":step["id"],"op":op,"details":detail,"work_units":meter.work-before,
                       "wall_s":perf_counter()-tick})
    out=dict(values[doc["output"]])
    state.messages.update(pending_messages)
    if "logz" in out:
        out.update(kind="logz",value=out.pop("logz"))
    return {"status":"ok","output":out,"events":events,"work_units":meter.work,
            "peak_table_entries":meter.peak_entries,"cache_entries":staged.entries},staged
